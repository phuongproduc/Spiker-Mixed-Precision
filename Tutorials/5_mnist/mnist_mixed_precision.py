"""
mnist_mixed_precision.py
Pipeline: Train SNN → Grid-search mixed-precision → Sinh báo cáo + VHDL

Yêu cầu:
    pip install torch torchvision snntorch pandas matplotlib seaborn tabulate
"""

import os, sys, json, logging, datetime
import torch

# ── Import spikerplus ────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "spiker_mixed"))
from spikerplus.dataloaders.mnist_dl import MnistDL
from spikerplus.net_builder          import NetBuilder
from spikerplus.trainer              import Trainer
from spikerplus.optimizer            import Optimizer
from spikerplus.vhdl_generator       import VhdlGenerator
from spikerplus.vhdl                 import write_vhdl

# ============================================================================
# CẤU HÌNH – chỉnh tại đây
# ============================================================================
DATA_DIR      = "Mnist/data"
BATCH_SIZE    = 64
NUM_STEPS     = 100
N_EPOCHS      = 20
MODEL_PATH    = "snn_mnist.pt"
RESULTS_DIR   = "results"
VHDL_OUT_DIR  = os.path.join(RESULTS_DIR, "SpikerMnist_MixedPrecision")
DEMO_MODE     = True   # True=range hẹp; False=full search


# ============================================================================
# REPORT GENERATION
# ============================================================================

def generate_report(df, best_config, acc_float, acc_uniform, acc_mixed,
                    uniform_config, n_in, n_h, n_out, results_dir, log_path):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    os.makedirs(results_dir, exist_ok=True)

    plt.rcParams.update({
        "font.family"      : "DejaVu Sans",
        "font.size"        : 11,
        "axes.labelsize"   : 12,
        "axes.titlesize"   : 12,
        "xtick.labelsize"  : 10,
        "ytick.labelsize"  : 10,
        "legend.fontsize"  : 9,
        "figure.dpi"       : 150,
        "savefig.dpi"      : 300,
        "savefig.bbox"     : "tight",
        "axes.grid"        : True,
        "grid.alpha"       : 0.3,
        "axes.spines.top"  : False,
        "axes.spines.right": False,
    })

    df = df.copy()
    df["accuracy_pct"] = df["accuracy"] * 100
    df["bit_cost"] = (
        df["layer_0_weights_bw"] * n_in * n_h +
        df["layer_1_weights_bw"] * n_h * n_out +
        df["layer_0_neurons_bw"] * n_h +
        df["layer_1_neurons_bw"] * n_out
    ) / 1000.0

    csv_path = os.path.join(results_dir, "all_results.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    logging.info(f"CSV saved → {csv_path}")

    _write_summary(df, best_config, acc_float, acc_uniform, acc_mixed,
                   uniform_config, n_in, n_h, n_out, results_dir, log_path)
    _fig_heatmap(df, results_dir)
    _fig_pareto(df, best_config, acc_float, acc_uniform, acc_mixed,
                uniform_config, n_in, n_h, n_out, results_dir)
    _fig_comparison(acc_float, acc_uniform, acc_mixed, results_dir)
    _fig_sensitivity(df, results_dir)
    logging.info(f"Toàn bộ kết quả → {results_dir}/")


def _save(fig, results_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(results_dir, f"{name}.{ext}"))
    import matplotlib.pyplot as plt
    plt.close(fig)
    logging.info(f"  Saved {name}.pdf / .png")


def _fig_heatmap(df, results_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns

    layer_info = [
        ("layer_0", "Hidden Layer (128 neurons)"),
        ("layer_1", "Output Layer (10 neurons)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    vmin = df["accuracy_pct"].min()
    vmax = df["accuracy_pct"].max()

    for ax, (ln, title) in zip(axes, layer_info):
        pivot = (df.groupby([f"{ln}_weights_bw", f"{ln}_neurons_bw"])
                   ["accuracy_pct"].mean().unstack())
        sns.heatmap(pivot, ax=ax, annot=True, fmt=".2f",
                    cmap="YlOrRd", vmin=vmin, vmax=vmax,
                    linewidths=0.5,
                    cbar_kws={"label": "Accuracy (%)", "shrink": 0.85},
                    annot_kws={"size": 8})
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Neuron State Bitwidth")
        ax.set_ylabel("Weight Bitwidth")
        ax.invert_yaxis()

    fig.suptitle(
        "Mean Test Accuracy by Per-Layer Bitwidth Configuration\n"
        "(averaged over fp_dec and the other layer's settings)",
        fontsize=11, y=1.02)
    plt.tight_layout()
    _save(fig, results_dir, "fig1_accuracy_heatmap")


def _fig_pareto(df, best_config, acc_float, acc_uniform, acc_mixed,
                uniform_config, n_in, n_h, n_out, results_dir):
    import matplotlib.pyplot as plt
    import numpy as np

    def _cost(cfg):
        return (cfg["layer_0"]["weights_bw"] * n_in * n_h +
                cfg["layer_1"]["weights_bw"] * n_h * n_out +
                cfg["layer_0"]["neurons_bw"] * n_h +
                cfg["layer_1"]["neurons_bw"] * n_out) / 1000.0

    costs = df["bit_cost"].values
    accs  = df["accuracy_pct"].values
    is_pareto = []
    for i in range(len(costs)):
        dominated = any(
            (costs[j] <= costs[i] and accs[j] >= accs[i])
            for j in range(len(costs)) if j != i
        )
        is_pareto.append(not dominated)
    df_p = df[is_pareto].sort_values("bit_cost")

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    sc = ax.scatter(df["bit_cost"], df["accuracy_pct"],
                    c=df["accuracy_pct"], cmap="Blues",
                    s=8, alpha=0.35, linewidths=0, zorder=1)
    ax.plot(df_p["bit_cost"], df_p["accuracy_pct"],
            "b-o", ms=4, lw=1.5, zorder=3, label="Pareto frontier")

    float_cost = 32 * (n_in * n_h + n_h * n_out) / 1000.0
    ax.axhline(acc_float * 100, color="#27ae60", ls="--", lw=1.2,
               label=f"Float32 ({acc_float*100:.2f}%)")

    uc_cost = _cost(uniform_config)
    ax.scatter([uc_cost], [acc_uniform * 100],
               marker="^", s=120, color="#e67e22", zorder=5,
               label=f"Uniform ({acc_uniform*100:.2f}%, {uc_cost:.1f} kb)")

    bc_cost = _cost(best_config)
    ax.scatter([bc_cost], [acc_mixed * 100],
               marker="*", s=220, color="#e74c3c", zorder=6,
               label=f"Best mixed ({acc_mixed*100:.2f}%, {bc_cost:.1f} kb)")

    savings_pct = (uc_cost - bc_cost) / uc_cost * 100
    ax.annotate(f"−{savings_pct:.1f}% memory",
                xy=(bc_cost, acc_mixed * 100),
                xytext=(bc_cost + 2, acc_mixed * 100 - 0.12),
                fontsize=8, color="#e74c3c",
                arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=0.8))

    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Accuracy (%)", fontsize=9)
    ax.set_xlabel("Estimated Parameter Memory (kbits)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Accuracy–Memory Trade-off & Pareto Frontier", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    _save(fig, results_dir, "fig2_pareto_frontier")


def _fig_comparison(acc_float, acc_uniform, acc_mixed, results_dir):
    import matplotlib.pyplot as plt

    labels = ["Float32\n(baseline)", "Uniform\nquantization", "Mixed-precision\n(ours)"]
    values = [acc_float * 100, acc_uniform * 100, acc_mixed * 100]
    colors = ["#2ecc71", "#3498db", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar(labels, values, color=colors, hatch=["", "//", ""],
                  edgecolor="black", linewidth=0.6, width=0.5, zorder=3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.04, f"{val:.2f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.axhline(acc_float * 100, color="#27ae60", ls="--", lw=1, alpha=0.6)

    for i, (bar, val) in enumerate(zip(bars[1:], values[1:]), 1):
        delta = val - acc_float * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() - 0.18, f"Δ={delta:+.2f}%",
                ha="center", fontsize=8, color="white", fontweight="bold")

    ax.set_ylim([min(values) - 0.5, max(values) + 0.5])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Quantization Accuracy Comparison", fontweight="bold")
    ax.grid(axis="y", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    _save(fig, results_dir, "fig3_accuracy_comparison")


def _fig_sensitivity(df, results_dir):
    import matplotlib.pyplot as plt

    params  = ["fp_dec", "weights_bw", "neurons_bw"]
    xlabels = ["Decimal Point (fp_dec)", "Weight Bitwidth", "Neuron State Bitwidth"]
    layers  = [("layer_0", "Hidden Layer", "#3498db"),
               ("layer_1", "Output Layer", "#e74c3c")]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, param, xlabel in zip(axes, params, xlabels):
        for ln, label, color in layers:
            col = f"{ln}_{param}"
            grp = df.groupby(col)["accuracy_pct"].agg(["mean", "std"])
            ax.plot(grp.index, grp["mean"], "o-",
                    color=color, label=label, lw=1.8, ms=5)
            ax.fill_between(grp.index,
                            grp["mean"] - grp["std"],
                            grp["mean"] + grp["std"],
                            alpha=0.15, color=color)
            for x_val, y_val in zip(grp.index, grp["mean"]):
                ax.text(x_val, y_val + 0.02, f"{y_val:.2f}",
                        ha="center", va="bottom", fontsize=7, color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy (%)" if param == "fp_dec" else "")
        ax.legend(fontsize=8)
        ax.set_xticks(sorted(df[f"layer_0_{param}"].unique()))

    fig.suptitle(
        "Parameter Sensitivity Analysis\n"
        "(mean ± std across all other parameter settings)",
        fontsize=11, y=1.03, fontweight="bold")
    plt.tight_layout()
    _save(fig, results_dir, "fig4_sensitivity_analysis")


def _write_summary(df, best_config, acc_float, acc_uniform, acc_mixed,
                   uniform_config, n_in, n_h, n_out, results_dir, log_path):
    def _cost(cfg):
        return (cfg["layer_0"]["weights_bw"] * n_in * n_h +
                cfg["layer_1"]["weights_bw"] * n_h * n_out +
                cfg["layer_0"]["neurons_bw"] * n_h +
                cfg["layer_1"]["neurons_bw"] * n_out) / 1000.0

    bc  = _cost(best_config)
    uc  = _cost(uniform_config)
    f32 = 32 * (n_in * n_h + n_h * n_out) / 1000.0

    top10 = df.nlargest(10, "accuracy_pct")
    top10_lines = ["  {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>8}".format(
        "l0_fp","l0_wbw","l0_nbw","l1_fp","l1_wbw","l1_nbw","loss","acc(%)")]
    for _, r in top10.iterrows():
        top10_lines.append("  {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8.4f} {:>8.2f}".format(
            int(r["layer_0_fp_dec"]), int(r["layer_0_weights_bw"]), int(r["layer_0_neurons_bw"]),
            int(r["layer_1_fp_dec"]), int(r["layer_1_weights_bw"]), int(r["layer_1_neurons_bw"]),
            r["loss"], r["accuracy_pct"]))

    sens_lines = []
    for ln in ["layer_0", "layer_1"]:
        sens_lines.append(f"  {ln}:")
        for p in ["fp_dec", "weights_bw", "neurons_bw"]:
            g = df.groupby(f"{ln}_{p}")["accuracy_pct"].std()
            sens_lines.append(f"    {p:15s}: std = {g.min():.3f}% – {g.max():.3f}%")

    text = "\n".join([
        "=" * 62,
        "  MIXED-PRECISION SNN SEARCH – FULL REPORT",
        f"  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 62,
        "",
        "── NETWORK ─────────────────────────────────────────────────",
        f"  {n_in} → {n_h} (LIF, subtract) → {n_out} (LIF, none)",
        "",
        "── GRID SEARCH ─────────────────────────────────────────────",
        f"  Total configs  : {len(df)}",
        f"  Accuracy range : {df['accuracy_pct'].min():.2f}% – {df['accuracy_pct'].max():.2f}%",
        f"  Mean ± Std     : {df['accuracy_pct'].mean():.2f}% ± {df['accuracy_pct'].std():.2f}%",
        "",
        "── ACCURACY COMPARISON ─────────────────────────────────────",
        f"  Float32 (no quantization) : {acc_float*100:.2f}%  [{f32:.1f} kbits]",
        f"  Uniform quantization      : {acc_uniform*100:.2f}%  [{uc:.1f} kbits]  Δ={acc_uniform*100-acc_float*100:+.2f}%",
        f"  Mixed-precision (ours)    : {acc_mixed*100:.2f}%  [{bc:.1f} kbits]  Δ={acc_mixed*100-acc_float*100:+.2f}%",
        f"  Memory savings vs uniform : {(uc-bc)/uc*100:.1f}%",
        "",
        "── BEST CONFIG ─────────────────────────────────────────────",
        json.dumps(best_config, indent=4),
        "",
        "── UNIFORM CONFIG ──────────────────────────────────────────",
        json.dumps(uniform_config, indent=4),
        "",
        "── TOP-10 CONFIGURATIONS ───────────────────────────────────",
        *top10_lines,
        "",
        "── SENSITIVITY (std of accuracy per parameter) ─────────────",
        *sens_lines,
        "",
        "── OUTPUT FILES ────────────────────────────────────────────",
        "  all_results.csv           – all search results",
        "  fig1_accuracy_heatmap.pdf – heatmap accuracy per layer",
        "  fig2_pareto_frontier.pdf  – accuracy vs memory Pareto",
        "  fig3_accuracy_comparison.pdf – uniform vs mixed bar chart",
        "  fig4_sensitivity_analysis.pdf – per-parameter sensitivity",
        "  summary.txt               – this file",
        "  run.log                   – full run log",
        "=" * 62,
    ])

    p = os.path.join(results_dir, "summary.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n\n" + text)
    logging.info(f"Summary saved → {p}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    import pandas as pd

    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = os.path.join(RESULTS_DIR, "run.log")
    logging.basicConfig(
        level    = logging.INFO,
        format   = "%(asctime)s  %(message)s",
        datefmt  = "%H:%M:%S",
        handlers = [
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger(__name__)
    log.info(f"Log → {log_path}")

    # Load data
    log.info("=== Load MNIST ===")
    dl = MnistDL(data_dir=DATA_DIR, num_steps=NUM_STEPS)
    train_loader, test_loader = dl.load(batch_size=BATCH_SIZE, num_workers=0)
    sample   = next(iter(train_loader))
    n_cycles = sample[0].shape[1]
    n_inputs  = sample[0].shape[2]
    n_hidden, n_output = 128, 10
    log.info(f"n_cycles={n_cycles}  n_inputs={n_inputs}")

    # Net dict
    net_dict = {
        "n_cycles": n_cycles, "n_inputs": n_inputs,
        "layer_0": {"neuron_model":"lif","n_neurons":n_hidden,
                    "beta":0.9375,"learn_beta":False,
                    "threshold":1.,"learn_threshold":False,"reset_mechanism":"subtract"},
        "layer_1": {"neuron_model":"lif","n_neurons":n_output,
                    "beta":0.9375,"learn_beta":False,
                    "threshold":1.,"learn_threshold":False,"reset_mechanism":"none"},
    }

    # Train / load
    snn = NetBuilder(net_dict).build()
    if os.path.exists(MODEL_PATH):
        log.info(f"=== Load checkpoint: {MODEL_PATH} ===")
        snn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    else:
        log.info(f"=== Train {N_EPOCHS} epochs ===")
        Trainer(snn).train(train_loader, test_loader, n_epochs=N_EPOCHS)
        torch.save(snn.state_dict(), MODEL_PATH)
        log.info(f"Checkpoint saved → {MODEL_PATH}")

    # Float baseline
    log.info("=== Float32 baseline ===")
    _, acc_float = Trainer(snn).evaluate(test_loader)
    log.info(f"Float32 accuracy: {acc_float*100:.2f}%")

    # Optim config
    if DEMO_MODE:
        optim_config = {
            "layer_0": {"weights_bw":{"min":4,"max":8},
                        "neurons_bw":{"min":8,"max":10},
                        "fp_dec"    :{"min":4,"max":5}},
            "layer_1": {"weights_bw":{"min":4,"max":6},
                        "neurons_bw":{"min":6,"max":8},
                        "fp_dec"    :{"min":4,"max":5}},
        }
    else:
        optim_config = {
            "layer_0": {"weights_bw":{"min":4,"max":10},
                        "neurons_bw":{"min":4,"max":10},
                        "fp_dec"    :{"min":3,"max":6}},
            "layer_1": {"weights_bw":{"min":4,"max":8},
                        "neurons_bw":{"min":4,"max":8},
                        "fp_dec"    :{"min":3,"max":6}},
        }

    # Grid search
    log.info("=== Grid search ===")
    opt = Optimizer(snn, net_dict, optim_config)
    opt.optimize(test_loader)
    opt.save_best_config(os.path.join(RESULTS_DIR, "best_config.json"))
    log.info(f"Best config:\n{json.dumps(opt.best_config, indent=4)}")

    # So sánh
    def _uniform(best):
        mw = max(v["weights_bw"] for v in best.values())
        mn = max(v["neurons_bw"] for v in best.values())
        mf = max(v["fp_dec"]     for v in best.values())
        return {ln: {"weights_bw":mw,"neurons_bw":mn,"fp_dec":mf} for ln in best}

    uniform_config = _uniform(opt.best_config)
    opt.build_quant_snn(uniform_config);  _, acc_uniform = opt.evaluate(test_loader)
    opt.build_quant_snn(opt.best_config); _, acc_mixed   = opt.evaluate(test_loader)

    log.info(f"\n{'='*52}\n"
             f"  Float32  : {acc_float*100:.2f}%\n"
             f"  Uniform  : {acc_uniform*100:.2f}%\n"
             f"  Mixed    : {acc_mixed*100:.2f}%\n"
             f"{'='*52}")

    # Report + biểu đồ
    log.info("=== Sinh báo cáo ===")
    generate_report(
        df=pd.DataFrame(opt.results),
        best_config=opt.best_config,
        acc_float=acc_float, acc_uniform=acc_uniform, acc_mixed=acc_mixed,
        uniform_config=uniform_config,
        n_in=n_inputs, n_h=n_hidden, n_out=n_output,
        results_dir=RESULTS_DIR, log_path=log_path,
    )

    # VHDL
    log.info("=== Sinh VHDL ===")
    gen = VhdlGenerator(opt.net, opt.best_config)
    write_vhdl(gen.generate(functional=True, interface=True), output_dir=VHDL_OUT_DIR)
    log.info(f"VHDL → {VHDL_OUT_DIR}/")
    log.info("=== Hoàn thành ===")