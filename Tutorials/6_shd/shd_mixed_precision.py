"""
shd_mixed_precision.py
Pipeline: Train SNN trên SHD → Grid-search mixed-precision → Báo cáo + VHDL
"""

import warnings, logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*Non-scalable fonts.*")
warnings.filterwarnings("ignore", category=UserWarning)

import os, sys, json, datetime, math
import torch
from torch.utils.data import DataLoader
import numpy as np
import snntorch.surrogate as surrogate   # <-- THÊM DÒNG NÀY

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "spiker_mixed"))
from spikerplus.dataloaders.shd_dl import ShdDL
from spikerplus.net_builder        import NetBuilder
from spikerplus.trainer            import Trainer
from spikerplus.optimizer          import Optimizer, QuantSNN
from spikerplus.vhdl_generator     import VhdlGenerator
from spikerplus.vhdl               import write_vhdl

# ============================================================================
# Cấu hình
# ============================================================================
DATA_DIR    = "SHD/data"
BATCH_SIZE  = 64
NUM_STEPS   = 200
MODEL_PATH  = "snn_shd.pt"
RESULTS_DIR = "results_2"
VHDL_OUT_DIR = os.path.join(RESULTS_DIR, "SpikerSHD_MixedPrecision")
DEMO_MODE   = True
MAX_BITS    = None

# ============================================================================
# REPORT GENERATION  (giữ nguyên, không thay đổi)
# ============================================================================

def generate_report(df, best_config, acc_float, acc_uniform, acc_mixed,
                    uniform_config, n_in, n_h, n_out, optimizer, results_dir, log_path):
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
        "savefig.dpi"      : 300,
        "savefig.bbox"     : "tight",
        "axes.spines.top"  : False,
        "axes.spines.right": False,
        "axes.grid"        : True,
        "grid.alpha"       : 0.25,
        "grid.linestyle"   : "--",
    })

    df = df.copy()
    df["accuracy_pct"] = df["accuracy"] * 100

    def _cfg_from_row(row):
        return {
            ln: {
                "weights_bw": int(row[f"{ln}_weights_bw"]),
                "neurons_bw": int(row[f"{ln}_neurons_bw"]),
                "fp_dec": int(row[f"{ln}_fp_dec"]),
            }
            for ln in best_config
        }

    df["bit_cost"] = df.apply(
        lambda row: optimizer.bit_cost(_cfg_from_row(row), mode="full"),
        axis=1,
    )

    float_cfg = {ln: {"weights_bw": 32, "neurons_bw": 32, "fp_dec": 16} for ln in best_config}
    MEM_FLOAT   = optimizer.bit_cost(float_cfg, mode="full")
    MEM_UNIFORM = optimizer.bit_cost(uniform_config, mode="full")
    MEM_MIXED   = optimizer.bit_cost(best_config, mode="full")

    C0 = "#2271B5"
    C1 = "#e74c3c"
    CG = "#27ae60"
    CO = "#e67e22"

    csv_path = os.path.join(results_dir, "all_results.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    logging.info(f"CSV saved → {csv_path}")

    def _save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(results_dir, f"{name}.{ext}"))
        plt.close(fig)
        logging.info(f"  Saved {name}.pdf / .png")

    # Fig 1: Quantization sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, ln, color, title in zip(
            axes, ["layer_0","layer_1"], [C0, C1],
            ["(a) Hidden Layer (128 neurons)", "(b) Output Layer (20 neurons)"]):
        col_w = f"{ln}_weights_bw"
        grp   = df.groupby(col_w).agg(
            acc_mean=("accuracy_pct","mean"),
            acc_std =("accuracy_pct","std"),
            mem_mean=("bit_cost",    "mean")).reset_index()
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ln1 = ax.errorbar(grp[col_w], grp["acc_mean"],
                          yerr=grp["acc_std"], fmt="o-",
                          color=color, lw=2, ms=6, capsize=4,
                          label="Accuracy (mean ± std)")
        ln2 = ax2.plot(grp[col_w], grp["mem_mean"] / MEM_FLOAT * 100,
                       "s--", color="#888888", lw=1.5, ms=5,
                       label="Memory (% of Float32)")
        ax.axhline(acc_float * 100, color=CG, ls=":", lw=1.5,
                   label=f"Float32 ({acc_float*100:.2f}%)")
        bw  = best_config[ln]["weights_bw"]
        row = grp[grp[col_w] == bw]
        if not row.empty:
            ax.scatter([bw], [row["acc_mean"].values[0]],
                       marker="*", s=220, color="#e74c3c", zorder=6,
                       label=f"Best (w_bw={bw})")
        ax.set_xlabel("Weight Bitwidth")
        ax.set_ylabel("Test Accuracy (%)")
        ax2.set_ylabel("Memory (% of Float32)")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xticks(grp[col_w].values)
        ax2.set_ylim([0, 25])
        handles = [ln1] + ln2 + [plt.Line2D([0],[0],color=CG,ls=":",lw=1.5)]
        labels  = ["Accuracy (mean ± std)", "Memory (%Float32)",
                   f"Float32 ({acc_float*100:.2f}%)"]
        ax.legend(handles, labels, fontsize=8, loc="lower right")
    fig.suptitle("Impact of Weight Bitwidth on Accuracy and Memory — SHD",
                 fontsize=11, y=1.02, fontweight="bold")
    plt.tight_layout()
    _save(fig, "fig1_quantization_sensitivity")

    # Fig 2: Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (ln, title) in zip(axes, [
            ("layer_0","Hidden Layer (128 neurons)"),
            ("layer_1","Output Layer (20 neurons)")]):
        pivot = (df.groupby([f"{ln}_weights_bw", f"{ln}_neurons_bw"])
                   ["accuracy_pct"].mean().unstack())
        sns.heatmap(pivot, ax=ax, annot=True, fmt=".2f",
                    cmap="YlOrRd",
                    vmin=df["accuracy_pct"].min(),
                    vmax=df["accuracy_pct"].max(),
                    linewidths=0.5,
                    cbar_kws={"label":"Accuracy (%)","shrink":0.85},
                    annot_kws={"size":9,"fontweight":"bold"})
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Neuron State Bitwidth")
        ax.set_ylabel("Weight Bitwidth")
        ax.invert_yaxis()
        bw = best_config[ln]["weights_bw"]
        bn = best_config[ln]["neurons_bw"]
        if bw in pivot.index and bn in pivot.columns:
            bi = list(pivot.index).index(bw)
            bj = list(pivot.columns).index(bn)
            ax.add_patch(plt.Rectangle((bj,bi),1,1,fill=False,
                                       edgecolor="#e74c3c",lw=2.5))
            ax.text(bj+0.5, bi-0.15, "★",
                    ha="center", va="bottom", fontsize=14, color="#e74c3c")
    fig.suptitle(
        "Mean Test Accuracy by Per-Layer Bitwidth Configuration — SHD\n"
        "(averaged over fp_dec and the other layer's settings)",
        fontsize=11, y=1.02)
    plt.tight_layout()
    _save(fig, "fig2_accuracy_heatmap")

    # Fig 3: Pareto frontier
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    costs = df["bit_cost"].values
    accs  = df["accuracy_pct"].values
    is_pareto = np.ones(len(costs), bool)
    for i in range(len(costs)):
        for j in range(len(costs)):
            if i != j and costs[j] <= costs[i] and accs[j] >= accs[i]:
                is_pareto[i] = False; break
    df_p = df[is_pareto].sort_values("bit_cost")
    sc   = ax.scatter(df["bit_cost"], df["accuracy_pct"],
                      c=df["accuracy_pct"], cmap="Blues",
                      s=12, alpha=0.4, linewidths=0, zorder=1,
                      vmin=accs.min(), vmax=accs.max())
    ax.plot(df_p["bit_cost"], df_p["accuracy_pct"],
            "b-o", ms=4, lw=1.5, zorder=3, label="Pareto frontier")
    ax.axhline(acc_float*100, color=CG, ls="--", lw=1.3,
               label=f"Float32 ({acc_float*100:.2f}%, {MEM_FLOAT:.0f} kb)")
    ax.scatter([MEM_UNIFORM],[acc_uniform*100],
               marker="^", s=150, color=CO, zorder=5,
               label=f"Uniform ({acc_uniform*100:.2f}%, {MEM_UNIFORM:.0f} kb)")
    ax.scatter([MEM_MIXED],[acc_mixed*100],
               marker="*", s=280, color="#e74c3c", zorder=6,
               label=f"Best mixed ({acc_mixed*100:.2f}%, {MEM_MIXED:.0f} kb)")
    savings_pct = (MEM_UNIFORM - MEM_MIXED) / MEM_UNIFORM * 100
    if savings_pct > 0:
        ax.annotate("", xy=(MEM_MIXED, acc_mixed*100 - 0.3),
                    xytext=(MEM_UNIFORM, acc_uniform*100 - 0.3),
                    arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.2))
        ax.text((MEM_MIXED+MEM_UNIFORM)/2, acc_mixed*100-0.8,
                f"−{savings_pct:.1f}% memory",
                ha="center", fontsize=8.5, color="#333333", fontweight="bold")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Accuracy (%)", fontsize=9)
    ax.set_xlabel("Estimated Parameter Memory (kbits)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Accuracy–Memory Trade-off & Pareto Frontier — SHD",
                 fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    _save(fig, "fig3_pareto_frontier")

    # Fig 4: Bar comparison
    fig, ax = plt.subplots(figsize=(5, 4))
    bl = ["Float32\n(baseline)", "Uniform\nquantization", "Mixed-precision\n(this work)"]
    ba = [acc_float*100, acc_uniform*100, acc_mixed*100]
    bm = [MEM_FLOAT, MEM_UNIFORM, MEM_MIXED]
    bc = [CG, CO, "#e74c3c"]
    bars = ax.bar(bl, ba, color=bc, edgecolor="black",
                  linewidth=0.6, width=0.45, zorder=3)
    for bar, acc, mem in zip(bars, ba, bm):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f"{acc:.2f}%", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()-0.3,
                f"{mem:.0f} kbits", ha="center", va="top",
                fontsize=8, color="white", fontweight="bold")
    for i, (bar, acc) in enumerate(zip(bars[1:], ba[1:]), 1):
        delta = acc - acc_float*100
        sign  = "+" if delta >= 0 else ""
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f"Δ={sign}{delta:.2f}%", ha="center",
                fontsize=8.5, color=bc[i], fontweight="bold")
    ax.axhline(acc_float*100, color=CG, ls="--", lw=1, alpha=0.5)
    ymin = min(ba) - 2
    ax.set_ylim([ymin, max(ba) + 2.5])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Quantization Accuracy Comparison — SHD", fontweight="bold")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    mem_float2mixed  = (MEM_FLOAT  - MEM_MIXED) / MEM_FLOAT  * 100
    mem_uni2mixed    = (MEM_UNIFORM - MEM_MIXED) / MEM_UNIFORM * 100
    ax.text(0.98, 0.05,
            f"Memory savings:\n"
            f"Float32 → Mixed: −{mem_float2mixed:.1f}%\n"
            f"Uniform → Mixed: −{mem_uni2mixed:.1f}%",
            transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f8f8",
                      edgecolor="#cccccc", alpha=0.9))
    plt.tight_layout()
    _save(fig, "fig4_accuracy_comparison")

    # Fig 5: Sensitivity
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    params  = ["fp_dec", "weights_bw", "neurons_bw"]
    xlabels = ["Fixed-point Decimal Bits (fp_dec)",
               "Weight Bitwidth",
               "Neuron State Bitwidth"]
    for ax, param, xlabel in zip(axes, params, xlabels):
        for ln, label, color in [("layer_0","Hidden Layer (L0)",C0),
                                  ("layer_1","Output Layer (L1)",C1)]:
            col = f"{ln}_{param}"
            grp = df.groupby(col)["accuracy_pct"].agg(["mean","std"])
            ax.plot(grp.index, grp["mean"], "o-",
                    color=color, label=label, lw=2, ms=6, zorder=3)
            ax.fill_between(grp.index,
                            grp["mean"]-grp["std"],
                            grp["mean"]+grp["std"],
                            alpha=0.15, color=color)
            for x_val, y_val in zip(grp.index, grp["mean"]):
                ax.text(x_val, y_val+0.08, f"{y_val:.2f}",
                        ha="center", va="bottom", fontsize=7.5, color=color)
        ax.axhline(acc_float*100, color=CG, ls=":", lw=1.5,
                   label=f"Float32 ({acc_float*100:.2f}%)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy (%)" if param == "fp_dec" else "")
        ax.legend(fontsize=8)
        ax.set_xticks(sorted(df[f"layer_0_{param}"].unique()))
    fig.suptitle(
        "Per-Parameter Sensitivity Analysis — SHD\n"
        "(mean ± std across all other parameter settings)",
        fontsize=11, y=1.03, fontweight="bold")
    plt.tight_layout()
    _save(fig, "fig5_sensitivity_analysis")

    # Summary text
    def _cost2(cfg):
        return optimizer.bit_cost(cfg, mode="full")

    top10 = df.nlargest(10, "accuracy_pct")
    top10_lines = ["  {:>6} {:>6} {:>6}  {:>6} {:>6} {:>6}  {:>8} {:>8}".format(
        "l0_fp","l0_wbw","l0_nbw","l1_fp","l1_wbw","l1_nbw","loss","acc(%)")]
    for _, r in top10.iterrows():
        top10_lines.append(
            "  {:>6} {:>6} {:>6}  {:>6} {:>6} {:>6}  {:>8.4f} {:>8.2f}".format(
                int(r["layer_0_fp_dec"]), int(r["layer_0_weights_bw"]),
                int(r["layer_0_neurons_bw"]), int(r["layer_1_fp_dec"]),
                int(r["layer_1_weights_bw"]), int(r["layer_1_neurons_bw"]),
                r["loss"], r["accuracy_pct"]))

    text = "\n".join([
        "=" * 62,
        "  MIXED-PRECISION SNN SEARCH – SHD REPORT",
        f"  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 62,
        "",
        "── NETWORK ─────────────────────────────────────────────────",
        f"  {n_in} → {n_h} (SYN/II-order LIF, subtract) → {n_out} (LIF, none)",
        "",
        "── GRID SEARCH ─────────────────────────────────────────────",
        f"  Total configs  : {len(df)}",
        f"  Accuracy range : {df['accuracy_pct'].min():.2f}% – {df['accuracy_pct'].max():.2f}%",
        f"  Mean ± Std     : {df['accuracy_pct'].mean():.2f}% ± {df['accuracy_pct'].std():.2f}%",
        "",
        "── ACCURACY COMPARISON ─────────────────────────────────────",
        f"  Float32 (no quantization) : {acc_float*100:.2f}%  [{MEM_FLOAT:.1f} kbits]",
        f"  Uniform quantization      : {acc_uniform*100:.2f}%  [{_cost2(uniform_config):.1f} kbits]  Δ={acc_uniform*100-acc_float*100:+.2f}%",
        f"  Mixed-precision (ours)    : {acc_mixed*100:.2f}%  [{_cost2(best_config):.1f} kbits]  Δ={acc_mixed*100-acc_float*100:+.2f}%",
        f"  Memory savings vs uniform : {(_cost2(uniform_config)-_cost2(best_config))/_cost2(uniform_config)*100:.1f}%",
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
        "── SENSITIVITY ─────────────────────────────────────────────",
        *[f"  {ln}: " + ", ".join(
            f"{p}={df.groupby(f'{ln}_{p}')['accuracy_pct'].std().mean():.3f}%"
            for p in ["fp_dec","weights_bw","neurons_bw"])
          for ln in ["layer_0","layer_1"]],
        "",
        "=" * 62,
    ])

    p = os.path.join(results_dir, "summary.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n\n" + text)
    logging.info(f"Summary → {p}")
    logging.info(f"Toàn bộ kết quả → {results_dir}/")

# ============================================================================
# Hàm hỗ trợ
# ============================================================================
def round_pow2(x):
    if x <= 0: return 0.0
    return 2.0 ** round(math.log2(x))

def compute_sparsity_weight(epoch, val_loss, val_acc, firing_rate,
                            target_min=0.01, target_max=0.03,
                            max_weight=1e-4, ramp_epochs=40):
    epoch_factor = 1.0 - math.exp(-epoch / ramp_epochs)
    mid = (target_min + target_max) / 2
    half = (target_max - target_min) / 2
    rate_error = (firing_rate - mid) / half
    rate_factor = 1.0 + 0.5 * math.tanh(rate_error * 3)
    acc_factor = 1.0 / (1.0 + math.exp(-10*(val_acc-0.6)))
    loss_factor = 1.0 / (1.0 + math.exp(5*(val_loss-1.0)))
    return max_weight * epoch_factor * rate_factor * acc_factor * loss_factor

def measure_firing_rate(net, dataloader, hidden_layer_name='rlif1'):
    net.eval()
    total_spikes = 0
    total_neurons = 0
    total_steps = 0
    device = next(net.parameters()).device
    with torch.no_grad():
        for data, _ in dataloader:
            if data.dim() == 3 and data.shape[1] == net.n_cycles:
                data = data.permute(1, 0, 2)
            data = data.to(device)
            net(data)
            if hidden_layer_name not in net.spk_rec:
                spk_keys = [k for k in net.spk_rec.keys() if "fc" not in k and "drop" not in k]
                if not spk_keys:
                    return 0.0
                hidden_layer_name = spk_keys[0]
            spk = net.spk_rec[hidden_layer_name]
            total_spikes += spk.sum().item()
            total_neurons += spk.shape[1] * spk.shape[2]
            total_steps += spk.shape[0]
    if total_neurons * total_steps == 0:
        return 0.0
    return total_spikes / (total_neurons * total_steps)

# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    import pandas as pd
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = os.path.join(RESULTS_DIR, "run.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                        datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    log = logging.getLogger(__name__)

    def collate_shd(batch):
        inputs = [item[0] for item in batch]
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        return torch.stack(inputs, dim=1), labels

    shd_dl = ShdDL(data_dir=DATA_DIR, num_steps=NUM_STEPS)
    train_loader = DataLoader(shd_dl.train_set, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0, drop_last=True,
                              collate_fn=collate_shd)
    test_loader = DataLoader(shd_dl.test_set, batch_size=BATCH_SIZE,
                             shuffle=True, num_workers=0, drop_last=True,
                             collate_fn=collate_shd)

    sample = next(iter(train_loader))
    n_cycles = sample[0].shape[0]
    n_inputs = sample[0].shape[2]
    n_hidden = 512
    n_output = 20
    log.info(f"n_cycles={n_cycles}  n_inputs={n_inputs}  n_output={n_output}")

    net_dict = {
        "n_cycles": n_cycles,
        "n_inputs": n_inputs,
        "layer_0": {"neuron_model":"rlif","n_neurons":n_hidden,"alpha":0.9,"learn_alpha":False,
                    "beta":0.9,"learn_beta":True,"threshold":0.8,"learn_threshold":True,
                    "reset_mechanism":"subtract"},
        "layer_1": {"neuron_model":"lif","n_neurons":n_output,"beta":0.9375,"learn_beta":True,
                    "threshold":0.8,"learn_threshold":True,"reset_mechanism":"none"},
    }

    snn = NetBuilder(net_dict).build()
    snn.layers["drop1"].p = 0.2
    snn.layers["drop2"].p = 0.2

    # Surrogate gradient slope
    for layer in snn.layers.values():
        if hasattr(layer, 'spike_grad'):
            layer.spike_grad = surrogate.fast_sigmoid(slope=15)

    # ===== Stage 1+2: Dense + Adaptive Sparsity =====
    if os.path.exists(MODEL_PATH):
        log.info(f"Load checkpoint {MODEL_PATH}")
        snn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    else:
        log.info("Stage 1+2: Dense + Adaptive Sparsity")
        optimizer = torch.optim.Adam(snn.parameters(), lr=1e-4, betas=(0.9,0.999), weight_decay=5e-5)
        trainer = Trainer(snn, readout_type='mem_avg', optimizer=optimizer,
                          dead_zone_range=(0.01,0.03), threshold_reg_weight=1e-4,
                          threshold_target=0.6, decay_reg_weight=0.0, grad_clip_norm=5.0)

        total_epochs = 200
        warmup_epochs = 10
        scheduler_warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: min(1.0, (e+1)/warmup_epochs))
        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs-warmup_epochs, eta_min=1e-6)

        best_val_acc = 0.0
        patience = 30
        wait = 0
        for epoch in range(total_epochs):
            train_loss, train_acc = trainer.train_one_epoch(train_loader, epoch=epoch)
            val_loss, val_acc = trainer.evaluate(test_loader)
            val_rate = measure_firing_rate(snn, test_loader, 'rlif1')
            new_lambda = compute_sparsity_weight(epoch, val_loss, val_acc, val_rate)
            trainer.set_sparsity_weight(new_lambda)

            if epoch < warmup_epochs:
                scheduler_warmup.step()
            else:
                scheduler_cosine.step()

            trainer.log(epoch, train_loss, val_loss, train_acc, val_acc)
            if epoch % 5 == 0:
                log.info(f"  FR={val_rate*100:.2f}%, λ={new_lambda:.2e}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                wait = 0
                torch.save(snn.state_dict(), MODEL_PATH)
            else:
                wait += 1
                if wait >= patience:
                    log.info(f"Early stop at epoch {epoch+1}")
                    break

        # Lưu optimizer state cuối và lr cuối
        optimizer_state = optimizer.state_dict()
        final_lr = scheduler_cosine.get_last_lr()[0] if epoch >= warmup_epochs else 1e-4
        log.info(f"Final LR: {final_lr:.2e}")
        snn.load_state_dict(torch.load(MODEL_PATH))
        log.info(f"Best val acc: {best_val_acc*100:.2f}%")

    # Float32 baseline
    _, acc_float = Trainer(snn, readout_type='mem_avg').evaluate(test_loader)
    log.info(f"Float32 accuracy: {acc_float*100:.2f}%")

    # ===== Stage 3: Sensitivity analysis =====
    log.info("=== Sensitivity analysis ===")
    # Tạo Optimizer tạm chỉ để chạy sensitivity
    temp_opt = Optimizer(snn, net_dict, {})  # config rỗng, nhưng sẽ dùng sensitivity_scan
    sens_results = temp_opt.sensitivity_scan(test_loader, ref_bw=8, low_bw=4)
    for r in sens_results:
        log.info(f"  {r['layer']}: loss={r['acc_loss_pp']:.2f}pp, sensitive={r['sensitive']}")

    # ===== Stage 4: Grid Search với bounds thu hẹp =====
    log.info("=== Grid Search (thu hẹp) ===")
    bounds = temp_opt.get_search_bounds_from_sensitivity(sens_results, ref_bw=8, low_bw=4, threshold=1.0)
    optim_config = {}
    for ln, b in bounds.items():
        optim_config[ln] = {
            "weights_bw": {"min": b['weights_bw'][0], "max": b['weights_bw'][1]},
            "neurons_bw": {"min": b['neurons_bw'][0], "max": b['neurons_bw'][1]},
            "fp_dec": {"min": b['fp_dec'][0], "max": b['fp_dec'][1]}
        }
    # Nếu DEMO_MODE, thu hẹp hơn nữa
    if DEMO_MODE:
        for ln in optim_config:
            optim_config[ln]["weights_bw"]["max"] = min(optim_config[ln]["weights_bw"]["max"], 8)
            optim_config[ln]["neurons_bw"]["max"] = min(optim_config[ln]["neurons_bw"]["max"], 8)
            optim_config[ln]["fp_dec"]["max"] = min(optim_config[ln]["fp_dec"]["max"], 6)
    log.info(f"Search bounds: {json.dumps(optim_config, indent=2)}")

    opt = Optimizer(snn, net_dict, optim_config)
    results = opt.optimize(test_loader, max_bits=MAX_BITS)
    best_config = opt.best_config
    log.info(f"Best config: {json.dumps(best_config, indent=2)}")

    # ===== Stage 5: QAT với best_config =====
    log.info("=== QAT with best config ===")
    quant_snn = QuantSNN(net_dict, best_config, stochastic=True)
    quant_snn.load_state_dict(snn.state_dict())

    # Kế thừa learning rate cuối của float, nhân 0.2
    qat_lr = final_lr * 0.2
    log.info(f"QAT initial lr: {qat_lr:.2e}")
    optimizer_qat = torch.optim.Adam(quant_snn.parameters(), lr=qat_lr, weight_decay=1e-5)
    # Có thể load optimizer state nếu muốn, nhưng do thêm quantizer nên bỏ qua

    trainer_qat = Trainer(quant_snn, readout_type='mem_avg', optimizer=optimizer_qat,
                          dead_zone_range=(0.01,0.03), threshold_reg_weight=1e-4,
                          threshold_target=0.6, decay_reg_weight=5e-4, grad_clip_norm=5.0)
    trainer_qat.set_sparsity_weight(1e-4)  # duy trì sparsity
    scheduler_qat = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_qat, T_max=40, eta_min=qat_lr * 0.1)

    best_qat_acc = 0.0
    patience_qat = 10
    wait_qat = 0
    for epoch in range(40):
        train_loss, train_acc = trainer_qat.train_one_epoch(train_loader, epoch=epoch)
        val_loss, val_acc = trainer_qat.evaluate(test_loader)
        scheduler_qat.step()
        trainer_qat.log(epoch, train_loss, val_loss, train_acc, val_acc)
        if val_acc > best_qat_acc:
            best_qat_acc = val_acc
            wait_qat = 0
            torch.save(quant_snn.state_dict(), "quant_best.pt")
        else:
            wait_qat += 1
            if wait_qat >= patience_qat:
                log.info(f"Early stop QAT at epoch {epoch+1}")
                break
    quant_snn.load_state_dict(torch.load("quant_best.pt"))
    log.info(f"QAT best acc: {best_qat_acc*100:.2f}%")
    snn = quant_snn

    # ===== Stage 6: Power‑of‑Two Projection và Recovery =====
    log.info("=== Power-of-Two Projection and Recovery ===")
    valid_shifts = np.array([1,2,3,4,5,6])
    valid_decays = 1.0 - 2.0**(-valid_shifts)
    def round_decay(x):
        idx = np.abs(valid_decays - x).argmin()
        return float(valid_decays[idx])

    with torch.no_grad():
        for name, param in snn.named_parameters():
            if 'beta' in name or 'alpha' in name:
                rounded = round_decay(param.item())
                param.fill_(rounded)
                param.requires_grad = False

    # Freeze threshold, chỉ train weight và bias
    for name, param in snn.named_parameters():
        if 'beta' in name or 'alpha' in name or 'threshold' in name:
            param.requires_grad = False
        else:
            param.requires_grad = True

    optimizer_rec = torch.optim.Adam(filter(lambda p: p.requires_grad, snn.parameters()),
                                     lr=1e-5, weight_decay=1e-5)
    trainer_rec = Trainer(snn, readout_type='mem_avg', optimizer=optimizer_rec,
                          dead_zone_range=(0.01,0.03), threshold_reg_weight=0.0,
                          decay_reg_weight=0.0)
    scheduler_rec = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_rec, T_max=30, eta_min=1e-7)

    best_rec_acc = 0.0
    for epoch in range(30):
        train_loss, train_acc = trainer_rec.train_one_epoch(train_loader, epoch=epoch)
        val_loss, val_acc = trainer_rec.evaluate(test_loader)
        scheduler_rec.step()
        log.info(f"Recovery Epoch {epoch+1}: acc={val_acc*100:.2f}%")
        if val_acc > best_rec_acc:
            best_rec_acc = val_acc
            torch.save(snn.state_dict(), "recovery_best.pt")
    snn.load_state_dict(torch.load("recovery_best.pt"))
    log.info(f"Recovery best acc: {best_rec_acc*100:.2f}%")

    # ===== Đánh giá cuối cùng =====
    log.info("=== Final evaluation ===")
    _, acc_final = Trainer(snn, readout_type='mem_avg').evaluate(test_loader)
    log.info(f"Final accuracy: {acc_final*100:.2f}%")

    # ===== Grid Search again? Không cần vì đã có best_config =====
    # Tính uniform và mixed accuracy (đã có trong opt)
    uniform_config = {ln: {"weights_bw": max(v['weights_bw'] for v in best_config.values()),
                           "neurons_bw": max(v['neurons_bw'] for v in best_config.values()),
                           "fp_dec": max(v['fp_dec'] for v in best_config.values())}
                      for ln in best_config}
    # Gán lại opt.net = snn để dùng evaluate
    opt.net = snn
    opt.build_quant_snn(uniform_config)
    _, acc_uniform = opt.evaluate(test_loader)
    opt.build_quant_snn(best_config)
    _, acc_mixed = opt.evaluate(test_loader)

    log.info(f"\n{'='*52}\n  Float32  : {acc_float*100:.2f}%\n  Uniform  : {acc_uniform*100:.2f}%\n  Mixed    : {acc_mixed*100:.2f}%\n{'='*52}")

    # ===== Báo cáo =====
    # Lưu kết quả của grid search vào dataframe (opt.results đã có)
    # Nhưng do opt.results đã được tính, ta dùng nó cho báo cáo
    df = pd.DataFrame(opt.results)
    generate_report(df, best_config, acc_float, acc_uniform, acc_mixed,
                    uniform_config, n_inputs, n_hidden, n_output, opt, RESULTS_DIR, log_path)

    # ===== VHDL =====
    log.info("Generating VHDL")
    gen = VhdlGenerator(snn, best_config)
    write_vhdl(gen.generate(functional=True, interface=True), output_dir=VHDL_OUT_DIR)
    log.info(f"VHDL → {VHDL_OUT_DIR}")
    log.info("Done")