"""
shd_mixed_precision.py
Pipeline: Train SNN trên SHD → Grid-search mixed-precision → Báo cáo + VHDL

Yêu cầu:
    pip install torch tonic snntorch pandas matplotlib seaborn tabulate

Dataset SHD (Spiking Heidelberg Digits):
    - 20 classes (0–9 tiếng Anh + tiếng Đức)
    - Input: 700 frequency channels
    - Tự động tải khi chạy lần đầu (khoảng 1.3 GB)
"""

# ── Tắt warning font NotoColorEmoji ──────────────────────────────────────────
import warnings, logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*Non-scalable fonts.*")
warnings.filterwarnings("ignore", category=UserWarning)

import os, sys, json, datetime
import torch
from torch.utils.data import DataLoader

# ── Import spikerplus ─────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "spiker_mixed"))
from spikerplus.dataloaders.shd_dl import ShdDL
from spikerplus.net_builder        import NetBuilder
from spikerplus.trainer            import Trainer
from spikerplus.optimizer          import Optimizer
from spikerplus.vhdl_generator     import VhdlGenerator
from spikerplus.vhdl               import write_vhdl

# ============================================================================
# CẤU HÌNH – chỉnh tại đây
# ============================================================================
DATA_DIR    = "SHD/data"
BATCH_SIZE  = 64
NUM_STEPS   = 200
N_EPOCHS    = 80   # syn neuron cần nhiều epoch hơn lif để hội tụ

MODEL_PATH  = "snn_shd.pt"
RESULTS_DIR = "results_2"
VHDL_OUT_DIR = os.path.join(RESULTS_DIR, "SpikerSHD_MixedPrecision")

# True = range hẹp (chạy nhanh, test);  False = full search (báo cáo)
DEMO_MODE   = True
# Budget ước lượng bộ nhớ (kbits) để giới hạn BRAM; đặt None nếu muốn bỏ qua.
MAX_BITS    = 1600


# ============================================================================
# REPORT GENERATION  (giống mnist, chỉ đổi nhãn layer)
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

    # Hằng số từ kết quả
    float_cfg = {ln: {"weights_bw": 32, "neurons_bw": 32, "fp_dec": 16} for ln in best_config}
    MEM_FLOAT   = optimizer.bit_cost(float_cfg, mode="full")
    MEM_UNIFORM = optimizer.bit_cost(uniform_config, mode="full")
    MEM_MIXED   = optimizer.bit_cost(best_config, mode="full")

    # Màu sắc
    C0 = "#2271B5"
    C1 = "#e74c3c"
    CG = "#27ae60"
    CO = "#e67e22"

    # Lưu CSV
    csv_path = os.path.join(results_dir, "all_results.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    logging.info(f"CSV saved → {csv_path}")

    def _save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(results_dir, f"{name}.{ext}"))
        plt.close(fig)
        logging.info(f"  Saved {name}.pdf / .png")

    # ── Fig 1: Quantization sensitivity ──────────────────────────────────────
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

    # ── Fig 2: Heatmap ────────────────────────────────────────────────────────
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

    # ── Fig 3: Pareto frontier ────────────────────────────────────────────────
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

    # ── Fig 4: Bar comparison ─────────────────────────────────────────────────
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

    # ── Fig 5: Sensitivity ────────────────────────────────────────────────────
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

    # ── Summary text ──────────────────────────────────────────────────────────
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

    def collate_shd(batch):
        inputs = [item[0] for item in batch]
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        return torch.stack(inputs, dim=1), labels

    # ── Load SHD ──────────────────────────────────────────────────────────────
    log.info("=== Load SHD ===")
    # Tạo DataLoader thủ công (num_workers=0 để tránh lỗi forkserver)
    # ShdDL.load() không hỗ trợ num_workers=0 trực tiếp
    shd_dl = ShdDL(data_dir=DATA_DIR, num_steps=NUM_STEPS)
    train_loader = DataLoader(
        shd_dl.train_set, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, drop_last=True,
        collate_fn=collate_shd)
    test_loader  = DataLoader(
        shd_dl.test_set,  batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, drop_last=True,
        collate_fn=collate_shd)

    sample   = next(iter(train_loader))
    n_cycles = sample[0].shape[0]   # timesteps
    n_inputs  = sample[0].shape[2]  # features (700 cho SHD)
    n_hidden  = 512
    n_output  = 20                  # SHD có 20 classes
    log.info(f"n_cycles={n_cycles}  n_inputs={n_inputs}  n_output={n_output}")

    # ── Net dict ──────────────────────────────────────────────────────────────
    net_dict = {
        "n_cycles" : n_cycles,
        "n_inputs" : n_inputs,
        # II-order LIF (syn): Isyn (decay α) + Vm (decay β)
        # Paper Sec 2.2: "II-order LIF excels in handling input sequences
        # with high temporal information content" → bắt buộc cho audio/SHD
        "layer_0"  : {
            "neuron_model"   : "rlif",    # II-order LIF thay vì I-order
            "n_neurons"      : n_hidden,
            "alpha"          : 0.9,      # synaptic decay
            "learn_alpha"    : False,
            "beta"           : 0.95,   # membrane decay
            "learn_beta"     : True,
            "threshold"      : 0.3,
            "learn_threshold": True,
            "reset_mechanism": "subtract",
        },
        # Readout: I-order LIF (tích lũy spike, không cần temporal dynamics)
        "layer_1"  : {
            "neuron_model"   : "lif",
            "n_neurons"      : n_output,
            "beta"           : 0.9375,
            "learn_beta"     : True,
            "threshold"      : 0.3,
            "learn_threshold": True,
            "reset_mechanism": "none",
        },
    }

    # ── Train / load checkpoint ───────────────────────────────────────────────
    snn = NetBuilder(net_dict).build()

    if not os.path.exists(MODEL_PATH):
        log.info(">>> Tiến hành phóng đại trọng số khởi tạo lớp ẩn...")
        with torch.no_grad():
            for name, param in snn.named_parameters():
                if "layer_0" in name and "weight" in name:
                    # Nhân ma trận trọng số ban đầu lên 4 hoặc 5 lần
                    param.data.mul_(2.0)
    # Override dropout probability after network construction
    snn.layers["drop1"].p = 0.2
    snn.layers["drop2"].p = 0.2
    if os.path.exists(MODEL_PATH):
        log.info(f"=== Load checkpoint: {MODEL_PATH} ===")
        snn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    else:
        # === Huấn luyện với Early Stopping ===
        trainer = Trainer(snn, readout_type='mem_avg', sparsity_weight = 1e-3, target_firing_rate = 0.08)
        best_val_acc = 0.0
        patience = 30
        wait = 0
        n_epochs_max = 200

        # Giảm learning rate
        lr = 1e-4
        weight_decay = 1e-4
        trainer.optimizer = torch.optim.Adam(
            snn.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            trainer.optimizer, mode='max', factor=0.5, patience=15)

        log.info(f"=== Bắt đầu huấn luyện với Early Stopping, LR={lr} ===")
        for epoch in range(n_epochs_max):
            train_loss, train_acc = trainer.train_one_epoch(train_loader)
            val_loss, val_acc = trainer.evaluate(test_loader)

            trainer.log(epoch, train_loss, val_loss, train_acc, val_acc, start_time=None)
            scheduler.step(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                wait = 0
                torch.save(snn.state_dict(), MODEL_PATH)
                log.info(f"  >>> Best model updated at epoch {epoch+1} (Acc: {val_acc*100:.2f}%)")
            else:
                wait += 1
                if wait >= patience:
                    log.info(f"  >>> Early stopping triggered after {epoch+1} epochs. Best Acc: {best_val_acc*100:.2f}%")
                    break

        snn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        log.info(f"Train completed. Best validation accuracy: {best_val_acc*100:.2f}%")
        log.info(f"Checkpoint saved → {MODEL_PATH}")

    # ── Đo firing rate của lớp ẩn ──────────────────────────────────────────────
    def measure_firing_rate(net, dataloader, hidden_layer_name='rlif1'):
        """
        Tính firing rate trung bình của một layer neuron trên toàn bộ test set.
        Trả về giá trị float trong khoảng [0, 1].
        """
        net.eval()
        total_spikes = 0
        total_neurons = 0
        total_steps = 0
        # Lấy device từ tham số đầu tiên
        device = next(net.parameters()).device

        with torch.no_grad():
            for data, _ in dataloader:
                # Đảm bảo shape: (time, batch, features)
                if data.dim() == 3 and data.shape[1] == net.n_cycles:
                    data = data.permute(1, 0, 2)
                data = data.to(device)
                net(data)
                
                # Lấy spike tensor của layer cần đo
                spk = net.spk_rec[hidden_layer_name]  # shape: (time, batch, n_neurons)
                total_spikes += spk.sum().item()
                total_neurons += spk.shape[1] * spk.shape[2]  # batch * n_neurons
                total_steps += spk.shape[0]  # số timesteps

        firing_rate = total_spikes / (total_neurons * total_steps)
        return firing_rate

    # Sử dụng ngay sau khi có mô hình float32 (snn)
    fr = measure_firing_rate(snn, test_loader, 'rlif1')
    print(f"\n🔥 Firing rate của lớp ẩn (rlif1): {fr:.4f} ({fr*100:.2f}%)")

    # ── Float32 baseline ──────────────────────────────────────────────────────
    log.info("=== Float32 baseline ===")
    # Dùng cùng readout_type như khi huấn luyện
    _, acc_float = Trainer(snn, readout_type='mem_avg').evaluate(test_loader)
    log.info(f"Float32 accuracy: {acc_float*100:.2f}%")

    # ── Diagnostic: weight range để verify fp_dec phù hợp ──────────────────────
    log.info("=== Diagnostic: Weight distribution ===")
    for key, val in snn.state_dict().items():
        if "weight" in key:
            pct_zero = (val.abs() < 0.015).float().mean() * 100
            log.info(f"  {key}: std={val.std():.4f}, "
                     f"max={val.abs().max():.4f}, "
                     f"% near-zero(<0.015)={pct_zero:.1f}%")
    # Nếu % near-zero > 30% với fp_dec hiện tại → tăng fp_dec hoặc tăng weights_bw

    # ── Optim config ──────────────────────────────────────────────────────────
    # SHD weights rất nhỏ (std ≈ 0.022 với 700 inputs) → cần fp_dec CAO hơn MNIST
    # Nếu fp_dec quá thấp: quantum lớn → ~40-83% weights bị làm tròn về 0 → mạng hỏng
    # Constraint trong optimizer: fp_dec ≤ weights_bw - 1
    #   → weights_bw phải ≥ fp_dec + 1  (ví dụ fp_dec=7 cần weights_bw ≥ 8)
    if DEMO_MODE:
        log.info("=== DEMO MODE ===")
        # fp_dec range: 6-8 (cao hơn MNIST vì SHD weights nhỏ hơn ~10x)
        # weights_bw: ≥ fp_dec+1 để pass _is_valid constraint
        # Tổng combo sau lọc _is_valid: ~200 (tương đương MNIST DEMO)
        optim_config = {
            "layer_0": {
                "weights_bw": {"min": 8,  "max": 12},  # ≥ fp_dec+1=7
                "neurons_bw": {"min": 8,  "max": 12},
                "fp_dec"    : {"min": 6,  "max": 9},   # quantum ≤ 0.016, ~21% về 0
            },
            "layer_1": {
                "weights_bw": {"min": 7,  "max": 10},   # ≥ fp_dec+1=7
                "neurons_bw": {"min": 6,  "max": 10},
                "fp_dec"    : {"min": 6,  "max": 8},
            },
        }
    else:
        log.info("=== FULL MODE ===")
        # Full search: quét rộng để tìm điểm knee trên Pareto frontier
        # Với bw nhỏ (< fp_dec+1) sẽ bị _is_valid filter → không ảnh hưởng kết quả
        optim_config = {
            "layer_0": {
                "weights_bw": {"min": 6,  "max": 12},
                "neurons_bw": {"min": 6,  "max": 12},
                "fp_dec"    : {"min": 5,  "max": 9},
            },
            "layer_1": {
                "weights_bw": {"min": 6,  "max": 10},
                "neurons_bw": {"min": 6,  "max": 10},
                "fp_dec"    : {"min": 5,  "max": 8},
            },
        }

    # ── Grid search ───────────────────────────────────────────────────────────
    log.info("=== Grid search mixed-precision ===")
    opt = Optimizer(snn, net_dict, optim_config)
    try:
        opt.optimize(test_loader, max_bits=MAX_BITS)
    except RuntimeError as exc:
        log.warning(f"Không tìm thấy cấu hình phù hợp với budget {MAX_BITS} kbits: {exc}")
        log.warning("Thử lại mà không áp dụng budget để lấy cấu hình tốt nhất...")
        opt.optimize(test_loader)
    opt.save_best_config(os.path.join(RESULTS_DIR, "best_config.json"))
    log.info(f"Best config:\n{json.dumps(opt.best_config, indent=4)}")

    best_cost = opt.bit_cost(opt.best_config, mode="baseline")
    best_bram = opt.bram_count(opt.best_config)
    log.info(f"Best config memory estimate: {best_cost:.1f} kbits, ~{best_bram} BRAM(36Kb)")

    # ── So sánh uniform vs mixed ──────────────────────────────────────────────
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

    # ── Báo cáo + biểu đồ ────────────────────────────────────────────────────
    log.info("=== Sinh báo cáo ===")
    generate_report(
        df              = pd.DataFrame(opt.results),
        best_config     = opt.best_config,
        acc_float       = acc_float,
        acc_uniform     = acc_uniform,
        acc_mixed       = acc_mixed,
        uniform_config  = uniform_config,
        n_in            = n_inputs,
        n_h             = n_hidden,
        n_out           = n_output,
        optimizer       = opt,
        results_dir     = RESULTS_DIR,
        log_path        = log_path,
    )
    # =====================================================================
    # QUANTIZATION-AWARE DECAY (QAD) & FINE-TUNING
    # =====================================================================

    # 1. Khởi tạo trainer cho mạng lượng tử hóa tốt nhất (opt.net) để fine-tune
    # Điều này đảm bảo 'trainer' luôn tồn tại dù bạn có load checkpoint hay không!
    trainer_q = Trainer(opt.net, readout_type='mem_avg', sparsity_weight=1e-3)
    
    # Định nghĩa các mốc decay mà VHDL Generator hỗ trợ (dựa trên pow2_shift)
    # shift = int(abs(log2(1 - decay))) -> decay = 1 - 2^(-shift)
    valid_shifts = np.array([1, 2, 3, 4, 5, 6]) 
    valid_decays = 1.0 - (2.0 ** (-valid_shifts)) 
    # Các mốc thực tế: [0.5, 0.75, 0.875, 0.9375, 0.96875, 0.984375]

    def round_to_hardware_decay(val):
        """Tìm giá trị decay phần cứng gần nhất với giá trị float đã học"""
        idx = np.abs(valid_decays - val).argmin()
        return float(valid_decays[idx])

    print("\n--- BẮT ĐẦU QUÁ TRÌNH LÀM TRÒN DECAY VỀ MỐC PHẦN CỨNG ---")

    # 2. Đọc mô hình tốt nhất sau lượng tử (opt.net) và chuyển sang chế độ eval
    opt.net.eval()

    # Tiến hành ép cứng các tham số alpha/beta về mốc Power-of-Two trực tiếp trên opt.net
    with torch.no_grad():
        for name, param in opt.net.named_parameters():
            if "beta" in name or "alpha" in name:
                original_val = param.data.item()
                rounded_val = round_to_hardware_decay(original_val)
                
                # Gán giá trị đã làm tròn ngược lại vào tham số mô hình
                param.fill_(rounded_val)
                # KHÓA THAM SỐ: Không cho phép học hay cập nhật decay này nữa
                param.requires_grad = False 
                
                # Tính toán shift tương ứng mà VHDL sẽ nhận được[cite: 3]
                calculated_shift = int(abs(np.log2(1.0 - rounded_val)))[cite: 3]
                print(f"-> {name}: {original_val:.6f}  ==> Làm tròn: {rounded_val:.6f} (VHDL Shift: {calculated_shift})")[cite: 3]

    # 3. Tiến hành Fine-tuning (Học bù) trực tiếp trên opt.net trong 3 Epochs
    # Lúc này, chỉ có các ma trận trọng số (weights) được cập nhật để thích ứng với các mức decay mới
    print("\n--- BẮT ĐẦU FINE-TUNING ĐỂ BÙ ĐẮP SAI SỐ (WEIGHTS UPDATE ONLY) ---")
    opt.net.train() # Chuyển mô hình lượng tử về lại chế độ huấn luyện

    # Cấu hình optimizer riêng cho pha fine-tune của opt.net với Learning Rate rất nhỏ
    fine_tune_lr = 1e-5 
    trainer_q.optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, opt.net.parameters()), 
        lr=fine_tune_lr, 
        weight_decay=5e-5
    )

    fine_tune_epochs = 3
    for epoch in range(fine_tune_epochs):
        # Truyền đầy đủ dataloader vào các hàm train và evaluate
        train_loss, train_acc = trainer_q.train_one_epoch(train_loader) 
        val_loss, val_acc = trainer_q.evaluate(test_loader) 
        print(f"Fine-tune Epoch {epoch+1}/{fine_tune_epochs} - Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    print("\n--- HOÀN THÀNH FINE-TUNING ---")
    opt.net.eval()

    # ── Sinh VHDL từ mô hình opt.net đã được fine-tune ────────────────────────
    log.info("=== Sinh VHDL ===")
    gen = VhdlGenerator(opt.net, opt.best_config)
    write_vhdl(gen.generate(functional=True, interface=True),
               output_dir=VHDL_OUT_DIR)
    log.info(f"VHDL → {VHDL_OUT_DIR}/")
    log.info("=== Hoàn thành ===")

    # ── Sinh VHDL ─────────────────────────────────────────────────────────────
    log.info("=== Sinh VHDL ===")
    gen = VhdlGenerator(opt.net, opt.best_config)
    write_vhdl(gen.generate(functional=True, interface=True),
               output_dir=VHDL_OUT_DIR)
    log.info(f"VHDL → {VHDL_OUT_DIR}/")
    log.info("=== Hoàn thành ===")