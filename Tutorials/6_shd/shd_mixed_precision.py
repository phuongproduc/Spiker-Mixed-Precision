"""
shd_mixed_precision.py
Pipeline: Train SNN trên SHD → Grid-search mixed-precision → Báo cáo + VHDL

Changes v2:
  1. Beta init: 0.9 → 0.9375 (giữ temporal info lâu hơn cho 200 timesteps)
  2. Surrogate slope: 15 → 25
  3. Dropout: 0.15 → 0.2
  4. bias=False (trong net_builder.py) — khớp 100% với VHDL Layer hiện tại
     (Layer chỉ có ROM w_exc/w_inh/w_rec + threshold, chưa hỗ trợ bias)
  5. Data augmentation: spike jitter + time shift
  6. Bật Stage 2 Adaptive Sparsity (compute_sparsity_weight)
  7. Grid search threshold khởi tạo [0.5, 0.8, 1.0]
  8. Thêm layer thứ 3: 700→512(RLIF)→128(LIF)→20(LIF)
  9. Tune LR schedule: warmup longer, cosine wider
"""

import warnings, logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*Non-scalable fonts.*")
warnings.filterwarnings("ignore", category=UserWarning)

import os, sys, json, datetime, math
import torch
from torch.utils.data import DataLoader
import numpy as np
import snntorch.surrogate as surrogate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "spiker_mixed"))
from spikerplus.dataloaders.shd_dl import ShdDL
from spikerplus.net_builder        import NetBuilder
from spikerplus.trainer            import Trainer
from spikerplus.optimizer          import Optimizer, QuantSNN
from spikerplus.vhdl_generator     import VhdlGenerator

# Phát hiện device (GPU/CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {device}  (cuda={torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"  Device name: {torch.cuda.get_device_name(0)}")
if torch.cuda.is_available():
    print(f"  Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
from spikerplus.vhdl               import write_vhdl

# ============================================================================
# Cấu hình
# ============================================================================
DATA_DIR    = "SHD/data"
BATCH_SIZE  = 64
NUM_STEPS   = 200

# PIN_MEMORY cho GPU
pin_memory = torch.cuda.is_available()
# ===== Preset mạng (2 lớp — checkpoint Colab 2-layer) =====
# Muốn quay lại mạng 3 lớp v2: thêm layer thứ 3 vào danh sách này.
NET_LAYERS = [
    {"neuron_model": "rlif", "n_neurons": 512, "alpha": 0.9, "learn_alpha": False,
     "beta": 0.9295, "learn_beta": True, "threshold": 0.7127, "learn_threshold": True,
     "reset_mechanism": "subtract"},
    {"neuron_model": "lif", "n_neurons": 20, "beta": 0.9942, "learn_beta": True,
     "threshold": 0.4595, "learn_threshold": True, "reset_mechanism": "none"},
]

MODEL_PATH  = "snn_2layer_colab.pt"  # checkpoint Colab; có thể trỏ sang snn_shd_8705.pt
RESULTS_DIR = "results_2layer"
VHDL_OUT_DIR = os.path.join(RESULTS_DIR, "SpikerSHD_2layer")
DEMO_MODE   = True
MAX_BITS    = None
DEVICE      = 'cpu'  # ép chạy CPU; đổi 'cuda' khi có GPU
FAST_SEARCH = True   # True: thu hẹp grid search (khả thi trên CPU/GPU)

# ============================================================================
# DATA AUGMENTATION (Change 5) - Moved to module level for multiprocessing
# ============================================================================
class SpikeJitter:
    """Dịch chuyển ngẫu nhiên spike timing ±jitter_max timesteps (vectorized).

    Vector hóa để tránh vòng lặp Python O(T*C) (200x700 = 140k iteration/sample)
    vốn làm chậm training trên CPU. Giữ nguyên semantics cũ:
    mỗi (timestep, channel) có một shift ngẫu nhiên riêng.
    """
    def __init__(self, jitter_max=2):
        self.jitter_max = jitter_max

    def __call__(self, spikes):
        # spikes: (T, C) binary tensor
        idx = spikes.nonzero()  # (K, 2): [t, c] của mọi spike
        if idx.numel() == 0:
            return spikes
        T, C = spikes.shape
        t_idx = idx[:, 0]
        c_idx = idx[:, 1]
        # shift ngẫu nhiên theo từng (timestep, channel)
        shifts = torch.randint(-self.jitter_max, self.jitter_max + 1,
                               (T, C), device=spikes.device)
        new_t = (t_idx + shifts[t_idx, c_idx]).clamp(0, T - 1)
        shifted = torch.zeros_like(spikes)
        shifted[new_t, c_idx] = 1
        return shifted

class SpikeDropout:
    """Randomly drop p% spikes"""
    def __init__(self, p=0.05):
        self.p = p

    def __call__(self, spikes):
        mask = torch.bernoulli(torch.full_like(spikes, 1.0 - self.p))
        return spikes * mask

class TimeShift:
    """Dịch toàn bộ spike train ±shift_max timesteps, zero-pad"""
    def __init__(self, shift_max=10):
        self.shift_max = shift_max

    def __call__(self, spikes):
        T, C = spikes.shape
        shift = torch.randint(-self.shift_max, self.shift_max+1, (1,)).item()
        if shift > 0:
            shifted = torch.zeros_like(spikes)
            shifted[shift:] = spikes[:-shift]
        elif shift < 0:
            shifted = torch.zeros_like(spikes)
            shifted[:shift] = spikes[-shift:]
        else:
            shifted = spikes
        return shifted

class Augmenter:
    """Composite augmentation cho spike trains"""
    def __init__(self, jitter_max=2, dropout_p=0.05, shift_max=10):
        self.jitter = SpikeJitter(jitter_max)
        self.dropout = SpikeDropout(dropout_p)
        self.time_shift = TimeShift(shift_max)

    def __call__(self, spikes):
        # Mỗi augmentation có 50% probability được apply
        if torch.rand(1).item() < 0.5:
            spikes = self.jitter(spikes)
        if torch.rand(1).item() < 0.5:
            spikes = self.dropout(spikes)
        if torch.rand(1).item() < 0.5:
            spikes = self.time_shift(spikes)
        return spikes

# Module-level instance - needed for collate_fn to be picklable
augmenter = Augmenter()


def collate_shd(batch):
    """Collate function for SHD dataset with augmentation.

    Must be at module level for multiprocessing pickling when num_workers > 0.
    """
    inputs = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    # Apply augmentation on training data
    # Augment each sample in batch
    augmented = []
    for s in inputs:
        aug_s = augmenter(s)
        augmented.append(aug_s)
    return torch.stack(augmented, dim=1), labels


def collate_test(batch):
    """Collate function for SHD test dataset (no augmentation)."""
    inputs = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return torch.stack(inputs, dim=1), labels

# ============================================================================
# REPORT GENERATION (giữ nguyên, không thay đổi)
# ============================================================================

def generate_report(df, best_config, acc_float, acc_uniform, acc_mixed,
                    uniform_config, layers, n_in, optimizer, results_dir, log_path):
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

    # Fig 1: Quantization sensitivity (dynamic number of layers)
    n_layers = len(best_config)
    layer_names = sorted(best_config.keys())
    colors = plt.cm.Set1(np.linspace(0, 0.8, n_layers)) if n_layers > 1 else [C0]
    layer_labels = {f"layer_{i}": f"({chr(97 + i)}) L{i} "
                    f"({'RLIF' if l['neuron_model'] == 'rlif' else 'LIF'}, "
                    f"{l['n_neurons']} neurons)"
                    for i, l in enumerate(layers)}
    fig, axes = plt.subplots(1, n_layers, figsize=(4.5 * n_layers, 4))
    if n_layers == 1:
        axes = [axes]
    for ax, ln, color in zip(axes, layer_names, colors):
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
        title = layer_labels.get(ln, f"({ln})")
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

    # Fig 2: Heatmap (dynamic number of layers)
    fig, axes = plt.subplots(1, n_layers, figsize=(4.5 * n_layers, 3.8))
    if n_layers == 1:
        axes = [axes]
    for ax, ln, color in zip(axes, layer_names, colors):
        pivot = (df.groupby([f"{ln}_weights_bw", f"{ln}_neurons_bw"])
                   ["accuracy_pct"].mean().unstack())
        sns.heatmap(pivot, ax=ax, annot=True, fmt=".2f",
                    cmap="YlOrRd",
                    vmin=df["accuracy_pct"].min(),
                    vmax=df["accuracy_pct"].max(),
                    linewidths=0.5,
                    cbar_kws={"label":"Accuracy (%)","shrink":0.85},
                    annot_kws={"size":9,"fontweight":"bold"})
        title = layer_labels.get(ln, ln)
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
        for ln, color in zip(layer_names, colors):
            label = layer_labels.get(ln, f"Layer {ln}")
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
        ax.set_xticks(sorted(df[f"{layer_names[0]}_{param}"].unique()))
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
    cols = []
    for i, ln in enumerate(layer_names):
        cols += [f"l{i}_fp", f"l{i}_wbw", f"l{i}_nbw"]
    top10_lines = ["  " + " ".join(f"{c:>6}" for c in cols) +
                   f"  {'loss':>8} {'acc(%)':>8}"]
    for _, r in top10.iterrows():
        vals = []
        for ln in layer_names:
            vals += [int(r[f"{ln}_fp_dec"]), int(r[f"{ln}_weights_bw"]),
                     int(r[f"{ln}_neurons_bw"])]
        top10_lines.append("  " + " ".join(f"{v:>6}" for v in vals) +
                           f"  {r['loss']:>8.4f} {r['accuracy_pct']:>8.2f}")

    text = "\n".join([
        "=" * 62,
        "  MIXED-PRECISION SNN SEARCH – SHD REPORT (v2)",
        f"  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 62,
        "",
        "── NETWORK ─────────────────────────────────────────────────",
        "  " + str(n_in) + " → " + " → ".join(
            f"{l['n_neurons']} ({'RLIF' if l['neuron_model']=='rlif' else 'LIF'},"
            f"{l['reset_mechanism']})" for l in layers),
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
          for ln in sorted(best_config)],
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
                            max_weight=5e-5, ramp_epochs=50):
    """
    Change 6: Adaptive sparsity weight.
    - epoch_factor: ramp dần trong ramp_epochs epochs
    - rate_factor: phạt mạnh khi firing rate lệch xa target
    - loss_factor: giảm sparsity khi val_loss cao (model đang struggle)
    """
    epoch_factor = 1.0 - math.exp(-epoch / ramp_epochs)
    mid = (target_min + target_max) / 2
    half = (target_max - target_min) / 2
    rate_error = (firing_rate - mid) / half
    rate_factor = 1.0 + 0.5 * math.tanh(rate_error * 3)
    # loss_factor: giảm sparsity khi loss cao (model cần tập trung học)
    loss_factor = 1.0 / (1.0 + val_loss * 2.0)
    return max_weight * epoch_factor * rate_factor * loss_factor

def measure_firing_rate(net, dataloader, hidden_layer_name='rlif1', n_batches=1):
    """Estimate firing rate from first n_batches instead of full dataset (~30x faster)"""
    net.eval()
    total_spikes = 0
    total_neurons = 0
    total_steps = 0
    device = next(net.parameters()).device
    with torch.no_grad():
        for i, (data, _) in enumerate(dataloader):
            if i >= n_batches:
                break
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
    log.info(f'Device: {DEVICE} | cuda available: {torch.cuda.is_available()}')

    shd_dl = ShdDL(data_dir=DATA_DIR, num_steps=NUM_STEPS)
    # Dùng nhiều worker để song song hóa load + augmentation trên CPU (8 cores)
    # collate_shd / collate_test được định nghĩa ở module level (để worker pickle được)
    NUM_WORKERS = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(shd_dl.train_set, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS, drop_last=True,
                              collate_fn=collate_shd)
    # Không augment test data
    test_loader = DataLoader(shd_dl.test_set, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS, drop_last=False,
                             collate_fn=collate_test)

    sample = next(iter(train_loader))
    n_cycles = sample[0].shape[0]
    n_inputs = sample[0].shape[2]

    log.info(f"n_cycles={n_cycles}  n_inputs={n_inputs}  net="
             + " → ".join(f"{l['n_neurons']} {l['neuron_model'].upper()}" for l in NET_LAYERS))

    net_dict = {"n_cycles": n_cycles, "n_inputs": n_inputs}
    for i, l in enumerate(NET_LAYERS):
        net_dict[f"layer_{i}"] = dict(l)   # bản copy để không sửa preset

    snn = NetBuilder(net_dict).build()
    # Dropout (NetBuilder đã set p=0.2; log lại cho chắc)
    log.info("Dropout p: " + ", ".join(
        f"{n}.p={snn.layers[n].p}" for n in snn.layers if "drop" in n))

    # Change 2: Surrogate gradient slope 15 → 25
    for layer in snn.layers.values():
        if hasattr(layer, 'spike_grad'):
            layer.spike_grad = surrogate.fast_sigmoid(slope=25)

    # ===== Stage 1+2: Dense + Adaptive Sparsity =====
    # Khởi tạo trước để tránh UnboundLocalError khi resume từ checkpoint
    final_lr = 5e-5
    if os.path.exists(MODEL_PATH):
        log.info(f"Load checkpoint {MODEL_PATH}")
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        # Xử lý tương thích checkpoint cũ (có recurrent.bias) với net_builder mới (bias=False)
        ckpt_keys = set(ckpt.keys())
        model_keys = set(name for name, _ in snn.named_parameters())
        extra = ckpt_keys - model_keys
        if extra:
            for k in extra:
                log.warning(f"  Bỏ qua key không khớp (checkpoint cũ): {k}")
            ckpt = {k: v for k, v in ckpt.items() if k in model_keys}
        missing = model_keys - ckpt_keys
        if missing:
            for k in missing:
                log.warning(f"  Key còn thiếu trong checkpoint: {k} (sẽ dùng init)")
        snn.load_state_dict(ckpt, strict=False)
    else:
        log.warning(f"KHÔNG thấy {MODEL_PATH} → sẽ TRAIN Stage 1+2 (trên CPU có thể chạy rất lâu). "
                    f"Muốn dùng checkpoint Colab 2-layer: đặt MODEL_PATH đúng rồi chạy lại.")
        log.info("Stage 1+2: Dense + Adaptive Sparsity")

        # Change 9: Tune LR schedule
        weight_params = [p for n, p in snn.named_parameters()
                         if 'threshold' not in n and 'beta' not in n and 'bias' not in n]
        neuron_params = [p for n, p in snn.named_parameters()
                         if 'threshold' in n or 'beta' in n]
        bias_params = [p for n, p in snn.named_parameters()
                       if 'bias' in n]
        log.info(f"weight_params (excl bias): {sum(p.numel() for p in weight_params)}, "
                 f"neuron_params (threshold/beta): {sum(p.numel() for p in neuron_params)}, "
                 f"bias_params: {sum(p.numel() for p in bias_params)}")

        # Change 9: Higher initial LR, separate bias LR
        optimizer = torch.optim.Adam([
            {'params': weight_params, 'lr': 5e-4},
            {'params': bias_params, 'lr': 5e-4},
            {'params': neuron_params, 'lr': 5e-5},
        ], betas=(0.9, 0.999), weight_decay=1e-4)

        trainer = Trainer(snn, readout_type='mem_avg', optimizer=optimizer,
                          dead_zone_range=(0.01, 0.03),
                          threshold_reg_weight=0.0,  # Stage 1: tự do học threshold
                          threshold_target=0.6, decay_reg_weight=0.0, grad_clip_norm=5.0, device=DEVICE)

        # Change 9: Cosine anneal with shorter warmup
        total_epochs = 250
        warmup_epochs = 20
        scheduler_warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: min(1.0, (e+1)/warmup_epochs))
        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs-warmup_epochs, eta_min=5e-6)

        best_val_acc = 0.0
        patience = 40
        wait = 0
        # Lưu FR gần nhất để tránh đo lại mỗi epoch
        cached_fr = None
        for epoch in range(total_epochs):
            train_loss, train_acc = trainer.train_one_epoch(train_loader, epoch=epoch)
            val_loss, val_acc = trainer.evaluate(test_loader)
            # Đo firing rate mỗi 5 epochs cho sparsity weight (không ảnh hưởng training quality)
            if epoch < 10 or epoch % 5 == 0:
                val_rate = measure_firing_rate(snn, test_loader, 'rlif1', n_batches=1)
                cached_fr = val_rate
            else:
                val_rate = cached_fr if cached_fr is not None else 0.015

            # Change 6: Bật Adaptive Sparsity từ epoch 60+
            if epoch >= 60:
                new_lambda = compute_sparsity_weight(
                    epoch, val_loss, val_acc, val_rate,
                    target_min=0.01, target_max=0.03,
                    max_weight=5e-5, ramp_epochs=50
                )
            else:
                new_lambda = 0.0
            trainer.set_sparsity_weight(new_lambda)

            if epoch < warmup_epochs:
                scheduler_warmup.step()
            else:
                scheduler_cosine.step()

            trainer.log(epoch, train_loss, val_loss, train_acc, val_acc)
            if epoch % 5 == 0:
                log.info(f"  FR={val_rate*100:.2f}%, λ_sparsity={new_lambda:.2e}")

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
        final_lr = scheduler_cosine.get_last_lr()[0] if epoch >= warmup_epochs else 5e-5
        log.info(f"Final LR: {final_lr:.2e}")
        snn.load_state_dict(torch.load(MODEL_PATH))
        log.info(f"Best val acc: {best_val_acc*100:.2f}%")

    # Float32 baseline
    _, acc_float = Trainer(snn, readout_type='mem_avg', device=DEVICE).evaluate(test_loader)
    log.info(f"Float32 accuracy: {acc_float*100:.2f}%")

    # ===== Stage 3: Sensitivity analysis =====
    log.info("=== Sensitivity analysis ===")

    # Diagnostic: phân bố trọng số vs resolution fp_dec (tránh fp_dec quá thô
    # xóa sạch ~90% trọng số — trọng số SHD rất nhỏ, std~0.02)
    log.info("--- Weight distribution diagnostics ---")
    for name, p in snn.named_parameters():
        if "weight" in name or "bias" in name:
            t = p.detach().float()
            abs_t = t.abs()
            frac_fp4 = (abs_t < 0.0625 / 2).float().mean().item() * 100   # res fp_dec=4
            frac_fp6 = (abs_t < 0.015625 / 2).float().mean().item() * 100  # res fp_dec=6
            log.info(f"  {name}: min={t.min().item():.5f} max={t.max().item():.5f} "
                     f"std={t.std().item():.5f} | %<res/2(fp4): {frac_fp4:.1f}% "
                     f"%<res/2(fp6): {frac_fp6:.1f}%")

    temp_opt = Optimizer(snn, net_dict, {}, device=DEVICE)
    sens_results = temp_opt.sensitivity_scan_v2(test_loader, ref_bw=8, test_bw_range=range(4, 9), include_layer_pairs=True)
    for r in sens_results["layer_results"]:
        log.info(f"  {r['layer']}: loss={r['mean_acc_loss_pp']:.2f}pp, sensitive={r['sensitive']}")

    # ===== Stage 4: Grid Search với bounds thu hẹp =====
    log.info("=== Grid Search (thu hẹp) ===")
    bounds = temp_opt.get_search_bounds_from_sensitivity(sens_results, ref_bw=8, low_bw=4, threshold=0.5)
    optim_config = {}
    for ln, b in bounds.items():
        optim_config[ln] = {
            "weights_bw": {"min": b['weights_bw'][0], "max": b['weights_bw'][1]},
            "neurons_bw": {"min": b['neurons_bw'][0], "max": b['neurons_bw'][1]},
            "fp_dec": {"min": b['fp_dec'][0], "max": b['fp_dec'][1]}
        }
    # Nếu DEMO_MODE, thu hẹp hơn nữa (fp_dec cap 10 thay vì 6 — trọng số cần
    # resolution cao; cap 6 cũ xóa ~50% trọng số)
    if DEMO_MODE:
        for ln in optim_config:
            optim_config[ln]["weights_bw"]["max"] = min(optim_config[ln]["weights_bw"]["max"], 10)
            optim_config[ln]["neurons_bw"]["max"] = min(optim_config[ln]["neurons_bw"]["max"], 10)
            optim_config[ln]["fp_dec"]["max"] = min(optim_config[ln]["fp_dec"]["max"], 9)
    log.info(f"Search bounds: {json.dumps(optim_config, indent=2)}")

    opt = Optimizer(snn, net_dict, optim_config, device=DEVICE)
    results = opt.optimize(test_loader, max_bits=MAX_BITS, max_combos=2048)
    best_config = opt.best_config
    log.info(f"Best config: {json.dumps(best_config, indent=2)}")

    # ===== Stage 5: QAT với best_config =====
    log.info("=== QAT with best config ===")
    quant_snn = QuantSNN(net_dict, best_config, stochastic=True)
    quant_snn.load_state_dict(snn.state_dict())

    # QAT learning rate — tăng lên 1e-4 (trước đây 2.5e-5 quá nhỏ, hội tụ ~0.3%/epoch)
    qat_lr = 1e-4
    log.info(f"QAT initial lr: {qat_lr:.2e}")
    optimizer_qat = torch.optim.Adam(quant_snn.parameters(), lr=qat_lr, weight_decay=1e-5)

    trainer_qat = Trainer(quant_snn, readout_type='mem_avg', optimizer=optimizer_qat,
                          dead_zone_range=(0.01,0.03), threshold_reg_weight=5e-5,
                          threshold_target=0.6, decay_reg_weight=5e-4, grad_clip_norm=5.0, device=DEVICE)
    trainer_qat.set_sparsity_weight(5e-5)
    scheduler_qat = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_qat, T_max=50, eta_min=qat_lr * 0.1)

    best_qat_acc = 0.0
    patience_qat = 15
    wait_qat = 0
    for epoch in range(50):
        train_loss, train_acc = trainer_qat.train_one_epoch(train_loader, epoch=epoch)
        val_loss, val_acc = trainer_qat.evaluate(test_loader)
        scheduler_qat.step()
        trainer_qat.log(epoch, train_loss, val_loss, train_acc, val_acc)
        if val_acc > best_qat_acc:
            best_qat_acc = val_acc
            wait_qat = 0
            torch.save(quant_snn.state_dict(), "quant_best_v2.pt")
        else:
            wait_qat += 1
            if wait_qat >= patience_qat:
                log.info(f"Early stop QAT at epoch {epoch+1}")
                break
    quant_snn.load_state_dict(torch.load("quant_best_v2.pt"))
    log.info(f"QAT best acc: {best_qat_acc*100:.2f}%")
    snn = quant_snn

    # ===== Stage 6: Power‑of‑Two Projection và Recovery =====
    log.info("=== Power-of-Two Projection and Recovery ===")
    # Mở rộng shifts: 1-8 để linh hoạt hơn
    valid_shifts = np.array([1,2,3,4,5,6,7,8])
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

    # Recovery với LR cao hơn để phục hồi accuracy drop
    optimizer_rec = torch.optim.Adam(filter(lambda p: p.requires_grad, snn.parameters()),
                                     lr=3e-5, weight_decay=1e-5)
    trainer_rec = Trainer(snn, readout_type='mem_avg', optimizer=optimizer_rec,
                          dead_zone_range=(0.01,0.03), threshold_reg_weight=0.0,
                          decay_reg_weight=0.0, device=DEVICE)
    scheduler_rec = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_rec, T_max=40, eta_min=1e-7)

    best_rec_acc = 0.0
    for epoch in range(40):
        train_loss, train_acc = trainer_rec.train_one_epoch(train_loader, epoch=epoch)
        val_loss, val_acc = trainer_rec.evaluate(test_loader)
        scheduler_rec.step()
        log.info(f"Recovery Epoch {epoch+1}: acc={val_acc*100:.2f}%")
        if val_acc > best_rec_acc:
            best_rec_acc = val_acc
            torch.save(snn.state_dict(), "recovery_best_v2.pt")
    snn.load_state_dict(torch.load("recovery_best_v2.pt"))
    log.info(f"Recovery best acc: {best_rec_acc*100:.2f}%")

    # ===== Đánh giá cuối cùng =====
    log.info("=== Final evaluation ===")
    _, acc_final = Trainer(snn, readout_type='mem_avg', device=DEVICE).evaluate(test_loader)
    log.info(f"Final accuracy: {acc_final*100:.2f}%")

    # ===== Grid Search again? Không cần vì đã có best_config =====
    uniform_config = {ln: {"weights_bw": max(v['weights_bw'] for v in best_config.values()),
                           "neurons_bw": max(v['neurons_bw'] for v in best_config.values()),
                           "fp_dec": max(v['fp_dec'] for v in best_config.values())}
                      for ln in best_config}
    # Quan trọng: cập nhật state_dict của optimizer sang trọng số HIỆN TẠI
    # (post-QAT/recovery). Trước đây build_quant_snn dùng state_dict gốc lúc
    # Stage 4 → acc_mixed chỉ là PTQ của mạng float, không phản ánh QAT.
    opt.state_dict = {k: v.clone() for k, v in snn.state_dict().items()}
    opt.build_quant_snn(uniform_config)
    _, acc_uniform = opt.evaluate(test_loader)
    opt.build_quant_snn(best_config)
    _, acc_mixed = opt.evaluate(test_loader)

    log.info(f"\n{'='*52}\n  Float32  : {acc_float*100:.2f}%\n  Uniform  : {acc_uniform*100:.2f}%\n  Mixed    : {acc_mixed*100:.2f}%\n{'='*52}")

    # ===== Báo cáo =====
    # Lưu kết quả của grid search vào dataframe (opt.results đã có)
    df = pd.DataFrame(opt.results)
    generate_report(df, best_config, acc_float, acc_uniform, acc_mixed,
                    uniform_config, NET_LAYERS, n_inputs, opt, RESULTS_DIR, log_path)

    # ===== VHDL =====
    log.info("Generating VHDL")
    gen = VhdlGenerator(snn, best_config)
    write_vhdl(gen.generate(functional=True, interface=True), output_dir=VHDL_OUT_DIR)
    log.info(f"VHDL → {VHDL_OUT_DIR}")
    log.info("Done")