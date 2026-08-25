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
    """Generates publication-ready figures adherence to IEEE/Elsevier visual standards."""
    import os, json, datetime, logging
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.ticker import MaxNLocator

    os.makedirs(results_dir, exist_ok=True)

    # ===== Publication Style Configuration =====
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 11,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.color": "#cccccc",
        "grid.linestyle": "--",
    })

    # Professional publication palette (Colorblind Safe)
    PALETTE = {
        "float": "#2ca02c",      # Forest Green
        "uniform": "#ff7f0e",    # Warm Amber
        "mixed": "#1f77b4",      # Steel Blue
        "highlight": "#d62728",  # Deep Red
        "neutral": "#7f7f7f",    # Neutral Gray
        "line1": "#1f77b4",
        "line2": "#e377c2"
    }

    df = df.copy()
    df["accuracy_pct"] = df["accuracy"] * 100

    def _cfg_from_row(row):
        return {ln: {"weights_bw": int(row[f"{ln}_weights_bw"]),
                     "neurons_bw": int(row[f"{ln}_neurons_bw"]),
                     "fp_dec": int(row[f"{ln}_fp_dec"])}
                for ln in best_config}

    df["bit_cost"] = df.apply(lambda row: optimizer.bit_cost(_cfg_from_row(row), mode="full"), axis=1)

    float_cfg = {ln: {"weights_bw": 32, "neurons_bw": 32, "fp_dec": 16} for ln in best_config}
    MEM_FLOAT   = optimizer.bit_cost(float_cfg, mode="full")
    MEM_UNIFORM = optimizer.bit_cost(uniform_config, mode="full")
    MEM_MIXED   = optimizer.bit_cost(best_config, mode="full")

    layer_names = sorted(best_config.keys())
    n_layers = len(layer_names)

    # Save CSV
    csv_path = os.path.join(results_dir, "all_results.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")

    # =========================================================================
    # Figure 1: Accuracy-Memory Pareto Frontier (Single Column width)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    costs = df["bit_cost"].values
    accs  = df["accuracy_pct"].values

    # Compute Pareto frontier
    is_pareto = np.ones(len(costs), dtype=bool)
    for i in range(len(costs)):
        for j in range(len(costs)):
            if i != j and costs[j] <= costs[i] and accs[j] >= accs[i]:
                if costs[j] < costs[i] or accs[j] > accs[i]:
                    is_pareto[i] = False
                    break

    df_p = df[is_pareto].sort_values("bit_cost")

    # Background design space
    ax.scatter(df["bit_cost"], df["accuracy_pct"], c="#b0c4de", s=12, alpha=0.5,
               edgecolors="none", zorder=2, label="Explored Configs")

    # Pareto Line
    ax.plot(df_p["bit_cost"], df_p["accuracy_pct"], color="#333333", linestyle="-",
            linewidth=1.2, zorder=3, label="Pareto Frontier")
    ax.scatter(df_p["bit_cost"], df_p["accuracy_pct"], color="#333333", s=18, zorder=4)

    # Baselines
    ax.axhline(acc_float*100, color=PALETTE["float"], linestyle=":", linewidth=1.2,
               zorder=1, label=f"Float32 ({acc_float*100:.2f}%)")

    ax.scatter(MEM_UNIFORM, acc_uniform*100, marker="^", s=60, color=PALETTE["uniform"],
               edgecolors="black", linewidths=0.5, zorder=5,
               label=f"Uniform ({acc_uniform*100:.2f}%)")

    ax.scatter(MEM_MIXED, acc_mixed*100, marker="*", s=100, color=PALETTE["highlight"],
               edgecolors="black", linewidths=0.5, zorder=6,
               label=f"Best Mixed ({acc_mixed*100:.2f}%)")

    ax.set_xlabel("Parameter Memory (kbits)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("(a) Accuracy vs. Memory Trade-off", fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="#e0e0e0", framealpha=0.9, loc="lower right")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig1_pareto_frontier.pdf"))
    plt.savefig(os.path.join(results_dir, "fig1_pareto_frontier.png"), dpi=300)
    plt.close()

    # =========================================================================
    # Figure 2: Quantization Performance Comparison (Bar Chart)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={'width_ratios': [1.2, 1]})

    categories = ["Float32\n(baseline)", "Uniform\n(10-bit)", "Mixed\n(Ours)"]
    accuracies = [acc_float*100, acc_uniform*100, acc_mixed*100]
    memories   = [MEM_FLOAT, MEM_UNIFORM, MEM_MIXED]
    colors     = [PALETTE["float"], PALETTE["uniform"], PALETTE["mixed"]]

    # Accuracy Bars
    bars1 = ax1.bar(categories, accuracies, width=0.45, color=colors, edgecolor="#333333", linewidth=0.7, zorder=3)
    ax1.axhline(acc_float*100, color=PALETTE["float"], linestyle="--", linewidth=0.8, alpha=0.7)

    for bar, acc in zip(bars1, accuracies):
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.15, f"{acc:.2f}%",
                 ha="center", va="bottom", fontweight="bold", fontsize=7.5)

    ymin = min(accuracies) - 0.8
    ymax = max(accuracies) + 0.8
    ax1.set_ylim([ymin, ymax])
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("(a) Classification Accuracy", fontweight="bold", loc="left")

    # Memory Bars
    bars2 = ax2.bar(categories, memories, width=0.45, color=colors, edgecolor="#333333", linewidth=0.7, zorder=3)
    for bar, mem in zip(bars2, memories):
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + (max(memories)*0.02), f"{mem:.0f} kb",
                 ha="center", va="bottom", fontsize=7.5)

    ax2.set_ylabel("Memory Footprint (kbits)")
    ax2.set_title("(b) Memory Consumption", fontweight="bold", loc="left")
    ax2.set_ylim([0, max(memories) * 1.15])

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig2_accuracy_memory_comparison.pdf"))
    plt.savefig(os.path.join(results_dir, "fig2_accuracy_memory_comparison.png"), dpi=300)
    plt.close()

    # =========================================================================
    # Figure 3: Grid Search Sensitivity Heatmaps (Equal Aspect Ratio)
    # =========================================================================
    fig, axes = plt.subplots(1, n_layers, figsize=(3.5 * n_layers, 3.2))
    if n_layers == 1:
        axes = [axes]

    v_min = df["accuracy_pct"].min()
    v_max = df["accuracy_pct"].max()

    for idx, ln in enumerate(layer_names):
        ax = axes[idx]
        pivot = df.pivot_table(index=f"{ln}_weights_bw", columns=f"{ln}_neurons_bw",
                               values="accuracy_pct", aggfunc="mean")

        im = ax.imshow(pivot.values, aspect="equal", cmap="Blues",
                       vmin=v_min, vmax=v_max, origin="lower")

        # Set Ticks
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticklabels(pivot.index)

        # Value Annotations with Adaptive Contrast Color
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    text_color = "white" if val > (v_min + v_max)/2 else "#222222"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            fontsize=7, color=text_color)

        # Highlight Best Configuration
        best_wbw = best_config[ln]["weights_bw"]
        best_nbw = best_config[ln]["neurons_bw"]
        if best_wbw in pivot.index and best_nbw in pivot.columns:
            bx = list(pivot.index).index(best_wbw)
            fx = list(pivot.columns).index(best_nbw)
            rect = plt.Rectangle((fx - 0.45, bx - 0.45), 0.9, 0.9, fill=False,
                                 edgecolor=PALETTE["highlight"], linewidth=1.8, zorder=10)
            ax.add_patch(rect)

        layer_info = layers[idx]
        ax.set_title(f"Layer {idx}: {ln.upper()} ({layer_info['n_neurons']} Neurons)", fontweight="bold")
        ax.set_xlabel("Neuron State Bitwidth")
        if idx == 0:
            ax.set_ylabel("Weight Bitwidth")

    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.2, 0.02, 0.6])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Mean Accuracy (%)", fontsize=8)

    plt.savefig(os.path.join(results_dir, "fig3_sensitivity_heatmaps.pdf"))
    plt.savefig(os.path.join(results_dir, "fig3_sensitivity_heatmaps.png"), dpi=300)
    plt.close()

    # =========================================================================
    # Figure 4: Per-Parameter Sensitivity Lines (Clean Text Alignment)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    params = ["fp_dec", "weights_bw", "neurons_bw"]
    param_titles = ["Fixed-point Decimal Bits", "Weight Bitwidth", "Neuron State Bitwidth"]

    for idx, p in enumerate(params):
        ax = axes[idx]
        for l_idx, ln in enumerate(layer_names):
            grouped = df.groupby(f"{ln}_{p}")["accuracy_pct"].agg(["mean", "std"]).reset_index()
            color = PALETTE["line1"] if l_idx == 0 else PALETTE["line2"]

            # Line + Error Shade
            ax.plot(grouped[f"{ln}_{p}"], grouped["mean"], marker="o", ms=4,
                    color=color, label=f"L{l_idx} ({layers[l_idx]['neuron_model'].upper()})", linewidth=1.2)
            ax.fill_between(grouped[f"{ln}_{p}"], grouped["mean"] - grouped["std"],
                            grouped["mean"] + grouped["std"], color=color, alpha=0.12)

        ax.axhline(acc_float*100, color=PALETTE["float"], linestyle=":", linewidth=1)
        ax.set_xlabel(param_titles[idx])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if idx == 0:
            ax.set_ylabel("Accuracy (%)")
            ax.legend(frameon=True, fontsize=7, loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig5_sensitivity_analysis.pdf"))
    plt.savefig(os.path.join(results_dir, "fig5_sensitivity_analysis.png"), dpi=300)
    plt.close()

    logging.info(f"Report figures saved successfully in standard publication format -> {results_dir}")

    # ========================================
    # Summary text report
    # ========================================
    top10 = df.nlargest(10, "accuracy_pct")
    cols_header = " ".join(f"{'Layer':>6}" for _ in best_config)
    for ln in layer_names:
        cols_header += f"  {'fp':>4}{'wb':>4}{'nb':>4}"
    cols_header += f"  {'Loss':>8}  {'Acc%':>6}"

    top10_lines = []
    for _, r in top10.iterrows():
        vals = ""
        for ln in layer_names:
            vals += f"{'L'+layer_names.index(ln):>6}"
            vals += f"  {int(r[f'{ln}_fp_dec']):>4}{int(r[f'{ln}_weights_bw']):>4}{int(r[f'{ln}_neurons_bw']):>4}"
        vals += f"  {r['loss']:>8.4f}  {r['accuracy_pct']:>6.2f}"
        top10_lines.append(vals)

    sensitivity_summary = "\n".join(
        f"  Layer {ln}: std(weights_bw)={df.groupby(f'{ln}_weights_bw')['accuracy_pct'].std().mean():.3f}%, "
        f"std(neurons_bw)={df.groupby(f'{ln}_neurons_bw')['accuracy_pct'].std().mean():.3f}%"
        for ln in sorted(best_config)
    )

    text = "\n".join([
        "=" * 70,
        "         MIXED-PRECISION SNN SEARCH – SHD REPORT",
        f"         Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 70,
        "",
        "── NETWORK ARCHITECTURE ──────────────────────────────",
        "  Input: {} channels → Hidden layers → Output: {} classes".format(n_in, layers[-1]['n_neurons']),
        "  ".join("{} neurons ({})".format(l['n_neurons'], l['neuron_model'].upper())
                 for l in layers),
        "",
        "── PERFORMANCE SUMMARY ──────────────────────────────",
        "  Total configs evaluated : {}".format(len(df)),
        "  Configs passing filter   : {}".format(len(top10)),
        "  Accuracy range           : {:.2f}% – {:.2f}%".format(df['accuracy_pct'].min(), df['accuracy_pct'].max()),
        "",
        "┌────────────┬──────────┬──────────────┬──────────────┐",
        "│ Mode       │ Accuracy │ Memory (kb)  │ vs Float32   │",
        "├────────────┼──────────┼──────────────┼──────────────┤",
        f"│ Float32    │ {acc_float*100:>6.2f}%  │ {MEM_FLOAT:>10,.1f} │ baseline     │",
        f"│ Uniform    │ {acc_uniform*100:>6.2f}%  │ {MEM_UNIFORM:>10,.1f} │ {acc_uniform*100-acc_float*100:+.2f}%        │",
        f"│ Mixed-prec │ {acc_mixed*100:>6.2f}%  │ {MEM_MIXED:>10,.1f} │ {acc_mixed*100-acc_float*100:+.2f}%        │",
        "└────────────┴──────────┴──────────────┴──────────────┘",
        "",
        "── BEST MIXED PRECISION CONFIGURATION ─────────────────",
        json.dumps(best_config, indent=2),
        "",
        "── TOP-5 CONFIGURATIONS BY ACCURACY ──────────────────",
        f"  {'Layer':>6}", "  ".join(f"{'fp':>4}{'wb':>4}{'nb':>4}" for _ in best_config),
        "  Loss      Acc%",
        *top10_lines[:5],
        "",
        "── PER-LAYER SENSITIVITY ──────────────────────────────",
        sensitivity_summary,
        "",
        "=" * 70,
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
    log.info("=== Stage 4: Grid Search (thu hẹp) ===")
    bounds = temp_opt.get_search_bounds_from_sensitivity(sens_results, ref_bw=8, low_bw=4, threshold=0.5)
    optim_config = {}
    for ln, b in bounds.items():
        optim_config[ln] = {
            "weights_bw": {"min": b['weights_bw'][0], "max": b['weights_bw'][1]},
            "neurons_bw": {"min": b['neurons_bw'][0], "max": b['neurons_bw'][1]},
            "fp_dec": {"min": b['fp_dec'][0], "max": b['fp_dec'][1]}
        }
    if DEMO_MODE:
        for ln in optim_config:
            optim_config[ln]["weights_bw"]["max"] = min(optim_config[ln]["weights_bw"]["max"], 10)
            optim_config[ln]["neurons_bw"]["max"] = min(optim_config[ln]["neurons_bw"]["max"], 10)
            optim_config[ln]["fp_dec"]["max"] = min(optim_config[ln]["fp_dec"]["max"], 9)

    opt = Optimizer(snn, net_dict, optim_config, device=DEVICE)
    results = opt.optimize(test_loader, max_bits=MAX_BITS, max_combos=2048)
    best_config = opt.best_config

    # LƯU STAGE 4
    with open(os.path.join(RESULTS_DIR, "stage4_grid_search_best_config.json"), "w") as f:
        json.dump(best_config, f, indent=4)
    torch.save(snn.state_dict(), os.path.join(RESULTS_DIR, "stage4_weights_baseline.pt"))
    log.info(f"Best config found: {json.dumps(best_config, indent=2)}")

    # ===== Stage 5: QAT với best_config =====
    log.info("=== Stage 5: QAT with best config ===")
    quant_snn = QuantSNN(net_dict, best_config, stochastic=True)
    quant_snn.load_state_dict(snn.state_dict())

    qat_lr = 1e-4
    optimizer_qat = torch.optim.Adam(quant_snn.parameters(), lr=qat_lr, weight_decay=1e-5)
    trainer_qat = Trainer(quant_snn, readout_type='mem_avg', optimizer=optimizer_qat,
                          dead_zone_range=(0.01,0.03), threshold_reg_weight=5e-5,
                          threshold_target=0.6, decay_reg_weight=5e-4, grad_clip_norm=5.0, device=DEVICE)
    trainer_qat.set_sparsity_weight(5e-5)

    best_qat_acc = 0.0
    for epoch in range(30): # Giảm số epoch QAT để tiết kiệm time, thường hội tụ nhanh
        train_loss, train_acc = trainer_qat.train_one_epoch(train_loader, epoch=epoch)
        val_loss, val_acc = trainer_qat.evaluate(test_loader)
        if val_acc > best_qat_acc:
            best_qat_acc = val_acc
            torch.save(quant_snn.state_dict(), os.path.join(RESULTS_DIR, "stage5_qat_best.pt"))
            with open(os.path.join(RESULTS_DIR, "stage5_config.json"), "w") as f:
                json.dump(best_config, f, indent=4)

    quant_snn.load_state_dict(torch.load(os.path.join(RESULTS_DIR, "stage5_qat_best.pt")))
    snn = quant_snn

    # ===== Stage 6: Power‑of‑Two Projection và Recovery =====
    log.info("=== Stage 6: Power-of-Two Projection and Recovery ===")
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
            if 'threshold' in name:
                param.requires_grad = False

    optimizer_rec = torch.optim.Adam(filter(lambda p: p.requires_grad, snn.parameters()),
                                     lr=3e-5, weight_decay=1e-5)
    trainer_rec = Trainer(snn, readout_type='mem_avg', optimizer=optimizer_rec, device=DEVICE)

    best_rec_acc = 0.0
    for epoch in range(30):
        train_loss, train_acc = trainer_rec.train_one_epoch(train_loader, epoch=epoch)
        val_loss, val_acc = trainer_rec.evaluate(test_loader)
        if val_acc > best_rec_acc:
            best_rec_acc = val_acc
            torch.save(snn.state_dict(), os.path.join(RESULTS_DIR, "stage6_recovery_final.pt"))
            # Quan trọng: Config của bản Recovery chính là best_config của Grid Search
            with open(os.path.join(RESULTS_DIR, "stage6_final_config.json"), "w") as f:
                json.dump(best_config, f, indent=4)
    
    snn.load_state_dict(torch.load(os.path.join(RESULTS_DIR, "stage6_recovery_final.pt")))
    
    # ===== Đánh giá cuối cùng =====
    log.info("=== Final Evaluation & VHDL Generation ===")
    # Đảm bảo dùng đúng config cuối
    final_config = best_config
    
    # Re-build mạng Quantized cuối cùng để đánh giá chính xác (stochastic=False)
    final_qnet = QuantSNN(net_dict, final_config, stochastic=False)
    final_qnet.load_state_dict(snn.state_dict())
    final_qnet.eval()
    _, acc_final = Trainer(final_qnet, readout_type='mem_avg', device=DEVICE).evaluate(test_loader)
    log.info(f"Final Quantized Accuracy (on FPGA simulation mode): {acc_final*100:.2f}%")

    # ===== VHDL =====
    log.info(f"Generating VHDL from FINAL checkpoint (Stage 6)")
    gen = VhdlGenerator(final_qnet, final_config)
    write_vhdl(gen.generate(functional=True, interface=True), output_dir=VHDL_OUT_DIR)

    # Lưu metadata cuối cùng vào thư mục VHDL để dễ tra cứu
    with open(os.path.join(VHDL_OUT_DIR, "hardware_metadata.json"), "w") as f:
        json.dump({
            "accuracy": acc_final,
            "config": final_config,
            "checkpoint": "stage6_recovery_final.pt",
            "timestamp": datetime.datetime.now().isoformat()
        }, f, indent=4)
    log.info("Done")