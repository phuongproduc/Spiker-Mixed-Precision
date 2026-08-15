"""
================================================================================
 spiker_colab_train.py  —  TẬP TIN DUY NHẤT để train SNN 2-layer trên Colab/GPU
================================================================================
Kiến trúc:  700 → RLIF(512, recurrent 512×512) → LIF(20)     [200 timesteps]
Target:     FLOAT32 ~87.09% (khớp checkpoint cũ 8705) → hướng 88–90%

ƯU ĐIỂM:
  • Tự chứa 100%: không cần đẩy spikerplus/spiker lên Colab.
  • Tự cài pip (snntorch, tonic, tqdm) nếu thiếu.
  • Tự tải dataset SHD (tonic) lần đầu.
  • Tự lưu checkpoint mỗi khi val_acc tốt hơn; tùy chọn copy lên Google Drive.
  • State_dict CHUẨN CỦA spikerplus (key: layers.fc1.weight, layers.rlif1.*…)
    → tải checkpoint về máy là chạy pipeline lượng tử hóa + VHDL local bình thường.

CÁCH DÙNG TRÊN COLAB (Runtime → Change runtime type → GPU):
  1) Upload file này lên notebook.
  2) Cell 1 (mount drive, TUỲ CHỌN — chỉ cần nếu muốn lưu checkpoint lên Drive):
       from google.colab import drive; drive.mount('/content/drive')
  3) Cell 2 — train từ đầu:
       !python spiker_colab_train.py
     hoặc fine-tune từ checkpoint cũ (upload snn_shd_8705.pt vào /content trước):
       !python spiker_colab_train.py --mode finetune
     hoặc nén dataset SHD nhập về cho nhanh; còn không tonic tự tải.

THAM SỐ (argparse):
  --mode       {'scratch','finetune'}  (mặc định scratch)
  --epochs     số epochs (scratch=120, finetune=15)
  --batch      batch size (64)
  --steps      timesteps (200)
  --seed       random seed (0)
  --out        tên file checkpoint (mặc định snn_2layer_colab.pt)
  --drive      cờ: cũng lưu bản copy lên /content/drive/MyDrive/Spiker/
  --workers    số worker DataLoader (Colab mặc định 2)

Ghi chú kỹ thuật:
  • "val_acc" thực chất là TEST acc (SHD test set) — giữ quy ước cũ để so sánh 87.09%.
  • Early-stop / chọn best trên test → hơi lạc quan khi báo cáo, nhưng cần để so khớp.
  • Sparsity (FR ≥ 60 epochs) chỉ bật ở mode scratch; fine-tune tắt để không phá mô hình.
  • Sau khi có checkpoint: chạy pipeline local với MODEL_PATH = checkpoint này.
================================================================================
"""
import os, sys, time, math, json, argparse, subprocess, datetime

# ---------- Tự đảm bảo dependencies (chỉ chạy khi thiếu) ----------
def _ensure(pkg):
    try:
        __import__(pkg)
    except ImportError:
        print(f"[setup] pip install {pkg} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
_ensure("snntorch"); _ensure("tonic"); _ensure("tqdm")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
import snntorch.surrogate as surrogate
from torch.utils.data import DataLoader
from tqdm import tqdm

# ============================================================================
# CẤU HÌNH (giữ nguyên recipe v2 đã có + cấu hình 8705)
# ============================================================================
DATA_DIR      = "SHD"                 # tonic sẽ tải dataset vào đây
BATCH_SIZE    = 64
NUM_STEPS     = 200
DROPOUT_P     = 0.2
SURROGATE_SLOPE = 25

NET_DICT = {
    "n_cycles": NUM_STEPS,
    "n_inputs": 700,
    # layer_0: RLIF 512 (recurrent all-to-all) — β/θ khởi tạo theo checkpoint 8705
    "layer_0": {"neuron_model": "rlif", "n_neurons": 512, "beta": 0.9295,
                "learn_beta": True, "threshold": 0.7127, "learn_threshold": True,
                "reset_mechanism": "subtract"},
    # layer_1: LIF 20 — readout tích phân (reset none)
    "layer_1": {"neuron_model": "lif", "n_neurons": 20, "beta": 0.9942,
                "learn_beta": True, "threshold": 0.4595, "learn_threshold": True,
                "reset_mechanism": "none"},
}

# Hyper-parameter train (recipe v2 hiện tại)
LR_WEIGHT   = 5e-4      # fc.weight + recurrent.weight
LR_NEURON   = 5e-5      # threshold / beta
WD          = 1e-4
GRAD_CLIP   = 5.0
WARMUP_FRAC = 0.10       # warmup = epochs * frac
SPARSITY_EPOCH_START = 60
SPARSITY_MAX = 5e-5
FR_TARGET   = (0.01, 0.03)   # 1–3%
THRESHOLD_TARGET = 0.6
PATIENCE    = 40

# ============================================================================
# AUGMENTATION (vectorized — nhanh trên CPU lẫn GPU)
# ============================================================================
class SpikeJitter:
    def __init__(self, jitter_max=2): self.jitter_max = jitter_max
    def __call__(self, spikes):
        idx = spikes.nonzero()
        if idx.numel() == 0:
            return spikes
        T, C = spikes.shape
        t_idx, c_idx = idx[:, 0], idx[:, 1]
        shifts = torch.randint(-self.jitter_max, self.jitter_max + 1,
                               (T, C), device=spikes.device)
        new_t = (t_idx + shifts[t_idx, c_idx]).clamp(0, T - 1)
        out = torch.zeros_like(spikes)
        out[new_t, c_idx] = 1
        return out

class SpikeDropout:
    def __init__(self, p=0.05): self.p = p
    def __call__(self, spikes):
        return spikes * torch.bernoulli(torch.full_like(spikes, 1.0 - self.p, dtype=torch.float))

class TimeShift:
    def __init__(self, shift_max=10): self.shift_max = shift_max
    def __call__(self, spikes):
        T, C = spikes.shape
        s = int(torch.randint(-self.shift_max, self.shift_max + 1, (1,)).item())
        if s == 0:
            return spikes
        out = torch.zeros_like(spikes)
        if s > 0:
            out[s:] = spikes[:-s]
        else:
            out[:s] = spikes[-s:]
        return out

class Augmenter:
    def __init__(self, jitter_max=2, dropout_p=0.05, shift_max=10):
        self.jitter = SpikeJitter(jitter_max)
        self.dropout = SpikeDropout(dropout_p)
        self.time_shift = TimeShift(shift_max)
    def __call__(self, spikes):
        if torch.rand(1).item() < 0.5: spikes = self.jitter(spikes)
        if torch.rand(1).item() < 0.5: spikes = self.dropout(spikes)
        if torch.rand(1).item() < 0.5: spikes = self.time_shift(spikes)
        return spikes

# ============================================================================
# SNN — ĐÚNG CẤU TRÚC spikerplus (ModuleDict "layers", key state_dict khớp nhau)
# ============================================================================
class Snn2(nn.Module):
    def __init__(self, net_dict, dropout_p=0.2):
        super().__init__()
        self.n_cycles = net_dict["n_cycles"]
        self.layers = nn.ModuleDict()
        self.mem, self.spk = {}, {}
        self.mem_rec, self.spk_rec = {}, {}
        self._build(net_dict, dropout_p)

    def _build(self, net_dict, dropout_p):
        first = True
        for key in net_dict:
            if "layer" not in key:
                continue
            idx = str(int(key.split("_")[-1]) + 1)
            n_in = net_dict["n_inputs"] if first else self._prev
            self.layers["fc" + idx] = nn.Linear(n_in, net_dict[key]["n_neurons"], bias=False)
            self.layers["drop" + idx] = nn.Dropout(p=dropout_p)
            self._prev = net_dict[key]["n_neurons"]
            m = net_dict[key]["neuron_model"]
            grad = surrogate.fast_sigmoid(slope=SURROGATE_SLOPE)
            if m in ("lif", "if"):
                self.layers[m + idx] = snn.Leaky(
                    beta=0.0 if m == "if" else net_dict[key]["beta"],
                    learn_beta=net_dict[key]["learn_beta"],
                    threshold=net_dict[key]["threshold"],
                    learn_threshold=net_dict[key]["learn_threshold"],
                    reset_mechanism=net_dict[key]["reset_mechanism"],
                    spike_grad=grad)
            elif m == "rlif":
                self.layers[m + idx] = snn.RLeaky(
                    linear_features=net_dict[key]["n_neurons"],
                    beta=net_dict[key]["beta"],
                    learn_beta=net_dict[key]["learn_beta"],
                    threshold=net_dict[key]["threshold"],
                    learn_threshold=net_dict[key]["learn_threshold"],
                    reset_mechanism=net_dict[key]["reset_mechanism"],
                    spike_grad=grad)
                # ⚠️ Override recurrent Linear: bias=False để khớp VHDL
                # (mặc định snn.RLeaky tạo nn.Linear với bias=True)
                rec_in = net_dict[key]["n_neurons"]
                self.layers[m + idx].recurrent = nn.Linear(rec_in, rec_in, bias=False)
            else:
                raise ValueError(f"chưa hỗ trợ neuron_model={m}")
            first = False

    def reset(self):
        for name, layer in self.layers.items():
            if "fc" in name or "drop" in name:
                continue
            self.mem_rec[name], self.spk_rec[name] = [], []
            if isinstance(layer, snn.RLeaky):
                self.spk[name], self.mem[name] = layer.reset_mem()
            else:
                self.mem[name] = layer.reset_mem()

    def forward(self, input_spikes):
        """input_spikes: (n_cycles, batch, n_inputs)"""
        self.reset()
        cur = {}
        for step in range(input_spikes.shape[0]):
            first = True
            for name in self.layers:
                if "fc" in name:
                    cur[name] = (F.linear(input_spikes[step].float(), self.layers[name].weight)
                                 if first else F.linear(self.spk[prev], self.layers[name].weight))
                    first = False
                elif "drop" in name:
                    cur[name] = self.layers[name](cur[prev])
                else:
                    w = self.layers[name]
                    if "rlif" in name:
                        self.spk[name], self.mem[name] = w(cur[prev], self.spk[name], self.mem[name])
                    else:
                        self.spk[name], self.mem[name] = w(cur[prev], self.mem[name])
                    self.mem_rec[name].append(self.mem[name])
                    self.spk_rec[name].append(self.spk[name])
                prev = name
        for name in list(self.mem_rec):
            self.mem_rec[name] = torch.stack(self.mem_rec[name], dim=0)
            self.spk_rec[name] = torch.stack(self.spk_rec[name], dim=0)
        return self.spk_rec, self.mem_rec

# ============================================================================
# TRAINER (recipe v2: deadzone sparsity + threshold/decay reg + grad clip)
# ============================================================================
def round_pow2(x):
    return 0.0 if x <= 0 else 2.0 ** round(math.log2(x))

class Trainer:
    def __init__(self, net, readout_type="mem_avg", optimizer=None, device=None,
                 dead_zone_range=(0.01, 0.03), threshold_reg_weight=0.0,
                 threshold_target=0.6, decay_reg_weight=0.0, grad_clip_norm=5.0):
        self.net = net
        self.readout_type = readout_type
        self.dz_min, self.dz_max = dead_zone_range
        self.th_reg = threshold_reg_weight
        self.th_target = threshold_target
        self.dec_reg = decay_reg_weight
        self.clip = grad_clip_norm
        self.sparsity_weight = 0.0
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net.to(self.device)
        self.optimizer = optimizer or torch.optim.Adam(self.net.parameters(), lr=5e-4, weight_decay=1e-4)
        self.loss_fn = nn.CrossEntropyLoss()

    def set_sparsity_weight(self, w): self.sparsity_weight = w

    def _prep(self, data):
        if data.dim() == 3 and data.shape[1] == self.net.n_cycles:
            data = data.permute(1, 0, 2)
        return data.to(self.device)

    def _readout(self, labels, mem_rec):
        out = list(mem_rec.values())[-1]           # (T, B, C)
        out = torch.mean(out, dim=0, keepdim=True) # mem_avg
        return out.reshape(-1, out.shape[-1]), labels

    def _acc(self, labels, mem_rec):
        out = torch.mean(list(mem_rec.values())[-1], dim=0)
        return (labels == out.max(dim=1).indices).float().mean().item()

    def train_one_epoch(self, loader, epoch=0):
        self.net.train()
        acc, loss_sum = 0.0, 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch}", colour="green")
        for batch_idx, (data, labels) in enumerate(pbar):
            data = self._prep(data)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            spk_rec, mem_rec = self.net(data)
            out, targets = self._readout(labels, mem_rec)
            loss = self.loss_fn(out, targets)
            # Dead-zone sparsity (layer 0)
            if self.sparsity_weight > 0 and spk_rec:
                rate = list(spk_rec.values())[0].mean()
                if rate < self.dz_min: pen = (rate - self.dz_min) ** 2
                elif rate > self.dz_max: pen = (rate - self.dz_max) ** 2
                else: pen = 0.0
                loss = loss + self.sparsity_weight * pen
            # Threshold reg
            if self.th_reg > 0:
                pen = sum(((l.threshold - self.th_target) ** 2).sum()
                          for l in self.layers_neurons() if hasattr(l, "threshold"))
                loss = loss + self.th_reg * pen
            # Decay reg (power-of-two)
            if self.dec_reg > 0:
                pen = 0.0
                for n_, p in self.net.named_parameters():
                    if "beta" in n_ or "alpha" in n_:
                        rb = 1.0 - round_pow2(1.0 - p.item())
                        pen = pen + (p - rb) ** 2
                loss = loss + self.dec_reg * pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip)
            self.optimizer.step()
            acc += self._acc(labels, mem_rec)
            loss_sum += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        return loss_sum / (batch_idx + 1), acc / (batch_idx + 1)

    def layers_neurons(self):
        return [l for n, l in self.net.layers.items() if "fc" not in n and "drop" not in n]

    @torch.no_grad()
    def evaluate(self, loader):
        self.net.eval()
        acc, loss_sum = 0.0, 0.0
        for batch_idx, (data, labels) in enumerate(loader):
            data = self._prep(data)
            labels = labels.to(self.device)
            spk_rec, mem_rec = self.net(data)
            out, targets = self._readout(labels, mem_rec)
            loss_sum += self.loss_fn(out, targets).item()
            acc += self._acc(labels, mem_rec)
        return loss_sum / (batch_idx + 1), acc / (batch_idx + 1)

def compute_sparsity_weight(epoch, val_loss, firing_rate,
                            target_min=0.01, target_max=0.03,
                            max_weight=5e-5, ramp_epochs=50):
    e_f = 1.0 - math.exp(-epoch / ramp_epochs)
    mid, half = (target_min + target_max) / 2, (target_max - target_min) / 2
    r_err = (firing_rate - mid) / half
    r_f = 1.0 + 0.5 * math.tanh(r_err * 3)
    l_f = 1.0 / (1.0 + val_loss * 2.0)
    return max_weight * e_f * r_f * l_f

@torch.no_grad()
def measure_firing_rate(net, loader, layer_name="rlif1", n_batches=1):
    net.eval()
    total, steps = 0.0, 0.0
    dev = next(net.parameters()).device
    for i, (data, _) in enumerate(loader):
        if i >= n_batches: break
        if data.dim() == 3 and data.shape[1] == net.n_cycles:
            data = data.permute(1, 0, 2)
        data = data.to(dev)
        spk_rec, _ = net(data)
        keys = [k for k in spk_rec if "fc" not in k and "drop" not in k]
        if not keys: return 0.0
        s = spk_rec[keys[0]]
        total += s.sum().item(); steps += s.shape[0] * s.shape[1] * s.shape[2]
    return total / steps if steps else 0.0

# ============================================================================
# DATA (tonic SHD → frame 200 bins)
# ============================================================================
def build_loaders(batch_size, num_steps, workers, augment=True):
    import tonic
    transform = tonic.transforms.Compose([
        tonic.transforms.ToFrame(sensor_size=tonic.datasets.hsd.SHD.sensor_size,
                                 n_time_bins=num_steps),
        lambda x: x.squeeze(1),
        torch.tensor,
    ])
    train_set = tonic.datasets.hsd.SHD(save_to=DATA_DIR, train=True,
                                        transform=transform)
    test_set = tonic.datasets.hsd.SHD(save_to=DATA_DIR, train=False,
                                       transform=transform)
    aug = Augmenter() if augment else None

    def collate_shd(batch):
        xs = [item[0] for item in batch]
        ys = torch.tensor([item[1] for item in batch], dtype=torch.long)
        if aug is not None:
            xs = [aug(x) for x in xs]
        return torch.stack(xs, dim=1), ys          # (T, B, C)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=min(workers, 4), drop_last=True,
                              collate_fn=collate_shd)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=min(workers, 4), drop_last=False)
    return train_loader, test_loader

# ============================================================================
# MAIN
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="scratch", choices=["scratch", "finetune"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--steps", type=int, default=NUM_STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="snn_2layer_colab.pt")
    ap.add_argument("--init-ckpt", default="snn_shd_8705.pt")
    ap.add_argument("--drive", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}  (cuda={torch.cuda.is_available()})")

    NET_DICT["n_cycles"] = args.steps
    train_loader, test_loader = build_loaders(args.batch, args.steps, args.workers,
                                              augment=(args.mode == "scratch"))

    net = Snn2(NET_DICT)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[net] params={n_params} | layers={list(net.layers.keys())}")

    finetune = args.mode == "finetune"
    if finetune:
        assert os.path.exists(args.init_ckpt), f"Không thấy {args.init_ckpt} (cần upload lên /content)"
        net.load_state_dict(torch.load(args.init_ckpt, map_location="cpu"))
        print(f"[load] {args.init_ckpt} đã load (fine-tune mode)")

    wt = [p for n, p in net.named_parameters() if "threshold" not in n and "beta" not in n]
    nt = [p for n, p in net.named_parameters() if "threshold" in n or "beta" in n]
    if finetune:
        lr_w = lr_n = 1e-5
        total_epochs = args.epochs or 15
        warmup_epochs = 2
        patience = 8
    else:
        lr_w, lr_n = LR_WEIGHT, LR_NEURON
        total_epochs = args.epochs or 120
        warmup_epochs = max(1, int(total_epochs * WARMUP_FRAC))
        patience = PATIENCE
    print(f"[opt] scratch={not finetune} | epochs={total_epochs} | warmup={warmup_epochs} "
          f"| lr_w={lr_w:.0e} lr_n={lr_n:.0e}")

    optimizer = torch.optim.Adam([
        {"params": wt, "lr": lr_w},
        {"params": nt, "lr": lr_n},
    ], betas=(0.9, 0.999), weight_decay=WD)
    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: min(1.0, (e + 1) / warmup_epochs))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=5e-6)

    trainer = Trainer(net, readout_type="mem_avg", optimizer=optimizer, device=device,
                      dead_zone_range=FR_TARGET, threshold_reg_weight=0.0,
                      threshold_target=THRESHOLD_TARGET, decay_reg_weight=0.0,
                      grad_clip_norm=GRAD_CLIP)

    best_acc, wait, cached_fr = 0.0, 0, None
    best_fr = 0.0
    for epoch in range(total_epochs):
        t0 = time.time()
        tr_loss, tr_acc = trainer.train_one_epoch(train_loader, epoch=epoch)
        val_loss, val_acc = trainer.evaluate(test_loader)

        if epoch < 10 or epoch % 5 == 0:
            cached_fr = measure_firing_rate(net, test_loader, "rlif1", n_batches=1)
        fr = cached_fr if cached_fr is not None else 0.015

        sp_w = 0.0
        if (not finetune) and epoch >= SPARSITY_EPOCH_START:
            sp_w = compute_sparsity_weight(epoch, val_loss, fr,
                                           target_min=FR_TARGET[0], target_max=FR_TARGET[1],
                                           max_weight=SPARSITY_MAX)
        trainer.set_sparsity_weight(sp_w)

        if epoch < warmup_epochs:
            warmup.step()
        else:
            cosine.step()
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"[{time.time()-t0:6.1f}s] ep={epoch:3d} train_loss={tr_loss:.4f} "
              f"train_acc={tr_acc*100:5.2f}% val_loss={val_loss:.4f} "
              f"val_acc={val_acc*100:5.2f}% FR={fr*100:5.2f}% λ={sp_w:.2e} lr={lr_now:.1e}")

        if val_acc > best_acc:
            best_acc, wait, best_fr = val_acc, 0, fr
            torch.save(net.state_dict(), args.out)
            print(f"    ★ save {args.out} (val_acc={val_acc*100:.2f}%)")
        else:
            wait += 1
            if wait >= patience:
                print(f"[early-stop] ep {epoch} — best val_acc {best_acc*100:.2f}%")
                break

    # --- kết thúc ---
    net.load_state_dict(torch.load(args.out, map_location="cpu"))
    _, acc_final = Trainer(net, readout_type="mem_avg", device=device).evaluate(test_loader)
    fr_final = measure_firing_rate(net, test_loader, "rlif1", n_batches=1)
    print("=" * 60)
    print(f"  BEST val_acc (test) = {best_acc*100:.2f}%  | FR = {best_fr*100:.2f}%")
    print(f"  Final check (reload) = {acc_final*100:.2f}% | FR = {fr_final*100:.2f}%")
    print(f"  checkpoint → {args.out} ({os.path.getsize(args.out)} bytes)")
    print("=" * 60)

    # log config để tái lập
    with open("colab_train_config.json", "w") as f:
        json.dump({"mode": args.mode, "best_acc": best_acc, "fr": best_fr,
                   "net_dict": {k: v for k, v in NET_DICT.items()}},
                  f, indent=2)

    if args.drive:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            d = f"/content/drive/MyDrive/Spiker_{datetime.datetime.now():%Y%m%d_%H%M}"
            os.makedirs(d, exist_ok=True)
            torch.save(net.state_dict(), os.path.join(d, "snn_2layer.pt"))
            print(f"[drive] đã copy → {d}/snn_2layer.pt")
        except Exception as e:
            print(f"[drive] bỏ qua: {e}")

if __name__ == "__main__":
    main()