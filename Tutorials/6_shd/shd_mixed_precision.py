"""
shd_mixed_precision.py - Pipeline v5 (Ultimate)
1. Load/Train Baseline FP32 (Full Bias Support)
2. Sensitivity Scan & Grid Search (Mixed-Precision Selection)
3. Unified QAT + PoT (Lock Beta PoT, train weights to adapt)
4. Baking & Bit-Accurate Integer Emulation (Verification)
5. VHDL Export (IP Core with Real Bias Phase)
"""

import warnings, logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import os, sys, json, math
import torch
import pandas as pd
from typing import cast
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
import numpy as np
import snntorch.surrogate as surrogate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../spiker"))
from spikerplus.dataloaders.shd_dl import ShdDL
from spikerplus.net_builder        import NetBuilder
from spikerplus.trainer            import Trainer
from spikerplus.optimizer          import Optimizer, QuantSNN, _layer_key
from spikerplus.vhdl_generator     import VhdlGenerator
from spikerplus.vhdl               import write_vhdl

# --- Cấu hình ---
DATA_DIR    = "SHD/data"
BATCH_SIZE  = 64
NUM_STEPS   = 200
MODEL_PATH  = "snn_2layer_shd.pt"
RESULTS_DIR = "results_final_v5"
VHDL_OUT_DIR = os.path.join(RESULTS_DIR, "SpikerSHD_VHDL")
DEVICE      = 'cpu'

NET_LAYERS = [
    {"neuron_model": "rlif", "n_neurons": 256, "alpha": 0.9, "learn_alpha": False,
     "beta": 0.9295, "learn_beta": True, "threshold": 0.7127, "learn_threshold": True,
     "reset_mechanism": "subtract"},
    {"neuron_model": "lif", "n_neurons": 20, "beta": 0.9942, "learn_beta": True,
     "threshold": 0.4595, "learn_threshold": True, "reset_mechanism": "none"},
]

# --- Helpers ---
def collate_shd(batch):
    inputs = torch.stack([item[0] for item in batch], dim=1)
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return inputs, labels

def collate_test(batch): return collate_shd(batch)

# ============================================================================
# FIX (BUG 2): FOLD BIAS INTO THRESHOLD
# VHDL neuron core does not have a bias port. To keep numerical behavior
# equivalent to the trained PyTorch model, the DC component of any bias
# (recurrent.bias or fc.bias) is folded into the threshold:
#     new_threshold = old_threshold - mean(bias) / (1 - beta)
# After folding, bias is set to 0.0 so VHDL generator can safely ignore it.
# ============================================================================
def fold_bias_into_threshold(sd: dict) -> dict:
    """Fold bias of every layer (with beta) into threshold. In-place on sd."""
    # Layer 0: rlif — has recurrent.bias
    if 'layers.rlif1.recurrent.bias' in sd and 'layers.rlif1.beta' in sd:
        b = sd['layers.rlif1.recurrent.bias']
        beta = sd['layers.rlif1.beta'].item()
        th = sd['layers.rlif1.threshold'].item()
        if abs(beta - 1.0) > 1e-9 and b.abs().max().item() > 0:
            bias_steady = b.mean().item() / (1 - beta)
            new_th = th - bias_steady
            sd['layers.rlif1.threshold'] = torch.tensor(new_th, dtype=sd['layers.rlif1.threshold'].dtype)
            sd['layers.rlif1.recurrent.bias'].fill_(0.0)
            logging.info(f"  Folded rlif1.recurrent.bias (mean={b.mean().item():.4f}) -> threshold (new={new_th:.4f})")
    # Layer 1: lif — has fc2.bias
    if 'layers.fc2.bias' in sd and 'layers.lif2.beta' in sd:
        b2 = sd['layers.fc2.bias']
        beta2 = sd['layers.lif2.beta'].item()
        th2 = sd['layers.lif2.threshold'].item()
        if abs(beta2 - 1.0) > 1e-9 and b2.abs().max().item() > 0:
            bias_steady2 = b2.mean().item() / (1 - beta2)
            new_th2 = th2 - bias_steady2
            sd['layers.lif2.threshold'] = torch.tensor(new_th2, dtype=sd['layers.lif2.threshold'].dtype)
            sd['layers.fc2.bias'].fill_(0.0)
            logging.info(f"  Folded fc2.bias (mean={b2.mean().item():.4f}) -> threshold (new={new_th2:.4f})")
    return sd

# ============================================================================
# STEP 4: BIT-ACCURATE INTEGER EMULATION
# ============================================================================
def run_integer_emulation(dataloader, state_dict, net_dict, config):
    logging.info("Step 4: Running Bit-Accurate Integer Emulation (Matches QuantSNN & VHDL)...")

    int_params = {}
    mem_fp_dict = {}

    for name, param in state_dict.items():
        ln = _layer_key(name)
        if ln not in config: continue
        cfg = config[ln]

        # Tính toán mem_fp giống QuantSNN: dành 5 bit cho phần nguyên để tránh saturation
        # mem_fp = neurons_bw - 1 (sign) - 5 (int)
        mem_fp = max(1, cfg["neurons_bw"] - 1 - 5)
        mem_fp_dict[ln] = mem_fp

        if "weight" in name or "bias" in name:
            val = param.detach().cpu().numpy()
            scaled = np.round(val * (2**cfg['fp_dec']))
            limit = 2**(cfg['weights_bw']-1)
            int_params[name] = np.clip(scaled, -limit, limit-1).astype(np.int64)
        elif "threshold" in name:
            val = param.item()
            # Threshold phải được scale theo mem_fp của neuron đó
            int_params[name] = int(round(val * (2**mem_fp)))
        elif "beta" in name:
            # Khớp VhdlGenerator.pow2_shift: k = int(abs(log2(1-beta))), clamp
            # khi 1-beta <= 0 (beta >= 1 do QAT) để tránh math domain error.
            value = 1.0 - param.item()
            int_params[name] = 0 if value <= 0 else int(abs(math.log2(value)))

    correct = 0
    total = 0
    first_batch = True

    bw0 = config['layer_0']['neurons_bw']
    bw1 = config['layer_1']['neurons_bw']
    fp_dec0 = config['layer_0']['fp_dec']
    fp_dec1 = config['layer_1']['fp_dec']
    mfp0 = mem_fp_dict['layer_0']
    mfp1 = mem_fp_dict['layer_1']

    # Clipping limits cho membrane (dựa trên bitwidth nguyên bản)
    lim0 = 2**(bw0-1)
    lim1 = 2**(bw1-1)

    with torch.no_grad():
        for data, labels in dataloader:
            batch_size = data.shape[1]
            mem_l0 = np.zeros((batch_size, net_dict['layer_0']['n_neurons']), dtype=np.int64)
            mem_l1 = np.zeros((batch_size, net_dict['layer_1']['n_neurons']), dtype=np.int64)
            spk0 = np.zeros((batch_size, net_dict['layer_0']['n_neurons']), dtype=np.int64)
            mem_l1_sum = np.zeros((batch_size, net_dict['layer_1']['n_neurons']), dtype=np.int64)

            spikes_in = data.cpu().numpy().astype(np.int64)

            for t in range(spikes_in.shape[0]):
                # --- LEAK PHASE ---
                # k == 0 (beta == 1.0) => hardware bỏ qua leak (QuantSNN._hw_forward
                # chỉ leak khi k > 0). Nếu không guard, (mem >> 0) == mem khiến
                # "mem -= mem" xóa sạch membrane mỗi bước -> L1 sụp accuracy.
                k0 = int_params['layers.rlif1.beta']
                k1 = int_params['layers.lif2.beta']
                if k0 > 0:
                    mem_l0 -= (mem_l0 >> k0)
                if k1 > 0:
                    mem_l1 -= (mem_l1 >> k1)

                # --- INPUT & RECURRENT PHASE ---
                # Tính toán input/recurrent (đang ở scale fp_dec)
                cur0 = (spikes_in[t] @ int_params['layers.fc1.weight'].T).astype(np.int64)
                if 'layers.rlif1.recurrent.weight' in int_params:
                    cur0 += (spk0 @ int_params['layers.rlif1.recurrent.weight'].T).astype(np.int64)
                if 'layers.rlif1.recurrent.bias' in int_params:
                    cur0 += int_params['layers.rlif1.recurrent.bias']

                # Shift về scale mem_fp của Layer 0 trước khi cộng vào membrane
                mem_l0 += (cur0 >> (fp_dec0 - mfp0))

                # SATURATE L0
                mem_l0 = np.clip(mem_l0, -lim0, lim0-1)

                # --- FIRE & RESET PHASE ---
                th0 = int_params['layers.rlif1.threshold']
                # Fire khi mem > threshold (khớp QuantSNN._hw_forward và VHDL).
                spk0 = (mem_l0 > th0).astype(np.int64)
                mem_l0 -= spk0 * th0

                # --- LAYER 1 INPUT ---
                cur1 = (spk0 @ int_params['layers.fc2.weight'].T).astype(np.int64)
                if 'layers.fc2.bias' in int_params:
                    cur1 += int_params['layers.fc2.bias']

                # Shift về scale mem_fp của Layer 1
                mem_l1 += (cur1 >> (fp_dec1 - mfp1))

                # SATURATE L1
                mem_l1 = np.clip(mem_l1, -lim1, lim1-1)

                # Accumulate for prediction
                mem_l1_sum += mem_l1

            preds = np.argmax(mem_l1_sum, axis=1)
            correct += np.sum(preds == labels.numpy())
            total += batch_size

    acc = correct / total
    logging.info(f"[>] Bit-Accurate Integer Accuracy: {acc*100:.2f}%")
    return acc

def generate_report(results_list, best_config, acc_float, acc_emu, optimizer, results_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(results_dir, exist_ok=True)

    df = pd.DataFrame(results_list)
    if not df.empty:
        df["accuracy_pct"] = df["accuracy"] * 100
        df.to_csv(os.path.join(results_dir, "all_results.csv"), index=False)
        plt.figure(figsize=(6, 4))
        x_col = "bit_cost" if "bit_cost" in df.columns else range(len(df))
        plt.scatter(x_col, df["accuracy_pct"], alpha=0.5)
        plt.xlabel("Bit Cost (KB)")
        plt.ylabel("Accuracy (%)")
        plt.title("Accuracy vs Memory Trade-off")
        plt.savefig(os.path.join(results_dir, "accuracy_vs_memory.png"))
        plt.close()

    summary = f"Baseline FP32: {acc_float*100:.2f}%\nFinal Integer: {acc_emu*100:.2f}%\nConfig: {json.dumps(best_config, indent=2)}"
    with open(os.path.join(results_dir, "summary.txt"), "w") as f: f.write(summary)

# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = os.path.join(RESULTS_DIR, "run.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                        handlers=[logging.FileHandler(log_path, mode="a"), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger(__name__)

    shd_dl = ShdDL(data_dir=DATA_DIR, num_steps=NUM_STEPS, augment=True)

    # --- TÁCH VALIDATION THEO SPEAKER (speaker-disjoint) --
    # SHD: train và test đến từ những NGƯỜI NÓI (speaker) KHÁC NHAU.
    # Nếu tách 10% MẪU ngẫu nhiên từ train làm val, val sẽ CÙNG speaker với train
    # -> val_acc bị thổi phồng (~97%) vì mô hình học đặc trưng riêng của speaker.
    # Để có metric trung thực (tương đương test set), ta giữ nguyên WHOLE SPEAKERS
    # cho val: chỉ đưa các speaker chưa từng xuất hiện trong train vào val.
    speakers = np.array(shd_dl.train_set.speaker)        # speaker id của từng mẫu train
    unique_speakers = np.unique(speakers)
    rng = np.random.RandomState(42)
    rng.shuffle(unique_speakers)
    total = len(speakers)
    target = int(0.1 * total)                            # ~10% số mẫu làm val
    val_indices = []
    for sp in unique_speakers:
        sp_idx = np.where(speakers == sp)[0].tolist()
        # Chỉ thêm speaker nếu CHƯA đủ target (tránh tràn ngưỡng do mỗi speaker
        # có số mẫu khác nhau). Nếu 1 speaker đã vượt target mà val rỗng thì vẫn thêm.
        if not val_indices or len(val_indices) + len(sp_idx) <= target:
            val_indices.extend(sp_idx)
        else:
            break
    val_set = set(val_indices)
    train_indices = [i for i in range(total) if i not in val_set]
    log.info(f"[Data] Speaker-disjoint split: {len(unique_speakers)} speakers, "
             f"val={len(val_indices)} mẫu ({len(val_indices)*100//total}%), "
             f"train={len(train_indices)} mẫu")

    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler   = SubsetRandomSampler(val_indices)

    train_loader = DataLoader(cast(Dataset, shd_dl.train_set), batch_size=BATCH_SIZE, sampler=train_sampler, collate_fn=collate_shd)
    val_loader   = DataLoader(cast(Dataset, shd_dl.val_set), batch_size=BATCH_SIZE, sampler=val_sampler, collate_fn=collate_shd)
    test_loader  = DataLoader(cast(Dataset, shd_dl.test_set), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_test)

    net_dict: dict = {"n_cycles": NUM_STEPS, "n_inputs": 700}
    for i, l in enumerate(NET_LAYERS): net_dict[f"layer_{i}"] = dict(l)
    snn = NetBuilder(net_dict).build()

    # --- STEP 1: Load/Train Baseline (Maximized) ---
    if os.path.exists(MODEL_PATH):
        log.info(f"[Step 1] Loading existing baseline: {MODEL_PATH}")
        snn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"), strict=False)
    else:
        log.info("[Step 1] Training Optimized Baseline (Targeting >90%)...")
        # CONFIG: Weight Decay giữ ở mức 1e-4 (bảo vệ gradient RNN), không thêm sparsity/L2 penalty
        optimizer = torch.optim.Adam(snn.parameters(), lr=3e-4, weight_decay=1e-4)
        # COSINE SCHEDULER: Giảm dần mượt về 0 trong 100 epoch đầu để tối ưu sự hội tụ
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        trainer = Trainer(snn, readout_type='mem_avg', device=DEVICE, threshold_reg_weight=0.05)

        for e in range(150):
            loss, train_acc = trainer.train_one_epoch(train_loader, e)

            # ĐÁNH GIÁ TRÊN VALIDATION SET CHỨ KHÔNG PHẢI TEST SET
            val_loss, val_acc = trainer.evaluate(val_loader)

            trainer.log(e, loss, val_loss, train_acc, val_acc)
            scheduler.step()

            # LƯU CHECKPOINT KHI VAL LOSS TỐT NHẤT (tránh overfit test set)
            is_best = val_loss < trainer.best_val_loss
            if is_best:
                torch.save(snn.state_dict(), MODEL_PATH)
                log.info(f"[BEST] New Best Baseline (Val Loss): {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

            # EARLY STOPPING: logic chuyển vào Trainer (mode='min', patience=20)
            if trainer.should_stop(val_loss, patience=20):
                log.info(f"[STOP] Early Stopping triggered at epoch {e}. Saving best model.")
                break

    _, acc_float = Trainer(snn, readout_type='mem_avg', device=DEVICE).evaluate(test_loader)
    log.info(f"Baseline FP32 Accuracy: {acc_float*100:.2f}%")

    # --- STEP 2: PTQ Grid Search ---
    config_path = os.path.join(RESULTS_DIR, "stage2_ptq_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f: best_config = json.load(f)
        opt = Optimizer(snn, net_dict, {ln:{"weights_bw":{"min":8,"max":12}} for ln in best_config}, device=DEVICE)
    else:
        log.info("[Step 2] Grid Searching...")
        # FIX: Removed `QuantSNN._MEM_QUANT_ENABLED = False` — sensitivity scan should reflect
        # actual FPGA behavior (membrane quantization enabled) to get realistic accuracy estimates.
        temp_opt = Optimizer(snn, net_dict, {}, device=DEVICE)
        bounds = temp_opt.get_intelligent_search_bounds(temp_opt.sensitivity_scan_v2(val_loader, ref_bw=10), ref_bw=10)
        opt = Optimizer(snn, net_dict, bounds, device=DEVICE)
        opt.optimize(val_loader, max_combos=1024)
        best_config = opt.best_config
        with open(config_path, "w") as f: json.dump(best_config, f, indent=4)
    log.info(f"Best Config: {json.dumps(best_config, indent=2)}")

    # --- STEP 3: Unified QAT (High Fidelity) ---
    final_weights_path = os.path.join(RESULTS_DIR, "final_weights.pt")
    if os.path.exists(final_weights_path):
        log.info("[Step 3] Resuming from existing QAT weights.")
    else:
        log.info("[Step 3] High-Fidelity QAT Training...")
        # Use instance attribute instead of class attribute (BUG 10 fix)
        # Note: QuantSNN now uses mem_quant_enabled instance attribute
        valid_shifts = np.array([1,2,3,4,5,6,7,8])
        valid_decays = 1.0 - 2.0**(-valid_shifts)
        with torch.no_grad():
            for name, param in snn.named_parameters():
                if 'beta' in name or 'alpha' in name:
                    param.fill_(valid_decays[np.abs(valid_decays - param.item()).argmin()])
                    param.requires_grad = False
                if 'threshold' in name: param.requires_grad = False

        opt.state_dict = snn.state_dict(); opt.build_quant_snn(best_config); quant_snn = opt.net
        optimizer_qat = torch.optim.Adam([p for p in quant_snn.parameters() if p.requires_grad], lr=2e-4, weight_decay=1e-6)
        scheduler_qat = torch.optim.lr_scheduler.StepLR(optimizer_qat, step_size=20, gamma=0.5)
        trainer_qat = Trainer(quant_snn, readout_type='mem_avg', optimizer=optimizer_qat, device=DEVICE)

        best_qat = 0
        for e in range(80):
            trainer_qat.train_one_epoch(train_loader, e)
            _, v = trainer_qat.evaluate(val_loader)
            scheduler_qat.step()
            if v > best_qat:
                best_qat = v
                torch.save(quant_snn.state_dict(), final_weights_path)
                # FIX: Update opt.state_dict with QAT weights so build_quant_snn() in Step 4
                # uses the QAT-trained weights, not the original FP32 baseline.
                opt.state_dict = quant_snn.state_dict()
                log.info(f"[QAT] Best: {v*100:.2f}%")
    
    # --- STEP 4: BIT-ACCURATE INTEGER EMULATION ---
    log.info("[Step 4] Baking parameters & Emulation...")
    sd = torch.load(final_weights_path, map_location="cpu")
    with torch.no_grad():
        for n, p in sd.items():
            ln = _layer_key(n)
            if best_config is not None and ln in best_config:
                cfg = best_config[ln]
                mem_fp = max(1, cfg['neurons_bw'] - 1 - 5)
                if "weight" in n or "bias" in n:
                    p.copy_(opt.quantizer.fixed_point(p, cfg['fp_dec'], cfg['weights_bw']))
                elif "threshold" in n:
                    # Threshold PHẢI ở scale mem_fp để khớp emulation và VHDL
                    # (trước đây bake ở fp_dec → lệch điểm fire).
                    p.copy_(opt.quantizer.fixed_point(p, mem_fp, cfg['neurons_bw']))
                elif "beta" in n:
                    # Snap beta về PoT 1-2^-k GIỐNG HỆT VhdlGenerator.pow2_shift
                    # (floor), thay vì argmin(valid_decays) vốn cho kết quả khác.
                    value = 1.0 - p.item()
                    k = 0 if value <= 0 else int(abs(math.log2(value)))
                    p.fill_(1.0 - 2.0 ** (-k))
    # Lưu bản đã bake để lần chạy sau (resume) và các công cụ chẩn đoán
    # (compare_3_paths.py) đọc đúng giá trị phần cứng, không phải beta thô.
    torch.save(sd, final_weights_path)

    # KHÔNG fold bias vào threshold nữa.
    # - VHDL CÓ cổng bias: VhdlGenerator.extract_fb_bias đọc recurrent.bias và
    #   truyền w_rec_bias xuống Layer/hardware, và run_integer_emulation cũng
    #   dùng recurrent.bias. Nên comment "VHDL has no bias port" đã lỗi thời.
    # - fold_bias_into_threshold cũ dùng b.mean() rồi gán vào threshold scalar →
    #   phá hỏng bias riêng của từng neuron (không thể biểu diễn per-neuron
    #   bằng một threshold scalar).
    # Giữ nguyên bias để QuantSNN / emulation / VHDL cùng dùng.

    opt.build_quant_snn(best_config); baked_net = opt.net; baked_net.load_state_dict(sd)

    # Evaluate baked_net (QuantSNN) to verify sd and config
    log.info("Verifying Baked QuantSNN accuracy...")
    _, acc_baked = Trainer(baked_net, readout_type='mem_avg', device=DEVICE).evaluate(test_loader)
    log.info(f"[>] Baked QuantSNN Accuracy: {acc_baked*100:.2f}%")

    # Run Bit-Accurate Emulation
    acc_emu = run_integer_emulation(test_loader, sd, net_dict, best_config)

    # --- STEP 5: VHDL ---
    log.info("[Step 5] Exporting VHDL...")
    write_vhdl(VhdlGenerator(baked_net, best_config).generate(functional=True, interface=True), output_dir=VHDL_OUT_DIR)

    results_to_report = getattr(opt, 'results', [])
    generate_report(results_to_report, best_config, acc_float, acc_emu, opt, RESULTS_DIR)
    log.info(f"Pipeline Complete. Check {RESULTS_DIR}")
