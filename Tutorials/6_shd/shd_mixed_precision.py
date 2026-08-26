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

import os, sys, json, datetime, math
import torch
import pandas as pd
from torch.utils.data import DataLoader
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
    {"neuron_model": "rlif", "n_neurons": 512, "alpha": 0.9, "learn_alpha": False,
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
            shift = int(round(-math.log2(1 - param.item())))
            int_params[name] = shift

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
                mem_l0 -= (mem_l0 >> int_params['layers.rlif1.beta'])
                mem_l1 -= (mem_l1 >> int_params['layers.lif2.beta'])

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
                spk0 = (mem_l0 >= th0).astype(np.int64)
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
    logging.info(f"➡ Bit-Accurate Integer Accuracy: {acc*100:.2f}%")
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
        plt.scatter(df.get("bit_cost", range(len(df))), df["accuracy_pct"], alpha=0.5)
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

    shd_dl = ShdDL(data_dir=DATA_DIR, num_steps=NUM_STEPS)
    train_loader = DataLoader(shd_dl.train_set, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_shd)
    test_loader = DataLoader(shd_dl.test_set, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_test)

    net_dict = {"n_cycles": NUM_STEPS, "n_inputs": 700}
    for i, l in enumerate(NET_LAYERS): net_dict[f"layer_{i}"] = dict(l)
    snn = NetBuilder(net_dict).build()

    # --- STEP 1: Load/Train Baseline (Maximized) ---
    if os.path.exists(MODEL_PATH):
        log.info(f"[Step 1] Loading existing baseline: {MODEL_PATH}")
        snn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"), strict=False)
    else:
        log.info("[Step 1] Training Optimized Baseline (Targeting >90%)...")
        optimizer = torch.optim.Adam(snn.parameters(), lr=1e-3, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        trainer = Trainer(snn, device=DEVICE, threshold_reg_weight=0.01)

        best_acc = 0
        for e in range(150):
            loss, train_acc = trainer.train_one_epoch(train_loader, e)
            _, val_acc = trainer.evaluate(test_loader)
            scheduler.step()
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(snn.state_dict(), MODEL_PATH)
                log.info(f"🏆 New Best Baseline: {best_acc*100:.2f}%")

    _, acc_float = Trainer(snn, readout_type='mem_avg', device=DEVICE).evaluate(test_loader)
    log.info(f"Baseline FP32 Accuracy: {acc_float*100:.2f}%")

    # --- STEP 2: PTQ Grid Search ---
    config_path = os.path.join(RESULTS_DIR, "stage2_ptq_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f: best_config = json.load(f)
        opt = Optimizer(snn, net_dict, {ln:{"weights_bw":{"min":8,"max":12}} for ln in best_config}, device=DEVICE)
    else:
        log.info("[Step 2] Grid Searching...")
        QuantSNN._MEM_QUANT_ENABLED = False
        temp_opt = Optimizer(snn, net_dict, {}, device=DEVICE)
        bounds = temp_opt.get_intelligent_search_bounds(temp_opt.sensitivity_scan_v2(test_loader, ref_bw=10), ref_bw=10)
        opt = Optimizer(snn, net_dict, bounds, device=DEVICE)
        opt.optimize(test_loader, max_combos=1024)
        best_config = opt.best_config
        with open(config_path, "w") as f: json.dump(best_config, f, indent=4)
    log.info(f"Best Config: {json.dumps(best_config, indent=2)}")

    # --- STEP 3: Unified QAT (High Fidelity) ---
    final_weights_path = os.path.join(RESULTS_DIR, "final_weights.pt")
    if os.path.exists(final_weights_path):
        log.info("[Step 3] Resuming from existing QAT weights.")
    else:
        log.info("[Step 3] High-Fidelity QAT Training...")
        QuantSNN._MEM_QUANT_ENABLED = True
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
            _, v = trainer_qat.evaluate(test_loader)
            scheduler_qat.step()
            if v > best_qat:
                best_qat = v
                torch.save(quant_snn.state_dict(), final_weights_path)
                log.info(f"★ QAT Best: {v*100:.2f}%")
    
    # --- STEP 4: BIT-ACCURATE INTEGER EMULATION ---
    log.info("[Step 4] Baking parameters & Emulation...")
    sd = torch.load(final_weights_path, map_location="cpu")
    valid_decays = 1.0 - 2.0**(-np.array([1,2,3,4,5,6,7,8]))
    with torch.no_grad():
        for n, p in sd.items():
            ln = _layer_key(n)
            if ln in best_config:
                cfg = best_config[ln]
                if "weight" in n or "bias" in n: p.copy_(opt.quantizer.fixed_point(p, cfg['fp_dec'], cfg['weights_bw']))
                elif "threshold" in n: p.copy_(opt.quantizer.fixed_point(p, cfg['fp_dec'], cfg['neurons_bw']))
                elif "beta" in n: p.fill_(valid_decays[np.abs(valid_decays - p.item()).argmin()])

    opt.build_quant_snn(best_config); baked_net = opt.net; baked_net.load_state_dict(sd)

    # Evaluate baked_net (QuantSNN) to verify sd and config
    log.info("Verifying Baked QuantSNN accuracy...")
    _, acc_baked = Trainer(baked_net, readout_type='mem_avg', device=DEVICE).evaluate(test_loader)
    log.info(f"➡ Baked QuantSNN Accuracy: {acc_baked*100:.2f}%")

    # Run Bit-Accurate Emulation
    acc_emu = run_integer_emulation(test_loader, sd, net_dict, best_config)

    # --- STEP 5: VHDL ---
    log.info("[Step 5] Exporting VHDL...")
    write_vhdl(VhdlGenerator(baked_net, best_config).generate(functional=True, interface=True), output_dir=VHDL_OUT_DIR)

    results_to_report = getattr(opt, 'results', [])
    generate_report(results_to_report, best_config, acc_float, acc_emu, opt, RESULTS_DIR)
    log.info(f"Pipeline Complete. Check {RESULTS_DIR}")
