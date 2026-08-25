"""
standalone_vhdl_generator.py
Generate FPGA VHDL directly from trained checkpoint — NO TRAINING, NO QAT.
Uses the best mixed-precision configuration found in previous grid search.
"""
import sys, os
sys.path.insert(0, '/run/media/fuongtan2909/MYDISK/FPGA_SNN_PROJECT/Spiker-public/spiker')
sys.path.insert(0, '/run/media/fuongtan2909/MYDISK/FPGA_SNN_PROJECT/Spiker-public/Tutorials/6_shd/spiker_mixed')

import torch, logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

from spikerplus.net_builder import NetBuilder
from spikerplus.optimizer import QuantSNN
from spikerplus.vhdl_generator import VhdlGenerator
from spikerplus.vhdl import write_vhdl

# ===== Configuration (Đồng bộ với Stage 6 Final) =====
RESULTS_DIR     = "/run/media/fuongtan2909/MYDISK/FPGA_SNN_PROJECT/Spiker-public/results_2layer"
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "stage6_recovery_final.pt")
CONFIG_PATH     = os.path.join(RESULTS_DIR, "stage6_final_config.json")
OUTPUT_DIR      = "./final_vhdl_spiker_output"

# Tự động load config từ JSON thay vì hardcode
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        BEST_CONFIG = json.load(f)
    print(f"✅ Loaded config from {CONFIG_PATH}")
else:
    # Fallback nếu chưa chạy script training mới
    BEST_CONFIG = {
        'layer_0': {'fp_dec': 7,  'weights_bw': 8,  'neurons_bw': 8},
        'layer_1': {'fp_dec': 9,  'weights_bw': 10, 'neurons_bw': 10}
    }
    print(f"⚠ Warning: Config file not found, using fallback.")

def main():
    print("="*70)
    print("STANDALONE VHDL GENERATOR — FROM STAGE 6 RECOVERY CHECKPOINT")
    print("="*70)

    # Step 1: Load trained network structure
    log.info("[1/4] Building base SNN architecture...")
    builder = NetBuilder(NET_DICT)
    base_snn = builder.build()
    log.info(f"    Architecture: {type(base_snn).__name__}")

    # Step 2: Load trained weights from checkpoint
    log.info("[2/4] Loading trained weights from checkpoint...")
    try:
        ckpt = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
        missing, unexpected = base_snn.load_state_dict(ckpt, strict=False)
        if missing: log.warning(f"    ⚠ Missing keys: {missing[:3]}...")
        if unexpected: log.warning(f"    ⚠ Unexpected keys: {unexpected[:3]}...")
        log.info("    ✅ Weights loaded successfully.")
    except FileNotFoundError:
        log.error(f"    ❌ Checkpoint not found at: {CHECKPOINT_PATH}")
        sys.exit(1)

    # Step 3: Create Quantized Network
    log.info("[3/4] Building quantized network with best_config...")
    qnet = QuantSNN(NET_DICT, BEST_CONFIG, stochastic=False)
    qnet.load_state_dict(base_snn.state_dict())
    log.info("    ✅ Quantized network built.")

    # Step 4: Generate VHDL
    log.info("[4/4] Generating VHDL files...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    gen = VhdlGenerator(qnet, BEST_CONFIG)
    vhdl_net = gen.generate(functional=True, interface=True)

    write_vhdl(vhdl_net, output_dir=OUTPUT_DIR)

    print("\n" + "="*70)
    print(f"🎉 SUCCESS! VHDL FILES GENERATED AT:")
    print(f"   {os.path.abspath(OUTPUT_DIR)}/")
    print("="*70)

if __name__ == '__main__':
    main()
