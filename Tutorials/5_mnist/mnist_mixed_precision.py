"""
mnist_mixed_precision.py
Pipeline: Train SNN → Grid-search mixed-precision per-layer → Sinh VHDL
"""

import os
import sys
import json
import logging
import torch

# ── Import spikerplus ─────────────────────────────────────────────────────────
# Thư mục spiker_mixed/ phải nằm cùng cấp với file này,
# hoặc chỉnh sys.path cho phù hợp với cấu trúc project của bạn.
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
BEST_CFG_PATH = "best_config.json"
VHDL_OUT_DIR  = "SpikerMnist_MixedPrecision"

# True  = range hẹp, chạy nhanh (test)
# False = range đầy đủ (báo cáo)
DEMO_MODE = True

# ============================================================================
# GUARD – bắt buộc khi dùng DataLoader num_workers > 0
# (Python 3.12+ / forkserver trên Linux)
# ============================================================================

if __name__ == '__main__':

    # ── Logging ──────────────────────────────────────────────────────────────
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s  %(message)s",
        datefmt = "%H:%M:%S"
    )
    log = logging.getLogger(__name__)

    # ── Load MNIST ───────────────────────────────────────────────────────────
    log.info("=== Load MNIST ===")
    data_loader = MnistDL(data_dir=DATA_DIR, num_steps=NUM_STEPS)

    # num_workers=0 → chạy trong main process, không spawn worker
    # → tránh hoàn toàn vấn đề forkserver
    train_loader, test_loader = data_loader.load(
        batch_size  = BATCH_SIZE,
        num_workers = 0,        # ← fix chính cho lỗi forkserver
    )

    # Lấy shape từ dữ liệu thực
    sample = next(iter(train_loader))
    n_cycles = sample[0].shape[1]   # timesteps
    n_inputs  = sample[0].shape[2]  # features (28*28 = 784)
    log.info(f"n_cycles={n_cycles}  n_inputs={n_inputs}")

    # ── Cấu hình mạng ────────────────────────────────────────────────────────
    net_dict = {
        "n_cycles" : n_cycles,
        "n_inputs" : n_inputs,

        # Hidden layer – LIF với reset subtract
        "layer_0": {
            "neuron_model"   : "lif",
            "n_neurons"      : 128,
            "beta"           : 0.9375,
            "learn_beta"     : False,
            "threshold"      : 1.,
            "learn_threshold": False,
            "reset_mechanism": "subtract",
        },

        # Readout layer – leaky integrator (không reset)
        "layer_1": {
            "neuron_model"   : "lif",
            "n_neurons"      : 10,
            "beta"           : 0.9375,
            "learn_beta"     : False,
            "threshold"      : 1.,
            "learn_threshold": False,
            "reset_mechanism": "none",
        },
    }

    # ── Build & Train (hoặc load checkpoint) ─────────────────────────────────
    snn = NetBuilder(net_dict).build()

    if os.path.exists(MODEL_PATH):
        log.info(f"=== Load checkpoint: {MODEL_PATH} ===")
        snn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    else:
        log.info(f"=== Train {N_EPOCHS} epochs ===")
        trainer = Trainer(snn)
        trainer.train(train_loader, test_loader, n_epochs=N_EPOCHS)
        torch.save(snn.state_dict(), MODEL_PATH)
        log.info(f"Checkpoint lưu → {MODEL_PATH}")

    # ── Cấu hình grid search per-layer ───────────────────────────────────────
    #
    # Tổng tổ hợp = Π(|range_layer_0|) × Π(|range_layer_1|)
    # DEMO: (5×3×2) × (3×3×2) = 30 × 18 = 540 tổ hợp
    # FULL: (7×7×4) × (5×5×4) ≈ 196 × 100 = 19 600 tổ hợp
    #
    if DEMO_MODE:
        log.info("=== DEMO MODE: range hẹp ===")
        optim_config = {
            "layer_0": {
                "weights_bw": {"min": 4, "max": 8},    # 5 giá trị
                "neurons_bw": {"min": 8, "max": 10},   # 3 giá trị
                "fp_dec"    : {"min": 4, "max": 5},    # 2 giá trị
            },
            "layer_1": {
                "weights_bw": {"min": 4, "max": 6},    # 3 giá trị
                "neurons_bw": {"min": 6, "max": 8},    # 3 giá trị
                "fp_dec"    : {"min": 4, "max": 5},    # 2 giá trị
            },
        }
    else:
        log.info("=== FULL MODE: range đầy đủ ===")
        optim_config = {
            "layer_0": {
                "weights_bw": {"min": 4, "max": 10},
                "neurons_bw": {"min": 4, "max": 10},
                "fp_dec"    : {"min": 3, "max":  6},
            },
            "layer_1": {
                "weights_bw": {"min": 4, "max": 8},
                "neurons_bw": {"min": 4, "max": 8},
                "fp_dec"    : {"min": 3, "max": 6},
            },
        }

    # ── Grid search ──────────────────────────────────────────────────────────
    log.info("=== Grid search mixed-precision ===")
    opt = Optimizer(snn, net_dict, optim_config)
    opt.optimize(test_loader)

    opt.save_best_config(BEST_CFG_PATH)
    log.info(f"Best config:\n{json.dumps(opt.best_config, indent=4)}")

    # ── So sánh uniform vs mixed ──────────────────────────────────────────────
    log.info("=== So sánh baseline vs mixed-precision ===")

    def _make_uniform(best_cfg):
        """Tạo config đồng nhất dùng max bitwidth từ best_config."""
        max_w  = max(v["weights_bw"] for v in best_cfg.values())
        max_n  = max(v["neurons_bw"] for v in best_cfg.values())
        max_fp = max(v["fp_dec"]     for v in best_cfg.values())
        return {ln: {"weights_bw": max_w, "neurons_bw": max_n, "fp_dec": max_fp}
                for ln in best_cfg}

    opt.build_quant_snn(_make_uniform(opt.best_config))
    _, acc_uniform = opt.evaluate(test_loader)

    opt.build_quant_snn(opt.best_config)
    _, acc_mixed = opt.evaluate(test_loader)

    log.info(
        f"\n{'='*50}\n"
        f"  Uniform (max bw) : {acc_uniform*100:.2f}%\n"
        f"  Mixed-precision  : {acc_mixed*100:.2f}%\n"
        f"{'='*50}"
    )

    # ── Sinh VHDL ────────────────────────────────────────────────────────────
    log.info("=== Sinh VHDL ===")
    gen      = VhdlGenerator(opt.net, opt.best_config)
    vhdl_snn = gen.generate(functional=True, interface=True)
    write_vhdl(vhdl_snn, output_dir=VHDL_OUT_DIR)

    log.info(f"VHDL → {VHDL_OUT_DIR}/")
    log.info("=== Hoàn thành ===")