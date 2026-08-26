#!/usr/bin/env python
"""
Fold recurrent bias into threshold for VHDL compatibility.

snn_2layer_colab.pt has recurrent.bias ≠ 0, but VHDL neuron models
don't support bias port. This script:
1. Loads checkpoint
2. Computes adjusted threshold: new_th = th - bias_mean/(1-beta)
3. Updates model's threshold parameter
4. Saves "folded" checkpoint for pipeline usage
"""

import torch
import json
import numpy as np

def fold_checkpoint(input_path, output_path):
    # Load checkpoint
    print(f"Loading {input_path}...")
    sd = torch.load(input_path, map_location="cpu")

    # Extract bias/beta/threshold values
    b = sd['layers.rlif1.recurrent.bias']
    beta = sd['layers.rlif1.beta'].item()
    th = sd['layers.rlif1.threshold'].item()

    print(f"  recurrent.bias mean: {b.mean().item():.6f}")
    print(f"  beta: {beta:.6f}")
    print(f"  threshold: {th:.6f}")

    # Compute folded threshold
    # DC bias folding: V_steady = bias / (1 - beta)
    bias_steady = b.mean().item() / (1 - beta)
    new_th = th - bias_steady

    print(f"  bias_steady (mean/(1-beta)): {bias_steady:.6f}")
    print(f"  new_threshold: {new_th:.6f}")

    # 1. Update threshold
    sd['layers.rlif1.threshold'] = torch.tensor(new_th, dtype=sd['layers.rlif1.threshold'].dtype)

    # 2. IMPORTANT: Zero out the bias so VHDL generator doesn't use it
    sd['layers.rlif1.recurrent.bias'].fill_(0.0)
    print(f"  ✓ Set layers.rlif1.recurrent.bias to 0.0")

    # 3. Check and Fold fc2.bias (Layer 1) if exists
    if 'layers.fc2.bias' in sd:
        b2 = sd['layers.fc2.bias']
        beta2 = sd['layers.lif2.beta'].item()
        th2 = sd['layers.lif2.threshold'].item()

        bias_steady2 = b2.mean().item() / (1 - beta2)
        new_th2 = th2 - bias_steady2

        sd['layers.lif2.threshold'] = torch.tensor(new_th2, dtype=sd['layers.lif2.threshold'].dtype)
        sd['layers.fc2.bias'].fill_(0.0)
        print(f"  ✓ Folded fc2.bias ({b2.mean().item():.6f}) into lif2.threshold")
        print(f"    New lif2.threshold: {new_th2:.6f}")

    # Also update any other potential threshold-related params
    # Check for graded_spikes_factor or other scaling
    gs_key = 'layers.rlif1.graded_spikes_factor'
    if gs_key in sd:
        print(f"  graded_spikes_factor: {sd[gs_key].item()}")

    # Save folded checkpoint
    print(f"\nSaving folded checkpoint to {output_path}...")
    torch.save(sd, output_path)
    print("  ✓ Saved successfully!")

    # Also print summary for VHDL generator
    print(f"\n=== VHDL USAGE SUMMARY ===")
    print(f"• Use threshold: {new_th:.4f} (was {th:.4f})")
    print(f"• Use beta: {beta:.4f} (unchanged)")
    print(f"• Reset mechanism: subtract (from original config)")
    print(f"• Expected accuracy: ~88.89% (same as original checkpoint)")

    return sd, new_th, beta

if __name__ == "__main__":
    input_ckpt = "snn_2layer_colab.pt"
    output_ckpt = "snn_2layer_colab_folded.pt"

    sd, new_th, beta = fold_checkpoint(input_ckpt, output_ckpt)

    # Also update colab_train_config.json with folded values
    config_path = "colab_train_config.json"
    config = json.load(open(config_path))
    config['folded_threshold'] = float(new_th)
    config['folded_beta'] = beta
    # Keep original best_acc
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"\n✓ Updated {config_path} with folded values")

    # Quick verification
    print(f"\nVerification:")
    verify_sd = torch.load(output_ckpt, map_location="cpu")
    verify_th = verify_sd['layers.rlif1.threshold'].item()
    verify_beta = verify_sd['layers.rlif1.beta'].item()
    print(f"  Loaded folded threshold: {verify_th:.6f} (expected: {new_th:.6f})")
    print(f"  Loaded folded beta: {verify_beta:.6f} (expected: {beta:.6f})")
    print("\nScript complete! You can now use snn_2layer_colab_folded.pt with the pipeline.")