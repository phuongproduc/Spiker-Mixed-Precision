---
name: spiker-snn-fpga
description: Workflows and conventions for the Spiker framework (spikerplus) that builds, trains, quantizes Spiking Neural Networks and generates synthesizable VHDL FPGA accelerators. Use when editing or extending anything under spiker/spikerplus (net_builder, trainer, optimizer, vhdl_generator, layers, dataloaders, vhdl/), adding tutorials, or running the SNN->quantize->VHDL pipeline for MNIST/SHD/AudioMNIST.
---

# Spiker: SNN -> quantize -> VHDL FPGA framework

This repo turns a high-level SNN description into a synthesizable VHDL accelerator.
The package lives in `spiker/spikerplus`; `Tutorials/` shows end-to-end usage;
`dse/` holds design-space-exploration notebooks; `results*/` store outputs.

## When to use

Activate this skill when the task touches the Python package in `spiker/spikerplus/`,
the VHDL backend under `spiker/spikerplus/vhdl/`, the notebooks in `Tutorials/`,
or when the user wants to run/understand the build -> train -> optimize -> generate pipeline.

## Core pipeline (4 blocks)

Always keep this order; each block feeds the next.

1. **NetBuilder** (`spiker/spikerplus/net_builder.py`) - turns a Python `net_dict`
   into an snnTorch trainable net. Keys: `n_cycles`, `n_inputs`, then `layer_N` dicts with
   `neuron_model` (`lif`/`rlif`/...), `n_neurons`, `alpha`, `beta`, `threshold`,
   `learn_*` flags, `reset_mechanism` (`subtract`/`zero`/`none`).
   Usage: `snn = NetBuilder(net_dict).build()`.
2. **Trainer** (`spiker/spikerplus/trainer.py`) - `Trainer(net, readout_type=...,
   sparsity/threshold/decay regs, device=...)`. Methods: `train_one_epoch`, `evaluate`,
   `should_stop` (early stop on val_loss), `store` (saves `state_dict`).
   Readouts: `mem`, `mem_max`, `mem_avg`, `mem_softmax`, `spk`, `spk_count`.
3. **Optimizer** (`spiker/spikerplus/optimizer.py`) - fixed-point quantization +
   bitwidth grid search. `Optimizer(snn, net_dict, optim_config).optimize(test_loader)`.
   Contains `Quantizer`, `QuantizedLinear`, `QuantSNN`, `sensitivity_scan[_v2]`,
   `get_intelligent_search_bounds`, `build_quant_snn`, `save_best_config`.
4. **VhdlGenerator** (`spiker/spikerplus/vhdl_generator.py`) -
   `VhdlGenerator(snn, optim_params).generate(interface=...)` returns a `Network`
   (or `FullAccelerator`); `print(net.code())`. Backend lives in `spiker/spikerplus/vhdl/`.

Minimal end-to-end:

```python
import logging, spikerplus
from spikerplus import NetBuilder, Trainer, Optimizer, VhdlGenerator
logging.basicConfig(level=logging.INFO)

snn = NetBuilder(net_dict).build()
Trainer(snn, device="cpu").train(train_loader, test_loader)
opt = Optimizer(snn, net_dict, optim_config)   # optim_config ranges are {min,max}
opt.optimize(test_loader)
vhdl = VhdlGenerator(snn, optim_params).generate(interface=True)  # optim_params are ints
```

## Config dict shapes

- `net_dict`: top-level `n_cycles`, `n_inputs`, plus `layer_0..layer_N` neuron dicts.
- `optim_config` (search ranges): per `layer_X` -> `weights_bw:{min,max}`, `neurons_bw:{min,max}`, `fp_dec:{min,max}`.
- `optim_params` (chosen point): per `layer_X` -> int `weights_bw`, `neurons_bw`, `fp_dec`.

Hardware constraints enforced by `VhdlGenerator._validate_config`: `fp_dec <= weights_bw-1`
and `fp_dec <= neurons_bw-1`; all three must be `int`.

## Conventions and gotchas

- Layer naming is positional and brittle: `NetBuilder` creates `layer_N -> fc(N+1)` and
  `neuron_...N+1`. Both `optimizer._layer_key` and `vhdl_generator._layer_key` map any name to
  `layer_` + (last number - 1). If you rename or reorder layers, keep this mapping consistent.
- Membrane fixed-point scale uses a 5-bit integer headroom:
  `mem_fp = max(1, neurons_bw - 1 - 5)`; thresholds are quantized at `mem_fp`, weights at `fp_dec`,
  and `weight_shift = max(0, fp_dec - mem_fp)`. Preserve this if you touch quantization or VHDL.
- `Trainer` auto-selects CUDA unless `device=` is passed; pass `device="cpu"` in tests/CI.
- Logging is via stdlib `logging`; call `logging.basicConfig(level=logging.INFO)` to see progress.
- Dataloaders (`spiker/spikerplus/dataloaders/`): `MnistDL`, `ShdDL`, `AudioMnistDL` -
  each exposes `.load(...)` returning `(train_loader, test_loader)`. MNIST uses `spikegen.rate`.
- VHDL tests/verification live under `spiker/verification/`; the backend helper
  `fixed_point_array` comes from `spiker/spikerplus/vhdl/utils.py`.
- Install requires `numpy`, `torch`, `snntorch` (`requirements.txt`); `tqdm` is also used by `Trainer`.

## How to work in this repo

- Prefer editing inside `spiker/spikerplus/`; keep the block boundaries (builder/trainer/optimizer/vhdl).
- Match existing style: tab-indented docs in README examples, 4-space code, descriptive names.
- When adding a layer type or neuron option, update `net_builder.py` AND `vhdl_generator.py`
  (extraction helpers) so hardware generation stays in sync.
- The terminal/WSL sandbox is often unavailable; rely on `read_file`/`grep` and, when running,
  keep commands bounded with a timeout.
- Do not commit weights (`*.pt`) or generated VHDL/build artifacts unless explicitly asked.

## Supporting files

See `reference/pipeline.md` in this skill directory for a compact end-to-end example and
the exact dict keys expected at each stage.
