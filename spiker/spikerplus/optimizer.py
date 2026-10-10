import re, logging, json, itertools, math, random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .net_builder import SNN, NetBuilder
from .trainer import Trainer

def round_pow2(x):
    if x <= 0: return 0.0
    return 2.0 ** round(math.log2(x))


class _HwUnsupported(Exception):
    """Raised when the integer (hardware) forward cannot model a neuron type."""

def _layer_key(name: str) -> str:
    """Map tên layer/parameter (vd: 'fc1.weight', 'rlif1.threshold') sang 'layer_X'.

    Quy tắc đặt tên trong NetBuilder: layer_N → fc(N+1) + neuron <model>(N+1).
    Nghĩa là số cuối trong tên luôn = chỉ số layer + 1, nên:
      fc1/rlif1 → layer_0, fc2/lif2 → layer_1, fc3/lif3 → layer_2, ...
      (cả fc, drop, bias lẫn neuron if/lif/syn/rif/rlif/rsyn đều dùng num - 1)
    """
    nums = re.findall(r'\d+', name)
    if not nums:
        raise ValueError(f"Không tìm được chỉ số trong tên: {name!r}")
    return "layer_" + str(int(nums[-1]) - 1)

class Quantizer:
    def __init__(self, stochastic=False):
        self.stochastic = stochastic

    def fixed_point(self, value, fp_dec, bitwidth):
        scaled = value * (2 ** fp_dec)
        if self.stochastic and torch.is_grad_enabled():
            floor_val = torch.floor(scaled)
            prob = scaled - floor_val
            rounded = floor_val + torch.bernoulli(prob)
        else:
            rounded = torch.round(scaled)
        if isinstance(rounded, torch.Tensor):
            integer = rounded.to(torch.int64)
        else:
            integer = rounded.astype(np.int64)
        clamped = self._saturate(integer, bitwidth)
        return clamped / (2 ** fp_dec)

    def quantize_ste(self, value, fp_dec, bitwidth):
        q = self.fixed_point(value, fp_dec, bitwidth)
        return value + (q - value).detach()

    def _saturate(self, value, bitwidth):
        hi = 2 ** (bitwidth - 1) - 1
        lo = -2 ** (bitwidth - 1)
        if isinstance(value, torch.Tensor):
            v = value.clone()
            v[v > hi] = hi
            v[v < lo] = lo
            return v  # Return float as-is
        return np.clip(value, lo, hi).astype(np.int64)  # Return int64 for numpy input


class QuantizedLinear(nn.Module):
    """
    Wraps an nn.Linear to apply STE quantization on every forward pass.

    QUAN TRỌNG: Phải gọi AFTER load_state_dict() để đảm bảo weight/bias
    được clone từ checkpoint, không phải từ initialization ngẫu nhiên.

    Giữ nguyên Parameter registration nên optimizer.param_groups vẫn hoạt động.
    """
    def __init__(self, linear: nn.Linear, quantizer: 'Quantizer', fp_dec: int, weights_bw: int):
        super().__init__()
        self.quantizer = quantizer
        self.fp_dec = fp_dec
        self.weights_bw = weights_bw
        # Clone weight/bias từ Linear input — nhưng CHỈ SAU KHI load_state_dict()
        self.weight = nn.Parameter(linear.weight.data.clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.data.clone())
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        w_q = self.quantizer.quantize_ste(self.weight, self.fp_dec, self.weights_bw)
        b_q = None
        if self.bias is not None:
            b_q = self.quantizer.quantize_ste(self.bias, self.fp_dec, self.weights_bw)
        return F.linear(x, w_q, b_q)






class QuantSNN(SNN):
    # 🔧 ENABLED — Mô phỏng chính xác hành vi của FPGA (mọi trạng thái đều là số nguyên/fixed-point)
    # Changed from class attribute to instance attribute (BUG 10 fix) to avoid cross-instance interference

    def __init__(self, net_dict, layer_configs, stochastic=False):
        super().__init__(net_dict)
        self.layer_configs = layer_configs
        self.quantizer = Quantizer(stochastic=stochastic)
        self.mem_quant_enabled = True  # Instance attribute instead of class attribute
        # Bit-accurate integer-membrane evaluation. When enabled AND the module is
        # in eval mode (not training), forward() runs the exact integer recurrence
        # the FPGA implements (mem shifted leak, max(0,..) weight shift, fire >,
        # threshold at mem_fp). During training we keep the differentiable float
        # path with STE so QAT still works.
        self.hw_exact = True
        # KHÔNG wrap ở đây! Wrap sau khi load_state_dict() trong build_quant_snn

    def _get_layer_key(self, layer_name):
        neuron_layers = [k for k in self.layers if "fc" not in k and "drop" not in k]
        for idx, name in enumerate(neuron_layers):
            if name == layer_name:
                return f"layer_{idx}"
        raise ValueError(f"Layer {layer_name} not found")

    @staticmethod
    def _hw_beta_shift(beta):
        """Shift bit k cho leak, GIỐNG HỆT VhdlGenerator.pow2_shift.

        Hardware leak: mem <- mem - (mem >> k)  <=>  beta_hw = 1 - 2^-k.
        VhdlGenerator.pow2_shift dùng int(abs(log2(1-beta))) (floor), nên
        QuantSNN phải dùng cùng công thức để beta train == beta deploy.
        """
        value = 1.0 - float(beta)
        if value <= 0:
            return 0
        return int(abs(math.log2(value)))

    def snap_beta_to_hardware(self):
        """Ép mọi beta về dạng PoT 1-2^-k mà VHDL thực sự dùng.

        QAT chỉ train weights (beta bị freeze), nên snap beta trong forward là
        an toàn và làm cho leak của QuantSNN khớp phần cứng (sai số còn lại chỉ
        là làm tròn floor <= 1 LSB, thay vì lệch 2^-k do beta float).
        """
        for layer in self.layers:
            if "fc" in layer or "drop" in layer:
                continue
            beta = getattr(self.layers[layer], "beta", None)
            if beta is None:
                continue
            k = self._hw_beta_shift(float(beta))
            with torch.no_grad():
                beta.fill_(1.0 - 2.0 ** (-k))

    @staticmethod
    def _neuron_prefix(layer):
        m = re.match(r'[a-z]+', layer)
        return m.group(0) if m else ""

    @staticmethod
    def _floor_shift(v, s):
        """Arithmetic right shift for signed ints (floor toward -inf), matching
        VHDL `shift_right` and numpy `>>` on negative values."""
        if s <= 0:
            return v
        return torch.div(v, (2 ** s), rounding_mode="floor")

    def _hw_forward(self, input_spikes):
        """Bit-accurate integer-membrane forward, mirroring VHDL / emulation.

        Only used at eval time (no gradients). Raises _HwUnsupported for neuron
        models whose integer semantics are not implemented, so forward() can fall
        back to the (differentiable) float path.
        """
        supported = {"if", "lif", "rif", "rlif"}
        self.reset()
        dev = input_spikes.device
        T, B = input_spikes.shape[0], input_spikes.shape[1]

        cfg_i, mem, spk = {}, {}, {}
        n_cur = None
        for layer in self.layers:
            if "drop" in layer:
                continue
            L = self.layers[layer]
            if "fc" in layer:
                n_cur = int(L.weight.shape[0])
                continue
            pre = self._neuron_prefix(layer)
            if pre not in supported:
                raise _HwUnsupported(pre)
            ln = _layer_key(layer)
            cfg = self.layer_configs[ln]
            fp = cfg["fp_dec"]
            mfp = self._mem_fp_dec(cfg)
            n = n_cur
            th_i = torch.round(L.threshold.detach() * (2 ** mfp)).to(torch.int64).reshape(-1)
            if th_i.numel() == 1:
                th_i = th_i.expand(n)
            cfg_i[layer] = dict(
                fp=fp, mfp=mfp, shift=max(0, fp - mfp), bw=cfg["neurons_bw"],
                th=th_i, k=(self._hw_beta_shift(float(L.beta)) if hasattr(L, "beta") else 0),
                reset=L.reset_mechanism, rec=(pre in ("rif", "rlif")), pre=pre,
            )
            mem[layer] = torch.zeros((B, n), dtype=torch.int64, device=dev)
            spk[layer] = torch.zeros((B, n), dtype=torch.int64, device=dev)

        # Integer weights (already-quantized values; round is a no-op post-bake).
        wq = {}
        for layer in self.layers:
            if "drop" in layer:
                continue
            L = self.layers[layer]
            if "fc" in layer:
                fp = self.layer_configs[_layer_key(layer)]["fp_dec"]
                wq[layer] = torch.round(L.weight.detach() * (2 ** fp)).to(torch.int64)
                if getattr(L, "bias", None) is not None:
                    wq[layer + "\x00b"] = torch.round(L.bias.detach() * (2 ** fp)).to(torch.int64)
            elif cfg_i[layer]["rec"]:
                fp = cfg_i[layer]["fp"]
                wq[layer + "\x00rw"] = torch.round(L.recurrent.weight.detach() * (2 ** fp)).to(torch.int64)
                if getattr(L.recurrent, "bias", None) is not None:
                    wq[layer + "\x00rb"] = torch.round(L.recurrent.bias.detach() * (2 ** fp)).to(torch.int64)

        xi = input_spikes.to(torch.int64)
        prev_layer = None
        for step in range(T):
            first = True
            cur = {}
            for layer in self.layers:
                if "drop" in layer:
                    continue
                if "fc" in layer:
                    src = xi[step] if first else spk[prev_layer]
                    c = src @ wq[layer].t()
                    b = wq.get(layer + "\x00b")
                    if b is not None:
                        c = c + b
                    cur[layer] = c
                    first = False
                else:
                    ci = cfg_i[layer]
                    m = mem[layer]
                    if ci["k"] > 0:
                        m = m - self._floor_shift(m, ci["k"])
                    c = cur[prev_layer]
                    if ci["rec"]:
                        c = c + spk[layer] @ wq[layer + "\x00rw"].t()
                        rb = wq.get(layer + "\x00rb")
                        if rb is not None:
                            c = c + rb
                    m = m + self._floor_shift(c, ci["shift"])
                    lim = 2 ** (ci["bw"] - 1)
                    m = torch.clamp(m, -lim, lim - 1)
                    th = ci["th"]
                    s = (m > th).to(torch.int64)
                    if ci["reset"] == "subtract":
                        m = m - s * th
                    elif ci["reset"] == "zero":
                        m = torch.where(s > 0, torch.zeros_like(m), m)
                    mem[layer] = m
                    spk[layer] = s
                    # Expose float views (real units) so readout/record work.
                    self.mem[layer] = m.to(torch.float32) / (2 ** ci["mfp"])
                    self.spk[layer] = s.to(torch.float32)
                prev_layer = layer
                if "fc" not in layer:
                    self.record(layer)
        self.stack_rec()

    def forward(self, input_spikes):
        if self.hw_exact and not self.training:
            try:
                return self._hw_forward(input_spikes)
            except _HwUnsupported:
                logging.warning(
                    "QuantSNN.hw_exact: integer forward not implemented for this "
                    "neuron model; falling back to float path."
                )
        self.reset()
        self.snap_beta_to_hardware()
        cur = {}
        for step in range(input_spikes.shape[0]):
            first = True
            for layer in self.layers:
                idx = str(self.extract_index(layer))
                if "fc" in layer:
                    ln = _layer_key(layer)
                    cfg = self.layer_configs[ln]
                    weight = self.layers[layer].weight
                    bias = self.layers[layer].bias if hasattr(self.layers[layer], 'bias') and self.layers[layer].bias is not None else None
                    weight_q = self.quantizer.quantize_ste(weight, cfg["fp_dec"], cfg["weights_bw"])
                    bias_q = self.quantizer.quantize_ste(bias, cfg["fp_dec"], cfg["weights_bw"]) if bias is not None else None
                    if first:
                        cur[layer] = F.linear(input_spikes[step], weight_q, bias_q)
                        first = False
                    else:
                        cur[layer] = F.linear(self.spk[prev_layer], weight_q, bias_q)
                elif "drop" in layer:
                    # Use the built-in nn.Dropout layer for consistent behavior
                    cur[layer] = self.layers[layer](cur[prev_layer])
                else:
                    if layer == "if" + idx:
                        self.spk[layer], self.mem[layer] = self.layers[layer](cur[prev_layer], self.mem[layer])
                    elif layer == "lif" + idx:
                        self.spk[layer], self.mem[layer] = self.layers[layer](cur[prev_layer], self.mem[layer])
                    elif layer == "syn" + idx:
                        self.spk[layer], self.syn[layer], self.mem[layer] = self.layers[layer](cur[prev_layer], self.syn[layer], self.mem[layer])
                    elif layer == "rif" + idx:
                        self.spk[layer], self.mem[layer] = self.layers[layer](cur[prev_layer], self.spk[layer], self.mem[layer])
                    elif layer == "rlif" + idx:
                        self.spk[layer], self.mem[layer] = self.layers[layer](cur[prev_layer], self.spk[layer], self.mem[layer])
                    elif layer == "rsyn" + idx:
                        self.spk[layer], self.syn[layer], self.mem[layer] = self.layers[layer](cur[prev_layer], self.spk[layer], self.syn[layer], self.mem[layer])
                    self.quantize(layer)
                prev_layer = layer
                self.record(layer)
        self.stack_rec()

    # Headroom integer bits cho mem/syn-state:
    # Giảm từ 7 xuống 5 để tăng độ phân giải thập phân (fractional bits).
    # Với threshold ~0.7, range +/-16 (5 bits) vẫn cực kỳ an toàn.
    _MEM_INT_BITS = 5

    @classmethod
    def _mem_fp_dec(cls, cfg):
        """fp_dec RIÊNG cho mem/syn-state, đảm bảo range ≥ ±64.

        fp_dec của cfg chỉ áp cho WEIGHT (giá trị nhỏ, cần resolution mịn).
        Mem-state thì ngược lại: giá trị lớn (quan sát tới 43.6) nên ưu tiên
        range. Nếu dùng chung fp_dec cao (vd 7) với neurons_bw=8 → range
        ±1.0 → mem bị clamp → accuracy sụp từ ~89% xuống ~50%.
        """
        return max(1, cfg["neurons_bw"] - 1 - cls._MEM_INT_BITS)

    def quantize(self, layer):
        # 🔧 OPTION A DISABLED — để benchmark chính xác impact của weight PTQ
        # Chỉ tắt trong QAT/training để tránh noise tích lũy qua 200 timestep.
        # Khi deploy VHDL thực tế, hãy quay lại ENABLE và dùng fp_dec phù hợp.
        if not self.mem_quant_enabled:
            return

        if layer not in self.mem or "fc" in layer or "drop" in layer:
            return
        cfg = self.layer_configs[self._get_layer_key(layer)]
        mem_fp = self._mem_fp_dec(cfg)
        q_mem = self.quantizer.fixed_point(self.mem[layer], mem_fp, cfg["neurons_bw"])
        self.mem[layer] = self.mem[layer] + (q_mem - self.mem[layer]).detach()
        if "syn" in layer:
            q_syn = self.quantizer.fixed_point(self.syn[layer], mem_fp, cfg["neurons_bw"])
            self.syn[layer] = self.syn[layer] + (q_syn - self.syn[layer]).detach()


class Optimizer(Trainer, NetBuilder):
    # Giảm xuống 0.1% để ưu tiên các cấu hình có độ chính xác cao nhất
    ACC_TOLERANCE = 0.001
    # fp_dec max mở rộng lên 15 (thay vì 4): với trọng số nhỏ (std~0.02),
    # fp_dec=4 có resolution 1/16=0.0625 → xóa sạch ~90% trọng số.
    # _is_valid() vẫn ép fp_dec ≤ min(weights_bw, neurons_bw) - 1.
    _DEFAULTS = {"weights_bw": {"min":4,"max":16}, "neurons_bw": {"min":4,"max":16}, "fp_dec":{"min":2,"max":15}}
    _FPGA_LIMITS = {"weights_bw":(2,32), "neurons_bw":(2,32), "fp_dec":(1,31)}

    def __init__(self, net, net_dict, optim_config, readout_type="mem", device=None):
        Trainer.__init__(self, net, readout_type, device=device)
        NetBuilder.__init__(self, net_dict)
        self.quantizer = Quantizer()
        self.state_dict = net.state_dict()
        self.net_dict = self.parse_config(net_dict)
        self._layer_names = sorted([k for k in net_dict if k not in ("n_inputs","n_cycles")],
                                   key=lambda k: int(re.findall(r'\d+',k)[0]))
        self._extract_dimensions()
        self.optim_config = self._parse_opt_config(optim_config)
        self.best_config = None
        self.pareto_configs = []
        self.results = []
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _extract_dimensions(self):
        self._layer_info = {}
        prev = self.net_dict["n_inputs"]
        for ln in self._layer_names:
            n_out = self.net_dict[ln]["n_neurons"]
            model = self.net_dict[ln].get("neuron_model","lif")
            self._layer_info[ln] = {"n_in":prev, "n_out":n_out, "model":model}
            prev = n_out

    def _parse_opt_config(self, optim_config):
        parsed = {}
        for ln, layer_cfg in optim_config.items():
            if ln not in self._layer_names:
                raise ValueError(f"{ln} not in net_dict")
            parsed[ln] = {}
            for param, rng in layer_cfg.items():
                # Chỉ xử lý các tham số lượng tử hóa hợp lệ, bỏ qua metadata như 'priority'
                if param not in self._DEFAULTS:
                    continue

                lo = rng.get("min", self._DEFAULTS[param]["min"])
                hi = rng.get("max", self._DEFAULTS[param]["max"])
                if lo > hi:
                    raise ValueError(f"min>max for {ln}.{param}")
                lim = self._FPGA_LIMITS[param]
                if lo < lim[0] or hi > lim[1]:
                    raise ValueError(f"{ln}.{param} out of FPGA range")
                parsed[ln][param] = list(range(lo, hi+1))
            for param in self._DEFAULTS:
                if param not in parsed[ln]:
                    d = self._DEFAULTS[param]
                    parsed[ln][param] = list(range(d["min"], d["max"]+1))
        n_combos = 1
        for cfg in parsed.values():
            for v in cfg.values():
                n_combos *= len(v)
        logging.info(f"Optimizer: {n_combos} combos")
        return parsed

    def _is_valid(self, layer_configs):
        for cfg in layer_configs.values():
            if cfg["fp_dec"] > cfg["weights_bw"] - 1: return False
            if cfg["fp_dec"] > cfg["neurons_bw"] - 1: return False
        return True

    @staticmethod
    def _has_recurrent(model):
        return model in ("rif", "rlif", "rsyn")

    def bit_cost(self, layer_configs, mode="baseline"):
        total = 0
        for ln, cfg in layer_configs.items():
            info = self._layer_info[ln]
            n_in, n_out = info["n_in"], info["n_out"]
            total += cfg["weights_bw"] * n_in * n_out
            # Ma trận recurrent (RLIF/RLIF/RSyn: n_out x n_out) chiếm ROM/BRAM
            if self._has_recurrent(info["model"]):
                total += cfg["weights_bw"] * n_out * n_out
            total += cfg["neurons_bw"] * n_out
            if "syn" in info["model"]:
                total += cfg["neurons_bw"] * n_out
            if mode == "full":
                total += cfg.get("threshold_bw", cfg["neurons_bw"]) * n_out
        return total / 1000.0

    def bram_count(self, layer_configs):
        total = 0
        for ln, cfg in layer_configs.items():
            info = self._layer_info[ln]
            bits = cfg["weights_bw"] * info["n_in"] * info["n_out"]
            if self._has_recurrent(info["model"]):
                bits += cfg["weights_bw"] * info["n_out"] * info["n_out"]
            total += (bits + 36863) // 36864
        return total

    def sensitivity_scan(self, dataloader, ref_bw=8, test_bw_range=None, n_test_layers=None):
        """
        Enhanced sensitivity scan that tests multiple bitwidth values per layer.

        Args:
            dataloader: DataLoader for evaluation
            ref_bw: Reference bitwidth for non-test layers (default: 8)
            test_bw_range: Range of bitwidths to test per layer (default: range(4, ref_bw+1))
            n_test_layers: Number of layers to test simultaneously (None = test one at a time)

        Returns:
            results: List of dicts with sensitivity analysis per layer/config
            layer_importance: Dict mapping layer -> importance score (mean accuracy loss)
        """
        from statistics import mean, stdev

        logging.info(f"Enhanced sensitivity scan: ref={ref_bw}")

        # Default test range: test bitwidths from 4 to ref_bw
        if test_bw_range is None:
            test_bw_range = list(range(4, ref_bw + 1))  # e.g., [4, 5, 6, 7, 8]

        # fp_dec = ref_bw - 1 (độ phân giải tối đa) — KHÔNG cap 4.
        # Cap 4 cũ khiến reference mất ~90% trọng số (trọng số std~0.02)
        ref_cfg = {ln: {"fp_dec": ref_bw - 1, "weights_bw": ref_bw, "neurons_bw": ref_bw}
                   for ln in self._layer_names}
        self.build_quant_snn(ref_cfg)
        _, ref_acc = self.evaluate(dataloader)
        logging.info(f"Reference accuracy (all {ref_bw}-bit): {ref_acc*100:.2f}%")

        # Determine which layers to test
        test_layer_names = self._layer_names
        if n_test_layers is not None and n_test_layers < len(test_layer_names):
            # Test only first n_test_layers
            test_layer_names = test_layer_names[:n_test_layers]
            logging.info(f"Testing {n_test_layers} layers out of {len(self._layer_names)}")

        # Store results: {layer: {bw: accuracy}}
        layer_results = {ln: {} for ln in test_layer_names}

        # Test each layer with each bitwidth
        for target_ln in test_layer_names:
            for bw in test_bw_range:
                test_cfg = {}
                for ln in self._layer_names:
                    if ln == target_ln:
                        test_cfg[ln] = {"fp_dec": bw - 1, "weights_bw": bw, "neurons_bw": bw}
                    else:
                        test_cfg[ln] = {"fp_dec": ref_bw - 1, "weights_bw": ref_bw, "neurons_bw": ref_bw}

                self.build_quant_snn(test_cfg)
                _, acc = self.evaluate(dataloader)
                layer_results[target_ln][bw] = acc

        # Calculate importance scores
        results = []
        layer_importance = {}

        for target_ln in test_layer_names:
            acc_losses = []
            for bw in test_bw_range:
                acc_loss = (ref_acc - layer_results[target_ln][bw]) * 100  # in percent
                acc_losses.append(acc_loss)

            # Mean accuracy loss across tested bitwidths
            mean_loss = mean(acc_losses) if acc_losses else 0
            std_loss = stdev(acc_losses) if len(acc_losses) > 1 else 0

            # Importance score: normalized mean accuracy loss
            importance_score = mean_loss / (ref_acc * 100) if ref_acc != 0 else 0

            # Determine which bitwidth is most critical (causes most accuracy loss)
            critical_bw = min(test_bw_range, key=lambda bw: layer_results[target_ln][bw]) if test_bw_range else ref_bw

            results.append({
                "layer": target_ln,
                "mean_acc_loss_pp": mean_loss,
                "acc_loss_std": std_loss,
                "tested_bitwidths": test_bw_range,
                "accuracies": {str(bw): layer_results[target_ln][bw] * 100 for bw in test_bw_range},
                "critical_bitwidth": critical_bw,
                "importance_score": importance_score,
                "sensitive": mean_loss > 0.5  # threshold: >0.5% accuracy loss is significant
            })

            layer_importance[target_ln] = {
                "importance_score": importance_score,
                "mean_acc_loss_pp": mean_loss,
                "std_acc_loss_pp": std_loss
            }

        # Sort by importance (most sensitive first)
        results.sort(key=lambda x: x["importance_score"], reverse=True)

        logging.info("Sensitivity scan complete.")
        for r in results:
            logging.info(f"  {r['layer']}: mean_loss={r['mean_acc_loss_pp']:.2f}±{r['acc_loss_std']:.2f}%, "
                        f"importance={r['importance_score']:.4f}, critical_bw={r['critical_bitwidth']}bit, "
                        f"sensitive={r['sensitive']}")

        return results, layer_importance

    def sensitivity_scan_v2(self, dataloader, ref_bw=8, test_bw_range=None, n_test_layers=None,
                           include_layer_pairs=False):
        """
        Enhanced v2 sensitivity scan with layer pair analysis and recommendations.

        New features:
        - Layer pair analysis to detect interaction effects
        - Bitwidth recommendations based on sensitivity scores
        - Priority allocation suggestions (CRITICAL/HIGH/MEDIUM/LOW/MINIMAL)
        - Memory impact analysis

        Args:
            dataloader: DataLoader for evaluation
            ref_bw: Reference bitwidth for non-test layers
            test_bw_range: Range of bitwidths to test
            n_test_layers: Number of layers to test
            include_layer_pairs: Whether to test layer combinations

        Returns:
            Dict with layer_results, layer_recommendations, pair_interactions, reference_accuracy, tested_bitwidths
        """
        from statistics import mean, stdev

        logging.info(f"Enhanced v2 sensitivity scan: ref={ref_bw}")

        if test_bw_range is None:
            test_bw_range = list(range(4, ref_bw + 1))

        # fp_dec = ref_bw - 1 (độ phân giải tối đa) — KHÔNG cap 4
        ref_cfg = {ln: {"fp_dec": ref_bw - 1, "weights_bw": ref_bw, "neurons_bw": ref_bw}
                   for ln in self._layer_names}
        self.build_quant_snn(ref_cfg)
        _, ref_acc = self.evaluate(dataloader)
        logging.info(f"Reference accuracy (all {ref_bw}-bit): {ref_acc*100:.2f}%")

        test_layer_names = self._layer_names
        if n_test_layers is not None and n_test_layers < len(test_layer_names):
            test_layer_names = test_layer_names[:n_test_layers]

        # Individual layer analysis
        layer_results = {ln: {} for ln in test_layer_names}

        for target_ln in test_layer_names:
            for bw in test_bw_range:
                test_cfg = {}
                for ln in self._layer_names:
                    if ln == target_ln:
                        test_cfg[ln] = {"fp_dec": bw - 1, "weights_bw": bw, "neurons_bw": bw}
                    else:
                        test_cfg[ln] = {"fp_dec": ref_bw - 1, "weights_bw": ref_bw, "neurons_bw": ref_bw}

                self.build_quant_snn(test_cfg)
                _, acc = self.evaluate(dataloader)
                layer_results[target_ln][bw] = acc

        # Pairwise interaction analysis (if enabled)
        pair_results = {}
        if include_layer_pairs and len(test_layer_names) >= 2:
            for i, ln1 in enumerate(test_layer_names):
                for ln2 in test_layer_names[i+1:]:
                    # Test both layers at low bitwidth simultaneously
                    test_cfg = {}
                    for ln in self._layer_names:
                        if ln == ln1 or ln == ln2:
                            test_cfg[ln] = {"fp_dec": 4, "weights_bw": 5, "neurons_bw": 8}  # fp_dec = bw-1 = 4
                        else:
                            test_cfg[ln] = {"fp_dec": ref_bw - 1, "weights_bw": ref_bw, "neurons_bw": ref_bw}

                    self.build_quant_snn(test_cfg)
                    _, acc = self.evaluate(dataloader)

                    def _acc_at(ln, bw):
                        return layer_results[ln].get(bw, min(layer_results[ln].values()))
                    individual_acc = min(_acc_at(ln1, 4), _acc_at(ln2, 4))  # worst case
                    interaction_loss = (ref_acc - acc) - (ref_acc - individual_acc)

                    pair_key = f"{ln1}+{ln2}"
                    pair_results[pair_key] = {
                        "acc": acc,
                        "interaction_loss": interaction_loss,
                        "is_significant": abs(interaction_loss) > 0.5
                    }

        # Calculate importance scores and recommendations
        results = []
        layer_recommendations = {}

        for target_ln in test_layer_names:
            acc_losses = []
            for bw in test_bw_range:
                acc_loss = (ref_acc - layer_results[target_ln][bw]) * 100
                acc_losses.append(acc_loss)

            mean_loss = mean(acc_losses) if acc_losses else 0
            std_loss = stdev(acc_losses) if len(acc_losses) > 1 else 0
            importance_score = mean_loss / (ref_acc * 100) if ref_acc != 0 else 0

            # Recommend bitwidth based on sensitivity
            if mean_loss > 5.0:
                rec_bitwidth = ref_bw  # Keep full precision
                rec_fp_dec = ref_bw - 1  # resolution tối đa, không cap 4
                priority = "CRITICAL"
            elif mean_loss > 2.0:
                rec_bitwidth = ref_bw - 1
                rec_fp_dec = max(2, ref_bw - 2)
                priority = "HIGH"
            elif mean_loss > 1.0:
                rec_bitwidth = ref_bw - 2
                rec_fp_dec = max(2, ref_bw - 3)
                priority = "MEDIUM"
            elif mean_loss > 0.5:
                rec_bitwidth = max(4, ref_bw - 3)
                rec_fp_dec = max(1, ref_bw - 4)
                priority = "LOW"
            else:
                rec_bitwidth = min(test_bw_range) if test_bw_range else 4
                rec_fp_dec = 1
                priority = "MINIMAL"

            critical_bw = min(test_bw_range, key=lambda bw: layer_results[target_ln][bw]) if test_bw_range else ref_bw

            results.append({
                "layer": target_ln,
                "mean_acc_loss_pp": mean_loss,
                "acc_loss_std": std_loss,
                "tested_bitwidths": test_bw_range,
                "accuracies": {str(bw): layer_results[target_ln][bw] * 100 for bw in test_bw_range},
                "critical_bitwidth": critical_bw,
                "importance_score": importance_score,
                "sensitive": mean_loss > 0.5,
                "recommended_bitwidth": rec_bitwidth,
                "recommended_fp_dec": rec_fp_dec,
                "priority": priority
            })

            layer_recommendations[target_ln] = {
                "recommended_bitwidth": rec_bitwidth,
                "recommended_fp_dec": rec_fp_dec,
                "priority": priority,
                "mean_acc_loss_pp": mean_loss
            }

        # Sort by priority and importance
        priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "MINIMAL": 4}
        results.sort(key=lambda x: (priority_order.get(x["priority"], 5), -x["importance_score"]))

        # Analyze pair interactions
        pair_insights = []
        if include_layer_pairs and pair_results:
            for pk, pr in pair_results.items():
                pair_insights.append({
                    "pair": pk,
                    "individual_losses": [layer_recommendations[pk.split('+')[0]]["mean_acc_loss_pp"],
                                          layer_recommendations[pk.split('+')[1]]["mean_acc_loss_pp"]],
                    "interaction_loss": pr["interaction_loss"],
                    "synergistic": pr["interaction_loss"] > 0.5,  # Worse than expected
                    "less_worse": pr["interaction_loss"] < -0.5  # Better than expected
                })
            # Sort by interaction significance
            pair_insights.sort(key=lambda x: abs(x["interaction_loss"]), reverse=True)

        logging.info("Sensitivity scan v2 complete.")

        return {
            "layer_results": results,
            "layer_recommendations": layer_recommendations,
            "pair_interactions": pair_insights,
            "reference_accuracy": ref_acc,
            "tested_bitwidths": test_bw_range
        }

    def get_intelligent_search_bounds(self, sensitivity_results, ref_bw=8, low_bw=4, threshold=0.5, max_bw=None):
        """
        Generate intelligent search bounds based on sensitivity analysis.

        Uses a smarter algorithm that considers:
        - Layer priority (CRITICAL > HIGH > MEDIUM > LOW > MINIMAL)
        - Importance score magnitude
        - Mean accuracy loss
        - Memory constraints

        Args:
            sensitivity_results: Results from sensitivity_scan_v2 method
            ref_bw: Reference bitwidth (default: 8)
            low_bw: Minimum bitwidth to consider (default: 4)
            threshold: Accuracy loss threshold (in %) to consider a layer important (default: 0.5%)
            max_bw: Upper bound của bitwidth tìm kiếm (mặc định ref_bw + 2).
                    Cho phép CRITICAL layer khám phá bitwidth CAO HƠN ref_bw
                    (trọng số nhỏ std~0.02 cần weights_bw ≥ 10-12 để giữ precision)

        Returns:
            bounds: Dict mapping layer -> {weights_bw, neurons_bw, fp_dec} ranges with priority
        """
        if max_bw is None:
            max_bw = ref_bw + 2
        bounds = {}
        priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "MINIMAL": 4}

        # Sort layers by priority
        sorted_layers = sorted(sensitivity_results["layer_recommendations"].items(),
                              key=lambda x: priority_order.get(x[1]["priority"], 5))

        for ln, rec in sorted_layers:
            mean_loss = rec["mean_acc_loss_pp"]
            priority = rec["priority"]

            if mean_loss > threshold:
                # Important layer - allocate good bitwidth
                if priority == "CRITICAL":
                    # Layer nhạy nhất: cho phép khám phá CAO HƠN ref_bw
                    w_bw_range = (ref_bw - 1, max_bw)
                    n_bw_range = (ref_bw - 1, max_bw)
                    f_dec_range = (ref_bw - 2, max_bw - 1)
                elif priority == "HIGH":
                    w_bw_range = (ref_bw - 2, max_bw)
                    n_bw_range = (ref_bw - 2, max_bw)
                    f_dec_range = (ref_bw - 3, max_bw - 1)
                elif priority == "MEDIUM":
                    w_bw_range = (max(low_bw, ref_bw - 3), ref_bw)
                    n_bw_range = (max(low_bw, ref_bw - 3), ref_bw)
                    f_dec_range = (max(1, low_bw - 1), ref_bw - 1)
                else:  # LOW or MINIMAL
                    # Aggressive reduction allowed
                    reduction = min(3, int(mean_loss / 2.0))
                    w_bw_range = (max(low_bw, ref_bw - reduction), ref_bw)
                    n_bw_range = (max(low_bw, ref_bw - reduction), ref_bw)
                    f_dec_range = (max(1, low_bw - 1), ref_bw - 2)
            else:
                # Less important layer
                w_bw_range = (low_bw, ref_bw)
                n_bw_range = (low_bw, ref_bw)
                f_dec_range = (1, ref_bw - 1)

            # Ensure valid ranges và trả về định dạng dict {"min", "max"} để khớp với _parse_opt_config
            bounds[ln] = {
                'weights_bw': {"min": max(low_bw, w_bw_range[0]), "max": min(self._FPGA_LIMITS["weights_bw"][1], w_bw_range[1])},
                'neurons_bw': {"min": max(low_bw, n_bw_range[0]), "max": min(self._FPGA_LIMITS["neurons_bw"][1], n_bw_range[1])},
                'fp_dec':     {"min": max(1, f_dec_range[0]),     "max": min(self._FPGA_LIMITS["fp_dec"][1], f_dec_range[1])},
                "priority": priority,
                "mean_acc_loss_pp": mean_loss
            }

        return bounds

    # Keep original methods for backward compatibility (they now delegate to v2)
    def get_search_bounds_from_sensitivity(self, sensitivity_results, ref_bw=8, low_bw=4, threshold=0.5):
        """Original method - now delegates to improved intelligent version"""
        return self.get_intelligent_search_bounds(sensitivity_results, ref_bw, low_bw, threshold)

    def optimize(self, dataloader, max_bits=None, max_combos=None, seed=0):
        layer_names = list(self.optim_config.keys())
        per_layer_combos = [list(itertools.product(
            self.optim_config[ln]["fp_dec"],
            self.optim_config[ln]["weights_bw"],
            self.optim_config[ln]["neurons_bw"]
        )) for ln in layer_names]
        total = 1
        for c in per_layer_combos:
            total *= len(c)

        all_combos = list(itertools.product(*per_layer_combos))
        # Giới hạn số combo (DEMO_MODE trên CPU): sample ngẫu nhiên có seed cố định
        if max_combos is not None and len(all_combos) > max_combos:
            rng = random.Random(seed)
            all_combos = rng.sample(all_combos, max_combos)
            logging.info(f"Optimize: sample {max_combos}/{total} combos (seed={seed})")
        else:
            logging.info(f"Optimize: {total} combos")

        self.results = []
        self.best_config = None
        best_acc = -1.0
        skipped = 0
        for combo in all_combos:
            layer_configs = {ln: {"fp_dec":fp,"weights_bw":w,"neurons_bw":n}
                             for ln,(fp,w,n) in zip(layer_names,combo)}
            if not self._is_valid(layer_configs):
                skipped += 1; continue
            cost = self.bit_cost(layer_configs, mode="baseline")
            if max_bits is not None and cost > max_bits:
                skipped += 1; continue
            try:
                self.build_quant_snn(layer_configs)
                loss, acc = self.evaluate(dataloader)
            except Exception as e:
                logging.warning(f"Skip config {layer_configs}: {e}")
                skipped += 1; continue
            record = {}
            for ln,(fp,w,n) in zip(layer_names,combo):
                record[f"{ln}_fp_dec"]=fp; record[f"{ln}_weights_bw"]=w; record[f"{ln}_neurons_bw"]=n
            record["loss"]=float(loss); record["accuracy"]=float(acc); record["bit_cost"]=float(cost); record["_layer_cfg"]=layer_configs
            self.results.append(record)
            if acc > best_acc: best_acc = acc
        if not self.results:
            raise RuntimeError("No valid configs")
        tol_lower = best_acc - self.ACC_TOLERANCE
        candidates = sorted([r for r in self.results if r["accuracy"]>=tol_lower], key=lambda r: r["bit_cost"])
        self.best_config = candidates[0]["_layer_cfg"]
        self.pareto_configs = [r["_layer_cfg"] for r in self._find_pareto(self.results)]
        logging.info(f"Best config: {json.dumps(self.best_config, indent=2)}")
        return self.results

    def _find_pareto(self, results):
        n = len(results)
        is_pareto = [True]*n
        for i in range(n):
            for j in range(n):
                if i!=j and results[j]["accuracy"]>=results[i]["accuracy"] and results[j]["bit_cost"]<=results[i]["bit_cost"] and (results[j]["accuracy"]>results[i]["accuracy"] or results[j]["bit_cost"]<results[i]["bit_cost"]):
                    is_pareto[i]=False; break
        return sorted([results[i] for i in range(n) if is_pareto[i]], key=lambda r: r["bit_cost"])

    def build_quant_snn(self, layer_configs):
        # Step 1: Create fresh QuantSNN (NO wrapping yet!)
        self.net = QuantSNN(self.net_dict, layer_configs, stochastic=False)

        # Step 2: Prepare state dict with quantization applied
        quant_sd = {k:v.clone() for k,v in self.state_dict.items()}
        for key, tensor in quant_sd.items():
            try:
                ln = _layer_key(key)
            except ValueError:
                continue
            if ln not in layer_configs:
                continue
            cfg = layer_configs[ln]
            if "weight" in key:
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], cfg["weights_bw"])
            elif "bias" in key:
                # FIX: Quantize bias with same scale as weights to match forward() scaling
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], cfg["weights_bw"])
            elif "threshold" in key:
                t_bw = cfg.get("threshold_bw", cfg["neurons_bw"])
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], t_bw)

        # Step 3: Load state dict into fresh QuantSNN
        self.net.load_state_dict(quant_sd)

        # Step 4: NOW wrap recurrent layers with QuantizedLinear
        # At this point, weights are already loaded from state_dict via load_state_dict
        # So QuantizedLinear.__init__() will clone correct weights!
        self._wrap_recurrent_quantized(self.net, layer_configs)

        self.net.to(self.device)

    def _wrap_recurrent_quantized(self, net: QuantSNN, layer_configs: dict):
        """
        Wrap recurrent Linear modules with QuantizedLinear AFTER state_dict has been loaded.

        This ensures QuantizedLinear clones the CORRECT weights from the loaded checkpoint,
        NOT from random initialization.

        Must be called AFTER net.load_state_dict().
        """
        for name, module in net.layers.items():
            rec = getattr(module, "recurrent", None)
            if rec is not None and isinstance(rec, nn.Linear):
                ln = _layer_key(name)
                cfg = layer_configs[ln]
                module.recurrent = QuantizedLinear(
                    rec, net.quantizer, cfg["fp_dec"], cfg["weights_bw"]
                )

    def save_best_config(self, path):
        clean = {ln:{k:v for k,v in cfg.items() if not k.startswith("_")} for ln,cfg in self.best_config.items()}
        with open(path,"w") as f:
            json.dump(clean,f,indent=4)