import re
import logging
import json
import itertools
import torch
import torch.nn as nn
import numpy as np
from tabulate import tabulate

from .net_builder import SNN, NetBuilder
from .trainer import Trainer


# ============================================================================
# Quantizer
# ============================================================================

class Quantizer:
    """
    Fixed-point quantization với round-nearest trước khi saturate.

    Pipeline fixed_point():
        value × 2^fp_dec  →  round  →  to_int  →  saturate  →  / 2^fp_dec

    round-nearest giảm systematic bias so với truncation của bản gốc.
    """

    def fixed_point(self, value, fp_dec, bitwidth):
        """Quantize rồi dequantize. Trả về float cùng shape với value."""
        scaled  = value * (2 ** fp_dec)
        rounded = self._round(scaled)
        integer = self._to_int(rounded)
        clamped = self._saturate(integer, bitwidth)
        return clamped / (2 ** fp_dec)

    def saturated_int(self, value, bitwidth):
        """to_int → saturate → float. Dùng cho neuron / synaptic state."""
        return self._saturate(self._to_int(value), bitwidth).float()

    def quantize_to_int(self, value, fp_dec, bitwidth):
        """
        Lượng tử hóa và trả về tensor int đã bão hòa (không dequantize).
        Dùng cho VHDL generator.
        """
        scaled = value * (2 ** fp_dec)
        rounded = self._round(scaled)
        integer = self._to_int(rounded)
        clamped = self._saturate(integer, bitwidth)
        return clamped  # int tensor

    # ── private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _round(value):
        if isinstance(value, torch.Tensor): return torch.round(value)
        if isinstance(value, np.ndarray):   return np.round(value)
        return round(value)

    @staticmethod
    def _to_int(value):
        if isinstance(value, torch.Tensor): return value.to(torch.int64)
        if isinstance(value, np.ndarray):   return value.astype(np.int64)
        return int(value)

    @staticmethod
    def _saturate(value, bitwidth):
        hi = 2 ** (bitwidth - 1) - 1
        lo = -2 ** (bitwidth - 1)
        if isinstance(value, torch.Tensor):
            v = value.clone()       # tránh modify tensor gốc
            v[v > hi] = hi
            v[v < lo] = lo
            return v.float()
        if isinstance(value, np.ndarray):
            return np.clip(value, lo, hi).astype(float)
        return float(max(lo, min(hi, value)))


# ============================================================================
# Helper
# ============================================================================

def _layer_key(name: str) -> str:
    """
    Map tên internal → key trong net_dict.
    'fc1' / 'lif1' / 'syn1' / 'layers.fc1.weight'  →  'layer_0'
    """
    nums = re.findall(r'\d+', name)
    if not nums:
        raise ValueError(f"Không tìm được chỉ số trong tên: {name!r}")
    return "layer_" + str(int(nums[-1]) - 1)


# ============================================================================
# QuantSNN
# ============================================================================

class QuantSNN(SNN):
    """
    SNN với mixed-precision quantization per-layer.

    layer_configs = {
        "layer_0": {"weights_bw": 6, "neurons_bw": 8, "fp_dec": 4},
        "layer_1": {"weights_bw": 4, "neurons_bw": 6, "fp_dec": 4},
    }
    """

    def __init__(self, net_dict, layer_configs: dict):
        super().__init__(net_dict)
        self.layer_configs = layer_configs
        self.quantizer     = Quantizer()
        # Loại bỏ các layer dropout vì không cần trong inference và gây rối forward
        self.layers = nn.ModuleDict({k: v for k, v in self.layers.items() if "drop" not in k})

    def _get_layer_key(self, layer_name: str) -> str:
        """Ánh xạ tên layer (ví dụ 'lif1') sang 'layer_0' dựa trên thứ tự xuất hiện."""
        neuron_layers = [k for k in self.layers if "fc" not in k and "drop" not in k]
        for idx, name in enumerate(neuron_layers):
            if name == layer_name:
                return f"layer_{idx}"
        raise ValueError(f"Không tìm thấy layer {layer_name} trong QuantSNN")

    def forward(self, input_spikes):
        self.reset()
        cur = {}

        if input_spikes.shape[0] != self.n_cycles:
            logging.warning(
                "Input data have a time dimension different from "
                "the network's number of steps.")

        for step in range(input_spikes.shape[0]):
            first = True
            for layer in self.layers:
                idx = str(self.extract_index(layer))

                if "fc" in layer:
                    if first:
                        cur[layer] = self.layers[layer](input_spikes[step])
                        first = False
                    else:
                        cur[layer] = self.layers[layer](self.spk[prev_layer])

                elif layer == "if"   + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](cur[prev_layer], self.mem[layer])
                elif layer == "lif"  + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](cur[prev_layer], self.mem[layer])
                elif layer == "syn"  + idx:
                    self.spk[layer], self.syn[layer], self.mem[layer] = \
                        self.layers[layer](cur[prev_layer],
                                           self.syn[layer], self.mem[layer])
                elif layer == "rif"  + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](cur[prev_layer],
                                           self.spk[layer], self.mem[layer])
                elif layer == "rlif" + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](cur[prev_layer],
                                           self.spk[layer], self.mem[layer])
                elif layer == "rsyn" + idx:
                    self.spk[layer], self.syn[layer], self.mem[layer] = \
                        self.layers[layer](cur[prev_layer], self.spk[layer],
                                           self.syn[layer], self.mem[layer])

                prev_layer = layer
                self.quantize(layer)
                self.record(layer)

        self.stack_rec()

    def quantize(self, layer: str):
        """Clamp mem (và syn nếu có) theo fp_dec và neurons_bw."""
        if layer not in self.mem:
            return
        if "fc" in layer:
            return
        cfg = self.layer_configs[self._get_layer_key(layer)]
        self.mem[layer] = self.quantizer.fixed_point(
            self.mem[layer], cfg["fp_dec"], cfg["neurons_bw"])
        if "syn" in layer:
            self.syn[layer] = self.quantizer.fixed_point(
                self.syn[layer], cfg["fp_dec"], cfg["neurons_bw"])


# ============================================================================
# Optimizer
# ============================================================================

class Optimizer(Trainer, NetBuilder):
    """
    Mixed-precision grid-search optimizer.

    optim_config format:
    {
        "layer_0": {
            "weights_bw": {"min": 4, "max": 8},
            "neurons_bw": {"min": 6, "max": 10},
            "fp_dec"    : {"min": 3, "max": 5},
        },
        "layer_1": { ... }
    }

    Các tham số (weights_bw, neurons_bw, fp_dec) là bắt buộc.
    Không có threshold_bw trong grid search mặc định để tránh
    bùng nổ tổ hợp (×25 mỗi khi thêm).
    """

    # Tolerance để chọn best config: thay vì max accuracy,
    # chọn config có cost thấp nhất trong vòng ACC_TOLERANCE của best.
    ACC_TOLERANCE = 0.005   # 0.5 percentage points

    # Giá trị mặc định nếu user bỏ qua min/max
    _DEFAULTS = {
        "weights_bw": {"min": 4, "max": 8},
        "neurons_bw": {"min": 4, "max": 10},
        "fp_dec"    : {"min": 2, "max": 4},
    }

    # Giới hạn FPGA (bắt buộc phải nằm trong range này)
    _FPGA_LIMITS = {
        "weights_bw": (2, 32),
        "neurons_bw": (2, 32),
        "fp_dec"    : (1, 31),
    }

    # ── Init ─────────────────────────────────────────────────────────────────

    def __init__(self, net, net_dict, optim_config, readout_type="mem"):
        Trainer.__init__(self, net, readout_type)
        NetBuilder.__init__(self, net_dict)

        self.quantizer  = Quantizer()
        self.state_dict = net.state_dict()
        self.net_dict   = self.parse_config(net_dict)

        self._layer_names = sorted(
            [k for k in net_dict if k not in ("n_inputs", "n_cycles")],
            key=lambda k: int(re.findall(r'\d+', k)[0])
        )
        self._extract_dimensions()
        self.optim_config = self._parse_opt_config(optim_config)

        self.best_config    = None
        self.pareto_configs = []
        self.results        = []

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Internal setup ────────────────────────────────────────────────────────

    def _extract_dimensions(self):
        """Trích xuất n_in, n_out, model cho từng layer từ net_dict."""
        self._layer_info = {}
        prev = self.net_dict["n_inputs"]
        for ln in self._layer_names:
            n_out = self.net_dict[ln]["n_neurons"]
            model = self.net_dict[ln].get("neuron_model", "lif")
            self._layer_info[ln] = {"n_in": prev, "n_out": n_out, "model": model}
            prev = n_out

    def _parse_opt_config(self, optim_config: dict) -> dict:
        """Chuyển range specs {"min": x, "max": y} thành lists giá trị."""
        parsed = {}
        for ln, layer_cfg in optim_config.items():
            if ln not in self._layer_names:
                raise ValueError(
                    f"'{ln}' không có trong net_dict. Hợp lệ: {self._layer_names}")

            parsed[ln] = {}
            for param, rng in layer_cfg.items():
                if param not in self._DEFAULTS:
                    raise ValueError(
                        f"Tham số '{param}' không hợp lệ. Chấp nhận: {set(self._DEFAULTS)}")
                lo = rng.get("min", self._DEFAULTS[param]["min"])
                hi = rng.get("max", self._DEFAULTS[param]["max"])
                if not (isinstance(lo, int) and isinstance(hi, int)):
                    raise TypeError(f"{ln}.{param}: min/max phải là int")
                if lo > hi:
                    raise ValueError(f"{ln}.{param}: min={lo} > max={hi}")

                # Kiểm tra giới hạn FPGA
                lim = self._FPGA_LIMITS[param]
                if lo < lim[0] or hi > lim[1]:
                    raise ValueError(
                        f"{ln}.{param}: [{lo},{hi}] vượt giới hạn FPGA [{lim[0]},{lim[1]}]")

                parsed[ln][param] = list(range(lo, hi + 1))

            # Điền default cho param còn thiếu
            for param in self._DEFAULTS:
                if param not in parsed[ln]:
                    d = self._DEFAULTS[param]
                    parsed[ln][param] = list(range(d["min"], d["max"] + 1))

        # Log summary
        summary = {ln: {p: f"[{v[0]}..{v[-1]}]" for p, v in cfg.items()}
                   for ln, cfg in parsed.items()}
        n_combos = 1
        for cfg in parsed.values():
            for v in cfg.values():
                n_combos *= len(v)
        logging.info(f"Optimizer khởi tạo:\n{json.dumps(summary, indent=4)}")
        logging.info(f"Tổng tổ hợp tối đa: {n_combos:,} (trước khi lọc validity)")
        return parsed

    def _is_valid(self, layer_configs: dict) -> bool:
        """
        fp_dec ≤ min(weights_bw, neurons_bw) - 1.

        Đảm bảo ít nhất 1 bit cho sign. Constraint bw-1 (không phải bw-2)
        vì Spiker+ accumulator xử lý được weight trong [-1, 1).
        """
        for cfg in layer_configs.values():
            fp = cfg["fp_dec"]
            if fp > cfg["weights_bw"] - 1: return False
            if fp > cfg["neurons_bw"]  - 1: return False
        return True

    # ── Cost model ────────────────────────────────────────────────────────────

    def bit_cost(self, layer_configs: dict, mode: str = "baseline") -> float:
        """
        Ước tính bộ nhớ tham số.
        mode="baseline" : weights + membrane state + synaptic state (nếu có)
        mode="full"     : + threshold
        Returns: kbits (float)
        """
        total = 0
        for ln, cfg in layer_configs.items():
            info = self._layer_info[ln]
            n_in, n_out = info["n_in"], info["n_out"]
            total += cfg["weights_bw"] * n_in * n_out          # weight memory
            total += cfg["neurons_bw"] * n_out                  # membrane state
            # Synaptic state cho neuron có synapse (syn, rsyn)
            if "syn" in info["model"]:
                total += cfg["neurons_bw"] * n_out
            if mode == "full":
                total += cfg.get("threshold_bw", cfg["neurons_bw"]) * n_out
        return total / 1000.0   # kbits

    def bram_count(self, layer_configs: dict) -> int:
        """Ước tính số BRAM 36Kb cần cho weights (Xilinx BRAM = 36,864 bits)."""
        total = 0
        for ln, cfg in layer_configs.items():
            info = self._layer_info[ln]
            bits = cfg["weights_bw"] * info["n_in"] * info["n_out"]
            total += (bits + 36863) // 36864
        return total

    # ── Sensitivity scan ─────────────────────────────────────────────────────

    def sensitivity_scan(self, dataloader, ref_bw: int = 8, low_bw: int = 4) -> list:
        """
        Pre-scan: giữ tất cả layers ở ref_bw, lần lượt hạ từng layer
        xuống low_bw và đo accuracy loss.

        Hữu ích để biết layer nào cần ưu tiên giữ precision cao.

        Returns
        -------
        list of {"layer", "acc_loss_pp", "sensitive"}
        sensitive = True nếu accuracy giảm > 1.0pp khi hạ xuống low_bw.
        """
        logging.info(f"\n=== Sensitivity scan (ref={ref_bw}-bit, low={low_bw}-bit) ===")

        # Reference: tất cả layers ở ref_bw
        ref_cfg = {ln: {"fp_dec": min(ref_bw - 1, 4),
                        "weights_bw": ref_bw, "neurons_bw": ref_bw}
                   for ln in self._layer_names}
        self.build_quant_snn(ref_cfg)
        _, ref_acc = self.evaluate(dataloader)
        logging.info(f"  Reference (all {ref_bw}-bit): {ref_acc*100:.2f}%")

        results = []
        for target_ln in self._layer_names:
            test_cfg = {}
            for ln in self._layer_names:
                bw = low_bw if ln == target_ln else ref_bw
                test_cfg[ln] = {"fp_dec": min(bw - 1, 4),
                                "weights_bw": bw, "neurons_bw": bw}
            self.build_quant_snn(test_cfg)
            _, acc = self.evaluate(dataloader)
            loss_pp   = (ref_acc - acc) * 100
            sensitive = loss_pp > 1.0
            results.append({
                "layer"       : target_ln,
                "acc_loss_pp" : round(loss_pp, 3),
                "sensitive"   : sensitive,
            })
            logging.info(
                f"  {target_ln} @ {low_bw}-bit: {acc*100:.2f}%  "
                f"Δ={loss_pp:+.2f}pp  {'⚠ sensitive' if sensitive else '✓ stable'}")

        n_sensitive = sum(1 for r in results if r["sensitive"])
        logging.info(f"  → {n_sensitive}/{len(results)} layers sensitive\n")
        return results

    # ── Grid search ───────────────────────────────────────────────────────────

    def optimize(self, dataloader, max_bits: float | None = None) -> str:
        """
        Grid search mixed-precision per-layer.

        Parameters
        ----------
        dataloader : DataLoader
        max_bits   : float | None
            Budget kbits tối đa. Nếu None, không lọc theo budget.
            Ví dụ: max_bits=500 → chỉ evaluate config ≤ 500 kbits.

        After call:
            self.best_config    → config tốt nhất (lowest cost trong ACC_TOLERANCE)
            self.pareto_configs → list config trên Pareto frontier
            self.results        → list dicts với đầy đủ thông tin mỗi combo
        """
        layer_names = list(self.optim_config.keys())

        # Combos per layer: (fp_dec, weights_bw, neurons_bw)
        per_layer_combos = [
            list(itertools.product(
                self.optim_config[ln]["fp_dec"],
                self.optim_config[ln]["weights_bw"],
                self.optim_config[ln]["neurons_bw"],
            ))
            for ln in layer_names
        ]

        # Table headers
        headers = []
        for ln in layer_names:
            headers += [f"{ln} fp", f"{ln} w_bw", f"{ln} n_bw"]
        headers += ["Loss", "Acc (%)", "Cost (kbits)"]

        # Reset state
        self.results     = []
        self.best_config = None
        best_acc         = -1.0
        skipped          = 0
        table            = []

        for combo in itertools.product(*per_layer_combos):

            # Unpack combo → layer_configs dict
            layer_configs = {
                ln: {"fp_dec": fp, "weights_bw": w, "neurons_bw": n}
                for ln, (fp, w, n) in zip(layer_names, combo)
            }

            # Filter 1: validity (fp_dec constraint)
            if not self._is_valid(layer_configs):
                skipped += 1
                continue

            # Filter 2: budget (kbits)
            cost = self.bit_cost(layer_configs, mode="baseline")
            if max_bits is not None and cost > max_bits:
                skipped += 1
                continue

            # Evaluate
            try:
                self.build_quant_snn(layer_configs)
                loss, acc = self.evaluate(dataloader)
            except Exception as e:
                logging.warning(f"Bỏ qua cấu hình {layer_configs} do lỗi: {e}")
                skipped += 1
                continue

            # Store record (gộp _layer_cfg để _find_pareto dùng)
            record = {}
            for ln, (fp, w, n) in zip(layer_names, combo):
                record[f"{ln}_fp_dec"]     = fp
                record[f"{ln}_weights_bw"] = w
                record[f"{ln}_neurons_bw"] = n
            record["loss"]       = float(loss)
            record["accuracy"]   = float(acc)
            record["bit_cost"]   = float(cost)   # kbits
            record["_layer_cfg"] = layer_configs
            self.results.append(record)

            if acc > best_acc:
                best_acc = acc

            row = [str(fp) for ln, (fp, w, n) in zip(layer_names, combo)
                   for val in (fp, w, n)]
            row = []
            for ln, (fp, w, n) in zip(layer_names, combo):
                row += [str(fp), str(w), str(n)]
            row += [f"{loss:.4f}", f"{acc*100:.2f}", f"{cost:.1f}"]
            table.append(row)

        if not self.results:
            raise RuntimeError(
                "Không có tổ hợp hợp lệ nào. Kiểm tra lại optim_config và max_bits.")

        # ── Chọn best: lowest cost trong tolerance của best_acc ───────────────
        tol_lower  = best_acc - self.ACC_TOLERANCE
        candidates = sorted(
            [r for r in self.results if r["accuracy"] >= tol_lower],
            key=lambda r: r["bit_cost"]
        )
        self.best_config = candidates[0]["_layer_cfg"]

        # ── Pareto frontier ───────────────────────────────────────────────────
        self.pareto_configs = [r["_layer_cfg"] for r in self._find_pareto(self.results)]

        # ── Log ───────────────────────────────────────────────────────────────
        table_str = "\n" + tabulate(table, headers=headers, tablefmt="grid")
        logging.info(table_str)

        budget_str = f", budget ≤ {max_bits:.1f} kbits" if max_bits else ""
        logging.info(
            f"\nKết quả: {len(self.results)} evaluated, {skipped} skipped{budget_str}."
            f"\nBest accuracy: {best_acc*100:.2f}%"
            f"\nBest config (acc={candidates[0]['accuracy']*100:.2f}%, "
            f"cost={candidates[0]['bit_cost']:.1f} kbits, "
            f"tolerance={self.ACC_TOLERANCE*100:.1f}pp):\n"
            + json.dumps(self.best_config, indent=4)
        )

        if len(self.pareto_configs) > 0:
            pareto_str = f"\nPareto-optimal ({len(self.pareto_configs)} configs):\n"
            for r in self._find_pareto(self.results)[:5]:
                pareto_str += (f"  acc={r['accuracy']*100:.2f}%  "
                               f"cost={r['bit_cost']:.1f} kbits\n")
            logging.info(pareto_str)

        return table_str

    # ── Build + save ──────────────────────────────────────────────────────────

    def _log_weight_preview(self, limit: int = 3):
        """Log một vài giá trị trọng số sau lượng tử hóa để kiểm tra phân bố."""
        for key, tensor in self.net.state_dict().items():
            if "weight" not in key or tensor.ndim < 2:
                continue
            preview = tensor.detach().cpu()[:min(5, tensor.shape[0]), :min(5, tensor.shape[1])]
            logging.info(f"  {key} sample (shape={tuple(tensor.shape)}):\n{preview}")
            limit -= 1
            if limit <= 0:
                break

    def build_quant_snn(self, layer_configs: dict):
        """Quantize state_dict rồi load vào QuantSNN mới."""
        self.net = QuantSNN(self.net_dict, layer_configs)
        quant_sd = {k: v.clone() for k, v in self.state_dict.items()}

        for key, tensor in quant_sd.items():
            try:
                ln = _layer_key(key)
            except ValueError:
                continue
            if ln not in layer_configs:
                continue

            cfg = layer_configs[ln]
            if "weight" in key:
                quant_sd[key] = self.quantizer.fixed_point(
                    tensor, cfg["fp_dec"], cfg["weights_bw"])
            elif "threshold" in key:
                t_bw = cfg.get("threshold_bw", cfg["neurons_bw"])
                quant_sd[key] = self.quantizer.fixed_point(
                    tensor, cfg["fp_dec"], t_bw)

        self.net.load_state_dict(quant_sd)
        self.net.to(self.device)
        logging.info(f"QuantSNN built:\n{json.dumps(layer_configs, indent=4)}")
        self._log_weight_preview()

    def save_best_config(self, path: str):
        """Lưu best_config ra JSON để dùng cho VhdlGenerator."""
        if self.best_config is None:
            raise RuntimeError("Chưa có best_config. Gọi optimize() trước.")
        # Loại bỏ internal keys trước khi lưu
        clean = {
            ln: {k: v for k, v in cfg.items() if not k.startswith("_")}
            for ln, cfg in self.best_config.items()
        }
        with open(path, "w") as f:
            json.dump(clean, f, indent=4)
        logging.info(f"Best config saved → {path}")

    # ── Pareto helper ─────────────────────────────────────────────────────────

    def _find_pareto(self, results: list) -> list:
        """
        Tìm Pareto-optimal configs: maximize accuracy, minimize bit_cost.
        A dominates B nếu A tốt hơn hoặc bằng cả 2 mặt, và tốt hơn ≥ 1 mặt.
        Trả về list dicts sorted by bit_cost ascending.
        """
        n = len(results)
        if n == 0:
            return []

        is_pareto = [True] * n
        for i in range(n):
            if not is_pareto[i]:
                continue
            for j in range(n):
                if i == j:
                    continue
                if (results[j]["accuracy"] >= results[i]["accuracy"] and
                    results[j]["bit_cost"]  <= results[i]["bit_cost"]  and
                    (results[j]["accuracy"] > results[i]["accuracy"] or
                     results[j]["bit_cost"] < results[i]["bit_cost"])):
                    is_pareto[i] = False
                    break

        return sorted(
            [results[i] for i in range(n) if is_pareto[i]],
            key=lambda r: r["bit_cost"]
        )