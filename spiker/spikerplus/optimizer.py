import re
import logging
import json
import itertools
import torch
from tabulate import tabulate
import numpy as np

from .net_builder import SNN, NetBuilder
from .trainer import Trainer


# ---------------------------------------------------------------------------
# Quantizer – fixed-point quantization with round-nearest before saturation
# ---------------------------------------------------------------------------

class Quantizer:

    @staticmethod
    def _round(value):
        """Round to nearest integer. Handles torch, numpy, scalars."""
        if isinstance(value, torch.Tensor):
            return torch.round(value)
        elif isinstance(value, np.ndarray):
            return np.round(value)
        return round(value)

    def fixed_point(self, value, fp_dec, bitwidth):
        """
        Lượng tử hóa fixed-point:
            1. scale = value × 2^fp_dec
            2. round → nearest integer
            3. saturate vào range signed [−2^{bw-1}, 2^{bw-1}−1]
            4. descale = saturated / 2^fp_dec
        """
        scaled = value * (2**fp_dec)
        rounded = self._round(scaled)                       # round-nearest
        integer = self.to_int(rounded)                      # → native int
        integer = self.saturate(integer, bitwidth)           # clamp in int domain
        return integer / (2**fp_dec)                         # true division → float

    def saturated_int(self, value, bitwidth):
        return self.saturate(self.to_int(value), bitwidth)

    def saturate(self, value, bitwidth):
        upper = 2**(bitwidth - 1) - 1
        lower = -2**(bitwidth - 1)
        if type(value).__module__ == np.__name__ or \
                type(value).__module__ == torch.__name__:
            res = value.clone() if torch.is_tensor(value) else value.copy()
            res[res > upper] = upper
            res[res < lower] = lower
            return res
        else:
            if value > upper:
                value = upper
            elif value < lower:
                value = lower
            return value

    def to_int(self, value):
        if type(value).__module__ == np.__name__:
            return value.astype(np.int64)
        elif type(value).__module__ == torch.__name__:
            return value.to(torch.int64)
        else:
            return int(value)


# ---------------------------------------------------------------------------
# Helper: map tên layer trong self.layers / state_dict  →  key trong net_dict
# ---------------------------------------------------------------------------

def _layer_key(name: str) -> str:
    """Trả về 'layer_N' từ tên như 'fc1', 'lif2', 'layers.fc1.weight', ..."""
    nums = re.findall(r'\d+', name)
    if not nums:
        raise ValueError(f"Không tìm được chỉ số trong tên: {name!r}")
    return "layer_" + str(int(nums[-1]) - 1)


# ---------------------------------------------------------------------------
# QuantSNN – forward pass có quantize per-layer
# ---------------------------------------------------------------------------

class QuantSNN(SNN):
    """
    SNN có lượng tử hóa mixed-precision: mỗi layer có
    neurons_bw riêng (lưu trong layer_configs).
    """

    def __init__(self, net_dict, layer_configs: dict):
        super().__init__(net_dict)
        self.layer_configs = layer_configs
        self.quantizer     = Quantizer()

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
        """ĐÃ SỬA: Ép mem/syn tuân thủ cấu trúc tỷ lệ fixed_point phân số (Đồng bộ FPGA)"""
        if "fc" in layer:
            return

        key      = _layer_key(layer)
        cfg      = self.layer_configs[key]
        n_bw     = cfg["neurons_bw"]
        fp_dec   = cfg["fp_dec"]

        self.mem[layer] = self.quantizer.fixed_point(self.mem[layer], fp_dec, n_bw)

        if "syn" in layer:
            self.syn[layer] = self.quantizer.fixed_point(self.syn[layer], fp_dec, n_bw)


# ---------------------------------------------------------------------------
# Optimizer – grid-search mixed-precision per-layer
# ---------------------------------------------------------------------------

class Optimizer(Trainer, NetBuilder):
    """
    Mixed-precision optimizer: mỗi layer có search range độc lập.
    """

    _DEFAULTS = {
        "weights_bw": {"min": 4, "max": 8},
        "neurons_bw": {"min": 4, "max": 10},
        "fp_dec"    : {"min": 2, "max": 3},
        "threshold_bw": {"min": 4, "max": 10},
    }
    _ALLOWED_PARAMS = set(_DEFAULTS.keys())

    _VALID_RANGES = {
        "fp_dec"    : {"min": 1, "max": 31},
        "weights_bw": {"min": 2, "max": 32},
        "neurons_bw": {"min": 2, "max": 32},
        "threshold_bw": {"min": 2, "max": 32},
    }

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

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

    def _extract_dimensions(self):
        self._n_inputs = self.net_dict["n_inputs"]
        self._layer_info = {}
        prev = self._n_inputs
        for ln in self._layer_names:
            n = self.net_dict[ln]["n_neurons"]
            model = self.net_dict[ln].get("neuron_model", "lif")
            self._layer_info[ln] = {"n_in": prev, "n_out": n, "model": model}
            prev = n

    def _parse_opt_config(self, optim_config: dict) -> dict:
        parsed = {}
        for layer_name, layer_cfg in optim_config.items():
            if layer_name not in self._layer_names:
                raise ValueError(f"'{layer_name}' không có trong net_dict.")

            parsed[layer_name] = {}
            for param, range_spec in layer_cfg.items():
                if param not in self._ALLOWED_PARAMS:
                    raise ValueError(f"Tham số không hợp lệ '{param}'.")

                lo = range_spec.get("min", self._DEFAULTS[param]["min"])
                hi = range_spec.get("max", self._DEFAULTS[param]["max"])

                if not (isinstance(lo, int) and isinstance(hi, int)):
                    raise ValueError("min/max phải là số nguyên")
                if lo > hi:
                    raise ValueError(f"{layer_name}.{param}: min ({lo}) > max ({hi})")

                self._validate_param_range(layer_name, param, lo, hi)
                parsed[layer_name][param] = list(range(lo, hi + 1))

            # ĐÃ SỬA: Nếu user không truyền threshold_bw, lấy dải cấu hình của neurons_bw làm mặc định để tránh lỗi KeyError
            if "threshold_bw" not in parsed[layer_name]:
                if "neurons_bw" in parsed[layer_name]:
                    parsed[layer_name]["threshold_bw"] = parsed[layer_name]["neurons_bw"].copy()
                else:
                    lo = self._DEFAULTS["threshold_bw"]["min"]
                    hi = self._DEFAULTS["threshold_bw"]["max"]
                    parsed[layer_name]["threshold_bw"] = list(range(lo, hi + 1))

            BASE_PARAMS = {"fp_dec", "weights_bw", "neurons_bw"}
            for param in BASE_PARAMS:
                if param not in parsed[layer_name]:
                    lo = self._DEFAULTS[param]["min"]
                    hi = self._DEFAULTS[param]["max"]
                    self._validate_param_range(layer_name, param, lo, hi)
                    parsed[layer_name][param] = list(range(lo, hi + 1))

        return parsed

    def _validate_param_range(self, layer_name, param, lo, hi):
        bounds = self._VALID_RANGES.get(param)
        if bounds is not None:
            if lo < bounds["min"] or hi > bounds["max"]:
                raise ValueError(f"{layer_name}.{param}: [{lo}, {hi}] vượt giới hạn.")

    def _is_valid_combination(self, layer_configs: dict) -> bool:
        for ln, cfg in layer_configs.items():
            fp = cfg["fp_dec"]
            for param in ("weights_bw", "neurons_bw"):
                bw = cfg[param]
                if fp > bw - 1:
                    return False
            t_bw = cfg.get("threshold_bw")
            if t_bw is not None and fp > t_bw - 1:
                return False
        return True

    def bit_cost(self, layer_configs: dict, mode: str = "full") -> float:
        total = 0
        for ln, cfg in layer_configs.items():
            info = self._layer_info[ln]
            n_in, n_out = info["n_in"], info["n_out"]
            w_bw = cfg["weights_bw"]
            n_bw = cfg["neurons_bw"]
            t_bw = cfg.get("threshold_bw", n_bw)

            total += w_bw * n_in * n_out
            total += n_bw * n_out

            if mode == "full":
                if info["model"] == "syn":
                    total += n_bw * n_out
                total += t_bw

        return total / 1000.0   # kbits

    def bram_count(self, layer_configs: dict) -> int:
        total_bram = 0
        for ln, cfg in layer_configs.items():
            info = self._layer_info[ln]
            n_in, n_out = info["n_in"], info["n_out"]
            w_bw = cfg["weights_bw"]
            bits = w_bw * n_in * n_out
            total_bram += (bits + 36864 - 1) // 36864
        return total_bram

    def _find_pareto(self, results):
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
                    results[j]["bit_cost"] <= results[i]["bit_cost"] and
                    (results[j]["accuracy"] > results[i]["accuracy"] or
                     results[j]["bit_cost"] < results[i]["bit_cost"])):
                    is_pareto[i] = False
                    break

        return sorted([results[i] for i in range(n) if is_pareto[i]], key=lambda r: r["bit_cost"])

    ACC_TOLERANCE = 0.005

    def sensitivity_scan(self, dataloader, ref_bw=8, low_bw=4):
        logging.info("\n=== Sensitivity pre-scan ===")
        ref_cfg = {}
        for ln in self._layer_names:
            ref_cfg[ln] = {"fp_dec": 3, "weights_bw": ref_bw,
                           "neurons_bw": ref_bw, "threshold_bw": ref_bw}
        self.build_quant_snn(ref_cfg)
        _, ref_acc = self.evaluate(dataloader)
        logging.info(f"  Reference (all {ref_bw}-bit): acc={ref_acc*100:.2f}%")

        results = []
        for ln in self._layer_names:
            cfg = {}
            for l2 in self._layer_names:
                bw = low_bw if l2 == ln else ref_bw
                cfg[l2] = {"fp_dec": 3, "weights_bw": bw,
                           "neurons_bw": bw, "threshold_bw": bw}
            self.build_quant_snn(cfg)
            _, acc = self.evaluate(dataloader)
            loss_pp = (ref_acc - acc) * 100
            results.append({
                "layer": ln,
                "acc_loss_pp": round(loss_pp, 2),
                "sensitive": loss_pp > 1.0,
            })
            logging.info(f"  {ln} @ {low_bw}-bit: acc={acc*100:.2f}%  "
                         f"(loss={loss_pp:.2f}pp{' ⚠' if loss_pp > 1.0 else ''})")

        return results

    def _build_combo_config(self, combo, layer_names):
        cfg = {}
        for i, ln in enumerate(layer_names):
            fp_dec, w_bw, n_bw, t_bw = combo[i]
            cfg[ln] = {
                "fp_dec"    : fp_dec,
                "weights_bw": w_bw,
                "neurons_bw": n_bw,
                "threshold_bw": t_bw,
            }
        return cfg

    def optimize(self, dataloader, max_bits: float | None = None,
                 sensitivity_low_bw: int | None = None):
        layer_names = list(self.optim_config.keys())

        if sensitivity_low_bw is not None:
            sens = self.sensitivity_scan(dataloader, low_bw=sensitivity_low_bw)
            for s in sens:
                if s["sensitive"]:
                    ln = s["layer"]
                    cur = self.optim_config[ln]["neurons_bw"]
                    if max(cur) < 10:
                        ext = list(range(max(cur) + 1, min(max(cur) + 4, 16) + 1))
                        self.optim_config[ln]["neurons_bw"] = cur + ext

        per_layer_combos = []
        for ln in layer_names:
            cfg = self.optim_config[ln]
            combos = list(itertools.product(
                cfg["fp_dec"], cfg["weights_bw"], cfg["neurons_bw"],
                cfg["threshold_bw"]))
            per_layer_combos.append(combos)

        headers = []
        for ln in layer_names:
            headers += [f"{ln} fp_dec", f"{ln} w_bw", f"{ln} n_bw", f"{ln} t_bw"]
        headers += ["Loss", "Accuracy", "Bit cost (kbit)"]

        table      = []
        best_acc   = -1.0
        self.results = []
        self.best_config = None
        total_combos = 0
        skipped      = 0

        for combo in itertools.product(*per_layer_combos):
            layer_configs = self._build_combo_config(combo, layer_names)

            if not self._is_valid_combination(layer_configs):
                skipped += 1
                continue

            total_combos += 1
            bc = self.bit_cost(layer_configs)

            if max_bits is not None and bc > max_bits:
                skipped += 1
                continue

            self.build_quant_snn(layer_configs)
            loss, acc = self.evaluate(dataloader)

            record = {}
            for i, ln in enumerate(layer_names):
                fp, w, n, t = combo[i]
                record[f"{ln}_fp_dec"]      = fp
                record[f"{ln}_weights_bw"]  = w
                record[f"{ln}_neurons_bw"]  = n
                record[f"{ln}_threshold_bw"] = t
            record["loss"]         = float(loss)
            record["accuracy"]     = float(acc)
            record["bit_cost"]     = bc
            record["_layer_cfg"]   = layer_configs
            self.results.append(record)

            if acc > best_acc:
                best_acc = acc

            row = []
            for i, ln in enumerate(layer_names):
                fp, w, n, t = combo[i]
                row += [str(fp), str(w), str(n), str(t)]
            row += [f"{loss:.4f}", f"{acc*100:.2f}%", f"{bc:.1f}"]
            table.append(row)

        if total_combos == 0:
            raise RuntimeError("Không có tổ hợp hợp lệ nào để đánh giá.")

        tol_lower = best_acc - self.ACC_TOLERANCE
        candidates = [
            (r["_layer_cfg"], r["accuracy"], r["bit_cost"])
            for r in self.results
            if r["accuracy"] >= tol_lower
        ]
        candidates.sort(key=lambda x: x[2])
        self.best_config = candidates[0][0]

        table_str = "\n" + tabulate(table, headers=headers, tablefmt="grid")
        logging.info(table_str)

        log_best = (
            "\nBest config (acc={:.2f}%, cost={:.1f} kbits"
            ", mode=tolerance={:.2f}pp):\n").format(
                best_acc * 100,
                self.bit_cost(self.best_config),
                self.ACC_TOLERANCE * 100)
        log_best += json.dumps(self.best_config, indent=4)

        if len(candidates) > 1:
            log_best += "\n\nCandidates trong tolerance (lowest cost first):\n"
            for cfg, acc, cost in candidates[:5]:
                log_best += f"  acc={acc*100:.2f}%  cost={cost:.1f} kbits\n"
        logging.info(log_best)

        # Pareto frontier
        pareto_results  = self._find_pareto(self.results)
        self.pareto_configs = [r["_layer_cfg"] for r in pareto_results]

        if self.pareto_configs:
            log_pareto = f"\nPareto-optimal configs ({len(self.pareto_configs)} found):\n"
            for r in pareto_results:
                log_pareto += (
                    f"  acc={r['accuracy']*100:.2f}%  "
                    f"cost={r['bit_cost']:.1f} kbits\n"
                    f"    {json.dumps(r['_layer_cfg'])}\n")
            logging.info(log_pareto)

        if max_bits is not None:
            budget_info = f", budget ≤ {max_bits:.1f} kbits"
        else:
            budget_info = ""
        logging.info(f"Tổng hợp: {total_combos} combos evaluated, "
                     f"{skipped} skipped{ budget_info}.\n")

        return table_str

    def build_quant_snn(self, layer_configs: dict):
        self.net = QuantSNN(self.net_dict, layer_configs)
        quant_sd = {k: v.clone() for k, v in self.state_dict.items()}

        for key, tensor in quant_sd.items():
            try: ln = _layer_key(key)
            except ValueError: continue

            if ln not in layer_configs: continue
            cfg = layer_configs[ln]

            if "weight" in key:
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], cfg["weights_bw"])
            elif "threshold" in key:
                t_bw = cfg.get("threshold_bw", cfg["neurons_bw"])
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], t_bw)

        self.net.load_state_dict(quant_sd)
        self.net.to(self.device)

    def save_best_config(self, path: str):
        if self.best_config is None:
            raise RuntimeError("Chưa có best_config. Gọi optimize() trước.")
        with open(path, "w") as f:
            json.dump(self.best_config, f, indent=4)