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
# Quantizer – Chuẩn hóa tính toán Native PyTorch tăng tốc độ vượt trội
# ---------------------------------------------------------------------------

class Quantizer:

    def fixed_point(self, value, fp_dec, bitwidth):
        """
        Lượng tử hóa fixed-point tối ưu hóa bằng Vectorization (Tránh CPU-GPU sync overhead)
        """
        scale = 2 ** fp_dec
        lower = -(2 ** (bitwidth - 1))
        upper = (2 ** (bitwidth - 1)) - 1

        if isinstance(value, torch.Tensor):
            # Thực hiện tính toán trực tiếp trên GPU/CPU tensor cực nhanh
            return torch.clamp(torch.round(value * scale), lower, upper) / scale
        elif isinstance(value, np.ndarray):
            return np.clip(np.round(value * scale), lower, upper) / scale
        else:
            scaled = round(value * scale)
            clamped = max(lower, min(upper, scaled))
            return clamped / scale

    def saturated_int(self, value, bitwidth):
        lower = -(2 ** (bitwidth - 1))
        upper = (2 ** (bitwidth - 1)) - 1
        
        if isinstance(value, torch.Tensor):
            return torch.clamp(value.to(torch.int64), lower, upper)
        elif isinstance(value, np.ndarray):
            return np.clip(value.astype(np.int64), lower, upper)
        else:
            return max(lower, min(upper, int(value)))


# ---------------------------------------------------------------------------
# Helper: Ánh xạ tên layer
# ---------------------------------------------------------------------------

def _layer_key(name: str) -> str:
    nums = re.findall(r'\d+', name)
    if not nums:
        raise ValueError(f"Không tìm được chỉ số trong tên: {name!r}")
    return "layer_" + str(int(nums[-1]) - 1)


# ---------------------------------------------------------------------------
# QuantSNN – Khắc phục lỗi logic luồng dữ liệu tuần tự
# ---------------------------------------------------------------------------

class QuantSNN(SNN):
    """
    SNN hỗ trợ mixed-precision hoàn chỉnh, sửa lỗi KeyError và NameError ở forward pass.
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
            layer_input = input_spikes[step]
            prev_layer = None

            for i, layer in enumerate(self.layers):
                idx = str(self.extract_index(layer))

                # Xử lý luồng dữ liệu đầu vào động (Sửa lỗi 'first' và 'prev_layer')
                if i == 0:
                    current_input = layer_input
                else:
                    if "fc" in prev_layer:
                        current_input = cur[prev_layer]
                    else:
                        current_input = self.spk[prev_layer]

                # Thực thi Layer tương ứng
                if "fc" in layer:
                    cur[layer] = self.layers[layer](current_input)
                elif layer == "if"   + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](current_input, self.mem[layer])
                elif layer == "lif"  + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](current_input, self.mem[layer])
                elif layer == "syn"  + idx:
                    self.spk[layer], self.syn[layer], self.mem[layer] = \
                        self.layers[layer](current_input, self.syn[layer], self.mem[layer])
                elif layer == "rif"  + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](current_input, self.spk[layer], self.mem[layer])
                elif layer == "rlif" + idx:
                    self.spk[layer], self.mem[layer] = \
                        self.layers[layer](current_input, self.spk[layer], self.mem[layer])
                elif layer == "rsyn" + idx:
                    self.spk[layer], self.syn[layer], self.mem[layer] = \
                        self.layers[layer](current_input, self.spk[layer], self.syn[layer], self.mem[layer])

                prev_layer = layer
                self.quantize(layer)
                self.record(layer)

        self.stack_rec()

    def quantize(self, layer: str):
        if "fc" in layer:
            return

        key = _layer_key(layer)
        if key not in self.layer_configs:
            return
            
        cfg    = self.layer_configs[key]
        n_bw   = cfg["neurons_bw"]
        fp_dec = cfg["fp_dec"]

        self.mem[layer] = self.quantizer.fixed_point(self.mem[layer], fp_dec, n_bw)

        if "syn" in layer:
            self.syn[layer] = self.quantizer.fixed_point(self.syn[layer], fp_dec, n_bw)


# ---------------------------------------------------------------------------
# Optimizer – Thuật toán Greedy Coordinate Descent chống nghẽn và treo máy
# ---------------------------------------------------------------------------

class Optimizer(Trainer, NetBuilder):
    """
    Sử dụng Greedy Search tối ưu hóa tuần tự từng layer thay cho Brute-force Grid Search.
    Độ phức tạp giảm mạnh giúp hệ thống chạy mượt mà trên các mạng SNN lớn.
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
        self.net            = None  # Khởi tạo instance rỗng để tái sử dụng bộ nhớ

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

        return total / 1000.0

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

    def optimize(self, dataloader, max_bits: float | None = None,
                 sensitivity_low_bw: int | None = None):
        """
        Thuật toán Greedy Coordinate Descent: Khởi tạo ở mức max cấu hình, 
        sau đó tối ưu riêng rẽ từng layer để tìm phương án giảm bit tối ưu nhất.
        """
        layer_names = list(self.optim_config.keys())

        # Thực thi sensitivity_scan để tinh chỉnh không gian tìm kiếm nếu được yêu cầu
        if sensitivity_low_bw is not None:
            sens = self.sensitivity_scan(dataloader, low_bw=sensitivity_low_bw)
            for s in sens:
                if s["sensitive"]:
                    ln = s["layer"]
                    cur = self.optim_config[ln]["neurons_bw"]
                    if max(cur) < 10:
                        ext = list(range(max(cur) + 1, min(max(cur) + 4, 16) + 1))
                        self.optim_config[ln]["neurons_bw"] = sorted(list(set(cur + ext)))

        # 1. Khởi tạo cấu hình ban đầu tại điểm chất lượng cao nhất (Cấu hình Max)
        current_best_config = {}
        for ln in layer_names:
            cfg = self.optim_config[ln]
            current_best_config[ln] = {
                "fp_dec": max(cfg["fp_dec"]),
                "weights_bw": max(cfg["weights_bw"]),
                "neurons_bw": max(cfg["neurons_bw"]),
                "threshold_bw": max(cfg["threshold_bw"])
            }

        headers = []
        for ln in layer_names:
            headers += [f"{ln} fp_dec", f"{ln} w_bw", f"{ln} n_bw", f"{ln} t_bw"]
        headers += ["Loss", "Accuracy", "Bit cost (kbit)"]

        table = []
        self.results = []
        skipped = 0

        # 2. Greedy Loop: Từng bước tối ưu hóa độc lập từng Layer một
        for target_layer in layer_names:
            logging.info(f"Greedy optimizing layer: {target_layer}")
            cfg_range = self.optim_config[target_layer]
            
            # Khởi tạo các tổ hợp riêng cho layer hiện tại
            layer_combos = list(itertools.product(
                cfg_range["fp_dec"], cfg_range["weights_bw"], 
                cfg_range["neurons_bw"], cfg_range["threshold_bw"]
            ))

            layer_best_acc = -1.0
            layer_best_combo = None

            for combo in layer_combos:
                fp, w, n, t = combo
                
                # Copy trạng thái tốt nhất toàn cục hiện tại và thay thế giá trị thử nghiệm của Layer này
                test_configs = {k: v.copy() for k, v in current_best_config.items()}
                test_configs[target_layer] = {
                    "fp_dec": fp, "weights_bw": w, "neurons_bw": n, "threshold_bw": t
                }

                if not self._is_valid_combination(test_configs):
                    skipped += 1
                    continue

                bc = self.bit_cost(test_configs)
                if max_bits is not None and bc > max_bits:
                    skipped += 1
                    continue

                self.build_quant_snn(test_configs)
                loss, acc = self.evaluate(dataloader)

                # Lưu log kết quả
                record = {}
                for ln in layer_names:
                    record[f"{ln}_fp_dec"] = test_configs[ln]["fp_dec"]
                    record[f"{ln}_weights_bw"] = test_configs[ln]["weights_bw"]
                    record[f"{ln}_neurons_bw"] = test_configs[ln]["neurons_bw"]
                    record[f"{ln}_threshold_bw"] = test_configs[ln]["threshold_bw"]
                record["loss"] = float(loss)
                record["accuracy"] = float(acc)
                record["bit_cost"] = bc
                record["_layer_cfg"] = test_configs
                self.results.append(record)

                # Ghi nhận kết quả nội bộ layer tốt nhất
                if acc > layer_best_acc:
                    layer_best_acc = acc
                    layer_best_combo = test_configs[target_layer].copy()

                # Đưa thông tin vào bảng hiển thị
                row = []
                for ln in layer_names:
                    row += [str(test_configs[ln]["fp_dec"]), str(test_configs[ln]["weights_bw"]),
                            str(test_configs[ln]["neurons_bw"]), str(test_configs[ln]["threshold_bw"])]
                row += [f"{loss:.4f}", f"{acc*100:.2f}%", f"{bc:.1f}"]
                table.append(row)

            # Cập nhật cấu hình tốt nhất của layer này vào cấu hình lõi
            if layer_best_combo is not None:
                current_best_config[target_layer] = layer_best_combo

        if not self.results:
            raise RuntimeError("Không có tổ hợp hợp lệ nào được tìm thấy hoặc vượt quá giới hạn budget.")

        # Lọc ra cấu hình tối ưu theo Tolerance tiêu chuẩn
        best_overall_acc = max(r["accuracy"] for r in self.results)
        tol_lower = best_overall_acc - self.ACC_TOLERANCE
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
                candidates[0][1] * 100,
                self.bit_cost(self.best_config),
                self.ACC_TOLERANCE * 100)
        log_best += json.dumps(self.best_config, indent=4)
        logging.info(log_best)

        # Trích xuất Pareto Frontier
        pareto_results = self._find_pareto(self.results)
        self.pareto_configs = [r["_layer_cfg"] for r in pareto_results]

        if self.pareto_configs:
            log_pareto = f"\nPareto-optimal configs ({len(self.pareto_configs)} found):\n"
            for r in pareto_results:
                log_pareto += (
                    f"  acc={r['accuracy']*100:.2f}%  "
                    f"cost={r['bit_cost']:.1f} kbits\n"
                    f"    {json.dumps(r['_layer_cfg'])}\n")
            logging.info(log_pareto)

        return table_str

    def build_quant_snn(self, layer_configs: dict):
        """
        Tối ưu hóa tái sử dụng bộ nhớ đối tượng Graph SNN, tránh Memory Leak và GPU Re-allocation overhead.
        """
        if self.net is None:
            self.net = QuantSNN(self.net_dict, layer_configs)
            self.net.to(self.device)
        else:
            self.net.layer_configs = layer_configs

        quant_sd = {}
        for key, tensor in self.state_dict.items():
            try: 
                ln = _layer_key(key)
            except ValueError: 
                quant_sd[key] = tensor.clone().to(self.device)
                continue

            if ln not in layer_configs: 
                quant_sd[key] = tensor.clone().to(self.device)
                continue
                
            cfg = layer_configs[ln]

            if "weight" in key:
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], cfg["weights_bw"]).to(self.device)
            elif "threshold" in key:
                t_bw = cfg.get("threshold_bw", cfg["neurons_bw"])
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], t_bw).to(self.device)
            else:
                quant_sd[key] = tensor.clone().to(self.device)

        self.net.load_state_dict(quant_sd)

    def save_best_config(self, path: str):
        if self.best_config is None:
            raise RuntimeError("Chưa có best_config. Gọi optimize() trước.")
        with open(path, "w") as f:
            json.dump(self.best_config, f, indent=4)