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
# Quantizer – không thay đổi so với bản gốc
# ---------------------------------------------------------------------------

class Quantizer:

    def fixed_point(self, value, fp_dec, bitwidth):
        quant = value * 2**fp_dec
        return self.saturated_int(quant, bitwidth)

    def saturated_int(self, value, bitwidth):
        return self.saturate(self.to_int(value), bitwidth)

    def saturate(self, value, bitwidth):
        if type(value).__module__ == np.__name__ or \
                type(value).__module__ == torch.__name__:
            value[value >  2**(bitwidth-1)-1] =  2**(bitwidth-1)-1
            value[value < -2**(bitwidth-1)  ] = -2**(bitwidth-1)
            return value.float()
        else:
            if   value >  2**(bitwidth-1)-1: value =  2**(bitwidth-1)-1
            elif value < -2**(bitwidth-1)  : value = -2**(bitwidth-1)
            return float(value)

    def to_int(self, value):
        if   type(value).__module__ == np.__name__:
            return value.astype(int).astype(float)
        elif type(value).__module__ == torch.__name__:
            return value.type(torch.int64).float()
        else:
            return float(int(value))


# ---------------------------------------------------------------------------
# Helper: map tên layer trong self.layers / state_dict  →  key trong net_dict
#
#   net_builder dùng:  idx = extract_index("layer_N") + 1  = N + 1
#   Nên:  fc1 / lif1  →  layer_0
#         fc2 / lif2  →  layer_1
#
#   Công thức ngược:   layer_name = "layer_" + str(numeric_index - 1)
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

    Parameters
    ----------
    net_dict      : dict cấu trúc mạng (không đổi so với gốc)
    layer_configs : dict  {"layer_0": {"neurons_bw": 8, "weights_bw": 6, "fp_dec": 3},
                           "layer_1": {"neurons_bw": 10, ...}, ...}
    """

    def __init__(self, net_dict, layer_configs: dict):
        super().__init__(net_dict)
        self.layer_configs = layer_configs
        self.quantizer     = Quantizer()

    # forward() không thay đổi so với QuantSNN gốc – chỉ gọi quantize(layer)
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
                self.quantize(layer)   # ← per-layer bw
                self.record(layer)

        self.stack_rec()

    def quantize(self, layer: str):
        """Clamp mem (và syn nếu có) theo neurons_bw của layer tương ứng."""
        if "fc" in layer:
            return                          # fc layer không có mem/syn

        key      = _layer_key(layer)        # "layer_N"
        cfg      = self.layer_configs[key]
        n_bw     = cfg["neurons_bw"]

        self.mem[layer] = self.quantizer.saturated_int(self.mem[layer], n_bw)

        if "syn" in layer:
            self.syn[layer] = self.quantizer.saturated_int(self.syn[layer], n_bw)


# ---------------------------------------------------------------------------
# Optimizer – grid-search mixed-precision per-layer
# ---------------------------------------------------------------------------

class Optimizer(Trainer, NetBuilder):
    """
    Mixed-precision optimizer: mỗi layer có search range độc lập.

    optim_config mới (per-layer):
    {
        "layer_0": {
            "weights_bw": {"min": 4, "max": 8},
            "neurons_bw": {"min": 4, "max": 10},
            "fp_dec"    : {"min": 2, "max": 4}
        },
        "layer_1": {
            "weights_bw": {"min": 4, "max": 6},
            "neurons_bw": {"min": 6, "max": 8},
            "fp_dec"    : {"min": 2, "max": 3}
        }
    }
    """

    # Giá trị mặc định nếu user bỏ qua min/max của một tham số
    _DEFAULTS = {
        "weights_bw": {"min": 4, "max": 8},
        "neurons_bw": {"min": 4, "max": 10},
        "fp_dec"    : {"min": 2, "max": 3},
    }
    _ALLOWED_PARAMS = set(_DEFAULTS.keys())

    def __init__(self, net, net_dict, optim_config, readout_type="mem"):
        Trainer.__init__(self, net, readout_type)
        NetBuilder.__init__(self, net_dict)

        self.quantizer  = Quantizer()
        self.state_dict = net.state_dict()
        self.net_dict   = self.parse_config(net_dict)   # từ NetBuilder gốc

        # Lấy danh sách layer names từ net_dict (bỏ qua n_inputs, n_cycles)
        self._layer_names = sorted(
            [k for k in net_dict if k not in ("n_inputs", "n_cycles")],
            key=lambda k: int(re.findall(r'\d+', k)[0])
        )

        self.optim_config = self._parse_opt_config(optim_config)
        self.best_config  = None   # được cập nhật sau khi gọi optimize()

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

    # ------------------------------------------------------------------
    # Parse
    # ------------------------------------------------------------------

    def _parse_opt_config(self, optim_config: dict) -> dict:
        """
        Chuyển user-provided ranges thành lists để dùng trong grid-search.
        Kết quả:
          {
            "layer_0": {"weights_bw": [4,5,6], "neurons_bw": [8,9,10], "fp_dec": [2,3]},
            ...
          }
        """
        parsed = {}

        for layer_name, layer_cfg in optim_config.items():
            if layer_name not in self._layer_names:
                raise ValueError(
                    f"'{layer_name}' không có trong net_dict. "
                    f"Các layer hợp lệ: {self._layer_names}")

            parsed[layer_name] = {}
            for param, range_spec in layer_cfg.items():
                if param not in self._ALLOWED_PARAMS:
                    raise ValueError(
                        f"Tham số không hợp lệ '{param}'. "
                        f"Chỉ chấp nhận: {self._ALLOWED_PARAMS}")

                lo = range_spec.get("min", self._DEFAULTS[param]["min"])
                hi = range_spec.get("max", self._DEFAULTS[param]["max"])

                if not (isinstance(lo, int) and isinstance(hi, int)):
                    raise ValueError("min/max phải là số nguyên")
                if lo > hi:
                    raise ValueError(
                        f"{layer_name}.{param}: min ({lo}) > max ({hi})")

                parsed[layer_name][param] = list(range(lo, hi + 1))

            # Điền tham số còn thiếu bằng default
            for param in self._ALLOWED_PARAMS:
                if param not in parsed[layer_name]:
                    lo = self._DEFAULTS[param]["min"]
                    hi = self._DEFAULTS[param]["max"]
                    parsed[layer_name][param] = list(range(lo, hi + 1))

        log_msg = "Optimizer (mixed-precision) đã khởi tạo:\n"
        log_msg += json.dumps(
            {k: {p: f"[{v[0]}..{v[-1]}]" for p, v in cfg.items()}
             for k, cfg in parsed.items()}, indent=4)
        logging.info(log_msg)

        return parsed

    # ------------------------------------------------------------------
    # Grid search
    # ------------------------------------------------------------------

    def optimize(self, dataloader):
        """
        Duyệt toàn bộ tổ hợp (fp_dec × weights_bw × neurons_bw) cho mỗi layer,
        sau đó cross-product qua tất cả các layer.

        Lưu cấu hình tốt nhất (accuracy cao nhất) vào self.best_config.
        """
        layer_names = list(self.optim_config.keys())

        # Với mỗi layer: tạo list các tuple (fp_dec, w_bw, n_bw)
        per_layer_combos = []
        for ln in layer_names:
            cfg = self.optim_config[ln]
            combos = list(itertools.product(
                cfg["fp_dec"],
                cfg["weights_bw"],
                cfg["neurons_bw"],
            ))
            per_layer_combos.append(combos)

        # Header cho bảng kết quả
        headers = []
        for ln in layer_names:
            headers += [f"{ln} fp_dec", f"{ln} w_bw", f"{ln} n_bw"]
        headers += ["Loss", "Accuracy"]

        table    = []
        best_acc = -1.0
        self.results = []   # reset: list of dicts, 1 entry per combo

        for combo in itertools.product(*per_layer_combos):
            # combo = ((fp0,w0,n0), (fp1,w1,n1), ...)
            layer_configs = {}
            for i, ln in enumerate(layer_names):
                fp_dec, w_bw, n_bw = combo[i]
                layer_configs[ln] = {
                    "fp_dec"    : fp_dec,
                    "weights_bw": w_bw,
                    "neurons_bw": n_bw,
                }

            self.build_quant_snn(layer_configs)
            loss, acc = self.evaluate(dataloader)

            # Ghi kết quả vào self.results (dùng cho pandas / biểu đồ)
            record = {}
            for i, ln in enumerate(layer_names):
                fp, w, n = combo[i]
                record[f"{ln}_fp_dec"]     = fp
                record[f"{ln}_weights_bw"] = w
                record[f"{ln}_neurons_bw"] = n
            record["loss"]     = float(loss)
            record["accuracy"] = float(acc)
            self.results.append(record)

            if acc > best_acc:
                best_acc         = acc
                self.best_config = layer_configs

            row = []
            for i, ln in enumerate(layer_names):
                fp, w, n = combo[i]
                row += [str(fp), str(w), str(n)]
            row += [f"{loss:.4f}", f"{acc*100:.2f}%"]
            table.append(row)

        table_str = "\n" + tabulate(table, headers=headers, tablefmt="grid")
        logging.info(table_str)

        log_best = "\nBest config (acc={:.2f}%):\n".format(best_acc * 100)
        log_best += json.dumps(self.best_config, indent=4)
        logging.info(log_best)

        return table_str

    # ------------------------------------------------------------------
    # Xây dựng QuantSNN với một bộ cấu hình per-layer cụ thể
    # ------------------------------------------------------------------

    def build_quant_snn(self, layer_configs: dict):
        """
        Lượng tử hóa weights/threshold trong state_dict theo layer_configs,
        rồi load vào một QuantSNN mới.

        Parameters
        ----------
        layer_configs : {"layer_0": {"weights_bw":6, "neurons_bw":8, "fp_dec":3}, ...}
        """
        self.net = QuantSNN(self.net_dict, layer_configs)

        quant_sd = {k: v.clone() for k, v in self.state_dict.items()}

        for key, tensor in quant_sd.items():
            try:
                ln  = _layer_key(key)          # "layer_N"
            except ValueError:
                continue                        # key không chứa số → bỏ qua

            if ln not in layer_configs:
                continue

            cfg = layer_configs[ln]

            if "weight" in key:
                quant_sd[key] = self.quantizer.fixed_point(
                    tensor, cfg["fp_dec"], cfg["weights_bw"])

            elif "threshold" in key:
                quant_sd[key] = self.quantizer.fixed_point(
                    tensor, cfg["fp_dec"], cfg["neurons_bw"])

        self.net.load_state_dict(quant_sd)
        self.net.to(self.device)

        log_msg = "QuantSNN (mixed-precision) đã load:\n"
        log_msg += json.dumps(layer_configs, indent=4)
        logging.info(log_msg)

    # ------------------------------------------------------------------
    # Tiện ích
    # ------------------------------------------------------------------

    def save_best_config(self, path: str):
        """Lưu best_config ra file JSON để dùng cho VhdlGenerator (Bước 3)."""
        if self.best_config is None:
            raise RuntimeError("Chưa có best_config. Gọi optimize() trước.")
        with open(path, "w") as f:
            json.dump(self.best_config, f, indent=4)
        logging.info(f"Best config đã lưu: {path}")