import re
import json
from math import log2
import torch
import numpy as np

from .vhdl.layer import Layer
from .vhdl.network import Network, FullAccelerator
from .utils import fixed_point_array


# ---------------------------------------------------------------------------
# Helper – giống với optimizer.py, tránh import vòng
# ---------------------------------------------------------------------------

def _layer_key(name: str) -> str:
    """
    Trả về 'layer_N' từ tên internal như 'lif1', 'fc2', 'syn3' ...

    net_builder đặt tên theo quy tắc:
        net_dict["layer_N"]  →  internal idx = N + 1
        →  "fc(N+1)", "lif(N+1)", "syn(N+1)", ...

    Nên ánh xạ ngược:  numeric_index - 1  →  N
    """
    nums = re.findall(r'\d+', name)
    if not nums:
        raise ValueError(f"Không tìm được chỉ số trong tên layer: {name!r}")
    return "layer_" + str(int(nums[-1]) - 1)


# ---------------------------------------------------------------------------
# VhdlGenerator
# ---------------------------------------------------------------------------

class VhdlGenerator:
    """
    Sinh VHDL từ một QuantSNN đã được lượng tử hóa mixed-precision.

    Parameters
    ----------
    net         : QuantSNN đã load best_config (từ Optimizer.build_quant_snn)
    optim_config: dict per-layer với các giá trị cụ thể (không phải range),
                  format:
                  {
                      "layer_0": {"neurons_bw": 8, "weights_bw": 6, "fp_dec": 3},
                      "layer_1": {"neurons_bw": 6, "weights_bw": 4, "fp_dec": 2},
                      ...
                  }
                  Có thể load trực tiếp từ file JSON do Optimizer.save_best_config() tạo ra.
    """

    def __init__(self, net, optim_config):

        self.net         = net
        self.optim_config = optim_config   # per-layer concrete values

        self.functional  = True   # default; bị ghi đè bởi generate()

        self._validate_config()

        self.input_size  = self.input_size(list(self.net.layers)[0])
        self.output_size = self.output_size(list(self.net.layers)[-2])

    # ------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------

    def _validate_config(self):
        required = {"neurons_bw", "weights_bw", "fp_dec"}
        for layer_name, cfg in self.optim_config.items():
            missing = required - cfg.keys()
            if missing:
                raise ValueError(
                    f"{layer_name}: thiếu tham số {missing} trong optim_config")
            for param, val in cfg.items():
                if param in required and not isinstance(val, int):
                    raise TypeError(
                        f"{layer_name}.{param} phải là int, nhận được {type(val)}")

            fp = cfg["fp_dec"]
            wb = cfg["weights_bw"]
            nb = cfg["neurons_bw"]
            if fp > wb - 1:
                raise ValueError(f"{layer_name}: fp_dec={fp} > weights_bw-1={wb-1}")
            if fp > nb - 1:
                raise ValueError(f"{layer_name}: fp_dec={fp} > neurons_bw-1={nb-1}")

    # ------------------------------------------------------------------
    # Sinh VHDL
    # ------------------------------------------------------------------


    def generate(self, functional=True, interface=False, debug=False):
        vhdl_net = Network(self.net.n_cycles, debug=debug)
        self.functional = functional

        ff_w = None  # khởi tạo
        for layer in self.net.layers:
            if "fc" in layer:
                ff_w = self.extract_weights(layer)
            else:
                vhdl_net.add(self.init_layer(layer, ff_w))

        if not interface:
            return vhdl_net
        else:
            return FullAccelerator(vhdl_net, self.input_size, self.output_size)

    # ------------------------------------------------------------------
    # Khởi tạo Layer với config per-layer
    # ------------------------------------------------------------------

    def init_layer(self, layer, ff_w):
        """
        Tạo đối tượng Layer (VHDL) với bitwidth/fp_dec riêng.
        ff_w : weight feedforward (numpy array float) từ layer fc.
        """
        ln  = _layer_key(layer)
        cfg = self.optim_config[ln]

        neurons_bw = cfg["neurons_bw"]
        weights_bw = cfg["weights_bw"]
        fp_dec     = cfg["fp_dec"]

        # Lượng tử hóa threshold
        th_float = np.repeat(self.extract_threshold(layer), ff_w.shape[0])
        th_int   = fixed_point_array(th_float, neurons_bw, fp_dec, conv_type="signed")

        # Lượng tử hóa feedforward weight
        ff_w_int = fixed_point_array(ff_w, weights_bw, fp_dec, conv_type="signed")

        # Lượng tử hóa recurrent weight (nếu có)
        fb_w_float = self.extract_weights(layer)  # None nếu không có
        if fb_w_float is not None and fb_w_float.size > 0:
            fb_w_int = fixed_point_array(fb_w_float, weights_bw, fp_dec, conv_type="signed")
        else:
            fb_w_int = np.zeros((ff_w.shape[0], ff_w.shape[0]), dtype=np.int64)

        beta_shift = self.extract_beta(layer)
        reset      = self.extract_reset(layer)

        return Layer(
            label       = layer,
            w_exc       = ff_w_int,          # int array
            w_inh       = fb_w_int,          # int array
            v_th        = th_int,            # int array
            bitwidth    = neurons_bw,
            fp_decimals = fp_dec,
            w_inh_bw    = weights_bw,
            w_exc_bw    = weights_bw,
            shift       = beta_shift,
            reset       = reset,
            functional  = self.functional
        )

    # ------------------------------------------------------------------
    # Helpers (không thay đổi so với bản gốc)
    # ------------------------------------------------------------------

    def input_size(self, layer):
        if "fc" in layer:
            return self.extract_weights(layer).shape[1]
        raise ValueError("Cannot compute size. I need a linear layer")

    def output_size(self, layer):
        if "fc" in layer:
            return self.extract_weights(layer).shape[0]
        raise ValueError("Cannot compute size. I need a linear layer")

    def extract_weights(self, layer):
        if hasattr(self.net.layers[layer], "weight"):
            return self.net.layers[layer].weight.data.cpu().numpy()
        elif hasattr(self.net.layers[layer], "recurrent") and hasattr(self.net.layers[layer].recurrent, "weight"):
            return self.net.layers[layer].recurrent.weight.data.cpu().numpy()
        else:
            return None

    def extract_threshold(self, layer):
        if hasattr(self.net.layers[layer], "threshold"):
            return np.array([self.net.layers[layer].threshold.data.item()])
        else:
            return np.array([1.0])

    def extract_reset(self, layer):
        if "reset_mechanism" in dir(self.net.layers[layer]):
            reset = self.net.layers[layer].reset_mechanism
            if   reset == "subtract": return "subtractive"
            elif reset == "zero"    : return "fixed"
            elif reset == "none"    : return "none"
            else:
                raise ValueError(f"Reset type không hỗ trợ: {reset!r}")

    def extract_alpha(self, layer):
        if "alpha" in dir(self.net.layers[layer]):
            alpha = self.net.layers[layer].alpha.data.item()
            return self.pow2_shift(1 - alpha)

    def extract_beta(self, layer):
        if "beta" in dir(self.net.layers[layer]):
            beta = self.net.layers[layer].beta.data.item()
            return self.pow2_shift(1 - beta)

    def pow2_shift(self, value):
        if value <= 0:
            return 0
        return int(abs(log2(value)))

    # ------------------------------------------------------------------
    # Tiện ích: load config từ file JSON (do save_best_config() tạo ra)
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, net, json_path: str):
        """
        Tạo VhdlGenerator bằng cách load per-layer config từ file JSON.

        Ví dụ:
            gen = VhdlGenerator.from_json(quant_net, "best_config.json")
            vhdl = gen.generate(functional=True)
        """
        with open(json_path) as f:
            cfg = json.load(f)
        # JSON lưu int nhưng json.load có thể trả về int, đảm bảo kiểu đúng
        for layer_name, params in cfg.items():
            for k, v in params.items():
                cfg[layer_name][k] = int(v)
        return cls(net, cfg)