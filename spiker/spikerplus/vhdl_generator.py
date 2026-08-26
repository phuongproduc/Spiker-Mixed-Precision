import re
import json
from math import log2
import torch
import numpy as np

from .vhdl.layer import Layer
from .vhdl.network import Network, FullAccelerator
from .utils import fixed_point_array


def _layer_key(name: str) -> str:
    """Map tên layer sang layer_X (khớp với optimizer._layer_key).

    NetBuilder đặt tên: layer_N → fc(N+1) + neuron <model>(N+1)
    → số cuối trong tên luôn = chỉ số layer + 1 → dùng num - 1 cho mọi loại.
    """
    nums = re.findall(r'\d+', name)
    if not nums:
        raise ValueError(f"Không tìm được chỉ số trong tên layer: {name!r}")
    return "layer_" + str(int(nums[-1]) - 1)


class VhdlGenerator:
    def __init__(self, net, optim_config):
        self.net         = net
        self.optim_config = optim_config
        self.functional  = True
        self._validate_config()
        self.input_size  = self.input_size(None)
        self.output_size = self.output_size(None)

    def _validate_config(self):
        required = {"neurons_bw", "weights_bw", "fp_dec"}
        for layer_name, cfg in self.optim_config.items():
            missing = required - cfg.keys()
            if missing:
                raise ValueError(f"{layer_name}: thiếu tham số {missing} trong optim_config")
            for param, val in cfg.items():
                if param in required and not isinstance(val, int):
                    raise TypeError(f"{layer_name}.{param} phải là int, nhận được {type(val)}")
            fp = cfg["fp_dec"]
            wb = cfg["weights_bw"]
            nb = cfg["neurons_bw"]
            if fp > wb - 1:
                raise ValueError(f"{layer_name}: fp_dec={fp} > weights_bw-1={wb-1}")
            if fp > nb - 1:
                raise ValueError(f"{layer_name}: fp_dec={fp} > neurons_bw-1={nb-1}")

    def generate(self, functional=True, interface=False, debug=False):
        vhdl_net = Network(self.net.n_cycles, debug=debug)
        self.functional = functional
        ff_w = None
        for layer in self.net.layers:
            if "fc" in layer:
                ff_w = self.extract_weights(layer)
            elif "drop" in layer:
                # Dropout chỉ tồn tại khi training, không có trên phần cứng
                continue
            else:
                vhdl_net.add(self.init_layer(layer, ff_w))
        if not interface:
            return vhdl_net
        else:
            return FullAccelerator(vhdl_net, self.input_size, self.output_size)

    def init_layer(self, layer, ff_w):
        ln  = _layer_key(layer)
        cfg = self.optim_config[ln]

        neurons_bw = cfg["neurons_bw"]
        weights_bw = cfg["weights_bw"]
        fp_dec     = cfg["fp_dec"]

        # Tích hợp logic Headroom (giống QuantSNN và run_integer_emulation)
        # mem_fp = neurons_bw - 1 (sign) - 5 (int headroom)
        mem_int_bits = 5
        mem_fp = max(1, neurons_bw - 1 - mem_int_bits)
        weight_shift = max(0, fp_dec - mem_fp)

        # Threshold PHẢI ở scale mem_fp để so sánh trực tiếp với membrane
        th_float = np.repeat(self.extract_threshold(layer), ff_w.shape[0])
        th_int   = fixed_point_array(th_float, neurons_bw, mem_fp, conv_type="signed")

        # Feedforward weight vẫn ở scale fp_dec nguyên bản
        ff_w_int = fixed_point_array(ff_w, weights_bw, fp_dec, conv_type="signed")

        # Recurrent weight/bias
        fb_w_float = self.extract_weights(layer)
        rec_w_int = fixed_point_array(fb_w_float, weights_bw, fp_dec, conv_type="signed") if fb_w_float is not None and fb_w_float.size > 0 else None

        fb_bias_float = self.extract_fb_bias(layer)
        rec_bias_int = fixed_point_array(fb_bias_float, weights_bw, fp_dec, conv_type="signed") if fb_bias_float is not None and fb_bias_float.size > 0 else None

        beta_shift = self.extract_beta(layer)
        reset      = self.extract_reset(layer)

        return Layer(
            label       = layer,
            w_exc       = ff_w_int,
            w_inh       = None,
            w_rec       = rec_w_int,
            w_rec_bias  = rec_bias_int,
            v_th        = th_int,
            bitwidth    = neurons_bw,
            fp_decimals = fp_dec,
            w_inh_bw    = weights_bw,
            w_exc_bw    = weights_bw,
            shift       = beta_shift,
            weight_shift = weight_shift, # Truyền tham số dịch bit xuống hardware
            reset       = reset,
            functional  = self.functional
        )

    # Các helper giữ nguyên
    def input_size(self, layer):
        if layer is not None and "fc" in layer:
            return self.extract_weights(layer).shape[1]
        # Fallback: tìm fc layer đầu tiên
        for l in self.net.layers:
            if "fc" in l:
                return self.extract_weights(l).shape[1]
        raise ValueError("Cannot compute size. No linear layer found")

    def output_size(self, layer):
        if layer is not None and "fc" in layer:
            return self.extract_weights(layer).shape[0]
        # Fallback: tìm fc layer cuối cùng
        last_fc = None
        for l in self.net.layers:
            if "fc" in l:
                last_fc = l
        if last_fc:
            return self.extract_weights(last_fc).shape[0]
        raise ValueError("Cannot compute size. No linear layer found")

    def extract_weights(self, layer):
        if hasattr(self.net.layers[layer], "weight"):
            return self.net.layers[layer].weight.data.cpu().numpy()
        elif hasattr(self.net.layers[layer], "recurrent") and hasattr(self.net.layers[layer].recurrent, "weight"):
            return self.net.layers[layer].recurrent.weight.data.cpu().numpy()
        else:
            return None

    def extract_fb_bias(self, layer):
        """Extract bias from layer. Check both recurrent bias and linear bias."""
        # 1. Check for recurrent.bias (RLIF)
        if hasattr(self.net.layers[layer], "recurrent") and hasattr(self.net.layers[layer].recurrent, "bias") and self.net.layers[layer].recurrent.bias is not None:
            return self.net.layers[layer].recurrent.bias.data.cpu().numpy()
        # 2. Check for linear bias (Standard LIF with bias)
        # Note: We need to find the fc layer associated with this neuron layer
        # Since Layer objects in vhdl_generator take w_exc and w_rec_bias separately,
        # we check if the linear layer just before this one had a bias.
        ln_idx = int(re.findall(r'\d+', layer)[0])
        fc_key = f"fc{ln_idx}"
        if fc_key in self.net.layers and hasattr(self.net.layers[fc_key], "bias") and self.net.layers[fc_key].bias is not None:
            return self.net.layers[fc_key].bias.data.cpu().numpy()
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
            else: raise ValueError(f"Reset type không hỗ trợ: {reset!r}")

    def extract_beta(self, layer):
        if "beta" in dir(self.net.layers[layer]):
            beta = self.net.layers[layer].beta.data.item()
            return self.pow2_shift(1 - beta)

    def pow2_shift(self, value):
        if value <= 0:
            return 0
        return int(abs(log2(value)))

    @classmethod
    def from_json(cls, net, json_path: str):
        with open(json_path) as f:
            cfg = json.load(f)
        for layer_name, params in cfg.items():
            for k, v in params.items():
                cfg[layer_name][k] = int(v)
        return cls(net, cfg)