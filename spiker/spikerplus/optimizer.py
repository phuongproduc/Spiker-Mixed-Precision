import re, logging, json, itertools, math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tabulate import tabulate
from .net_builder import SNN, NetBuilder
from .trainer import Trainer

def round_pow2(x):
    if x <= 0: return 0.0
    return 2.0 ** round(math.log2(x))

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
            return v.float()
        return np.clip(value, lo, hi).astype(float)


class QuantSNN(SNN):
    def __init__(self, net_dict, layer_configs, stochastic=False):
        super().__init__(net_dict)
        self.layer_configs = layer_configs
        self.quantizer = Quantizer(stochastic=stochastic)

    def _get_layer_key(self, layer_name):
        neuron_layers = [k for k in self.layers if "fc" not in k and "drop" not in k]
        for idx, name in enumerate(neuron_layers):
            if name == layer_name:
                return f"layer_{idx}"
        raise ValueError(f"Layer {layer_name} not found")

    def forward(self, input_spikes):
        self.reset()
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

    def quantize(self, layer):
        if layer not in self.mem or "fc" in layer or "drop" in layer:
            return
        cfg = self.layer_configs[self._get_layer_key(layer)]
        q_mem = self.quantizer.fixed_point(self.mem[layer], cfg["fp_dec"], cfg["neurons_bw"])
        self.mem[layer] = self.mem[layer] + (q_mem - self.mem[layer]).detach()
        if "syn" in layer:
            q_syn = self.quantizer.fixed_point(self.syn[layer], cfg["fp_dec"], cfg["neurons_bw"])
            self.syn[layer] = self.syn[layer] + (q_syn - self.syn[layer]).detach()


class Optimizer(Trainer, NetBuilder):
    ACC_TOLERANCE = 0.005
    _DEFAULTS = {"weights_bw": {"min":4,"max":8}, "neurons_bw": {"min":4,"max":10}, "fp_dec":{"min":2,"max":4}}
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
                if param not in self._DEFAULTS:
                    raise ValueError(f"Invalid param {param}")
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

    def sensitivity_scan(self, dataloader, ref_bw=8, low_bw=4):
        logging.info(f"Sensitivity scan: ref={ref_bw}, low={low_bw}")
        ref_cfg = {ln: {"fp_dec":min(ref_bw-1,4), "weights_bw":ref_bw, "neurons_bw":ref_bw} for ln in self._layer_names}
        self.build_quant_snn(ref_cfg)
        _, ref_acc = self.evaluate(dataloader)
        results = []
        for target_ln in self._layer_names:
            test_cfg = {}
            for ln in self._layer_names:
                bw = low_bw if ln == target_ln else ref_bw
                test_cfg[ln] = {"fp_dec":min(bw-1,4), "weights_bw":bw, "neurons_bw":bw}
            self.build_quant_snn(test_cfg)
            _, acc = self.evaluate(dataloader)
            results.append({"layer":target_ln, "acc_loss_pp":(ref_acc-acc)*100, "sensitive":(ref_acc-acc)>0.01})
        return results

    def get_search_bounds_from_sensitivity(self, sensitivity_results, ref_bw=8, low_bw=4, threshold=1.0):
        """
        Dựa trên sensitivity scan, trả về bounds cho grid search.
        threshold: nếu acc_loss_pp > threshold thì layer nhạy, giữ bit cao; ngược lại cho phép bit thấp.
        """
        bounds = {}
        for res in sensitivity_results:
            ln = res['layer']
            if res['acc_loss_pp'] > threshold:
                # nhạy: giới hạn trong khoảng gần ref_bw
                bounds[ln] = {'weights_bw': (max(ref_bw-1, low_bw), ref_bw),
                              'neurons_bw': (max(ref_bw-1, low_bw), ref_bw),
                              'fp_dec': (max(ref_bw-2, low_bw-1), ref_bw-1)}
            else:
                # ít nhạy: có thể xuống thấp
                bounds[ln] = {'weights_bw': (low_bw, ref_bw),
                              'neurons_bw': (low_bw, ref_bw),
                              'fp_dec': (max(low_bw-1, 1), ref_bw-1)}
        return bounds

    def optimize(self, dataloader, max_bits=None):
        layer_names = list(self.optim_config.keys())
        per_layer_combos = [list(itertools.product(
            self.optim_config[ln]["fp_dec"],
            self.optim_config[ln]["weights_bw"],
            self.optim_config[ln]["neurons_bw"]
        )) for ln in layer_names]
        self.results = []
        self.best_config = None
        best_acc = -1.0
        skipped = 0
        for combo in itertools.product(*per_layer_combos):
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
        self.net = QuantSNN(self.net_dict, layer_configs, stochastic=False)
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
            elif "threshold" in key:
                t_bw = cfg.get("threshold_bw", cfg["neurons_bw"])
                quant_sd[key] = self.quantizer.fixed_point(tensor, cfg["fp_dec"], t_bw)
        self.net.load_state_dict(quant_sd)
        self.net.to(self.device)

    def save_best_config(self, path):
        clean = {ln:{k:v for k,v in cfg.items() if not k.startswith("_")} for ln,cfg in self.best_config.items()}
        with open(path,"w") as f:
            json.dump(clean,f,indent=4)