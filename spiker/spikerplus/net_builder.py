import re
import json
import logging
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class SNN(nn.Module):
    def __init__(self, net_dict):
        super(SNN, self).__init__()
        self.n_cycles = net_dict["n_cycles"]
        self.layers = nn.ModuleDict()
        self.syn = {}
        self.mem = {}
        self.spk = {}
        self.spk_drop = {}          # spike sau dropout
        self.syn_rec = {}
        self.mem_rec = {}
        self.spk_rec = {}
        self.build_snn(net_dict)

    def build_snn(self, net_dict):
        first = True
        grad = surrogate.fast_sigmoid(slope=25)   # surrogate tường minh

        for key in net_dict:
            if "layer" in key:
                idx = str(self.extract_index(key) + 1)

                if first:
                    self.layers["fc" + idx] = nn.Linear(
                        in_features=net_dict["n_inputs"],
                        out_features=net_dict[key]["n_neurons"],
                        bias=False
                    )
                    n_inputs_next = net_dict[key]["n_neurons"]
                    first = False
                else:
                    self.layers["fc" + idx] = nn.Linear(
                        in_features=n_inputs_next,
                        out_features=net_dict[key]["n_neurons"],
                        bias=False
                    )
                    n_inputs_next = net_dict[key]["n_neurons"]

                # Dropout layer – sẽ được áp dụng sau spike neuron
                self.layers["drop" + idx] = nn.Dropout(p=0.2)

                # ── Neuron ──────────────────────────────────────────────
                if net_dict[key]["neuron_model"] == "if":
                    name = "if" + idx
                    self.layers[name] = snn.Leaky(
                        beta=0.0,
                        threshold=net_dict[key]["threshold"],
                        learn_threshold=net_dict[key]["learn_threshold"],
                        reset_mechanism=net_dict[key]["reset_mechanism"],
                        spike_grad=grad
                    )
                elif net_dict[key]["neuron_model"] == "lif":
                    name = "lif" + idx
                    self.layers[name] = snn.Leaky(
                        beta=net_dict[key]["beta"],
                        learn_beta=net_dict[key]["learn_beta"],
                        threshold=net_dict[key]["threshold"],
                        learn_threshold=net_dict[key]["learn_threshold"],
                        reset_mechanism=net_dict[key]["reset_mechanism"],
                        spike_grad=grad
                    )
                elif net_dict[key]["neuron_model"] == "syn":
                    name = "syn" + idx
                    self.layers[name] = snn.Synaptic(
                        alpha=net_dict[key]["alpha"],
                        learn_alpha=net_dict[key]["learn_alpha"],
                        beta=net_dict[key]["beta"],
                        learn_beta=net_dict[key]["learn_beta"],
                        threshold=net_dict[key]["threshold"],
                        learn_threshold=net_dict[key]["learn_threshold"],
                        reset_mechanism=net_dict[key]["reset_mechanism"],
                        spike_grad=grad
                    )
                elif net_dict[key]["neuron_model"] == "rif":
                    name = "rif" + idx
                    self.layers[name] = snn.RLeaky(
                        linear_features=net_dict[key]["n_neurons"],
                        beta=0.0,
                        threshold=net_dict[key]["threshold"],
                        learn_threshold=net_dict[key]["learn_threshold"],
                        reset_mechanism=net_dict[key]["reset_mechanism"],
                        spike_grad=grad
                    )
                elif net_dict[key]["neuron_model"] == "rlif":
                    name = "rlif" + idx
                    self.layers[name] = snn.RLeaky(
                        linear_features=net_dict[key]["n_neurons"],
                        beta=net_dict[key]["beta"],
                        learn_beta=net_dict[key]["learn_beta"],
                        threshold=net_dict[key]["threshold"],
                        learn_threshold=net_dict[key]["learn_threshold"],
                        reset_mechanism=net_dict[key]["reset_mechanism"],
                        spike_grad=grad
                    )
                elif net_dict[key]["neuron_model"] == "rsyn":
                    name = "rsyn" + idx
                    self.layers[name] = snn.RSynaptic(
                        linear_features=net_dict[key]["n_neurons"],
                        alpha=net_dict[key]["alpha"],
                        learn_alpha=net_dict[key]["learn_alpha"],
                        beta=net_dict[key]["beta"],
                        learn_beta=net_dict[key]["learn_beta"],
                        threshold=net_dict[key]["threshold"],
                        learn_threshold=net_dict[key]["learn_threshold"],
                        reset_mechanism=net_dict[key]["reset_mechanism"],
                        spike_grad=grad
                    )
                else:
                    raise ValueError("Invalid neuron model. Pick one between if, lif, syn, rif, rlif, rsyn.")

    def reset(self):
        for layer in self.layers:
            idx = str(self.extract_index(layer))
            if "fc" not in layer and "drop" not in layer:
                self.mem_rec[layer] = []
                self.syn_rec[layer] = []
                self.spk_rec[layer] = []

                if layer == "if" + idx:
                    self.mem[layer] = self.layers[layer].reset_mem()
                elif layer == "lif" + idx:
                    self.mem[layer] = self.layers[layer].reset_mem()
                elif layer == "syn" + idx:
                    self.syn[layer], self.mem[layer] = self.layers[layer].reset_mem()
                elif layer == "rif" + idx:
                    self.spk[layer], self.mem[layer] = self.layers[layer].reset_mem()
                elif layer == "rlif" + idx:
                    self.spk[layer], self.mem[layer] = self.layers[layer].reset_mem()
                elif layer == "rsyn" + idx:
                    self.spk[layer], self.syn[layer], self.mem[layer] = self.layers[layer].reset_mem()
        self.spk_drop = {}

    def record(self, layer):
        if "fc" not in layer and "drop" not in layer:
            self.mem_rec[layer].append(self.mem[layer])
            self.spk_rec[layer].append(self.spk[layer])
            if "syn" in layer:
                self.syn_rec[layer].append(self.syn[layer])

    def stack_rec(self):
        for layer in self.layers:
            if "fc" not in layer and "drop" not in layer:
                self.mem_rec[layer] = torch.stack(self.mem_rec[layer], dim=0)
                self.spk_rec[layer] = torch.stack(self.spk_rec[layer], dim=0)
                if "syn" in layer:
                    self.syn_rec[layer] = torch.stack(self.syn_rec[layer], dim=0)

    def extract_index(self, layer_name):
        index = re.findall(r'\d+', layer_name)
        if len(index) != 1:
            raise ValueError(f"Invalid layer name: {layer_name}. Use \"layer_\" + integer.")
        return int(index[0])

    def forward(self, input_spikes):
        self.reset()
        self.spk_drop = {}
        cur = {}

        if input_spikes.shape[0] != self.n_cycles:
            logging.warning(
                "Input data time dimension differs from network's n_cycles."
            )

        for step in range(input_spikes.shape[0]):
            first = True

            for layer in self.layers:
                # Skip explicit dropout layers in the main loop (we apply
                # dropout to spike outputs after neuron computation)
                if "drop" in layer:
                    continue

                idx = str(self.extract_index(layer))

                if "fc" in layer:
                    if first:
                        cur[layer] = self.layers[layer](input_spikes[step])
                        first = False
                    else:
                        cur[layer] = self.layers[layer](self.spk_drop[prev_layer])

                elif layer == "if" + idx:
                    self.spk[layer], self.mem[layer] = self.layers[layer](
                        cur[prev_layer], self.mem[layer]
                    )

                elif layer == "lif" + idx:
                    self.spk[layer], self.mem[layer] = self.layers[layer](
                        cur[prev_layer], self.mem[layer]
                    )

                elif layer == "syn" + idx:
                    self.spk[layer], self.syn[layer], self.mem[layer] = self.layers[layer](
                        cur[prev_layer], self.syn[layer], self.mem[layer]
                    )

                elif layer == "rif" + idx:
                    self.spk[layer], self.mem[layer] = self.layers[layer](
                        cur[prev_layer], self.spk[layer], self.mem[layer]
                    )

                elif layer == "rlif" + idx:
                    self.spk[layer], self.mem[layer] = self.layers[layer](
                        cur[prev_layer], self.spk[layer], self.mem[layer]
                    )

                elif layer == "rsyn" + idx:
                    self.spk[layer], self.syn[layer], self.mem[layer] = self.layers[layer](
                        cur[prev_layer], self.spk[layer], self.syn[layer], self.mem[layer]
                    )

                # Apply dropout to spike outputs (if a drop layer exists)
                if "fc" not in layer and "drop" not in layer:
                    drop_key = "drop" + idx
                    if drop_key in self.layers:
                        self.spk_drop[layer] = self.layers[drop_key](self.spk[layer])
                    else:
                        self.spk_drop[layer] = self.spk[layer]

                prev_layer = layer
                self.record(layer)

        self.stack_rec()


class NetBuilder:
    def __init__(self, net_dict):
        self.default_dict = {
            "n_cycles": 73,
            "n_inputs": 40,
            "layer_0": {
                "neuron_model": "lif",
                "n_neurons": 128,
                "alpha": 0.9,
                "learn_alpha": False,
                "beta": 0.9375,
                "learn_beta": False,
                "threshold": 1.0,
                "learn_threshold": False,
                "reset_mechanism": "subtract"
            },
            "layer_1": {
                "neuron_model": "lif",
                "n_neurons": 10,
                "alpha": 0.9,
                "learn_alpha": False,
                "beta": 0.9375,
                "learn_beta": False,
                "threshold": 1.0,
                "learn_threshold": False,
                "reset_mechanism": "none"
            }
        }

        self.net_allowed_keys = self.select_keys()
        self.supported_models = ["if", "lif", "syn", "rif", "rlif", "rsyn"]
        self.has_alpha = {
            "if": False, "lif": False, "syn": True,
            "rif": False, "rlif": False, "rsyn": True,
        }
        self.has_beta = {
            "if": False, "lif": True, "syn": True,
            "rif": False, "rlif": True, "rsyn": True,
        }
        self.supported_resets = ["zero", "subtract", "none"]
        self.net_dict = self.parse_config(net_dict)

    def build(self):
        snn = SNN(self.net_dict)
        logging.info(f"Network ready: {snn}")
        return snn

    def select_keys(self):
        keywords = self.default_dict.keys()
        allowed_keys = []
        for k in keywords:
            k = re.sub(r'\d+', '', k)
            if k not in allowed_keys:
                allowed_keys.append(k)
        return allowed_keys

    def parse_config(self, net_dict):
        parsed_dict = {}
        for key in net_dict:
            if any(allowed in key for allowed in self.net_allowed_keys):
                if "layer" not in key:
                    if not isinstance(net_dict[key], int):
                        raise ValueError(f"{key} must be an integer.")
                    parsed_dict[key] = net_dict[key]
                else:
                    parsed_dict[key] = {}
                    layer = net_dict[key]

                    # n_neurons
                    parsed_dict[key]["n_neurons"] = layer.get("n_neurons", self.default_dict["layer_0"]["n_neurons"])
                    if not isinstance(parsed_dict[key]["n_neurons"], int):
                        raise ValueError("n_neurons must be integer.")

                    # neuron_model
                    model = layer.get("neuron_model", self.default_dict["layer_0"]["neuron_model"])
                    if model not in self.supported_models:
                        raise ValueError(f"Unsupported neuron model: {model}")
                    parsed_dict[key]["neuron_model"] = model

                    # threshold
                    parsed_dict[key]["threshold"] = layer.get("threshold", self.default_dict["layer_0"]["threshold"])
                    if not isinstance(parsed_dict[key]["threshold"], (int, float)):
                        raise ValueError("threshold must be numeric.")

                    # learn_threshold
                    parsed_dict[key]["learn_threshold"] = layer.get("learn_threshold", self.default_dict["layer_0"]["learn_threshold"])
                    if not isinstance(parsed_dict[key]["learn_threshold"], bool):
                        raise ValueError("learn_threshold must be boolean.")

                    # reset_mechanism
                    reset = layer.get("reset_mechanism", self.default_dict["layer_0"]["reset_mechanism"])
                    if reset not in self.supported_resets:
                        raise ValueError(f"Invalid reset mechanism: {reset}")
                    parsed_dict[key]["reset_mechanism"] = reset

                    # alpha (nếu có)
                    if self.has_alpha[model]:
                        parsed_dict[key]["alpha"] = layer.get("alpha", self.default_dict["layer_0"]["alpha"])
                        if not isinstance(parsed_dict[key]["alpha"], float) or not (0 <= parsed_dict[key]["alpha"] <= 1):
                            raise ValueError("alpha must be float in [0,1].")
                        parsed_dict[key]["learn_alpha"] = layer.get("learn_alpha", self.default_dict["layer_0"]["learn_alpha"])
                        if not isinstance(parsed_dict[key]["learn_alpha"], bool):
                            raise ValueError("learn_alpha must be boolean.")

                    # beta (nếu có)
                    if self.has_beta[model]:
                        parsed_dict[key]["beta"] = layer.get("beta", self.default_dict["layer_0"]["beta"])
                        if not isinstance(parsed_dict[key]["beta"], float) or not (0 <= parsed_dict[key]["beta"] <= 1):
                            raise ValueError("beta must be float in [0,1].")
                        parsed_dict[key]["learn_beta"] = layer.get("learn_beta", self.default_dict["layer_0"]["learn_beta"])
                        if not isinstance(parsed_dict[key]["learn_beta"], bool):
                            raise ValueError("learn_beta must be boolean.")

        # bổ sung n_cycles, n_inputs nếu thiếu
        parsed_dict.setdefault("n_cycles", self.default_dict["n_cycles"])
        parsed_dict.setdefault("n_inputs", self.default_dict["n_inputs"])

        # nếu không có layer nào, thêm mặc định
        if not any(k.startswith("layer_") for k in parsed_dict):
            for key in self.default_dict:
                if key.startswith("layer_"):
                    parsed_dict[key] = self.default_dict[key]

        logging.info(f"Network configured:\n{json.dumps(parsed_dict, indent=4)}")
        return parsed_dict


if __name__ == "__main__":
    from net_dict import net_dict
    logging.basicConfig(level=logging.INFO)
    net_builder = NetBuilder(net_dict)
    snn = net_builder.build()