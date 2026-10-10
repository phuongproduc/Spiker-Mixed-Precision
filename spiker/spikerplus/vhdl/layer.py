import numpy as np

from math import log2

from .multi_input import MultiInput
from .lif_neuron import LIFneuron
from .rom import Rom
from .addr_converter import AddrConverter
from .barrier import Barrier
from .testbench import Testbench
from .spiker_pkg import SpikerPackage
from .vhdl import track_signals, debug_component, sub_components, write_file_all
from .utils import ceil_pow2, random_binary, int_to_hex, int_to_bin, \
    fixed_point_array

from .vhdltools.vhdl_block import VHDLblock
from .vhdltools.if_statement import If


class Layer(VHDLblock):

    def __init__(self, label = "", w_exc = np.array([[0.2, 0.3]]),
             w_inh = np.array([[-0.1, -0.2]]),
             w_rec = None,
             w_rec_bias = None,
             v_th = np.array([8]),
             v_reset = np.array([2]), bitwidth = 16, fp_decimals = 0,
             w_inh_bw = 5, w_exc_bw = 5, shift = 10, weight_shift = 0, reset = "fixed",
             functional = False, debug = False, debug_list = []):

        if reset == "none" and functional is True:
            debug = True
            debug_list.append("neuron_dp_none_v")

        # Tự động chuẩn hóa: vector 1D → ma trận 2D
        if w_rec is not None and hasattr(w_rec, "ndim") and w_rec.ndim == 1:
            w_rec = w_rec.reshape(-1, 1)
        if w_rec_bias is not None and hasattr(w_rec_bias, "ndim") and w_rec_bias.ndim == 1:
            w_rec_bias = w_rec_bias.reshape(-1, 1)

        self.n_neurons      = w_exc.shape[0]
        self.n_exc_inputs   = w_exc.shape[1]
        self.n_inh_inputs   = w_inh.shape[1] if w_inh is not None else 0
        self.n_rec_inputs   = w_rec.shape[1] if w_rec is not None else 0
        self.n_rec_bias     = w_rec_bias.shape[0] if w_rec_bias is not None else 0

        self.name = "layer_" + str(self.n_neurons) + "_neurons_" + \
            str(self.n_exc_inputs) + "_inputs"

        self.exc_cnt_bitwidth = max(1, int(log2(ceil_pow2(self.n_exc_inputs)))) if self.n_exc_inputs > 0 else 1
        self.inh_cnt_bitwidth = max(1, int(log2(ceil_pow2(self.n_inh_inputs)))) if self.n_inh_inputs > 0 else 1
        self.rec_cnt_bitwidth = max(1, int(log2(ceil_pow2(self.n_rec_inputs)))) if self.n_rec_inputs > 0 else 1

        self.bitwidth       = bitwidth
        self.fp_decimals    = fp_decimals
        self.w_exc_bw       = w_exc_bw
        self.w_inh_bw       = w_inh_bw
        self.shift          = shift
        self.weight_shift    = weight_shift

        self.w_exc      = w_exc
        self.w_inh      = w_inh
        self.w_rec      = w_rec
        self.w_rec_bias   = w_rec_bias
        # v_th đã được VhdlGenerator.init_layer lượng tử ở scale mem_fp
        # (fixed_point_array(..., mem_fp, signed)). Quantize lại ở đây với
        # fp_decimals sẽ nhân thêm 2^fp_dec → bão hoà về bit-limit.
        self.v_th       = np.asarray(v_th, dtype=np.int64)

        self.functional     = functional

        # Ensure recurrent weights and bias are in (N, 1) format for parallel VHDL architecture
        if self.w_rec is not None and hasattr(self.w_rec, "ndim") and self.w_rec.ndim == 1:
            self.w_rec = self.w_rec.reshape(-1, 1)
        if self.w_rec_bias is not None and hasattr(self.w_rec_bias, "ndim") and self.w_rec_bias.ndim == 1:
            self.w_rec_bias = self.w_rec_bias.reshape(-1, 1)

        w_rec = self.w_rec
        w_rec_bias = self.w_rec_bias

        self.spiker_pkg = SpikerPackage()

        self.multi_input = MultiInput(
            n_exc_inputs    = self.n_exc_inputs,
            n_inh_inputs    = self.n_inh_inputs,
            n_rec_inputs    = self.n_rec_inputs,
            debug           = debug,
            debug_list      = debug_list
        )

        self.lif_neuron = LIFneuron(
            bitwidth    = bitwidth,
            w_inh_bw    = w_inh_bw,
            w_exc_bw    = w_exc_bw,
            shift       = shift,
            weight_shift = weight_shift,
            reset       = reset,
            debug       = debug,
            debug_list  = debug_list
        )

        self.exc_mem = Rom(
            init_array  = w_exc,
            bitwidth    = w_exc_bw,
            fp_decimals = fp_decimals,
            name_term   = "_exc" + label,
            functional  = self.functional
        ) 

        self.inh_mem = Rom(
            init_array  = w_inh if w_inh is not None else np.zeros((self.n_neurons, 0)),
            bitwidth    = w_inh_bw,
            fp_decimals = fp_decimals,
            name_term   = "_inh" + label,
            functional  = self.functional
        ) 

        if w_rec is not None:
            self.rec_mem = Rom(
                init_array  = w_rec,
                bitwidth    = w_exc_bw,
                fp_decimals = fp_decimals,
                name_term   = "_rec" + label,
                functional  = self.functional
            )
        else:
            self.rec_mem = None

        if w_rec_bias is not None:
            self.rec_bias_mem = Rom(
                init_array  = w_rec_bias,
                bitwidth    = w_exc_bw,
                fp_decimals = fp_decimals,
                name_term   = "_rec_bias" + label,
                functional  = self.functional
            )
        else:
            self.rec_bias_mem = None

        self.addr_converter_exc = AddrConverter(bitwidth=self.exc_cnt_bitwidth)
        self.addr_converter_inh = AddrConverter(bitwidth=self.inh_cnt_bitwidth)
        self.addr_converter_rec = AddrConverter(bitwidth=self.rec_cnt_bitwidth)

        self.barrier = Barrier(bitwidth=self.n_neurons)

        if self.lif_neuron.reset == "fixed":
            self.v_reset = fixed_point_array(v_reset, bitwidth, fp_decimals)

        self.components = [self.multi_input, self.lif_neuron, self.exc_mem, self.inh_mem,
                           self.addr_converter_exc, self.addr_converter_inh,
                           self.barrier]
        if self.rec_mem is not None:
            self.components.append(self.rec_mem)
            self.components.append(self.addr_converter_rec)
        if self.rec_bias_mem is not None:
            self.components.append(self.rec_bias_mem)

        super().__init__(entity_name = self.name)
        self.vhdl(debug = debug, debug_list = debug_list)


    def vhdl(self, debug=False, debug_list=[]):
        self.library.add("ieee")
        self.library["ieee"].package.add("std_logic_1164")
        self.library["ieee"].package.add("numeric_std")
        self.library.add("work")
        self.library["work"].package.add("spiker_pkg")

        # Generics
        self.entity.generic.add(name="n_exc_inputs", gen_type="integer", value=str(self.n_exc_inputs))
        self.entity.generic.add(name="n_inh_inputs", gen_type="integer", value=str(self.n_inh_inputs))
        self.entity.generic.add(name="n_rec_inputs", gen_type="integer", value=str(self.n_rec_inputs))
        self.entity.generic.add(name="exc_cnt_bitwidth", gen_type="integer", value=str(self.exc_cnt_bitwidth))
        self.entity.generic.add(name="inh_cnt_bitwidth", gen_type="integer", value=str(self.inh_cnt_bitwidth))
        self.entity.generic.add(name="rec_cnt_bitwidth", gen_type="integer", value=str(self.rec_cnt_bitwidth))
        self.entity.generic.add(name="neuron_bit_width", gen_type="integer", value=str(self.bitwidth))
        if self.w_inh_bw < self.bitwidth:
            self.entity.generic.add(name="inh_weights_bit_width", gen_type="integer", value=str(self.w_inh_bw))
        if self.w_exc_bw < self.bitwidth:
            self.entity.generic.add(name="exc_weights_bit_width", gen_type="integer", value=str(self.w_exc_bw))
        self.entity.generic.add(name="rec_weights_bit_width", gen_type="integer", value=str(self.w_exc_bw))
        self.entity.generic.add(name="shift", gen_type="integer", value=str(self.shift))
        self.entity.generic.add(name="weight_shift", gen_type="integer", value=str(self.weight_shift))

        # Ports
        self.entity.port.add(name="clk", direction="in", port_type="std_logic")
        self.entity.port.add(name="rst_n", direction="in", port_type="std_logic")
        self.entity.port.add(name="start", direction="in", port_type="std_logic")
        self.entity.port.add(name="restart", direction="in", port_type="std_logic")

        self.entity.port.add(name="exc_spikes", direction="in",
                             port_type="std_logic_vector(n_exc_inputs-1 downto 0)")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_spikes", direction="in",
                                 port_type="std_logic_vector(n_inh_inputs-1 downto 0)")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_spikes", direction="in",
                                 port_type="std_logic_vector(n_rec_inputs-1 downto 0)")

        self.entity.port.add(name="ready", direction="out", port_type="std_logic")
        self.entity.port.add(name="out_spikes", direction="out",
                             port_type="std_logic_vector(" + str(self.n_neurons-1) + " downto 0)")

        hex_width = int(log2(ceil_pow2(self.n_neurons)) // 4)
        if hex_width == 0:
            hex_width = 1

        # Constants
        for i in range(self.n_neurons):
            self.architecture.constant.add(
                name="v_th_" + int_to_hex(i, hex_width),
                const_type="signed(neuron_bit_width-1 downto 0)",
                value="\"" + int_to_bin(self.v_th[i], self.bitwidth) + "\""
            )
            if self.lif_neuron.reset == "fixed":
                self.architecture.constant.add(
                    name="v_reset_" + int_to_hex(i, hex_width),
                    const_type="signed(neuron_bit_width-1 downto 0)",
                    value="\"" + int_to_bin(self.v_reset[i], self.bitwidth) + "\""
                )

        # Signals
        signals = [
            ("start_neurons", "std_logic"),
            ("neurons_restart", "std_logic"),
            ("neurons_ready", "std_logic"),
            ("exc", "std_logic"),
            ("inh", "std_logic"),
            ("rec", "std_logic"),
            ("exc_spike", "std_logic"),
            ("inh_spike", "std_logic"),
            ("rec_spike", "std_logic"),
            ("bias_signal", "std_logic"), # <-- Tín hiệu mới
            ("exc_cnt", "std_logic_vector(exc_cnt_bitwidth-1 downto 0)"),
            ("inh_cnt", "std_logic_vector(inh_cnt_bitwidth-1 downto 0)"),
            ("rec_cnt", "std_logic_vector(rec_cnt_bitwidth-1 downto 0)"),
            ("exc_addr", "std_logic_vector(exc_cnt_bitwidth-1 downto 0)"),
            ("inh_addr", "std_logic_vector(inh_cnt_bitwidth-1 downto 0)"),
            ("rec_addr", "std_logic_vector(rec_cnt_bitwidth-1 downto 0)"),
            ("neuron_restart", "std_logic"),
            ("barrier_ready", "std_logic"),
            ("out_spikes_inst", "std_logic_vector(" + str(self.n_neurons-1) + " downto 0)"),
            ("out_sample", "std_logic")
        ]
        for name, typ in signals:
            self.architecture.signal.add(name=name, signal_type=typ)

        # Weight signals per neuron
        for i in range(self.n_neurons):
            hex_index = int_to_hex(i, hex_width)
            self.architecture.signal.add(name="neuron_ready_" + hex_index, signal_type="std_logic")

            # exc weight
            if self.w_exc_bw < self.bitwidth:
                self.architecture.signal.add(
                    name="exc_weight_" + hex_index,
                    signal_type="std_logic_vector(exc_weights_bit_width-1 downto 0)"
                )
            else:
                self.architecture.signal.add(
                    name="exc_weight_" + hex_index,
                    signal_type="std_logic_vector(neuron_bit_width-1 downto 0)"
                )

            # inh weight
            if self.n_inh_inputs > 0:
                if self.w_inh_bw < self.bitwidth:
                    self.architecture.signal.add(
                        name="inh_weight_" + hex_index,
                        signal_type="std_logic_vector(inh_weights_bit_width-1 downto 0)"
                    )
                else:
                    self.architecture.signal.add(
                        name="inh_weight_" + hex_index,
                        signal_type="std_logic_vector(neuron_bit_width-1 downto 0)"
                    )

            # rec weight
            if self.n_rec_inputs > 0:
                if self.w_exc_bw < self.bitwidth:
                    self.architecture.signal.add(
                        name="rec_weight_" + hex_index,
                        signal_type="std_logic_vector(rec_weights_bit_width-1 downto 0)"
                    )
                else:
                    self.architecture.signal.add(
                        name="rec_weight_" + hex_index,
                        signal_type="std_logic_vector(neuron_bit_width-1 downto 0)"
                    )


        # --- Add rec_bias_weight signals (one per neuron) ---
        if self.n_rec_inputs > 0 and self.w_rec_bias is not None:
            for i in range(self.n_neurons):
                hx = int_to_hex(i, max(1, hex_width))
                # Each neuron instance needs its own bias_value pin
                # The VHDL template expects signed(rec_bias_weight_XX)
                self.architecture.signal.add(
                    name="rec_bias_weight_" + hx,
                    signal_type="std_logic_vector(rec_weights_bit_width-1 downto 0)"
                )

        # Components
        self.architecture.component.add(self.multi_input)
        self.architecture.component.add(self.lif_neuron)
        self.architecture.component.add(self.exc_mem)
        if self.n_inh_inputs > 0:
            self.architecture.component.add(self.inh_mem)
        if self.rec_mem is not None:
            self.architecture.component.add(self.rec_mem)
        if self.rec_bias_mem is not None:
            self.architecture.component.add(self.rec_bias_mem)
        self.architecture.component.add(self.addr_converter_exc)
        if self.n_inh_inputs > 0:
            self.architecture.component.add(self.addr_converter_inh)
        if self.rec_mem is not None:
            self.architecture.component.add(self.addr_converter_rec)
        self.architecture.component.add(self.barrier)

        # neurons_ready
        neurons_ready = "neurons_ready <= "
        for i in range(self.n_neurons):
            neurons_ready += "neuron_ready_" + int_to_hex(i, hex_width) + " and "
        neurons_ready += "barrier_ready;"
        self.architecture.bodyCodeHeader.add(neurons_ready)

        # Multi-input instance
        self.architecture.instances.add(self.multi_input, "multi_input_control")
        self.architecture.instances["multi_input_control"].generic_map()
        self.architecture.instances["multi_input_control"].port_map()
        self.architecture.instances["multi_input_control"].p_map.add("clk", "clk")
        self.architecture.instances["multi_input_control"].p_map.add("rst_n", "rst_n")
        self.architecture.instances["multi_input_control"].p_map.add("start", "start")
        self.architecture.instances["multi_input_control"].p_map.add("restart", "restart")
        self.architecture.instances["multi_input_control"].p_map.add("neurons_ready", "neurons_ready")
        self.architecture.instances["multi_input_control"].p_map.add("exc_spikes", "exc_spikes")
        if self.n_inh_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("inh_spikes", "inh_spikes")
        if self.n_rec_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("rec_spikes", "rec_spikes")

        # Connect outputs from multi_input
        self.architecture.instances["multi_input_control"].p_map.add("ready", "start_neurons")
        self.architecture.instances["multi_input_control"].p_map.add("neuron_restart", "neuron_restart")
        self.architecture.instances["multi_input_control"].p_map.add("exc", "exc")
        if self.n_inh_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("inh", "inh")
        if self.n_rec_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("rec", "rec")
        self.architecture.instances["multi_input_control"].p_map.add("out_sample", "out_sample")
        self.architecture.instances["multi_input_control"].p_map.add("exc_spike", "exc_spike")
        if self.n_inh_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("inh_spike", "inh_spike")
        if self.n_rec_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("rec_spike", "rec_spike")
        self.architecture.instances["multi_input_control"].p_map.add("bias", "bias_signal") # <-- Kết nối
        self.architecture.instances["multi_input_control"].p_map.add("exc_cnt", "exc_cnt")
        if self.n_inh_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("inh_cnt", "inh_cnt")
        if self.n_rec_inputs > 0:
            self.architecture.instances["multi_input_control"].p_map.add("rec_cnt", "rec_cnt")

        # LIF neuron instances
        for i in range(self.n_neurons):
            hex_index = int_to_hex(i, hex_width)
            neuron_name = "neuron_" + hex_index
            exc_weight_name = "exc_weight_" + hex_index
            inh_weight_name = "inh_weight_" + hex_index if self.n_inh_inputs > 0 else None
            rec_weight_name = "rec_weight_" + hex_index if self.n_rec_inputs > 0 else None
            rec_bias_weight_name = "rec_bias_weight_" + hex_index if self.w_rec_bias is not None else None
            v_th_name = "v_th_" + hex_index
            neuron_ready_name = "neuron_ready_" + hex_index

            self.architecture.instances.add(self.lif_neuron, neuron_name)
            self.architecture.instances[neuron_name].generic_map()
            self.architecture.instances[neuron_name].port_map()
            self.architecture.instances[neuron_name].p_map.add("clk", "clk")
            self.architecture.instances[neuron_name].p_map.add("rst_n", "rst_n")
            self.architecture.instances[neuron_name].p_map.add("restart", "restart")
            self.architecture.instances[neuron_name].p_map.add("exc", "exc")   # vẫn kết nối dù không dùng
            self.architecture.instances[neuron_name].p_map.add("bias", "bias_signal") # <-- Kích hoạt Bias mỗi timestep
            if self.n_rec_inputs > 0:
                self.architecture.instances[neuron_name].p_map.add("rec", "rec")
            else:
                self.architecture.instances[neuron_name].p_map.add("rec", "'0'")

            self.architecture.instances[neuron_name].p_map.add("exc_spike", "exc_spike")
            if self.n_inh_inputs > 0:
                self.architecture.instances[neuron_name].p_map.add("inh", "inh")
                self.architecture.instances[neuron_name].p_map.add("inh_spike", "inh_spike")
            else:
                self.architecture.instances[neuron_name].p_map.add("inh", "'0'")
                self.architecture.instances[neuron_name].p_map.add("inh_spike", "'0'")
            if self.n_rec_inputs > 0:
                self.architecture.instances[neuron_name].p_map.add("rec_spike", "rec_spike")
            else:
                self.architecture.instances[neuron_name].p_map.add("rec_spike", "'0'")
            self.architecture.instances[neuron_name].p_map.add("exc_weight", "signed(" + exc_weight_name + ")")
            if inh_weight_name is not None:
                self.architecture.instances[neuron_name].p_map.add("inh_weight", "signed(" + inh_weight_name + ")")
            else:
                self.architecture.instances[neuron_name].p_map.add("inh_weight", "to_signed(0, neuron_bit_width)")
            if rec_weight_name is not None:
                self.architecture.instances[neuron_name].p_map.add("rec_weight", "signed(" + rec_weight_name + ")")
            else:
                self.architecture.instances[neuron_name].p_map.add("rec_weight", "to_signed(0, neuron_bit_width)")
            if self.w_rec_bias is not None:
                self.architecture.instances[neuron_name].p_map.add("rec_bias", "signed(" + rec_bias_weight_name + ")")
            else:
                self.architecture.instances[neuron_name].p_map.add("rec_bias", "to_signed(0, neuron_bit_width)")
            self.architecture.instances[neuron_name].p_map.add("v_th", v_th_name)
            if self.lif_neuron.reset == "fixed":
                self.architecture.instances[neuron_name].p_map.add("v_reset", "v_reset_" + hex_index)
            elif self.lif_neuron.reset == "none" and self.functional is True:
                self.architecture.instances[neuron_name].p_map.add("neuron_dp_none_v",
                    "neuron_dp_none_v(" + str(self.bitwidth*(i+1)-1) + " downto " + str(self.bitwidth*i) + ")"
                )
            self.architecture.instances[neuron_name].p_map.add("neuron_ready", neuron_ready_name)
            self.architecture.instances[neuron_name].p_map.add("out_spike", "out_spikes_inst(" + str(i) + ")")

        # Excitatory memory
        self.architecture.instances.add(self.exc_mem, "exc_mem")
        self.architecture.instances["exc_mem"].generic_map()
        self.architecture.instances["exc_mem"].port_map()
        self.architecture.instances["exc_mem"].p_map.add("addra", "exc_addr")
        self.architecture.instances["exc_mem"].p_map.add("clka", "clk")
        for i in range(self.n_neurons):
            hex_index = int_to_hex(i, hex_width)
            exc_weight_name = "exc_weight_" + hex_index
            dout_name = "dout_" + hex_index
            self.architecture.instances["exc_mem"].p_map.add(dout_name, exc_weight_name)

        # Excitatory address converter
        self.architecture.instances.add(self.addr_converter_exc, "exc_addr_conv")
        self.architecture.instances["exc_addr_conv"].generic_map()
        self.architecture.instances["exc_addr_conv"].g_map.add("N", "exc_cnt_bitwidth")
        self.architecture.instances["exc_addr_conv"].port_map()
        self.architecture.instances["exc_addr_conv"].p_map.add("addr_in", "exc_cnt")
        self.architecture.instances["exc_addr_conv"].p_map.add("addr_out", "exc_addr")

        # Inhibitory memory
        if self.n_inh_inputs > 0:
            self.architecture.instances.add(self.inh_mem, "inh_mem")
            self.architecture.instances["inh_mem"].generic_map()
            self.architecture.instances["inh_mem"].port_map()
            self.architecture.instances["inh_mem"].p_map.add("addra", "inh_addr")
            self.architecture.instances["inh_mem"].p_map.add("clka", "clk")
            for i in range(self.n_neurons):
                hex_index = int_to_hex(i, hex_width)
                inh_weight_name = "inh_weight_" + hex_index
                dout_name = "dout_" + hex_index
                self.architecture.instances["inh_mem"].p_map.add(dout_name, inh_weight_name)

            self.architecture.instances.add(self.addr_converter_inh, "inh_addr_conv")
            self.architecture.instances["inh_addr_conv"].generic_map()
            self.architecture.instances["inh_addr_conv"].g_map.add("N", "inh_cnt_bitwidth")
            self.architecture.instances["inh_addr_conv"].port_map()
            self.architecture.instances["inh_addr_conv"].p_map.add("addr_in", "inh_cnt")
            self.architecture.instances["inh_addr_conv"].p_map.add("addr_out", "inh_addr")

        # Recurrent memory
        if self.rec_mem is not None:
            self.architecture.instances.add(self.rec_mem, "rec_mem")
            self.architecture.instances["rec_mem"].generic_map()
            self.architecture.instances["rec_mem"].port_map()
            self.architecture.instances["rec_mem"].p_map.add("addra", "rec_addr")
            self.architecture.instances["rec_mem"].p_map.add("clka", "clk")
            for i in range(self.n_neurons):
                hex_index = int_to_hex(i, hex_width)
                rec_weight_name = "rec_weight_" + hex_index
                dout_name = "dout_" + hex_index
                self.architecture.instances["rec_mem"].p_map.add(dout_name, rec_weight_name)

            self.architecture.instances.add(self.addr_converter_rec, "rec_addr_conv")
            self.architecture.instances["rec_addr_conv"].generic_map()
            self.architecture.instances["rec_addr_conv"].g_map.add("N", "rec_cnt_bitwidth")
            self.architecture.instances["rec_addr_conv"].port_map()
            self.architecture.instances["rec_addr_conv"].p_map.add("addr_in", "rec_cnt")
            self.architecture.instances["rec_addr_conv"].p_map.add("addr_out", "rec_addr")

        # Recurrent bias memory
        if self.rec_bias_mem is not None:
            self.architecture.instances.add(self.rec_bias_mem, "rec_bias_mem")
            self.architecture.instances["rec_bias_mem"].generic_map()
            self.architecture.instances["rec_bias_mem"].port_map()
            # Bias is constant, but we use rec_addr to sync with weights if needed
            # or just address 0 if it has only 1 row.
            self.architecture.instances["rec_bias_mem"].p_map.add("addra", "rec_addr")
            self.architecture.instances["rec_bias_mem"].p_map.add("clka", "clk")
            for i in range(self.n_neurons):
                hex_index = int_to_hex(i, hex_width)
                rec_bias_name = "rec_bias_weight_" + hex_index
                dout_name = "dout_" + hex_index
                self.architecture.instances["rec_bias_mem"].p_map.add(dout_name, rec_bias_name)

        # Barrier
        self.architecture.instances.add(self.barrier, "spikes_barrier")
        self.architecture.instances["spikes_barrier"].generic_map()
        self.architecture.instances["spikes_barrier"].g_map.add("N", str(self.n_neurons))
        self.architecture.instances["spikes_barrier"].port_map()
        self.architecture.instances["spikes_barrier"].p_map.add("reg_in", "out_spikes_inst")
        self.architecture.instances["spikes_barrier"].p_map.add("reg_out", "out_spikes")
        self.architecture.instances["spikes_barrier"].p_map.add("ready", "barrier_ready")

        if debug:
            debug_component(self, debug_list)

        if self.lif_neuron.reset == "none" and self.functional is True:
            self.entity.port.add(
                name="neuron_dp_none_v",
                direction="out",
                port_type="signed(" + str(self.bitwidth*self.n_neurons - 1) + " downto 0)"
            )

    def write_file_all(self, output_dir="output", rm=False):
        write_file_all(self, output_dir=output_dir, rm=rm)