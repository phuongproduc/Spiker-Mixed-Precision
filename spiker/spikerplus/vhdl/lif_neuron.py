from .lif_neuron_dp import LIFneuronDP
from .lif_neuron_cu import LIFneuronCU
from .and_mask import AndMask
from .testbench import Testbench

from .spiker_pkg import SpikerPackage
from .vhdl import track_signals, debug_component, sub_components, write_file_all

from .vhdltools.vhdl_block import VHDLblock

class LIFneuron(VHDLblock):
    def __init__(self, bitwidth=16, w_inh_bw=16, w_exc_bw=16,
                 shift=10, weight_shift=0, reset="fixed", debug=False, debug_list=[]):
        self.reset_types = ["fixed", "subtractive", "none", "subtract"]
        if reset not in self.reset_types:
            raise ValueError(str(reset) + " reset type not allowed")
        self.reset = reset

        self.name = "neuron_" + self.reset
        self.spiker_pkg = SpikerPackage()

        self.datapath = LIFneuronDP(
            bitwidth=bitwidth,
            w_inh_bw=w_inh_bw,
            w_exc_bw=w_exc_bw,
            shift=shift,
            weight_shift=weight_shift,
            reset=reset,
            debug=debug,
            debug_list=debug_list
        )

        self.control_unit = LIFneuronCU(
            reset=reset,
            debug=debug,
            debug_list=debug_list
        )
        
        self.and_mask = AndMask(data_type="signed")

        self.bitwidth = bitwidth
        self.w_exc_bw = w_exc_bw
        self.w_inh_bw = w_inh_bw
        self.shift = shift
        self.weight_shift = weight_shift
        self.components = sub_components(self)

        super().__init__(entity_name=self.name)
        self.vhdl(debug=debug, debug_list=debug_list)

    def vhdl(self, debug=False, debug_list=[]):
        self.library.add("ieee")
        self.library["ieee"].package.add("std_logic_1164")
        self.library["ieee"].package.add("numeric_std")
        self.library.add("work")
        self.library["work"].package.add("spiker_pkg")
                
        # Generics
        self.entity.generic.add(name="neuron_bit_width", gen_type="integer", value=str(self.bitwidth))
        if self.w_inh_bw < self.bitwidth:
            self.entity.generic.add(name="inh_weights_bit_width", gen_type="integer", value=str(self.w_inh_bw))
        if self.w_exc_bw < self.bitwidth:
            self.entity.generic.add(name="exc_weights_bit_width", gen_type="integer", value=str(self.w_exc_bw))
        self.entity.generic.add(name="rec_weights_bit_width", gen_type="integer", value=str(self.w_exc_bw))
        self.entity.generic.add(name="shift", gen_type="integer", value=str(self.shift))
        self.entity.generic.add(name="weight_shift", gen_type="integer", value=str(self.weight_shift))

        # Ports
        self.entity.port.add(name="v_th", direction="in", port_type="signed(neuron_bit_width-1 downto 0)")
        if self.reset == "fixed":
            self.entity.port.add(name="v_reset", direction="in", port_type="signed(neuron_bit_width-1 downto 0)")

        # exc_weight
        if self.w_exc_bw < self.bitwidth:
            self.entity.port.add(name="exc_weight", direction="in",
                                 port_type="signed(exc_weights_bit_width-1 downto 0)")
        else:
            self.entity.port.add(name="exc_weight", direction="in",
                                 port_type="signed(neuron_bit_width-1 downto 0)")

        # inh_weight
        if self.w_inh_bw < self.bitwidth:
            self.entity.port.add(name="inh_weight", direction="in",
                                 port_type="signed(inh_weights_bit_width-1 downto 0)")
        else:
            self.entity.port.add(name="inh_weight", direction="in",
                                 port_type="signed(neuron_bit_width-1 downto 0)")

        # rec_weight
        if self.w_exc_bw < self.bitwidth:
            self.entity.port.add(name="rec_weight", direction="in",
                                 port_type="signed(exc_weights_bit_width-1 downto 0)")
        else:
            self.entity.port.add(name="rec_weight", direction="in",
                                 port_type="signed(neuron_bit_width-1 downto 0)")

        # rec_bias
        if self.w_exc_bw < self.bitwidth:
            self.entity.port.add(name="rec_bias", direction="in",
                                 port_type="signed(exc_weights_bit_width-1 downto 0)")
        else:
            self.entity.port.add(name="rec_bias", direction="in",
                                 port_type="signed(neuron_bit_width-1 downto 0)")

        # Controls
        self.entity.port.add(name="clk", direction="in", port_type="std_logic")
        self.entity.port.add(name="rst_n", direction="in", port_type="std_logic")
        self.entity.port.add(name="restart", direction="in", port_type="std_logic")
        self.entity.port.add(name="exc", direction="in", port_type="std_logic")
        self.entity.port.add(name="inh", direction="in", port_type="std_logic")
        self.entity.port.add(name="rec", direction="in", port_type="std_logic")
        self.entity.port.add(name="exc_spike", direction="in", port_type="std_logic")
        self.entity.port.add(name="inh_spike", direction="in", port_type="std_logic")
        self.entity.port.add(name="rec_spike", direction="in", port_type="std_logic")
        self.entity.port.add(name="bias", direction="in", port_type="std_logic")

        # Output
        self.entity.port.add(name="neuron_ready", direction="out", port_type="std_logic")
        self.entity.port.add(name="out_spike", direction="out", port_type="std_logic")

        # Signals
        self.architecture.signal.add(name="update_sel", signal_type="std_logic_vector(1 downto 0)")
        self.architecture.signal.add(name="add_or_sub", signal_type="std_logic")
        if self.reset == "fixed":
            self.architecture.signal.add(name="v_update", signal_type="std_logic")
        self.architecture.signal.add(name="v_en", signal_type="std_logic")
        self.architecture.signal.add(name="v_rst_n", signal_type="std_logic")
        self.architecture.signal.add(name="exceed_v_th", signal_type="std_logic")

        # Masks
        if self.w_exc_bw < self.bitwidth:
            self.architecture.signal.add(name="masked_exc_weight",
                                         signal_type="signed(exc_weights_bit_width-1 downto 0)")
        else:
            self.architecture.signal.add(name="masked_exc_weight",
                                         signal_type="signed(neuron_bit_width-1 downto 0)")

        if self.w_inh_bw < self.bitwidth:
            self.architecture.signal.add(name="masked_inh_weight",
                                         signal_type="signed(inh_weights_bit_width-1 downto 0)")
        else:
            self.architecture.signal.add(name="masked_inh_weight",
                                         signal_type="signed(neuron_bit_width-1 downto 0)")

        if self.w_exc_bw < self.bitwidth:
            self.architecture.signal.add(name="masked_rec_weight",
                                         signal_type="signed(exc_weights_bit_width-1 downto 0)")
        else:
            self.architecture.signal.add(name="masked_rec_weight",
                                         signal_type="signed(neuron_bit_width-1 downto 0)")

        # Components
        self.architecture.component.add(self.datapath)
        self.architecture.component.add(self.control_unit)
        self.architecture.component.add(self.and_mask)

        # Datapath
        self.architecture.instances.add(self.datapath, "datapath")
        self.architecture.instances["datapath"].generic_map()
        self.architecture.instances["datapath"].port_map()
        self.architecture.instances["datapath"].p_map.add("exc_weight", "masked_exc_weight")
        self.architecture.instances["datapath"].p_map.add("inh_weight", "masked_inh_weight")
        self.architecture.instances["datapath"].p_map.add("rec_weight", "masked_rec_weight")
        self.architecture.instances["datapath"].p_map.add("rec_bias", "rec_bias")

        # Control unit
        self.architecture.instances.add(self.control_unit, "control_unit")
        self.architecture.instances["control_unit"].generic_map()
        self.architecture.instances["control_unit"].port_map()
        self.architecture.instances["control_unit"].p_map.add("rec", "rec")   # kết nối rec
        self.architecture.instances["control_unit"].p_map.add("bias", "bias") # kết nối bias

        # Exc mask
        self.architecture.instances.add(self.and_mask, "exc_mask")
        self.architecture.instances["exc_mask"].generic_map()
        self.architecture.instances["exc_mask"].g_map.add("N",
            "exc_weights_bit_width" if self.w_exc_bw < self.bitwidth else "neuron_bit_width")
        self.architecture.instances["exc_mask"].port_map()
        self.architecture.instances["exc_mask"].p_map.add("input_bits", "exc_weight")
        self.architecture.instances["exc_mask"].p_map.add("mask_bit", "exc_spike")
        self.architecture.instances["exc_mask"].p_map.add("output_bits", "masked_exc_weight")

        # Inh mask
        self.architecture.instances.add(self.and_mask, "inh_mask")
        self.architecture.instances["inh_mask"].generic_map()
        self.architecture.instances["inh_mask"].g_map.add("N",
            "inh_weights_bit_width" if self.w_inh_bw < self.bitwidth else "neuron_bit_width")
        self.architecture.instances["inh_mask"].port_map()
        self.architecture.instances["inh_mask"].p_map.add("input_bits", "inh_weight")
        self.architecture.instances["inh_mask"].p_map.add("mask_bit", "inh_spike")
        self.architecture.instances["inh_mask"].p_map.add("output_bits", "masked_inh_weight")

        # Rec mask
        self.architecture.instances.add(self.and_mask, "rec_mask")
        self.architecture.instances["rec_mask"].generic_map()
        self.architecture.instances["rec_mask"].g_map.add("N",
            "exc_weights_bit_width" if self.w_exc_bw < self.bitwidth else "neuron_bit_width")
        self.architecture.instances["rec_mask"].port_map()
        self.architecture.instances["rec_mask"].p_map.add("input_bits", "rec_weight")
        self.architecture.instances["rec_mask"].p_map.add("mask_bit", "rec_spike")
        self.architecture.instances["rec_mask"].p_map.add("output_bits", "masked_rec_weight")

        if debug:
            debug_component(self, debug_list)

    def write_file_all(self, output_dir="output", rm=False):
        write_file_all(self, output_dir=output_dir, rm=rm)