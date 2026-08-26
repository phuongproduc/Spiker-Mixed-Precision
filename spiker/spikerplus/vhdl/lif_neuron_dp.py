from .shifter import Shifter
from .add_sub import AddSub
from .mux import Mux
from .reg import Reg
from .cmp import Cmp

from .testbench import Testbench
from .vhdl import track_signals, debug_component, sub_components, write_file_all

from .vhdltools.vhdl_block import VHDLblock
from .vhdltools.if_statement import If

class LIFneuronDP(VHDLblock):

    def __init__(self, bitwidth=16, w_inh_bw=16, w_exc_bw=16,
                 shift=10, weight_shift=0, reset="fixed", debug=False, debug_list=[]):
        self.reset_types = ["fixed", "subtractive", "none", "subtract"]
        if reset not in self.reset_types:
            raise ValueError(str(reset) + " reset type not allowed")
        self.reset = reset
        self.name = "neuron_dp_" + self.reset

        self.shifter = Shifter(bitwidth=bitwidth, shift=shift)
        self.mux8to1_signed = Mux(n_in=8, in_type="signed", bitwidth=bitwidth)
        self.add_sub = AddSub(bitwidth=bitwidth, saturated=True)
        if self.reset == "fixed":
            self.mux2to1_signed = Mux(n_in=2, in_type="signed", bitwidth=bitwidth)
        self.reg_signed_sync_rst = Reg(bitwidth=bitwidth, reg_type="signed", rst="sync")
        self.cmp_gt = Cmp(bitwidth=bitwidth)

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

        # Generics
        self.entity.generic.add(name="neuron_bit_width", gen_type="integer", value=str(self.bitwidth))
        if self.w_inh_bw < self.bitwidth:
            self.entity.generic.add(name="inh_weights_bit_width", gen_type="integer", value=str(self.w_inh_bw))
        if self.w_exc_bw < self.bitwidth:
            self.entity.generic.add(name="exc_weights_bit_width", gen_type="integer", value=str(self.w_exc_bw))
        # Thêm generic cho rec (dùng chung bitwidth với exc)
        self.entity.generic.add(name="rec_weights_bit_width", gen_type="integer", value=str(self.w_exc_bw))
        self.entity.generic.add(name="shift", gen_type="integer", value=str(self.shift))
        self.entity.generic.add(name="weight_shift", gen_type="integer", value=str(self.weight_shift))

        # Ports
        self.entity.port.add(name="v_th", direction="in", port_type="signed(neuron_bit_width-1 downto 0)")
        if self.reset == "fixed":
            self.entity.port.add(name="v_reset", direction="in", port_type="signed(neuron_bit_width-1 downto 0)")

        # inh_weight (vẫn giữ nhưng không dùng)
        if self.w_inh_bw < self.bitwidth:
            self.entity.port.add(name="inh_weight", direction="in", port_type="signed(inh_weights_bit_width-1 downto 0)")
        else:
            self.entity.port.add(name="inh_weight", direction="in", port_type="signed(neuron_bit_width-1 downto 0)")

        # exc_weight
        if self.w_exc_bw < self.bitwidth:
            self.entity.port.add(name="exc_weight", direction="in", port_type="signed(exc_weights_bit_width-1 downto 0)")
        else:
            self.entity.port.add(name="exc_weight", direction="in", port_type="signed(neuron_bit_width-1 downto 0)")

        # rec_weight (mới)
        self.entity.port.add(name="rec_weight", direction="in", port_type="signed(rec_weights_bit_width-1 downto 0)")
        # rec_bias
        self.entity.port.add(name="rec_bias", direction="in", port_type="signed(rec_weights_bit_width-1 downto 0)")

        # Controls
        self.entity.port.add(name="clk", direction="in", port_type="std_logic")
        self.entity.port.add(name="update_sel", direction="in", port_type="std_logic_vector(1 downto 0)")
        self.entity.port.add(name="add_or_sub", direction="in", port_type="std_logic")
        if self.reset == "fixed":
            self.entity.port.add(name="v_update", direction="in", port_type="std_logic")
        self.entity.port.add(name="v_en", direction="in", port_type="std_logic")
        self.entity.port.add(name="v_rst_n", direction="in", port_type="std_logic")
        self.entity.port.add(name="exceed_v_th", direction="out", port_type="std_logic")

        # Signals
        self.architecture.signal.add(name="update", signal_type="signed(neuron_bit_width-1 downto 0)")
        if self.reset == "fixed":
            self.architecture.signal.add(name="update_value", signal_type="signed(neuron_bit_width-1 downto 0)")
        self.architecture.signal.add(name="v_value", signal_type="signed(neuron_bit_width-1 downto 0)")
        self.architecture.signal.add(name="v", signal_type="signed(neuron_bit_width-1 downto 0)")
        self.architecture.signal.add(name="v_shifted", signal_type="signed(neuron_bit_width-1 downto 0)")

        # Components
        self.architecture.component.add(self.shifter)
        self.architecture.component.add(self.add_sub)
        self.architecture.component.add(self.mux8to1_signed)
        if self.reset == "fixed":
            self.architecture.component.add(self.mux2to1_signed)
        self.architecture.component.add(self.reg_signed_sync_rst)
        self.architecture.component.add(self.cmp_gt)

        # Shifter
        self.architecture.instances.add(self.shifter, "v_shifter")
        self.architecture.instances["v_shifter"].generic_map()
        self.architecture.instances["v_shifter"].g_map.add("N", "neuron_bit_width")
        self.architecture.instances["v_shifter"].port_map("pos", "v", "v_shifted")

        # Mux 8-to-1
        self.architecture.instances.add(self.mux8to1_signed, "update_mux")
        self.architecture.instances["update_mux"].generic_map()
        self.architecture.instances["update_mux"].g_map.add("bitwidth", "neuron_bit_width")
        self.architecture.instances["update_mux"].port_map(mode="no")
        self.architecture.instances["update_mux"].p_map.add("mux_sel", "update_sel")

        # in0: BIAS
        self.architecture.signal.add(name="in0_raw", signal_type="signed(neuron_bit_width-1 downto 0)")
        self.architecture.signal.add(name="in0_shifted", signal_type="signed(neuron_bit_width-1 downto 0)")
        if self.w_exc_bw < self.bitwidth:
            self.architecture.bodyCodeHeader.add("in0_raw(neuron_bit_width-1 downto rec_weights_bit_width) <= (others => rec_bias(rec_weights_bit_width-1));\n")
            self.architecture.bodyCodeHeader.add("in0_raw(rec_weights_bit_width-1 downto 0) <= rec_bias;\n")
        else:
            self.architecture.bodyCodeHeader.add("in0_raw <= rec_bias;\n")
        self.architecture.bodyCodeHeader.add("in0_shifted <= shift_right(in0_raw, weight_shift);\n")
        self.architecture.instances["update_mux"].p_map.add("in0", "in0_shifted")

        # in1: LEAK
        self.architecture.instances["update_mux"].p_map.add("in1", "v_shifted")

        # in2: EXCITE
        self.architecture.signal.add(name="in2_raw", signal_type="signed(neuron_bit_width-1 downto 0)")
        self.architecture.signal.add(name="in2_shifted", signal_type="signed(neuron_bit_width-1 downto 0)")
        if self.w_exc_bw < self.bitwidth:
            self.architecture.bodyCodeHeader.add("in2_raw(neuron_bit_width-1 downto exc_weights_bit_width) <= (others => exc_weight(exc_weights_bit_width-1));\n")
            self.architecture.bodyCodeHeader.add("in2_raw(exc_weights_bit_width-1 downto 0) <= exc_weight;\n")
        else:
            self.architecture.bodyCodeHeader.add("in2_raw <= exc_weight;\n")
        self.architecture.bodyCodeHeader.add("in2_shifted <= shift_right(in2_raw, weight_shift);\n")
        self.architecture.instances["update_mux"].p_map.add("in2", "in2_shifted")

        # in3: RECURRENT
        self.architecture.signal.add(name="in3_raw", signal_type="signed(neuron_bit_width-1 downto 0)")
        self.architecture.signal.add(name="in3_shifted", signal_type="signed(neuron_bit_width-1 downto 0)")
        if self.w_exc_bw < self.bitwidth:
            self.architecture.bodyCodeHeader.add("in3_raw(neuron_bit_width-1 downto rec_weights_bit_width) <= (others => rec_weight(rec_weights_bit_width-1));\n")
            self.architecture.bodyCodeHeader.add("in3_raw(rec_weights_bit_width-1 downto 0) <= rec_weight;\n")
        else:
            self.architecture.bodyCodeHeader.add("in3_raw <= rec_weight;\n")
        self.architecture.bodyCodeHeader.add("in3_shifted <= shift_right(in3_raw, weight_shift);\n")
        self.architecture.instances["update_mux"].p_map.add("in3", "in3_shifted")

        # in4: SUBTRACTIVE RESET (V_th)
        self.architecture.instances["update_mux"].p_map.add("in4", "v_th")

        # Các input còn lại gán bằng 0
        for i in range(5, 8):
            self.architecture.instances["update_mux"].p_map.add("in"+str(i), "(others => '0')")

        self.architecture.instances["update_mux"].p_map.add("mux_out", "update")

        # Adder/subtractor (v + update)
        self.architecture.instances.add(self.add_sub, "update_add_sub")
        self.architecture.instances["update_add_sub"].generic_map()
        self.architecture.instances["update_add_sub"].g_map.add("N", "neuron_bit_width")
        self.architecture.instances["update_add_sub"].port_map()
        self.architecture.instances["update_add_sub"].p_map.add("in0", "v")
        self.architecture.instances["update_add_sub"].p_map.add("in1", "update")
        self.architecture.instances["update_add_sub"].p_map.add("add_or_sub", "add_or_sub")
        if self.reset == "fixed":
            self.architecture.instances["update_add_sub"].p_map.add("add_sub_out", "update_value")
        else:
            self.architecture.instances["update_add_sub"].p_map.add("add_sub_out", "v_value")

        # Mux 2-to-1 cho reset fixed
        if self.reset == "fixed":
            self.architecture.instances.add(self.mux2to1_signed, "v_mux")
            self.architecture.instances["v_mux"].generic_map()
            self.architecture.instances["v_mux"].g_map.add("bitwidth", "neuron_bit_width")
            self.architecture.instances["v_mux"].port_map()
            self.architecture.instances["v_mux"].p_map.add("mux_sel", "v_update")
            self.architecture.instances["v_mux"].p_map.add("in0", "v_reset")
            self.architecture.instances["v_mux"].p_map.add("in1", "update_value")
            self.architecture.instances["v_mux"].p_map.add("mux_out", "v_value")

        # Register
        self.architecture.instances.add(self.reg_signed_sync_rst, "v_reg")
        self.architecture.instances["v_reg"].generic_map()
        self.architecture.instances["v_reg"].g_map.add("N", "neuron_bit_width")
        self.architecture.instances["v_reg"].port_map()
        self.architecture.instances["v_reg"].p_map.add("en", "v_en")
        self.architecture.instances["v_reg"].p_map.add("rst_n", "v_rst_n")
        self.architecture.instances["v_reg"].p_map.add("reg_in", "v_value")
        self.architecture.instances["v_reg"].p_map.add("reg_out", "v")

        # Comparator
        self.architecture.instances.add(self.cmp_gt, "fire_cmp")
        self.architecture.instances["fire_cmp"].generic_map()
        self.architecture.instances["fire_cmp"].g_map.add("N", "neuron_bit_width")
        self.architecture.instances["fire_cmp"].port_map()
        self.architecture.instances["fire_cmp"].p_map.add("in0", "v")
        self.architecture.instances["fire_cmp"].p_map.add("in1", "v_th")
        self.architecture.instances["fire_cmp"].p_map.add("cmp_out", "exceed_v_th")

        if debug:
            debug_component(self, debug_list)

    def write_file_all(self, output_dir="output", rm=False):
        write_file_all(self, output_dir=output_dir, rm=rm)