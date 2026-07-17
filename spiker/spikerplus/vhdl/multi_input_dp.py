from math import log2
from .vhdl_or import Or
from .mux import Mux
from .reg import Reg
from .cnt import Cnt
from .cmp import Cmp
from .testbench import Testbench
from .vhdl import track_signals, debug_component, sub_components, write_file_all
from .utils import ceil_pow2, random_binary
from .vhdltools.vhdl_block import VHDLblock
from .vhdltools.if_statement import If

class MultiInputDP(VHDLblock):
    def __init__(self, n_exc_inputs=2, n_inh_inputs=2, n_rec_inputs=0,
                 debug=False, debug_list=[]):
        self.name = "multi_input_dp_{}_exc_{}_inh_{}_rec".format(
            n_exc_inputs, n_inh_inputs, n_rec_inputs)

        self.n_exc_inputs = n_exc_inputs
        self.n_inh_inputs = n_inh_inputs
        self.n_rec_inputs = n_rec_inputs

        self.exc_cnt_bitwidth = int(log2(ceil_pow2(n_exc_inputs))) if n_exc_inputs > 0 else 0
        self.inh_cnt_bitwidth = int(log2(ceil_pow2(n_inh_inputs))) if n_inh_inputs > 0 else 0
        self.rec_cnt_bitwidth = int(log2(ceil_pow2(n_rec_inputs))) if n_rec_inputs > 0 else 0

        # OR để phát hiện có spike
        self.exc_or = Or(bitwidth=n_exc_inputs) if n_exc_inputs > 0 else None
        self.inh_or = Or(bitwidth=n_inh_inputs) if n_inh_inputs > 0 else None
        self.rec_or = Or(bitwidth=n_rec_inputs) if n_rec_inputs > 0 else None

        # Register để sample spike
        self.exc_reg = Reg(bitwidth=n_exc_inputs, reg_type="std_logic_vector", rst="sync", active="low") if n_exc_inputs > 0 else None
        self.inh_reg = Reg(bitwidth=n_inh_inputs, reg_type="std_logic_vector", rst="sync", active="low") if n_inh_inputs > 0 else None
        self.rec_reg = Reg(bitwidth=n_rec_inputs, reg_type="std_logic_vector", rst="sync", active="low") if n_rec_inputs > 0 else None

        # Mux để chọn spike theo cnt
        self.exc_mux = Mux(n_in=ceil_pow2(n_exc_inputs), in_type="std_logic", bitwidth=1) if n_exc_inputs > 0 else None
        self.inh_mux = Mux(n_in=ceil_pow2(n_inh_inputs), in_type="std_logic", bitwidth=1) if n_inh_inputs > 0 else None
        self.rec_mux = Mux(n_in=ceil_pow2(n_rec_inputs), in_type="std_logic", bitwidth=1) if n_rec_inputs > 0 else None

        # Counter
        self.exc_cnt = Cnt(bitwidth=self.exc_cnt_bitwidth) if n_exc_inputs > 0 else None
        self.inh_cnt = Cnt(bitwidth=self.inh_cnt_bitwidth) if n_inh_inputs > 0 else None
        self.rec_cnt = Cnt(bitwidth=self.rec_cnt_bitwidth) if n_rec_inputs > 0 else None

        # Comparator để stop
        self.exc_cmp = Cmp(bitwidth=self.exc_cnt_bitwidth, cmp_type="eq", signal_type="std_logic") if n_exc_inputs > 0 else None
        self.inh_cmp = Cmp(bitwidth=self.inh_cnt_bitwidth, cmp_type="eq", signal_type="std_logic") if n_inh_inputs > 0 else None
        self.rec_cmp = Cmp(bitwidth=self.rec_cnt_bitwidth, cmp_type="eq", signal_type="std_logic") if n_rec_inputs > 0 else None

        self.components = sub_components(self)
        super().__init__(entity_name=self.name)
        self.vhdl(debug=debug, debug_list=debug_list)

    def vhdl(self, debug=False, debug_list=[]):
        self.library.add("ieee")
        self.library["ieee"].package.add("std_logic_1164")
        self.library["ieee"].package.add("numeric_std")

        # Generics
        self.entity.generic.add(name="n_exc_inputs", gen_type="integer", value=str(self.n_exc_inputs))
        self.entity.generic.add(name="n_inh_inputs", gen_type="integer", value=str(self.n_inh_inputs))
        self.entity.generic.add(name="n_rec_inputs", gen_type="integer", value=str(self.n_rec_inputs))
        self.entity.generic.add(name="exc_cnt_bitwidth", gen_type="integer", value=str(self.exc_cnt_bitwidth))
        self.entity.generic.add(name="inh_cnt_bitwidth", gen_type="integer", value=str(self.inh_cnt_bitwidth))
        self.entity.generic.add(name="rec_cnt_bitwidth", gen_type="integer", value=str(self.rec_cnt_bitwidth))

        # Ports
        self.entity.port.add(name="clk", direction="in", port_type="std_logic")
        self.entity.port.add(name="rst_n", direction="in", port_type="std_logic")

        # Input spikes
        self.entity.port.add(name="exc_spikes", direction="in",
                             port_type="std_logic_vector(n_exc_inputs-1 downto 0)")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_spikes", direction="in",
                                 port_type="std_logic_vector(n_inh_inputs-1 downto 0)")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_spikes", direction="in",
                                 port_type="std_logic_vector(n_rec_inputs-1 downto 0)")

        # Controls
        self.entity.port.add(name="exc_sample", direction="in", port_type="std_logic")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_sample", direction="in", port_type="std_logic")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_sample", direction="in", port_type="std_logic")

        self.entity.port.add(name="exc_rst_n", direction="in", port_type="std_logic")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_rst_n", direction="in", port_type="std_logic")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_rst_n", direction="in", port_type="std_logic")

        self.entity.port.add(name="exc_cnt_en", direction="in", port_type="std_logic")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_cnt_en", direction="in", port_type="std_logic")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_cnt_en", direction="in", port_type="std_logic")

        self.entity.port.add(name="exc_cnt_rst_n", direction="in", port_type="std_logic")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_cnt_rst_n", direction="in", port_type="std_logic")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_cnt_rst_n", direction="in", port_type="std_logic")

        # Outputs
        self.entity.port.add(name="exc_yes", direction="out", port_type="std_logic")
        self.entity.port.add(name="exc_spike", direction="out", port_type="std_logic")
        self.entity.port.add(name="exc_stop", direction="out", port_type="std_logic")
        self.entity.port.add(name="exc_cnt", direction="out",
                             port_type="std_logic_vector(exc_cnt_bitwidth-1 downto 0)")

        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_yes", direction="out", port_type="std_logic")
            self.entity.port.add(name="inh_spike", direction="out", port_type="std_logic")
            self.entity.port.add(name="inh_stop", direction="out", port_type="std_logic")
            self.entity.port.add(name="inh_cnt", direction="out",
                                 port_type="std_logic_vector(inh_cnt_bitwidth-1 downto 0)")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_yes", direction="out", port_type="std_logic")
            self.entity.port.add(name="rec_spike", direction="out", port_type="std_logic")
            self.entity.port.add(name="rec_stop", direction="out", port_type="std_logic")
            self.entity.port.add(name="rec_cnt", direction="out",
                                 port_type="std_logic_vector(rec_cnt_bitwidth-1 downto 0)")

        # Internal signals
        self.architecture.signal.add(name="exc_cnt_int", signal_type="std_logic_vector(exc_cnt_bitwidth-1 downto 0)")
        self.architecture.signal.add(name="inh_cnt_int", signal_type="std_logic_vector(inh_cnt_bitwidth-1 downto 0)")
        self.architecture.signal.add(name="rec_cnt_int", signal_type="std_logic_vector(rec_cnt_bitwidth-1 downto 0)")
        self.architecture.signal.add(name="exc_spikes_sampled", signal_type="std_logic_vector(n_exc_inputs-1 downto 0)")
        if self.n_inh_inputs > 0:
            self.architecture.signal.add(name="inh_spikes_sampled", signal_type="std_logic_vector(n_inh_inputs-1 downto 0)")
        if self.n_rec_inputs > 0:
            self.architecture.signal.add(name="rec_spikes_sampled", signal_type="std_logic_vector(n_rec_inputs-1 downto 0)")

        # Components
        if self.exc_or:
            self.architecture.component.add(self.exc_or)
        if self.inh_or:
            self.architecture.component.add(self.inh_or)
        if self.rec_or:
            self.architecture.component.add(self.rec_or)
        if self.exc_reg:
            self.architecture.component.add(self.exc_reg)
        if self.inh_reg:
            self.architecture.component.add(self.inh_reg)
        if self.rec_reg:
            self.architecture.component.add(self.rec_reg)
        if self.exc_mux:
            self.architecture.component.add(self.exc_mux)
        if self.inh_mux:
            self.architecture.component.add(self.inh_mux)
        if self.rec_mux:
            self.architecture.component.add(self.rec_mux)
        if self.exc_cnt:
            self.architecture.component.add(self.exc_cnt)
        if self.inh_cnt:
            self.architecture.component.add(self.inh_cnt)
        if self.rec_cnt:
            self.architecture.component.add(self.rec_cnt)
        if self.exc_cmp:
            self.architecture.component.add(self.exc_cmp)
        if self.inh_cmp:
            self.architecture.component.add(self.inh_cmp)
        if self.rec_cmp:
            self.architecture.component.add(self.rec_cmp)

        # Output assignments
        self.architecture.bodyCodeHeader.add("exc_cnt <= exc_cnt_int;")
        if self.n_inh_inputs > 0:
            self.architecture.bodyCodeHeader.add("inh_cnt <= inh_cnt_int;")
        if self.n_rec_inputs > 0:
            self.architecture.bodyCodeHeader.add("rec_cnt <= rec_cnt_int;")

        # ---- OR gates ----
        if self.exc_or:
            self.architecture.instances.add(self.exc_or, "exc_or")
            self.architecture.instances["exc_or"].generic_map()
            self.architecture.instances["exc_or"].g_map.add("N", "n_exc_inputs")
            self.architecture.instances["exc_or"].port_map()
            self.architecture.instances["exc_or"].p_map.add("or_in", "exc_spikes")
            self.architecture.instances["exc_or"].p_map.add("or_out", "exc_yes")

        if self.inh_or:
            self.architecture.instances.add(self.inh_or, "inh_or")
            self.architecture.instances["inh_or"].generic_map()
            self.architecture.instances["inh_or"].g_map.add("N", "n_inh_inputs")
            self.architecture.instances["inh_or"].port_map()
            self.architecture.instances["inh_or"].p_map.add("or_in", "inh_spikes")
            self.architecture.instances["inh_or"].p_map.add("or_out", "inh_yes")

        if self.rec_or:
            self.architecture.instances.add(self.rec_or, "rec_or")
            self.architecture.instances["rec_or"].generic_map()
            self.architecture.instances["rec_or"].g_map.add("N", "n_rec_inputs")
            self.architecture.instances["rec_or"].port_map()
            self.architecture.instances["rec_or"].p_map.add("or_in", "rec_spikes")
            self.architecture.instances["rec_or"].p_map.add("or_out", "rec_yes")

        # ---- Registers ----
        if self.exc_reg:
            self.architecture.instances.add(self.exc_reg, "exc_reg")
            self.architecture.instances["exc_reg"].generic_map()
            self.architecture.instances["exc_reg"].g_map.add("N", "n_exc_inputs")
            self.architecture.instances["exc_reg"].port_map()
            self.architecture.instances["exc_reg"].p_map.add("reg_in", "exc_spikes")
            self.architecture.instances["exc_reg"].p_map.add("en", "exc_sample")
            self.architecture.instances["exc_reg"].p_map.add("rst_n", "exc_rst_n")
            self.architecture.instances["exc_reg"].p_map.add("reg_out", "exc_spikes_sampled")

        if self.inh_reg:
            self.architecture.instances.add(self.inh_reg, "inh_reg")
            self.architecture.instances["inh_reg"].generic_map()
            self.architecture.instances["inh_reg"].g_map.add("N", "n_inh_inputs")
            self.architecture.instances["inh_reg"].port_map()
            self.architecture.instances["inh_reg"].p_map.add("reg_in", "inh_spikes")
            self.architecture.instances["inh_reg"].p_map.add("en", "inh_sample")
            self.architecture.instances["inh_reg"].p_map.add("rst_n", "inh_rst_n")
            self.architecture.instances["inh_reg"].p_map.add("reg_out", "inh_spikes_sampled")

        if self.rec_reg:
            self.architecture.instances.add(self.rec_reg, "rec_reg")
            self.architecture.instances["rec_reg"].generic_map()
            self.architecture.instances["rec_reg"].g_map.add("N", "n_rec_inputs")
            self.architecture.instances["rec_reg"].port_map()
            self.architecture.instances["rec_reg"].p_map.add("reg_in", "rec_spikes")
            self.architecture.instances["rec_reg"].p_map.add("en", "rec_sample")
            self.architecture.instances["rec_reg"].p_map.add("rst_n", "rec_rst_n")
            self.architecture.instances["rec_reg"].p_map.add("reg_out", "rec_spikes_sampled")

        # ---- Mux for exc ----
        if self.exc_mux:
            self.architecture.instances.add(self.exc_mux, "exc_mux")
            self.architecture.instances["exc_mux"].port_map()
            # mux sel
            if self.exc_mux.entity.port["mux_sel"].port_type == "std_logic":
                self.architecture.instances["exc_mux"].p_map.add("mux_sel", "exc_cnt_int(0)")
            else:
                self.architecture.instances["exc_mux"].p_map.add("mux_sel", "exc_cnt_int")
            # inputs
            for i in range(ceil_pow2(self.n_exc_inputs)):
                if i < self.n_exc_inputs:
                    self.architecture.instances["exc_mux"].p_map.add("in"+str(i), "exc_spikes_sampled("+str(i)+")")
                else:
                    self.architecture.instances["exc_mux"].p_map.add("in"+str(i), "'0'")
            self.architecture.instances["exc_mux"].p_map.add("mux_out", "exc_spike")

        # ---- Mux for inh ----
        if self.inh_mux:
            self.architecture.instances.add(self.inh_mux, "inh_mux")
            self.architecture.instances["inh_mux"].port_map()
            if self.inh_mux.entity.port["mux_sel"].port_type == "std_logic":
                self.architecture.instances["inh_mux"].p_map.add("mux_sel", "inh_cnt_int(0)")
            else:
                self.architecture.instances["inh_mux"].p_map.add("mux_sel", "inh_cnt_int")
            for i in range(ceil_pow2(self.n_inh_inputs)):
                if i < self.n_inh_inputs:
                    self.architecture.instances["inh_mux"].p_map.add("in"+str(i), "inh_spikes_sampled("+str(i)+")")
                else:
                    self.architecture.instances["inh_mux"].p_map.add("in"+str(i), "'0'")
            self.architecture.instances["inh_mux"].p_map.add("mux_out", "inh_spike")

        # ---- Mux for rec ----
        if self.rec_mux:
            self.architecture.instances.add(self.rec_mux, "rec_mux")
            self.architecture.instances["rec_mux"].port_map()
            if self.rec_mux.entity.port["mux_sel"].port_type == "std_logic":
                self.architecture.instances["rec_mux"].p_map.add("mux_sel", "rec_cnt_int(0)")
            else:
                self.architecture.instances["rec_mux"].p_map.add("mux_sel", "rec_cnt_int")
            for i in range(ceil_pow2(self.n_rec_inputs)):
                if i < self.n_rec_inputs:
                    self.architecture.instances["rec_mux"].p_map.add("in"+str(i), "rec_spikes_sampled("+str(i)+")")
                else:
                    self.architecture.instances["rec_mux"].p_map.add("in"+str(i), "'0'")
            self.architecture.instances["rec_mux"].p_map.add("mux_out", "rec_spike")

        # ---- Counters ----
        if self.exc_cnt:
            self.architecture.instances.add(self.exc_cnt, "exc_counter")
            self.architecture.instances["exc_counter"].generic_map()
            self.architecture.instances["exc_counter"].g_map.add("N", "exc_cnt_bitwidth")
            self.architecture.instances["exc_counter"].g_map.add("rst_value", str(2**self.exc_cnt_bitwidth-1 if self.exc_cnt_bitwidth > 0 else 0))
            self.architecture.instances["exc_counter"].port_map()
            self.architecture.instances["exc_counter"].p_map.add("clk", "clk")
            self.architecture.instances["exc_counter"].p_map.add("rst_n", "rst_n")
            self.architecture.instances["exc_counter"].p_map.add("cnt_en", "exc_cnt_en")
            self.architecture.instances["exc_counter"].p_map.add("cnt_rst_n", "exc_cnt_rst_n")
            self.architecture.instances["exc_counter"].p_map.add("cnt_out", "exc_cnt_int")

        if self.inh_cnt:
            self.architecture.instances.add(self.inh_cnt, "inh_counter")
            self.architecture.instances["inh_counter"].generic_map()
            self.architecture.instances["inh_counter"].g_map.add("N", "inh_cnt_bitwidth")
            self.architecture.instances["inh_counter"].g_map.add("rst_value", str(2**self.inh_cnt_bitwidth-1 if self.inh_cnt_bitwidth > 0 else 0))
            self.architecture.instances["inh_counter"].port_map()
            self.architecture.instances["inh_counter"].p_map.add("clk", "clk")
            self.architecture.instances["inh_counter"].p_map.add("rst_n", "rst_n")
            self.architecture.instances["inh_counter"].p_map.add("cnt_en", "inh_cnt_en")
            self.architecture.instances["inh_counter"].p_map.add("cnt_rst_n", "inh_cnt_rst_n")
            self.architecture.instances["inh_counter"].p_map.add("cnt_out", "inh_cnt_int")

        if self.rec_cnt:
            self.architecture.instances.add(self.rec_cnt, "rec_counter")
            self.architecture.instances["rec_counter"].generic_map()
            self.architecture.instances["rec_counter"].g_map.add("N", "rec_cnt_bitwidth")
            self.architecture.instances["rec_counter"].g_map.add("rst_value", str(2**self.rec_cnt_bitwidth-1 if self.rec_cnt_bitwidth > 0 else 0))
            self.architecture.instances["rec_counter"].port_map()
            self.architecture.instances["rec_counter"].p_map.add("clk", "clk")
            self.architecture.instances["rec_counter"].p_map.add("rst_n", "rst_n")
            self.architecture.instances["rec_counter"].p_map.add("cnt_en", "rec_cnt_en")
            self.architecture.instances["rec_counter"].p_map.add("cnt_rst_n", "rec_cnt_rst_n")
            self.architecture.instances["rec_counter"].p_map.add("cnt_out", "rec_cnt_int")

        # ---- Comparators ----
        if self.exc_cmp:
            self.architecture.instances.add(self.exc_cmp, "exc_cmp")
            self.architecture.instances["exc_cmp"].generic_map()
            self.architecture.instances["exc_cmp"].g_map.add("N", "exc_cnt_bitwidth")
            self.architecture.instances["exc_cmp"].port_map()
            self.architecture.instances["exc_cmp"].p_map.add("in0", "exc_cnt_int")
            self.architecture.instances["exc_cmp"].p_map.add("in1", "std_logic_vector(to_unsigned(n_exc_inputs-1, exc_cnt_bitwidth))")
            self.architecture.instances["exc_cmp"].p_map.add("cmp_out", "exc_stop")

        if self.inh_cmp:
            self.architecture.instances.add(self.inh_cmp, "inh_cmp")
            self.architecture.instances["inh_cmp"].generic_map()
            self.architecture.instances["inh_cmp"].g_map.add("N", "inh_cnt_bitwidth")
            self.architecture.instances["inh_cmp"].port_map()
            self.architecture.instances["inh_cmp"].p_map.add("in0", "inh_cnt_int")
            self.architecture.instances["inh_cmp"].p_map.add("in1", "std_logic_vector(to_unsigned(n_inh_inputs-1, inh_cnt_bitwidth))")
            self.architecture.instances["inh_cmp"].p_map.add("cmp_out", "inh_stop")

        if self.rec_cmp:
            self.architecture.instances.add(self.rec_cmp, "rec_cmp")
            self.architecture.instances["rec_cmp"].generic_map()
            self.architecture.instances["rec_cmp"].g_map.add("N", "rec_cnt_bitwidth")
            self.architecture.instances["rec_cmp"].port_map()
            self.architecture.instances["rec_cmp"].p_map.add("in0", "rec_cnt_int")
            self.architecture.instances["rec_cmp"].p_map.add("in1", "std_logic_vector(to_unsigned(n_rec_inputs-1, rec_cnt_bitwidth))")
            self.architecture.instances["rec_cmp"].p_map.add("cmp_out", "rec_stop")

        if debug:
            debug_component(self, debug_list)

    def write_file_all(self, output_dir="output", rm=False):
        write_file_all(self, output_dir=output_dir, rm=rm)