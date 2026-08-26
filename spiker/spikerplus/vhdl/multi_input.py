from math import log2
from .multi_input_dp import MultiInputDP
from .multi_input_cu import MultiInputCU
from .testbench import Testbench
from .spiker_pkg import SpikerPackage
from .vhdl import track_signals, debug_component, sub_components, write_file_all
from .utils import ceil_pow2
from .vhdltools.vhdl_block import VHDLblock

class MultiInput(VHDLblock):
    def __init__(self, n_exc_inputs=2, n_inh_inputs=2, n_rec_inputs=0, debug=False, debug_list=[]):
        self.name = "multi_input_{}_exc_{}_inh_{}_rec".format(
            n_exc_inputs, n_inh_inputs, n_rec_inputs)

        self.n_exc_inputs = n_exc_inputs
        self.n_inh_inputs = n_inh_inputs
        self.n_rec_inputs = n_rec_inputs

        self.exc_cnt_bitwidth = int(log2(ceil_pow2(n_exc_inputs))) if n_exc_inputs > 0 else 0
        self.inh_cnt_bitwidth = int(log2(ceil_pow2(n_inh_inputs))) if n_inh_inputs > 0 else 0
        self.rec_cnt_bitwidth = int(log2(ceil_pow2(n_rec_inputs))) if n_rec_inputs > 0 else 0

        self.spiker_pkg = SpikerPackage()

        self.datapath = MultiInputDP(
            n_exc_inputs=n_exc_inputs,
            n_inh_inputs=n_inh_inputs,
            n_rec_inputs=n_rec_inputs,
            debug=debug,
            debug_list=debug_list
        )
        self.control_unit = MultiInputCU(
            debug=debug,
            debug_list=debug_list
        )
        self.components = sub_components(self)
        super().__init__(entity_name=self.name)
        self.vhdl(debug=debug, debug_list=debug_list)

    def vhdl(self, debug=False, debug_list=[]):
        self.library.add("ieee")
        self.library["ieee"].package.add("std_logic_1164")
        self.library.add("work")
        self.library["work"].package.add("spiker_pkg")

        # Generics
        self.entity.generic.add(name="n_exc_inputs", gen_type="integer", value=str(self.n_exc_inputs))
        self.entity.generic.add(name="n_inh_inputs", gen_type="integer", value=str(self.n_inh_inputs))
        self.entity.generic.add(name="n_rec_inputs", gen_type="integer", value=str(self.n_rec_inputs))
        self.entity.generic.add(name="exc_cnt_bitwidth", gen_type="integer", value=str(self.exc_cnt_bitwidth))
        self.entity.generic.add(name="inh_cnt_bitwidth", gen_type="integer", value=str(self.inh_cnt_bitwidth))
        self.entity.generic.add(name="rec_cnt_bitwidth", gen_type="integer", value=str(self.rec_cnt_bitwidth))

        # Input controls
        self.entity.port.add(name="clk", direction="in", port_type="std_logic")
        self.entity.port.add(name="rst_n", direction="in", port_type="std_logic")
        self.entity.port.add(name="restart", direction="in", port_type="std_logic")
        self.entity.port.add(name="start", direction="in", port_type="std_logic")

        # Input spikes
        self.entity.port.add(name="exc_spikes", direction="in",
                             port_type="std_logic_vector(n_exc_inputs-1 downto 0)")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_spikes", direction="in",
                                 port_type="std_logic_vector(n_inh_inputs-1 downto 0)")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_spikes", direction="in",
                                 port_type="std_logic_vector(n_rec_inputs-1 downto 0)")

        self.entity.port.add(name="neurons_ready", direction="in", port_type="std_logic")

        # Outputs
        self.entity.port.add(name="exc_cnt", direction="out",
                             port_type="std_logic_vector(exc_cnt_bitwidth-1 downto 0)")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh_cnt", direction="out",
                                 port_type="std_logic_vector(inh_cnt_bitwidth-1 downto 0)")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec_cnt", direction="out",
                                 port_type="std_logic_vector(rec_cnt_bitwidth-1 downto 0)")

        self.entity.port.add(name="ready", direction="out", port_type="std_logic")
        self.entity.port.add(name="neuron_restart", direction="out", port_type="std_logic")
        self.entity.port.add(name="exc", direction="out", port_type="std_logic")
        if self.n_inh_inputs > 0:
            self.entity.port.add(name="inh", direction="out", port_type="std_logic")
        if self.n_rec_inputs > 0:
            self.entity.port.add(name="rec", direction="out", port_type="std_logic")
        self.entity.port.add(name="out_sample", direction="out", port_type="std_logic")
        self.entity.port.add(name="exc_spike", direction="out", port_type="std_logic")
        self.entity.port.add(name="inh_spike", direction="out", port_type="std_logic")
        self.entity.port.add(name="rec_spike", direction="out", port_type="std_logic")
        self.entity.port.add(name="bias", direction="out", port_type="std_logic") # <-- Port mới

        # Internal signals
        sigs = [
            ("spike_sample", "std_logic"),
            ("spike_rst_n", "std_logic"),
            ("exc_cnt_en", "std_logic"),
            ("exc_cnt_rst_n", "std_logic"),
            ("inh_cnt_en", "std_logic"),
            ("inh_cnt_rst_n", "std_logic"),
            ("rec_cnt_en", "std_logic"),
            ("rec_cnt_rst_n", "std_logic"),
            ("exc_yes", "std_logic"),
            ("exc_stop", "std_logic"),
            ("inh_yes", "std_logic"),
            ("inh_stop", "std_logic"),
            ("rec_yes", "std_logic"),
            ("rec_stop", "std_logic")
        ]
        for name, typ in sigs:
            self.architecture.signal.add(name=name, signal_type=typ)

        self.architecture.bodyCodeHeader.add("out_sample <= spike_sample;")

        # Datapath instance
        self.architecture.instances.add(self.datapath, "datapath")
        self.architecture.component.add(self.datapath)
        self.architecture.instances["datapath"].generic_map()
        self.architecture.instances["datapath"].port_map()
        self.architecture.instances["datapath"].generic_map()
        self.architecture.instances["datapath"].port_map()
        self.architecture.instances["datapath"].p_map.add("clk", "clk")
        self.architecture.instances["datapath"].p_map.add("rst_n", "rst_n")
        self.architecture.instances["datapath"].p_map.add("exc_spikes", "exc_spikes")

        self.architecture.instances["datapath"].p_map.add("exc_sample", "spike_sample")

        self.architecture.instances["datapath"].p_map.add("exc_rst_n", "spike_rst_n")

        self.architecture.instances["datapath"].p_map.add("exc_cnt_en", "exc_cnt_en")

        self.architecture.instances["datapath"].p_map.add("exc_cnt_rst_n", "exc_cnt_rst_n")
        if self.n_inh_inputs > 0:
            self.architecture.instances["datapath"].p_map.add("inh_spikes", "inh_spikes")
            self.architecture.instances["datapath"].p_map.add("inh_sample", "spike_sample")
            self.architecture.instances["datapath"].p_map.add("inh_rst_n", "spike_rst_n")
            self.architecture.instances["datapath"].p_map.add("inh_cnt_en", "inh_cnt_en")
            self.architecture.instances["datapath"].p_map.add("inh_cnt_rst_n", "inh_cnt_rst_n")
        if self.n_rec_inputs > 0:
            self.architecture.instances["datapath"].p_map.add("rec_spikes", "rec_spikes")
            self.architecture.instances["datapath"].p_map.add("rec_sample", "spike_sample")
            self.architecture.instances["datapath"].p_map.add("rec_rst_n", "spike_rst_n")
            self.architecture.instances["datapath"].p_map.add("rec_cnt_en", "rec_cnt_en")
            self.architecture.instances["datapath"].p_map.add("rec_cnt_rst_n", "rec_cnt_rst_n")

        # Outputs from datapath
        self.architecture.instances["datapath"].p_map.add("exc_yes", "exc_yes")
        self.architecture.instances["datapath"].p_map.add("exc_stop", "exc_stop")
        self.architecture.instances["datapath"].p_map.add("exc_cnt", "exc_cnt")
        self.architecture.instances["datapath"].p_map.add("exc_spike", "exc_spike")

        if self.n_inh_inputs > 0:
            self.architecture.instances["datapath"].p_map.add("inh_yes", "inh_yes")
            self.architecture.instances["datapath"].p_map.add("inh_stop", "inh_stop")
            self.architecture.instances["datapath"].p_map.add("inh_cnt", "inh_cnt")
            self.architecture.instances["datapath"].p_map.add("inh_spike", "inh_spike")
        if self.n_rec_inputs > 0:
            self.architecture.instances["datapath"].p_map.add("rec_yes", "rec_yes")
            self.architecture.instances["datapath"].p_map.add("rec_stop", "rec_stop")
            self.architecture.instances["datapath"].p_map.add("rec_cnt", "rec_cnt")
            self.architecture.instances["datapath"].p_map.add("rec_spike", "rec_spike")

        # Control unit instance
        self.architecture.instances.add(self.control_unit, "control_unit")
        self.architecture.component.add(self.control_unit)
        self.architecture.instances["control_unit"].generic_map()
        self.architecture.instances["control_unit"].port_map()
        self.architecture.instances["control_unit"].generic_map()
        self.architecture.instances["control_unit"].port_map()
        self.architecture.instances["control_unit"].p_map.add("clk", "clk")
        self.architecture.instances["control_unit"].p_map.add("rst_n", "rst_n")
        self.architecture.instances["control_unit"].p_map.add("restart", "restart")
        self.architecture.instances["control_unit"].p_map.add("start", "start")
        self.architecture.instances["control_unit"].p_map.add("neurons_ready", "neurons_ready")

        # Inputs from datapath to control
        self.architecture.instances["control_unit"].p_map.add("exc_yes", "exc_yes")
        self.architecture.instances["control_unit"].p_map.add("exc_stop", "exc_stop")
        if self.n_inh_inputs > 0:
            self.architecture.instances["control_unit"].p_map.add("inh_yes", "inh_yes")
            self.architecture.instances["control_unit"].p_map.add("inh_stop", "inh_stop")
        if self.n_rec_inputs > 0:
            self.architecture.instances["control_unit"].p_map.add("rec_yes", "rec_yes")
            self.architecture.instances["control_unit"].p_map.add("rec_stop", "rec_stop")

        # Outputs from control to datapath
        self.architecture.instances["control_unit"].p_map.add("exc_cnt_en", "exc_cnt_en")
        self.architecture.instances["control_unit"].p_map.add("exc_cnt_rst_n", "exc_cnt_rst_n")
        if self.n_inh_inputs > 0:
            self.architecture.instances["control_unit"].p_map.add("inh_cnt_en", "inh_cnt_en")
            self.architecture.instances["control_unit"].p_map.add("inh_cnt_rst_n", "inh_cnt_rst_n")
        if self.n_rec_inputs > 0:
            self.architecture.instances["control_unit"].p_map.add("rec_cnt_en", "rec_cnt_en")
            self.architecture.instances["control_unit"].p_map.add("rec_cnt_rst_n", "rec_cnt_rst_n")

        # Control outputs (external)
        self.architecture.instances["control_unit"].p_map.add("spike_sample", "spike_sample")
        self.architecture.instances["control_unit"].p_map.add("spike_rst_n", "spike_rst_n")
        self.architecture.instances["control_unit"].p_map.add("neuron_restart", "neuron_restart")
        self.architecture.instances["control_unit"].p_map.add("ready", "ready")
        self.architecture.instances["control_unit"].p_map.add("bias", "bias") # <-- Kết nối

        # Remove auto-mapped ports that have no corresponding signal
        # when inhibitory/recurrent inputs are absent (ports not declared)
        if self.n_inh_inputs == 0:
            # 'inh' output port of control_unit has no target signal in parent
            for k in ["inh", "inh_spike"]:
                if k in self.architecture.instances["control_unit"].p_map:
                    del self.architecture.instances["control_unit"].p_map[k]
        if self.n_rec_inputs == 0:
            # 'rec' output port of control_unit has no target signal in parent
            for k in ["rec", "rec_spike"]:
                if k in self.architecture.instances["control_unit"].p_map:
                    del self.architecture.instances["control_unit"].p_map[k]

        self.architecture.instances["control_unit"].p_map.add("exc", "exc")
        if self.n_inh_inputs > 0:
            self.architecture.instances["control_unit"].p_map.add("inh", "inh")
        if self.n_rec_inputs > 0:
            self.architecture.instances["control_unit"].p_map.add("rec", "rec")
        if self.n_inh_inputs == 0:
            self.architecture.bodyCodeHeader.add("inh_yes <= '0';")
            self.architecture.bodyCodeHeader.add("inh_stop <= '0';")
            self.architecture.bodyCodeHeader.add("inh_spike <= '0';")
        if self.n_rec_inputs == 0:
            self.architecture.bodyCodeHeader.add("rec_yes <= '0';")
            self.architecture.bodyCodeHeader.add("rec_stop <= '0';")
            self.architecture.bodyCodeHeader.add("rec_spike <= '0';")
        if debug:
            debug_component(self, debug_list)

    def write_file_all(self, output_dir="output", rm=False):
        write_file_all(self, output_dir=output_dir, rm=rm)