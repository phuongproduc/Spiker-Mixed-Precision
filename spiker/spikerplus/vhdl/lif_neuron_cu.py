from .spiker_pkg import SpikerPackage
from .vhdl import track_signals, debug_component, sub_components, write_file_all
from .vhdltools.vhdl_block import VHDLblock
from .vhdltools.if_statement import If

class LIFneuronCU(VHDLblock):

    def __init__(self, reset="fixed", debug=False, debug_list=[]):
        self.reset_types = ["fixed", "subtractive", "none", "subtract"]
        if reset not in self.reset_types:
            raise ValueError(str(reset) + " reset type not allowed")
        self.reset = reset
        self.name = "neuron_cu_" + self.reset
        self.spiker_pkg = SpikerPackage()
        self.components = sub_components(self)
        super().__init__(entity_name=self.name)
        self.vhdl(debug=debug, debug_list=debug_list)

    def vhdl(self, debug=False, debug_list=[]):
        self.library.add("ieee")
        self.library["ieee"].package.add("std_logic_1164")
        self.library.add("work")
        self.library["work"].package.add("spiker_pkg")

        # Inputs
        self.entity.port.add(name="clk", direction="in", port_type="std_logic")
        self.entity.port.add(name="rst_n", direction="in", port_type="std_logic")
        self.entity.port.add(name="restart", direction="in", port_type="std_logic")
        self.entity.port.add(name="exc", direction="in", port_type="std_logic")
        self.entity.port.add(name="inh", direction="in", port_type="std_logic")
        self.entity.port.add(name="rec", direction="in", port_type="std_logic")
        self.entity.port.add(name="bias", direction="in", port_type="std_logic") # <-- Tín hiệu kích hoạt Bias
        self.entity.port.add(name="exceed_v_th", direction="in", port_type="std_logic")

        # Outputs
        self.entity.port.add(name="update_sel", direction="out", port_type="std_logic_vector(2 downto 0)") # Tăng lên 3-bit
        self.entity.port.add(name="add_or_sub", direction="out", port_type="std_logic")
        if self.reset == "fixed":
            self.entity.port.add(name="v_update", direction="out", port_type="std_logic")
        self.entity.port.add(name="v_en", direction="out", port_type="std_logic")
        self.entity.port.add(name="v_rst_n", direction="out", port_type="std_logic")
        self.entity.port.add(name="neuron_ready", direction="out", port_type="std_logic")
        self.entity.port.add(name="out_spike", direction="out", port_type="std_logic")

        # Signals
        self.architecture.signal.add(name="present_state", signal_type="neuron_states")
        self.architecture.signal.add(name="next_state", signal_type="neuron_states")

        # State transition
        self.architecture.processes.add("state_transition")
        self.architecture.processes["state_transition"].sensitivity_list.add("clk")
        self.architecture.processes["state_transition"].sensitivity_list.add("rst_n")
        self.architecture.processes["state_transition"].if_list.add()
        self.architecture.processes["state_transition"].if_list[0]._if_.conditions.add("rst_n = '0'")
        self.architecture.processes["state_transition"].if_list[0]._if_.body.add("present_state <= reset;")
        self.architecture.processes["state_transition"].if_list[0]._elsif_.add()
        self.architecture.processes["state_transition"].if_list[0]._elsif_[0].conditions.add("clk'event")
        self.architecture.processes["state_transition"].if_list[0]._elsif_[0].conditions.add("clk = '1'", "and")
        self.architecture.processes["state_transition"].if_list[0]._elsif_[0].body.add("present_state <= next_state;")

        # State evaluation
        self.architecture.processes.add("state_evaluation")
        self.architecture.processes["state_evaluation"].sensitivity_list.add("present_state")
        self.architecture.processes["state_evaluation"].sensitivity_list.add("restart")
        self.architecture.processes["state_evaluation"].sensitivity_list.add("exc")
        self.architecture.processes["state_evaluation"].sensitivity_list.add("inh")
        self.architecture.processes["state_evaluation"].sensitivity_list.add("rec")
        self.architecture.processes["state_evaluation"].sensitivity_list.add("exceed_v_th")
        self.architecture.processes["state_evaluation"].case_list.add("present_state")
        for state in self.spiker_pkg.pkg_dec.type_list["neuron_states"].typeElement:
            self.architecture.processes["state_evaluation"].case_list["present_state"].when_list.add(state)

        # reset
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["reset"].body.add("next_state <= idle;")

        # idle
        # Kiểm tra rec > exc > inh
        inh_check = If()
        inh_check._if_.conditions.add("inh = '1'")
        inh_check._if_.body.add("next_state <= inhibit;")
        inh_check._else_.body.add("next_state <= excite;")

        exc_check = If()
        exc_check._if_.conditions.add("exc = '1'")
        exc_check._if_.body.add(inh_check)
        exc_check._else_.body.add("next_state <= idle;")

        rec_check = If()
        rec_check._if_.conditions.add("rec = '1'")
        rec_check._if_.body.add("next_state <= rec_phase;")
        rec_check._else_.body.add(exc_check)

        bias_check = If()
        bias_check._if_.conditions.add("bias = '1'")
        bias_check._if_.body.add("next_state <= bias_phase;")
        bias_check._else_.body.add(rec_check)

        restart_check = If()
        restart_check._if_.conditions.add("restart = '1'")
        restart_check._if_.body.add("next_state <= init;")
        restart_check._else_.body.add(bias_check)

        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["idle"].body.add(restart_check)

        # init
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["init"].body.add("next_state <= idle;")

        # excite
        exc_check2 = If()
        exc_check2._if_.conditions.add("exc = '1'")
        exc_check2._if_.body.add("next_state <= excite;")
        exc_check2._else_.body.add("next_state <= idle;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["excite"].body.add(exc_check2)

        # inhibit
        inh_check2 = If()
        inh_check2._if_.conditions.add("inh = '1'")
        inh_check2._if_.body.add("next_state <= inhibit;")
        inh_check2._else_.body.add("next_state <= idle;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["inhibit"].body.add(inh_check2)

        # rec_phase (mới)
        rec_check2 = If()
        rec_check2._if_.conditions.add("rec = '1'")
        rec_check2._if_.body.add("next_state <= rec_phase;")
        rec_check2._else_.body.add("next_state <= idle;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["rec_phase"].body.add(rec_check2)

        # bias_phase (mới)
        bias_check2 = If()
        bias_check2._if_.conditions.add("bias = '1'")
        bias_check2._if_.body.add("next_state <= bias_phase;")
        bias_check2._else_.body.add("next_state <= idle;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["bias_phase"].body.add(bias_check2)

        # leak
        exc_inh_check = If()
        exc_inh_check._if_.conditions.add("exc = '1'")
        exc_inh_check._if_.conditions.add("inh = '1'", "and")
        exc_inh_check._if_.body.add("next_state <= leak;")
        exc_inh_check._else_.body.add("next_state <= idle;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["leak"].body.add(exc_inh_check)

        # fire
        exc_inh_check2 = If()
        exc_inh_check2._if_.conditions.add("exc = '1'")
        exc_inh_check2._if_.conditions.add("inh = '1'", "and")
        exc_inh_check2._if_.body.add("next_state <= leak;")
        exc_inh_check2._else_.body.add("next_state <= idle;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["fire"].body.add(exc_inh_check2)

        self.architecture.processes["state_evaluation"].case_list["present_state"].others.body.add("next_state <= reset;")

        # Output evaluation
        self.architecture.processes.add("output_evaluation")
        self.architecture.processes["output_evaluation"].sensitivity_list.add("present_state")
        self.architecture.processes["output_evaluation"].bodyHeader.add("update_sel <= \"001\";") # Mặc định là Leak
        self.architecture.processes["output_evaluation"].bodyHeader.add("add_or_sub <= '0';")
        if self.reset == "fixed":
            self.architecture.processes["output_evaluation"].bodyHeader.add("v_update <= '1';")
        self.architecture.processes["output_evaluation"].bodyHeader.add("v_en <= '0';")
        self.architecture.processes["output_evaluation"].bodyHeader.add("v_rst_n <= '1';")
        self.architecture.processes["output_evaluation"].bodyHeader.add("out_spike <= '0';")
        self.architecture.processes["output_evaluation"].bodyHeader.add("neuron_ready <= '0';")

        self.architecture.processes["output_evaluation"].case_list.add("present_state")
        for state in self.spiker_pkg.pkg_dec.type_list["neuron_states"].typeElement:
            self.architecture.processes["output_evaluation"].case_list["present_state"].when_list.add(state)

        # reset
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["reset"].body.add("v_rst_n <= '0';")
        # idle
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["idle"].body.add("neuron_ready <= '1';")
        # init
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["init"].body.add("v_rst_n <= '0';")
        # excite
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["excite"].body.add("update_sel <= \"010\";")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["excite"].body.add("v_en <= '1';")
        # inhibit
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inhibit"].body.add("update_sel <= \"011\";")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inhibit"].body.add("v_en <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inhibit"].body.add("add_or_sub <= '1';")
        # rec_phase
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_phase"].body.add("update_sel <= \"011\";")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_phase"].body.add("v_en <= '1';")
        # bias_phase (Mới - in0)
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["bias_phase"].body.add("update_sel <= \"000\";")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["bias_phase"].body.add("v_en <= '1';")
        # leak
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["leak"].body.add("update_sel <= \"001\";")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["leak"].body.add("add_or_sub <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["leak"].body.add("v_en <= '1';")
        # fire
        if self.reset == "fixed":
            self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["fire"].body.add("v_update <= '0';")
        elif self.reset == "subtractive":
            self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["fire"].body.add("update_sel <= \"100\";") # in4 = v_th
            self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["fire"].body.add("add_or_sub <= '1';")

        self.architecture.processes["output_evaluation"].case_list["present_state"].others.body.add("v_rst_n <= '0';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["fire"].body.add("v_en <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["fire"].body.add("out_spike <= '1';")

        self.architecture.processes["output_evaluation"].case_list["present_state"].others.body.add("v_rst_n <= '0';")

        if debug:
            debug_component(self, debug_list)

    def write_file_all(self, output_dir="output", rm=False):
        write_file_all(self, output_dir=output_dir, rm=rm)