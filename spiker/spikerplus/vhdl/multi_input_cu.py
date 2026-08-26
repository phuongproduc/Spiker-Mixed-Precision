from .spiker_pkg import SpikerPackage
from .vhdl import track_signals, debug_component, sub_components, write_file_all

from .vhdltools.vhdl_block import VHDLblock
from .vhdltools.if_statement import If

class MultiInputCU(VHDLblock):

    def __init__(self, debug=False, debug_list=[]):
        self.name = "multi_input_cu"
        self.spiker_pkg = SpikerPackage()
        self.components = sub_components(self)
        super().__init__(entity_name=self.name)
        self.vhdl(debug=debug, debug_list=debug_list)

    def vhdl(self, debug=False, debug_list=[]):
        # Libraries
        self.library.add("ieee")
        self.library["ieee"].package.add("std_logic_1164")
        self.library.add("work")
        self.library["work"].package.add("spiker_pkg")

        # ===== Ports =====
        # Input from outside
        self.entity.port.add(name="clk", direction="in", port_type="std_logic")
        self.entity.port.add(name="rst_n", direction="in", port_type="std_logic")
        self.entity.port.add(name="restart", direction="in", port_type="std_logic")
        self.entity.port.add(name="start", direction="in", port_type="std_logic")
        self.entity.port.add(name="neurons_ready", direction="in", port_type="std_logic")

        # Input from datapath (3 kênh)
        self.entity.port.add(name="exc_yes", direction="in", port_type="std_logic")
        self.entity.port.add(name="exc_stop", direction="in", port_type="std_logic")
        self.entity.port.add(name="inh_yes", direction="in", port_type="std_logic")
        self.entity.port.add(name="inh_stop", direction="in", port_type="std_logic")
        self.entity.port.add(name="rec_yes", direction="in", port_type="std_logic")   # thêm
        self.entity.port.add(name="rec_stop", direction="in", port_type="std_logic") # thêm

        # Output towards datapath
        self.entity.port.add(name="exc_cnt_en", direction="out", port_type="std_logic")
        self.entity.port.add(name="exc_cnt_rst_n", direction="out", port_type="std_logic")
        self.entity.port.add(name="inh_cnt_en", direction="out", port_type="std_logic")
        self.entity.port.add(name="inh_cnt_rst_n", direction="out", port_type="std_logic")
        self.entity.port.add(name="rec_cnt_en", direction="out", port_type="std_logic")     # thêm
        self.entity.port.add(name="rec_cnt_rst_n", direction="out", port_type="std_logic") # thêm

        self.entity.port.add(name="exc", direction="out", port_type="std_logic")
        self.entity.port.add(name="inh", direction="out", port_type="std_logic")
        self.entity.port.add(name="rec", direction="out", port_type="std_logic")  # thêm
        self.entity.port.add(name="bias", direction="out", port_type="std_logic") # <-- Output mới kích hoạt bias của neuron

        self.entity.port.add(name="spike_sample", direction="out", port_type="std_logic")
        self.entity.port.add(name="spike_rst_n", direction="out", port_type="std_logic")
        self.entity.port.add(name="neuron_restart", direction="out", port_type="std_logic")
        self.entity.port.add(name="ready", direction="out", port_type="std_logic")

        # ===== Signals =====
        self.architecture.signal.add(name="present_state", signal_type="mi_states")
        self.architecture.signal.add(name="next_state", signal_type="mi_states")

        # ===== State transition process =====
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

        # ===== State evaluation (FSM) =====
        self.architecture.processes.add("state_evaluation")
        self.architecture.processes["state_evaluation"].sensitivity_list.add("present_state")
        for key in self.entity.port:
            if self.entity.port[key].direction == "in" and key not in ("clk", "rst_n"):
                self.architecture.processes["state_evaluation"].sensitivity_list.add(key)

        self.architecture.processes["state_evaluation"].case_list.add("present_state")
        for state in self.spiker_pkg.pkg_dec.type_list["mi_states"].typeElement:
            self.architecture.processes["state_evaluation"].case_list["present_state"].when_list.add(state)

        # ---- Các trạng thái ----
        # reset
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["reset"].body.add("next_state <= idle_wait;")

        # idle_wait
        nr_check = If()
        nr_check._if_.conditions.add("neurons_ready = '1'")
        nr_check._if_.body.add("next_state <= idle;")
        nr_check._else_.body.add("next_state <= idle_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["idle_wait"].body.add(nr_check)

        # idle
        start_check = If()
        start_check._if_.conditions.add("start = '1'")
        start_check._if_.body.add("next_state <= sample;")
        start_check._else_.body.add("next_state <= idle;")
        restart_check = If()
        restart_check._if_.conditions.add("restart = '1'")
        restart_check._if_.body.add("next_state <= init_wait;")
        restart_check._else_.body.add(start_check)
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["idle"].body.add(restart_check)

        # init_wait
        nr_check2 = If()
        nr_check2._if_.conditions.add("neurons_ready = '1'")
        nr_check2._if_.body.add("next_state <= init;")
        nr_check2._else_.body.add("next_state <= init_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["init_wait"].body.add(nr_check2)

        # init
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["init"].body.add("next_state <= idle;")

        # sample -> bias_wait
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["sample"].body.add("next_state <= bias_wait;")

        # bias_wait
        bw_check = If()
        bw_check._if_.conditions.add("neurons_ready = '1'")
        bw_check._if_.body.add("next_state <= bias_update;")
        bw_check._else_.body.add("next_state <= bias_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["bias_wait"].body.add(bw_check)

        # bias_update (Sau khi cộng Bias xong mới kiểm tra Spike)
        # Xác định kênh nào có spike: ưu tiên exc -> inh -> rec
        sample_body = If()
        sample_body._if_.conditions.add("exc_yes = '1'")
        # nếu exc có spike
        if_exc = If()
        if_exc._if_.conditions.add("inh_yes = '1'")
        if_exc._if_.body.add("next_state <= exc_inh_wait;")
        if_exc._else_.body.add("next_state <= exc_wait;")
        sample_body._if_.body.add(if_exc)
        # nếu không có exc
        if_inh = If()
        if_inh._if_.conditions.add("inh_yes = '1'")
        # nếu inh có spike, kiểm tra rec
        if_inh_rec = If()
        if_inh_rec._if_.conditions.add("rec_yes = '1'")
        if_inh_rec._if_.body.add("next_state <= inh_rec_wait;")
        if_inh_rec._else_.body.add("next_state <= inh_wait;")
        if_inh._if_.body.add(if_inh_rec)
        # nếu không có inh
        if_rec_only = If()
        if_rec_only._if_.conditions.add("rec_yes = '1'")
        if_rec_only._if_.body.add("next_state <= rec_wait;")
        if_rec_only._else_.body.add("next_state <= idle;")
        if_inh._else_.body.add(if_rec_only)
        sample_body._else_.body.add(if_inh)
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["bias_update"].body.add(sample_body)

        # --- Các trạng thái cho rec ---
        # rec_wait
        nr_check_rec = If()
        nr_check_rec._if_.conditions.add("neurons_ready = '1'")
        nr_check_rec._if_.body.add("next_state <= rec_update;")
        nr_check_rec._else_.body.add("next_state <= rec_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["rec_wait"].body.add(nr_check_rec)

        # rec_update
        rec_stop_check = If()
        rec_stop_check._if_.conditions.add("rec_stop = '1'")
        rec_stop_check._if_.body.add("next_state <= idle;")
        rec_stop_check._else_.body.add("next_state <= rec_update;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["rec_update"].body.add(rec_stop_check)

        # ---- Các trạng thái cho exc_inh_rec (cả 3 kênh) ----
        # exc_inh_wait (đã có)
        nr_check_exc_inh = If()
        nr_check_exc_inh._if_.conditions.add("neurons_ready = '1'")
        nr_check_exc_inh._if_.body.add("next_state <= exc_update_full;")
        nr_check_exc_inh._else_.body.add("next_state <= exc_inh_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["exc_inh_wait"].body.add(nr_check_exc_inh)
        # exc_update_full
        exc_update_full_check = If()
        exc_update_full_check._if_.conditions.add("exc_stop = '1'")
        exc_update_full_check._if_.body.add("next_state <= inh_wait_full;")
        exc_update_full_check._else_.body.add("next_state <= exc_update_full;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["exc_update_full"].body.add(exc_update_full_check)
        # inh_wait_full
        nr_check_inh_full = If()
        nr_check_inh_full._if_.conditions.add("neurons_ready = '1'")
        nr_check_inh_full._if_.body.add("next_state <= inh_update_full;")
        nr_check_inh_full._else_.body.add("next_state <= inh_wait_full;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["inh_wait_full"].body.add(nr_check_inh_full)
        # inh_update_full
        inh_update_full_check = If()
        inh_update_full_check._if_.conditions.add("inh_stop = '1'")
        inh_update_full_check._if_.body.add("next_state <= rec_wait_full;")
        inh_update_full_check._else_.body.add("next_state <= inh_update_full;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["inh_update_full"].body.add(inh_update_full_check)

        # rec_wait_full (mới)
        nr_check_rec_full = If()
        nr_check_rec_full._if_.conditions.add("neurons_ready = '1'")
        nr_check_rec_full._if_.body.add("next_state <= rec_update_full;")
        nr_check_rec_full._else_.body.add("next_state <= rec_wait_full;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["rec_wait_full"].body.add(nr_check_rec_full)

        # rec_update_full (mới)
        rec_update_full_check = If()
        rec_update_full_check._if_.conditions.add("rec_stop = '1'")
        rec_update_full_check._if_.body.add("next_state <= idle;")
        rec_update_full_check._else_.body.add("next_state <= rec_update_full;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["rec_update_full"].body.add(rec_update_full_check)

        # ---- Các trạng thái cho exc_wait, exc_update (đã có) ----
        # exc_wait
        nr_check_exc = If()
        nr_check_exc._if_.conditions.add("neurons_ready = '1'")
        nr_check_exc._if_.body.add("next_state <= exc_update;")
        nr_check_exc._else_.body.add("next_state <= exc_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["exc_wait"].body.add(nr_check_exc)
        # exc_update
        exc_update_check = If()
        exc_update_check._if_.conditions.add("exc_stop = '1'")
        exc_update_check._if_.body.add("next_state <= idle;")
        exc_update_check._else_.body.add("next_state <= exc_update;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["exc_update"].body.add(exc_update_check)

        # inh_wait, inh_update
        nr_check_inh = If()
        nr_check_inh._if_.conditions.add("neurons_ready = '1'")
        nr_check_inh._if_.body.add("next_state <= inh_update;")
        nr_check_inh._else_.body.add("next_state <= inh_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["inh_wait"].body.add(nr_check_inh)
        inh_update_check = If()
        inh_update_check._if_.conditions.add("inh_stop = '1'")
        inh_update_check._if_.body.add("next_state <= idle;")
        inh_update_check._else_.body.add("next_state <= inh_update;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["inh_update"].body.add(inh_update_check)

        # inh_rec_wait (mới, cho trường hợp có cả inh và rec)
        nr_check_inh_rec = If()
        nr_check_inh_rec._if_.conditions.add("neurons_ready = '1'")
        nr_check_inh_rec._if_.body.add("next_state <= inh_rec_update;")
        nr_check_inh_rec._else_.body.add("next_state <= inh_rec_wait;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["inh_rec_wait"].body.add(nr_check_inh_rec)

        # inh_rec_update (mới)
        # Ưu tiên inh trước, sau đó rec
        inh_rec_body = If()
        inh_rec_body._if_.conditions.add("inh_stop = '1'")
        inh_rec_body._if_.body.add("next_state <= rec_wait;")
        inh_rec_body._else_.body.add("next_state <= inh_rec_update;")
        self.architecture.processes["state_evaluation"].case_list["present_state"].when_list["inh_rec_update"].body.add(inh_rec_body)

        # others
        self.architecture.processes["state_evaluation"].case_list["present_state"].others.body.add("next_state <= reset;")

        # ===== Output evaluation =====
        self.architecture.processes.add("output_evaluation")
        self.architecture.processes["output_evaluation"].sensitivity_list.add("present_state")

        # Default values
        defaults = [
            "exc_cnt_en <= '0';", "exc_cnt_rst_n <= '0';",
            "inh_cnt_en <= '0';", "inh_cnt_rst_n <= '0';",
            "rec_cnt_en <= '0';", "rec_cnt_rst_n <= '0';",
            "exc <= '0';", "inh <= '0';", "rec <= '0';", "bias <= '0';",
            "spike_sample <= '0';", "spike_rst_n <= '1';",
            "neuron_restart <= '0';", "ready <= '0';"
        ]
        for line in defaults:
            self.architecture.processes["output_evaluation"].bodyHeader.add(line)

        self.architecture.processes["output_evaluation"].case_list.add("present_state")
        for state in self.spiker_pkg.pkg_dec.type_list["mi_states"].typeElement:
            self.architecture.processes["output_evaluation"].case_list["present_state"].when_list.add(state)

        # --- reset ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["reset"].body.add("exc_cnt_rst_n <= '0';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["reset"].body.add("inh_cnt_rst_n <= '0';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["reset"].body.add("rec_cnt_rst_n <= '0';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["reset"].body.add("spike_rst_n <= '0';")

        # --- idle_wait ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["idle_wait"].body.add("ready <= '0';")

        # --- idle ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["idle"].body.add("ready <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["idle"].body.add("spike_rst_n <= '0';")

        # --- init_wait ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["init_wait"].body.add("ready <= '0';")

        # --- init ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["init"].body.add("neuron_restart <= '1';")

        # --- sample ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["sample"].body.add("exc <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["sample"].body.add("inh <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["sample"].body.add("rec <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["sample"].body.add("spike_sample <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["sample"].body.add("ready <= '0';")

        # --- bias_wait ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["bias_wait"].body.add("ready <= '0';")

        # --- bias_update ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["bias_update"].body.add("bias <= '1';")

        # --- exc_inh_wait ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_inh_wait"].body.add("ready <= '0';")

        # --- exc_update_full ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_update_full"].body.add("exc <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_update_full"].body.add("exc_cnt_rst_n <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_update_full"].body.add("exc_cnt_en <= '1';")

        # --- inh_wait_full ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_wait_full"].body.add("ready <= '0';")

        # --- inh_update_full ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_update_full"].body.add("inh <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_update_full"].body.add("inh_cnt_en <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_update_full"].body.add("inh_cnt_rst_n <= '1';")

        # --- rec_wait_full --- (mới)
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_wait_full"].body.add("ready <= '0';")

        # --- rec_update_full --- (mới)
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_update_full"].body.add("rec <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_update_full"].body.add("rec_cnt_en <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_update_full"].body.add("rec_cnt_rst_n <= '1';")

        # --- exc_wait ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_wait"].body.add("ready <= '0';")

        # --- exc_update ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_update"].body.add("exc <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_update"].body.add("exc_cnt_rst_n <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["exc_update"].body.add("exc_cnt_en <= '1';")

        # --- inh_wait ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_wait"].body.add("ready <= '0';")

        # --- inh_update ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_update"].body.add("inh <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_update"].body.add("inh_cnt_en <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_update"].body.add("inh_cnt_rst_n <= '1';")

        # --- rec_wait --- (mới)
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_wait"].body.add("ready <= '0';")

        # --- rec_update --- (mới)
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_update"].body.add("rec <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_update"].body.add("rec_cnt_en <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["rec_update"].body.add("rec_cnt_rst_n <= '1';")

        # --- inh_rec_wait --- (mới)
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_rec_wait"].body.add("ready <= '0';")

        # --- inh_rec_update --- (mới)
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_rec_update"].body.add("inh <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_rec_update"].body.add("inh_cnt_en <= '1';")
        self.architecture.processes["output_evaluation"].case_list["present_state"].when_list["inh_rec_update"].body.add("inh_cnt_rst_n <= '1';")
        # Lưu ý: rec sẽ được xử lý trong rec_update sau khi inh_update kết thúc

        # --- others ---
        self.architecture.processes["output_evaluation"].case_list["present_state"].others.body.add("spike_rst_n <= '0';")

        # Debug
        if debug:
            debug_component(self, debug_list)

    def write_file_all(self, output_dir="output", rm=False):
        write_file_all(self, output_dir=output_dir, rm=rm)