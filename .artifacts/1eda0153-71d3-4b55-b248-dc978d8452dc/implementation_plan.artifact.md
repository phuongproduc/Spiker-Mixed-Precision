# Chạy tiếp Step 4 và Step 5 cho SHD Mixed Precision

Người dùng đã dừng sớm Step 3 và muốn chạy tiếp các bước còn lại (Step 4: Emulation và Step 5: VHDL Export) sử dụng kết quả đã có trong `results_final_v5`.

## Cấu trúc hiện tại
- Script chính: `Tutorials/6_shd/shd_mixed_precision.py`
- Kết quả Step 3: `results_final_v5/final_weights.pt` (đã tồn tại)
- Cấu hình Step 2: `results_final_v5/stage2_ptq_config.json` (đã tồn tại)

## Phân tích script `shd_mixed_precision.py`
Script hiện tại đã có cơ chế kiểm tra sự tồn tại của các file kết quả để bỏ qua các bước trước đó:
- **Step 2**: Bỏ qua nếu `stage2_ptq_config.json` tồn tại.
- **Step 3**: Bỏ qua training nếu `final_weights.pt` tồn tại.

Tuy nhiên, script vẫn thực hiện việc đánh giá Baseline Accuracy (Step 1) mỗi khi chạy, điều này có thể tốn khoảng 30 giây.

## Kế hoạch thực hiện

### 1. Kiểm tra và chuẩn bị
- Xác nhận các file cần thiết trong `results_final_v5`.
- Kiểm tra lại đường dẫn `spiker_mixed` trong script (có vẻ đường dẫn này không còn đúng hoặc đang trỏ sai, vì `spikerplus` nằm trong thư mục `spiker/`). Tôi sẽ cập nhật đường dẫn này để đảm bảo script chạy được.

### 2. Thực thi [MODIFY] [shd_mixed_precision.py](file:///run/media/fuongtan2909/MYDISK/FPGA_SNN_PROJECT/Spiker-public/Tutorials/6_shd/shd_mixed_precision.py)
- Cập nhật đường dẫn import để trỏ chính xác vào bộ thư viện `spikerplus`.
- Đảm bảo script sẽ chạy thẳng vào Step 4 và Step 5.

### 3. Chạy script
- Thực hiện chạy script từ thư mục gốc của dự án.
- Theo dõi `run.log` để xác nhận Step 4 (Integer Emulation) và Step 5 (VHDL Export) hoàn tất.

## Verification Plan

### Manual Verification
- Kiểm tra file `results_final_v5/run.log` để xem kết quả Accuracy của Step 4.
- Kiểm tra sự tồn tại của thư mục `results_final_v5/SpikerSHD_VHDL` chứa các file VHDL đã được export.
- Kiểm tra file `results_final_v5/summary.txt`.
