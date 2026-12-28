# DATASET_POLICY.md — Chính sách Dữ liệu, License & Chống Rò rỉ Train/Test

## 1. Quy tắc Bắt buộc (Zero Data Leakage)
1. **Không bao giờ trộn dữ liệu Train và Test.**
2. **Mọi bảng đánh giá định lượng phải ghi rõ:** Tên dataset, phiên bản/nguồn, loại Ground Truth (`Official Laser STL` vs `49-view Teacher Proxy` vs `Synthetic Exact 3D Mesh`), tập split, số lượng mẫu và `random_seed`.
3. **Không đánh đồng hình học AI dự đoán với hình học quan sát thực tế** (`Observed` vs `Inferred` vs `Uncertain`).

## 2. Nhánh DTU MVS (`data_dtu/`)
- **Dữ liệu hiện có trên máy:** `data_dtu/dtu_test/` gồm **22 cảnh thuộc tập đánh giá DTU** (`scan1..scan118`, nguồn công khai học thuật DTU Robot Image Dataset — Technical University of Denmark, mục đích nghiên cứu phi thương mại).
- **Dữ liệu dẫn xuất đã tạo (`data_dtu/ml_dataset/`):**
  - `complete_ply/*_49v.ply`: Point cloud mật độ cao từ 49 ảnh (CasMVSNet teacher).
  - **Cảnh báo giao thức:** Do máy chưa tải bộ `Points/stl/` (laser scan chuẩn 6.3 GB) và `dtu_training`, mọi chỉ số đo so với `*_49v.ply` được ghi rõ trong `Experiment Registry` là **`DTU-Local-49v-Proxy`** (tuyệt đối không tuyên bố là điểm benchmark DTU laser chính thức). Khi có `Points/stl/stlXXX_total.ply` + `ObsMask`, `eval_dtu_metrics.py` hỗ trợ chấm chuẩn DTU ngay lập tức.
- **Quy tắc split nội bộ khi so sánh thuật toán MVS:**
  - Bộ test khóa cố định: `scan9, scan24, scan114` (đa dạng kiến trúc, gạch, tượng cong).
  - Mọi fine-tune thực nghiệm nội bộ chỉ chạy trên cảnh ngoài tập test (`scan4, 10, 11, 12, 13, 15, 23, 29`).

## 3. Nhánh Video-to-3D (`outputs/video_jobs/`)
- Chấp nhận video người dùng tải lên (`MP4`, `MOV`, `AVI`) để xử lý cục bộ trên máy.
- Video kiểm thử hồi quy (`tests/sample_video/`) được tạo cục bộ từ ảnh thực tế/tổng hợp có quyền sử dụng mở, không chứa dữ liệu cá nhân.

## 4. Nhánh Animal Shape Completion (`datasets/animals/`)
- **Kiểm tra nguồn & License thực tế:**
  - *SMAL / SMALR:* Yêu cầu đăng ký cấp phép học thuật riêng từ Max Planck Institute (không tải tự động không phép).
  - *Animal3D / Animal4D / DOVE:* Dung lượng lớn hoặc yêu cầu form đăng ký/GitHub LFS thủ công; được đăng ký làm nguồn tham khảo mở rộng trong `datasets/animals/registry.json`.
  - **Bộ dữ liệu thực thi chuẩn & tự chủ trên RTX 3050 4 GB (`CV11-Animal3D-Synth-v1`, License: CC0 / Local Generated):**
    - Xây dựng **36 cá thể động vật 3D đa loài** (6 nhóm loài: `dog`, `cat`, `horse`, `deer`, `cow`, `bear` × 6 cá thể riêng biệt mỗi loài với tỉ lệ cơ thể, chiều dài chân/cổ/tai/đuôi, tư thế đầu/đuôi và màu lông khác nhau hoàn toàn).
    - **Có Ground Truth 3D bề mặt tuyệt đối (exact watertight 3D mesh + point cloud)** và **dữ liệu đầu vào khuyết thực tế** (render/chiếu che khuất 2–4 góc nhìn phía trước-bên, mất mặt sau/chân khuất + nhiễu độ sâu MVS).
    - **Quy tắc chia Split nghiêm ngặt theo cá thể (Per-Individual Split — ZERO Leakage):**
      - `Train`: Cá thể `#1, #2, #3, #4` của mỗi loài (**24 cá thể**).
      - `Validation`: Cá thể `#5` của mỗi loài (**6 cá thể**).
      - `Test`: Cá thể `#6` của mỗi loài (**6 cá thể hoàn toàn chưa từng xuất hiện trong Train/Val!**).
    - Toàn bộ metadata, thông số hình học và split được khóa trong `datasets/animals/registry.json`.

## 5. Quản lý Lưu trữ trên Ổ `D:`
- Toàn bộ cache thư viện (`TORCH_HOME`, `HF_HOME`, `YOLO_CONFIG_DIR`) trỏ về `D:\học\thigiacmaytinh\cv11_solo\_cache\` để bảo vệ ổ `C:` (hiện chỉ còn 20.5 GB trống).
- Giới hạn lưu trữ `jobs/` mặc định `<= 2.0 GB` (tự động giữ 15 job gần nhất khi chạy cleanup có kiểm soát).
