# CONSTRAINTS.md — Hợp đồng Chất lượng Nâng cấp CV-11 (Thị giác Máy tính)

## 1. Cam kết Hình học & Tách Vật thể
- **Mặc định `clean_strict` (KHÔNG chắp vá):** Không sinh mảng vỏ sau giả (`back-shell`) hay vá lỗ lớn gây biến dạng xấu. Chấp nhận lỗ hổng trung thực tại vùng bị che khuất hoàn toàn; chỉ khử nhiễu biên và làm mượt giữ cạnh sắc nét.
- **Tách đúng 100% vật thể mục tiêu (`Target-Only Isolation`):** Khi yêu cầu dựng vật thể (ví dụ mô hình đặt trên bàn gỗ cạnh đồ vật khác), hệ thống áp dụng đồng thời:
  1. Tách mask 2D đúng đối tượng mục tiêu (Click / Text prompt / Auto Subject) trên mọi góc nhìn.
  2. Khử mặt phẳng bàn đỡ (gỗ/trắng/màu) bằng **3D RANSAC Plane Segmentation** kết hợp kiểm tra pháp tuyến hướng lên và vùng đáy.
  3. Lọc cụm chính bằng **3D DBSCAN Clustering** loại bỏ toàn bộ vật thể lạ xung quanh và điểm nhiễu bay.

## 2. Cam kết Học máy Lặp & Đánh giá Khoa học
- **Chống rò rỉ dữ liệu tuyệt đối:** Mọi vòng huấn luyện (`CasMVSNet-FT`, `MVSNetClassic`, `MVSDepthRefinerNet`) chỉ dùng `local_train_scans` (`scan4,10,11,12,13,15,23`) và chọn mô hình trên `val` (`scan29`); **tuyệt đối không chạm** 3 cảnh held-out `scan9, scan24, scan114`.
- **Học lặp cải tiến thật:** Ghi nhận chi tiết từng vòng/epoch (`Loss`, `MAE mm`, `<2mm %`, `<4mm %`, `VRAM GB`) và chỉ giữ checkpoint tốt nhất theo validation.
- **So sánh đa thuật toán bằng chỉ số %:** Đánh giá công bằng 6 thuật toán (`CasMVSNet Base`, `CasMVSNet + Refiner`, `CasMVSNet-FT`, `SparseSurf (AAAI 2026)`, `MVSNetClassic-Iterative`, `PatchmatchMVS-CUDA`) kèm `Accuracy@1mm (%)`, `Accuracy@2mm (%)`, `Completeness@2mm (%)`, `F-score@2mm (%)`, `Overall Chamfer (mm)`, `VRAM`, `Runtime`.

## 3. Cam kết Phần cứng & Mã nguồn
- **RTX 3050 Laptop 4 GB VRAM:** Đỉnh VRAM mọi pipeline/huấn luyện giữ an toàn `<= 2.4 GB`, toàn bộ cache đặt tại `D:\học\thigiacmaytinh\cv11_solo\_cache\`.
- **Code gọn Ponytail:** Tái sử dụng module sẵn có, không lớp bọc dư thừa, không lỗi console/NaN JSON, mọi tính năng mới đều có kiểm thử tự động & kiểm chứng ảnh/đồ thị thực tế.
- **Trạng thái server:** Tắt web trong quá trình phát triển/huấn luyện; chỉ bật tạm để chạy kiểm thử API tự động rồi tắt gọn theo yêu cầu người dùng.
