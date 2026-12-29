# CV-11 · Precision Computer Vision 3D Reconstruction & Iterative ML Lab

Nền tảng nghiên cứu & thực nghiệm Thị giác Máy tính cho tái tạo 3D đa góc nhìn không đầy đủ từ **ảnh (2–49 ảnh)**, **video đa vật thể (chọn đúng 1 vật thể)** và **AI Shape Completion nhánh động vật** — tối ưu hoàn toàn trên **NVIDIA RTX 3050 Laptop 4 GB VRAM** (Windows + WSL2 Ubuntu).

---

## 1. Các Nâng cấp Trọng tâm (CV-11 Precision Lab)

1. **Hình học Sạch Tuyệt đối (`clean_strict` mặc định):** Không chắp vá vỏ giả (`0` synthetic back-shell blobs), giữ nguyên hình học đa góc nhìn trung thực sắc nét (chấp nhận lỗ hổng ở vùng khuất hoàn toàn thay vì vá xấu).
2. **Tách Đúng 100% Vật thể Mục tiêu (`Target-Only Isolation` 2 tầng):**
   - **Tầng 2D ([target_isolator.py](./pipelines/isolation/target_isolator.py)):** Tách đúng đối tượng theo mô tả văn bản (Anh/Việt), click tọa độ `(x,y)` hoặc Auto Primary Subject (`YOLOv8n-seg` + GrabCut + Cross-view HSV Re-ID + edge erosion).
   - **Tầng 3D:** Khử mặt phẳng bàn đỡ (bàn gỗ/trắng/màu) bằng **3D RANSAC Plane Segmentation** + lọc cụm chính **3D DBSCAN Clustering** loại bỏ toàn bộ đồ vật đặt cạnh.
   - **Kiểm chứng định lượng (mô hình trên bàn gỗ + 2 vật thể lạ):** Loại **100.0%** bàn gỗ, loại **100.0%** vật thể xung quanh, độ tinh khiết đầu ra **100.0%**, bảo toàn **99.54%** mô hình mục tiêu.
3. **Học Máy Lặp Đa Vòng (Zero Data Leakage — [iterative_ml_trainer.py](./experiments/iterative_ml_trainer.py)):**
   - Tập Train (`scan4, 10, 11, 12, 13, 15, 23`) & Val (`scan29`) tách biệt hoàn toàn với Held-Out Test (`scan9, scan24, scan114`).
   - **`CasMVSNet-FT` (3 vòng, BF16, 1.90 GB VRAM):** Val MAE giảm **13.942 mm → 11.053 mm** (**+20.72%**).
   - **`MVSNetClassic` (3 vòng, 12 epochs, FP32, 0.76 GB VRAM):** Val MAE giảm **13.499 mm → 7.894 mm** (**+41.5%**), `<2mm` đạt **33.22%**.
   - **`MVSDepthRefinerNet` (3 vòng, 24 epochs, [depth_refiner.py](./pipelines/dtu_mvs/algorithms/depth_refiner.py)):** Học khử điểm nhiễu bay & làm sắc cạnh chiều sâu, nâng **Confidence Filter PR-AUC lên 84.0%** (cao nhất 5 thuật toán, tăng **+19.9%** so với `CasMVSNet-FT` thô).
4. **10 Chức năng Nghiên cứu & Phân tích Thị giác Máy tính:**
   - **5 Thuật toán MVS so sánh bằng chỉ số `%`** (`Acc@1mm%`, `Acc@2mm%`, `Comp@2mm%`, `F-score@2mm%`, `Overall mm`, `VRAM`, `Time`).
   - **6 Biểu đồ tương tác Chart.js** trên Web Studio + **9 biểu đồ PNG độ phân giải cao** (`experiments/charts/`).
   - **Dual Synced 3D Comparator (A ↔ B):** So sánh 2 thuật toán 3D song song đồng bộ camera trên Three.js.
   - **3D Geometric Error Heatmap GLB ([error_heatmap.py](./pipelines/dtu_mvs/error_heatmap.py)):** Tô màu sai số hình học từng đỉnh (0–5 mm) so với GT.
   - **3D Camera Frustums & 360° Coverage:** Hiển thị trực quan vị trí camera và độ phủ góc nhìn quanh vật thể.
   - **Thước đo 3D (2-Point mm Ruler):** Click 2 điểm trên bề mặt 3D để đo kích thước vật lý bằng mm.
   - **Mặt cắt ngang 3D (Cross-Section Clipping Slicer):** Cắt lát mô hình theo trục Y kiểm tra độ dày và cấu trúc bên trong.
   - **Chẩn đoán Hình học Mesh:** Đếm chính xác số lỗ (`hole_loops`), cạnh biên, diện tích bề mặt (mm²), hộp bao (mm).
   - **Tích hợp Video-to-3D & Animal Shape Completion** (`AnimalResUNet3D`, 6 chỉ số định lượng, phân tách minh bạch 3 vùng Observed/Inferred/Uncertain).
   - **Xuất Báo cáo Bảo vệ 1-Click:** Markdown ([CV11_Technical_Report.md](./outputs/CV11_Technical_Report.md)), Bảng LaTeX ([CV11_Benchmark_Tables.tex](./outputs/CV11_Benchmark_Tables.tex)) và JSON ([cv_benchmark_suite.json](./experiments/cv_benchmark_suite.json)).

---

## 2. Kết quả Benchmark Held-Out (`scan9, scan24, scan114` · 3 Views · `clean_strict`)

> Giao thức: `DTU-Local-49v-Proxy` (đo trên 3 cảnh held-out tuyệt đối không xuất hiện trong tập train/val).

| Thuật toán | Acc @1mm (%) | Acc @2mm (%) | Comp @2mm (%) | F-score @2mm (%) | Overall (mm) | PR-AUC (%) | VRAM (GB) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CasMVSNet (Base, 79-scan)** | **94.42%** | 97.49% | **49.29%** | **65.48%** | **1.7737** | 77.1% | 1.98 | 26.33 |
| **CasMVSNet + Refiner (Iter)** | 89.86% | 96.02% | 46.45% | 62.54% | 1.9635 | **84.0%** | 1.98 | 30.86 |
| **CasMVSNet-FT (Iter)** | 89.80% | 96.01% | 46.12% | 62.23% | 1.9685 | 64.1% | 1.98 | 26.70 |
| **SparseSurf (AAAI 2026)** | 94.21% | **99.31%** | 28.92% | 44.07% | 2.1397 | 80.2% | 0.51 | 34.84 |
| **MVSNetClassic (Iter 12ep)** | 60.34% | 83.28% | 24.98% | 37.98% | 2.8455 | 64.0% | 0.48 | 19.13 |
| **PatchmatchMVS (CUDA)** | 88.71% | 98.37% | 18.76% | 30.17% | 2.7393 | 77.7% | **0.46** | 19.83 |

*(Tại 5 ảnh trên `scan9` & `scan24`, **SparseSurf (AAAI 2026)** đạt `F-score@2mm = 71.22%` và `70.08%`, vượt `CasMVSNet Base` trong khi chỉ tốn `0.44 GB VRAM`. Xem kiến trúc tích hợp tại [`docs/ADR-002_SparseSurf_Integration.md`](./docs/ADR-002_SparseSurf_Integration.md).)*

- **Animal Shape Completion (6 cá thể Held-Out Test, `AnimalResUNet3D`, 0.42 GB VRAM):** `IoU = 0.9009`, `F-score = 0.9826`, `Missing-Region Acc = 91.64%`, `Observed Preservation = 100.0%`.

---

## 3. Tài liệu & Hợp đồng Kỹ thuật

- [`CONSTRAINTS.md`](./CONSTRAINTS.md) — Hợp đồng tiêu chuẩn hình học sạch, tách vật thể, chống rò rỉ dữ liệu & VRAM.
- [`PROJECT_AUDIT.md`](./PROJECT_AUDIT.md), [`ARCHITECTURE.md`](./ARCHITECTURE.md), [`IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md), [`MODEL_SELECTION.md`](./MODEL_SELECTION.md), [`DATASET_POLICY.md`](./DATASET_POLICY.md).

---

## 4. Khởi chạy Web Studio & Kiểm thử

### Bật Web Studio (khi cần sử dụng)
```bash
cd /home/msi13/cv11_solo
/home/msi13/cv11_envs/web_3d/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
Sau đó mở **`http://127.0.0.1:8000`** (hoặc phơi HTTPS mobile bằng `cloudflared tunnel --url http://localhost:8000`).

### Chạy lại Huấn luyện Học lặp & Benchmark
```bash
cd /home/msi13/cv11_solo
/home/msi13/cv11_envs/casmvs_pt/bin/python -u experiments/iterative_ml_trainer.py --track all
/home/msi13/cv11_envs/web_3d/bin/python -u experiments/benchmark_cv_suite.py
```

### Chạy Bộ Kiểm thử Nghiệm thu (9/9 Suites)
```bash
/home/msi13/cv11_envs/web_3d/bin/python /home/msi13/cv11_solo/tests/test_cv11_platform.py
```
