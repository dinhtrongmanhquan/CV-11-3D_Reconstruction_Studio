# CV-11 · Precision Computer Vision 3D Reconstruction & Official DTU 119-Scene Laser ML Lab

Nền tảng nghiên cứu & thực nghiệm Thị giác Máy tính cho tái tạo 3D đa góc nhìn không đầy đủ từ **ảnh (2–49 ảnh)**, **trọn bộ 119 cảnh DTU chuẩn học thuật (`79 Train + 18 Val + 22 Test`)**, **video đa vật thể (chọn đúng 1 vật thể)** và **AI Shape Completion nhánh động vật** — tối ưu hoàn toàn trên **NVIDIA RTX 3050 Laptop 4 GB VRAM** (Windows + WSL2 Ubuntu).

---

## 1. Các Nâng cấp Trọng tâm (CV-11 Official DTU Laser Edition)

1. **Tích hợp Trọn bộ 119 Cảnh Official MVSNet/CasMVSNet DTU (`dtu_training/mvs_training/dtu/`, [ADR-003](./docs/ADR-003_Official_DTU_Training_Integration.md)):**
   - **40,817 ảnh `Rectified/` (`640×512`)** trải rộng trên **7 điều kiện chiếu sáng (`light 0..6`)** + **5,831 bản đồ độ sâu quét Laser thật (`depth_map_*.pfm` `160×128`)**.
   - **Giao thức chống rò rỉ chuẩn CVPR/ECCV (100% Zero-Leakage):** **79 cảnh Train / 18 cảnh Validation / 22 cảnh Held-Out Test** (không trùng bất kỳ cảnh nào!).
   - **Căn chỉnh Sub-Pixel Chính xác (`s3[0::4, 0::4]`):** Giám sát trực tiếp tại gốc pixel nguyên của `Cameras/train/*_cam.txt` (sai số trung vị `0.737 mm`) và hợp nhất 49 bản đồ Laser `.pfm` thành **Đám mây điểm Laser Ground Truth 3D** (`_cache/laser_gt_ply/*_laser_gt.ply`) cho toàn bộ **119 cảnh** ngay trong Web Studio.
2. **Học Máy Lặp Đa Vòng trên 79 Cảnh Laser `.pfm` Chính thức ([iterative_ml_trainer.py](./experiments/iterative_ml_trainer.py)):**
   - **`CasMVSNet-FT` (79 cảnh Train, BF16, 1.90 GB VRAM):** Val MAE trên 18 cảnh giảm **4.901 mm → 4.459 mm** (`<2mm` tăng lên **77.68%**), giúp **`CasMVSNet-FT` vượt qua cả `CasMVSNet` gốc trên tập Held-Out Test (`F-score@2mm = 73.17% > 72.93%`, `Overall = 1.5500 mm < 1.5699 mm`)**!
   - **`MVSDepthRefinerNet` (18 epochs FP32 trên 79 cảnh Laser GT, [depth_refiner.py](./pipelines/dtu_mvs/algorithms/depth_refiner.py)):** Giảm tiếp Val MAE xuống **4.412 mm** (`<2mm = 78.33%`, `InlierF1 = 87.8%`), nâng **Confidence Filter PR-AUC lên 86.9%** (cao nhất toàn bộ 6 thuật toán!) và đạt **`F-score@2mm = 72.99%`** trên Held-Out Test.
   - **`MVSNetClassic` (12 epochs FP32 @ `384×288`, 0.69 GB VRAM):** Val MAE trên 18 cảnh giảm **13.34 mm → 11.07 mm** (`<2mm` tăng **40.3% → 45.0%**), nâng `F-score@2mm` trên Held-Out Test từ **37.98% lên 49.01%**!
3. **Hình học Sạch & Mịn (`clean_smooth` / `clean_strict` — Không Vá Vỏ Giả):**
   - `0` synthetic back-shell blobs, khử gợn độ sâu bằng Bilateral Filter 2ms + nội suy màu đỉnh sub-pixel bilinear + xuất glTF 2.0 chuẩn `sRGB -> Linear` hiển thị sáng rõ màu thật trên Three.js `RoomEnvironment`.
4. **Tách Đúng 100% Vật thể Mục tiêu (`Target-Only Isolation` 2 tầng — [target_isolator.py](./pipelines/isolation/target_isolator.py)):**
   - Tầng 2D (`YOLOv8n-seg` + GrabCut + Cross-view HSV Re-ID) + Tầng 3D (**3D RANSAC Support-Plane Removal** + **3D DBSCAN Clustering**).
   - **Kiểm chứng định lượng (mô hình trên bàn gỗ + 2 vật thể lạ):** Loại **100.0%** bàn gỗ, loại **100.0%** vật thể xung quanh, độ tinh khiết đầu ra **100.0%**, bảo toàn **99.54%** mô hình mục tiêu.
5. **Studio 3D Tinh Gọn 2 Tab & Phân tích 6 Thuật toán:**
   - **Tab 1 (`01 · Dựng 3D`):** Chọn bất kỳ vật thể nào trong **119 cảnh DTU** (`22 Test + 18 Val + 79 Train`) hoặc tải ảnh thật lên, dựng 3D mượt mà với **3D Màu thật**, **Laser Error Heatmap (mm)**, **Point Cloud**, Wireframe và tải `.GLB / .PLY / .OBJ`.
   - **Tab 2 (`02 · So sánh Thuật toán & Biểu đồ ML`):** **Dual Synced 3D Comparator (A ↔ B)** xoay đồng bộ camera + 4 biểu đồ tương tác Chart.js + tải báo cáo 1-Click (`.MD`, `.TEX`, `.JSON`).

---

## 2. Kết quả Benchmark 6 Thuật toán trên Official DTU Laser Ground Truth (`scan9, scan24, scan114` · 3 Views · `clean_strict`)

> Giao thức: `Official-DTU-Laser-PFM-GT` (79 Train / 18 Val / 22 Held-Out Test Zero-Leakage; chấm trực tiếp trên đám mây điểm Laser `.pfm` chính thức).

| Thuật toán | Acc @1mm (%) | Acc @2mm (%) | Comp @2mm (%) | F-score @2mm (%) | Overall (mm) | PR-AUC (%) | VRAM (GB) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CasMVSNet-FT (79-Scan Laser Iter)** | 73.15% | 89.53% | **63.98%** | **73.17%** | **1.5500** | 74.9% | 1.96 | 21.46 |
| **CasMVSNet + Refiner (Laser Iter)** | 71.25% | 89.47% | 63.71% | 72.99% | 1.5983 | **86.9%** | 1.96 | 23.83 |
| **CasMVSNet (Base Pretrained)** | 74.40% | 90.15% | 63.32% | 72.93% | 1.5699 | 77.6% | 1.96 | 21.98 |
| **SparseSurf (AAAI 2026)** | **77.32%** | **96.89%** | 42.83% | 57.54% | 2.0212 | 77.2% | 0.51 | 17.07 |
| **MVSNetClassic (79-Scan Laser Iter)** | 36.34% | 67.20% | 39.50% | 49.01% | 2.8488 | 58.9% | 0.48 | 13.46 |
| **PatchmatchMVS (CUDA Zero-Shot)** | 72.45% | 94.45% | 31.50% | 43.24% | 2.6336 | 78.0% | **0.46** | **13.09** |

*(Tại 5 ảnh trên `scan114`, **SparseSurf (AAAI 2026)** đạt `F-score@2mm = 83.42%` chỉ với `0.44 GB VRAM`. Xem chi tiết kiến trúc tại [`docs/ADR-002_SparseSurf_Integration.md`](./docs/ADR-002_SparseSurf_Integration.md) và [`docs/ADR-003_Official_DTU_Training_Integration.md`](./docs/ADR-003_Official_DTU_Training_Integration.md).)*

- **Animal Shape Completion (6 cá thể Held-Out Test, `AnimalResUNet3D`, 0.42 GB VRAM):** `IoU = 0.9009`, `F-score = 0.9826`, `Missing-Region Acc = 91.64%`, `Observed Preservation = 100.0%`.

---

## 3. Tài liệu & Hợp đồng Kỹ thuật

- [`CONSTRAINTS.md`](./CONSTRAINTS.md) — Hợp đồng tiêu chuẩn hình học sạch, tách vật thể, chống rò rỉ dữ liệu & VRAM.
- [`docs/ADR-002_SparseSurf_Integration.md`](./docs/ADR-002_SparseSurf_Integration.md) — Tích hợp thuật toán SparseSurf (AAAI 2026).
- [`docs/ADR-003_Official_DTU_Training_Integration.md`](./docs/ADR-003_Official_DTU_Training_Integration.md) — Tích hợp bộ `dtu_training` 119 cảnh Laser `.pfm` & căn chỉnh sub-pixel.
- [`PROJECT_AUDIT.md`](./PROJECT_AUDIT.md), [`ARCHITECTURE.md`](./ARCHITECTURE.md), [`IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md), [`MODEL_SELECTION.md`](./MODEL_SELECTION.md), [`DATASET_POLICY.md`](./DATASET_POLICY.md).

---

## 4. Khởi chạy Web Studio & Kiểm thử

### Bật Web Studio
```bash
cd /home/msi13/cv11_solo
/home/msi13/cv11_envs/web_3d/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
Mở **`http://127.0.0.1:8000`** (hoặc phơi HTTPS mobile bằng `cloudflared tunnel --url http://localhost:8000`).

### Chạy lại Huấn luyện Học lặp (79 Cảnh Official Laser PFM) & Benchmark
```bash
cd /home/msi13/cv11_solo
/home/msi13/cv11_envs/casmvs_pt/bin/python -u experiments/iterative_ml_trainer.py --track all
/home/msi13/cv11_envs/web_3d/bin/python -u experiments/benchmark_cv_suite.py
```

### Chạy Bộ Kiểm thử Nghiệm thu (10/10 Suites)
```bash
/home/msi13/cv11_envs/web_3d/bin/python /home/msi13/cv11_solo/tests/test_cv11_platform.py
```
