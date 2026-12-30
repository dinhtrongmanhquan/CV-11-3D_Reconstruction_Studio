# CV-11 · Báo cáo Đánh giá Thực nghiệm Thị giác Máy tính (Official DTU 119-Scene Laser GT)
- **Cập nhật:** 2026-12-30 07:57:52
- **Giao thức đo:** `Official-DTU-Laser-PFM-GT (79 Train / 18 Val / 22 Test Zero-Leakage; Held-Out: scan9, scan24, scan114; clean_strict)`
- **Kho dữ liệu huấn luyện & kiểm định chính thức:** `dtu_training/mvs_training/dtu/` (**79 cảnh Train + 18 cảnh Val + 22 cảnh Test = 119 cảnh**, `40,817` ảnh đa ánh sáng `Rectified/`, `5,831` bản đồ độ sâu quét Laser thật `.pfm`, **0% rò rỉ Train/Val/Test**)
- **Chế độ dựng bề mặt:** `clean_strict` (không chắp vá back-shell giả, giữ nguyên hình học trung thực)

## 1. Bảng So sánh 6 Thuật toán trên Held-Out DTU Laser Ground Truth (3-View, chỉ số %)
| Thuật toán | Acc @1mm (%) | Acc @2mm (%) | Comp @2mm (%) | F-score @2mm (%) | Overall (mm) | VRAM Peak (GB) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CasMVSNet + Refiner** | 71.25% | 89.47% | 63.71% | **72.99%** | 1.5983 | 1.96 | 23.83 |
| **CasMVSNet-FT (Iter)** | 73.15% | 89.53% | 63.98% | **73.17%** | 1.55 | 1.96 | 21.46 |
| **CasMVSNet (Base)** | 74.4% | 90.15% | 63.32% | **72.93%** | 1.5699 | 1.96 | 21.98 |
| **SparseSurf (AAAI 26)** | 77.32% | 96.89% | 42.83% | **57.54%** | 2.0212 | 0.51 | 17.07 |
| **PatchmatchMVS (CUDA)** | 72.45% | 94.45% | 31.5% | **43.24%** | 2.6336 | 0.46 | 13.09 |
| **MVSNetClassic (Iter)** | 36.34% | 67.2% | 39.5% | **49.01%** | 2.8488 | 0.48 | 13.46 |

## 2. Đánh giá Tách Vật thể Thật trên 4 Cảnh DTU Thô vs Laser GT (Không giả lập)
- **Giao thức:** `Real-DTU-Untouched-49v-vs-Physical-Table-and-Laser-GT (no synthetic data)`
- **Tỷ lệ bảo toàn vật thể thật (d_GT ≤ 2.5mm, h > 4.5mm):** `99.83%`
- **Tỷ lệ loại bỏ mặt bàn thật DTU (RANSAC Support Plane):** `65.28%` (3/4 cảnh phát hiện bàn)
- **Tỷ lệ loại bỏ nhiễu MVS lệch GT (> 2.5mm):** `5.77%`
- **Độ tinh khiết đầu ra (Purity trước → sau):** `43.06% → 62.76%`

| Cảnh DTU | Phát hiện bàn | Bảo toàn vật thể | Bỏ mặt bàn thật | Bỏ nhiễu MVS | Purity trước | Purity sau |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `scan9` | Có | 99.32% | 79.13% | 1.87% | 47.87% | **55.43%** |
| `scan24` | Có | 100.0% | 75.94% | 2.56% | 44.24% | **55.75%** |
| `scan114` | Có | 100.0% | 99.48% | 14.35% | 20.81% | **79.4%** |
| `scan4` | Không | 100.0% | 6.58% | 4.3% | 59.32% | **60.45%** |
