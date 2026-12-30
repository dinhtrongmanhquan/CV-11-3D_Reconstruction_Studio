# CV-11 · 3D Reconstruction Studio

**Tái tạo hình dạng vật thể 3D từ ảnh đa góc nhìn không đầy đủ** bằng Multi-View Stereo (`CasMVSNet`, `CasMVSNet-FT`, `CasMVSNet + Refiner`, `SparseSurf (AAAI 2026)`, `PatchmatchMVS (CUDA)`, `MVSNetClassic`) — đánh giá định lượng trên bộ **Official DTU 119 cảnh Laser PFM GT**, tối ưu chạy trọn vẹn trên **NVIDIA RTX 3050 Laptop (4 GB VRAM)**.

- **Sinh viên thực hiện:** `1871020477 - Đinh Trọng Mạnh Quân` · `1871020186 - Lê Thế Duy`
- **Giảng viên hướng dẫn:** `Lê Trung Hiếu`
- **Đơn vị / Lớp:** `CNTT_18-01`
- **Năm:** `2026`
- **Poster A3 (in chuẩn `297 × 420 mm`, 1 trang, bố cục 15 mục học thuật · SVG Pipeline · Giống/Khác · 10 ảnh thật):** [`Poster.pdf`](./Poster.pdf) · [`outputs/poster_cv11.html`](./outputs/poster_cv11.html)
- **Báo cáo kỹ thuật & bảng LaTeX:** [`outputs/CV11_Technical_Report.md`](./outputs/CV11_Technical_Report.md) · [`outputs/CV11_Benchmark_Tables.tex`](./outputs/CV11_Benchmark_Tables.tex)

---

## Poster A3 (297 × 420 mm · 1 trang)

![Poster A3 CV-11](./outputs/poster_cv11_preview.png)

> Tải bản PDF chuẩn in A3 (1 trang): [`Poster.pdf`](./Poster.pdf) · Bản HTML tự chứa Base64 (mở offline mọi máy): [`outputs/poster_cv11.html`](./outputs/poster_cv11.html)

---

## 1. Ảnh kết quả thực tế từ Web Studio (`http://127.0.0.1:8000`)

### Tab 01 · Tái tạo 3D (`scan9` · Màu gốc Unlit, không lưới sàn) & dải 4 bước MVS

| 3D Mesh (`scan9`, Unlit true color) | 4 bước xử lý (`Ảnh gốc → Depth → Confidence → Clean Fusion`) |
| :---: | :---: |
| ![scan9 3D Mesh](./outputs/poster_assets/01_scan9_mesh.jpg) | ![4 bước tái tạo MVS](./outputs/poster_assets/02_4steps.jpg) |

### Tab 02 · Biểu đồ Train Loss, Val Loss & Hội tụ học lặp (3 mô hình tự huấn luyện trên 4 GB VRAM)

| Train Loss (`CasMVSNet-FT`) | Val Loss (`CasMVSNet-FT`) |
| :---: | :---: |
| ![Train Loss CasMVSNet-FT](./outputs/poster_assets/09_train_loss.png) | ![Val Loss CasMVSNet-FT](./outputs/poster_assets/10_val_loss.png) |

| CasMVSNet Iterative FT | MVSNetClassic Multi-Round | MVSDepthRefinerNet |
| :---: | :---: | :---: |
| ![CasMVSNet Iterative FT](./outputs/poster_assets/03_conv_casmvs.png) | ![MVSNetClassic Multi-Round](./outputs/poster_assets/04_conv_mvsnet.png) | ![MVSDepthRefinerNet](./outputs/poster_assets/05_conv_refiner.png) |

### Tab 02 · So sánh 6 thuật toán & Radar hiệu năng tổng hợp

| Biểu đồ cột theo tỷ lệ % | Radar hiệu năng tổng hợp (%) |
| :---: | :---: |
| ![So sánh 6 thuật toán](./outputs/poster_assets/06_bar_6algo.png) | ![Radar hiệu năng](./outputs/poster_assets/07_radar_6algo.png) |

![Bảng đánh giá định lượng 6 thuật toán](./outputs/poster_assets/08_table_6algo.png)

---

## 2. Dữ liệu & Kết quả Benchmark chính thức (`70/70` lượt)

### Phân chia chống rò rỉ (`0%` overlap)
- **Kho dữ liệu `dtu_training/mvs_training/dtu/`:** **119 cảnh DTU** = **79 Train / 18 Val / 22 Held-Out Test** (`40,817` ảnh `Rectified/` `640×512` trên 7 điều kiện ánh sáng + `5,831` bản đồ độ sâu quét Laser `.pfm` `128×160`).
- **Kiểm chứng hiệu chuẩn:** `K_DIFF_MAX = 0.0`, `EXT_DIFF_MAX = 0.0` giữa `dtu_training` (`640×512`) và `data_dtu/dtu_test/scan9` (`1600×1200` crop `(x0=160, y0=88)` × `0.5`).
- **Căn chỉnh độ sâu Laser GT:** `s3[0::4, 0::4]` (trùng gốc pixel nguyên).

### Bảng so sánh 6 thuật toán (`3-View optimal`, `clean_strict`, Held-Out `scan9, scan24, scan114`)

| Thuật toán | Acc @1mm (%) | Acc @2mm (%) | Comp @2mm (%) | F-score @2mm (%) | Overall (mm) | VRAM Peak (GB) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CasMVSNet-FT (Iter)** | 73.15% | 89.53% | **63.98%** | **73.17%** | **1.5500** | 1.96 | 21.46 |
| **CasMVSNet + Refiner** | 71.25% | 89.47% | 63.71% | 72.99% | 1.5983 | 1.96 | 23.83 |
| **CasMVSNet (Base)** | 74.40% | 90.15% | 63.32% | 72.93% | 1.5699 | 1.96 | 21.98 |
| **SparseSurf (AAAI 26)** | **77.32%** | **96.89%** | 42.83% | 57.54% | 2.0212 | 0.51 | 17.07 |
| **MVSNetClassic (Iter)\*** | 36.34% | 67.20% | 39.50% | 49.01% | 2.8488 | 0.48 | 13.46 |
| **PatchmatchMVS (CUDA)** | 72.45% | 94.45% | 31.50% | 43.24% | 2.6336 | **0.46** | **13.09** |

> **Ghi chú minh bạch so sánh công bằng:**
> - Toàn bộ `70/70` lượt trong `experiments/dtu_subset_logs.csv` khớp 100% với `experiments/cv_benchmark_suite.json`, `fallback_dtu/metrics.json`, `CV11_Technical_Report.md` và `CV11_Benchmark_Tables.tex` (`0` trùng lặp, `0` NaN/Inf, `0` sai công thức `Overall` & `F-score@2mm`).
> - \*`MVSNetClassic` chạy ở `384×288` (khớp độ phân giải huấn luyện), 5 thuật toán còn lại chạy ở `640×480`.
> - `casmvsnet_ft` và `mvsnet` có `n=11` lượt (không chạy `scan9` `10v`); 4 thuật toán còn lại có `n=12`; `3v random` chỉ chạy trên `scan9` (`4×12 + 2×11 = 70`).

### Tóm tắt 3 mô hình học lặp (`experiments/train_log_*.csv`)
- **`CasMVSNet-FT` (`R0-E0 → R3-E6`):** Val MAE `4.901 mm → 4.295 mm` (tốt nhất tại `R2-E4`, `<2mm` đỉnh `77.68%` tại `R2-E3`, `1.90 GB` VRAM).
- **`MVSNetClassic` (`E1 → E12`):** Val MAE `13.336 mm → 11.070 mm` (tốt nhất tại `E9`, `<2mm` đạt `45.02%` tại `E12`, `0.69 GB` VRAM).
- **`MVSDepthRefinerNet` (`E1 → E18`):** Raw MAE `4.459 mm →` Refined `4.412 mm` (tốt nhất tại `E10`, `inlier_f1 = 87.81%` tại `E18`, `0.84 GB` VRAM).

---

## 3. Tính năng & Nâng cấp kỹ thuật đã triển khai

1. **Tái tạo 3D sắc nét, đúng màu thật (commit `76d48ec`):**
   - Bỏ làm mịn quá đà: `Strict Raw` = `0` vòng Taubin, `Sharp Natural` = `1` vòng nhẹ (`lambda=0.35, mu=-0.37`).
   - Nâng chi tiết hình học: Screened Poisson `depth=9`, `120,000 faces`, chiếu màu ưu tiên góc trực diện `cos⁶`.
   - Point Cloud gốc mật độ cao: `result_pcd.glb` xuất trực tiếp từ đám mây điểm `fused.ply` (`250,000` điểm, chuẩn `sRGB → Linear` glTF 2.0).
   - Trình xem Three.js: chế độ **`Màu gốc (Không bóng giả)`** (`MeshBasicMaterial`, `toneMapped: false`) mặc định và đã bỏ lưới sàn `GridHelper` (`7cae9cb`).
2. **Web Studio tinh gọn 2 Tab (commit `e284ab8`):**
   - **Tab 01 (`01 · Dựng 3D`):** Chọn 1 trong 119 cảnh DTU hoặc tải 2–49 ảnh thật, chọn thuật toán/góc nhìn, xem `3D Màu thật` / `Error Heatmap` / `Point Cloud`, tải `.GLB / .PLY / .OBJ`. Đã bỏ checkbox bật/tắt tách mặt bàn khỏi UI theo yêu cầu (`isolate_target` mặc định `False`).
   - **Tab 02 (`02 · So sánh Thuật toán & Biểu đồ ML`):** So sánh đồng bộ camera A ↔ B, bảng 6 thuật toán, 4 biểu đồ Chart.js (đã sửa cắt mép cột `offset: true` trên Biểu đồ 2), tải báo cáo `.MD / .TEX / .JSON`.
3. **Ổn định & an toàn hệ thống (commit `ea13ced`):**
   - Upload streaming giới hạn dung lượng (`HTTP 413`), khóa `RLock` + `fcntl.flock` + ghi nguyên tử `os.replace` cho `JobManager`/`ExperimentManager`, `trap EXIT` dọn `/tmp`, WebGL `disposeObject3D()`, `_loadSeq` chống race condition khi tải GLB, chặn điểm sau camera (`z ≤ 0`) trong `homo_warp` / `patchmatch_mvs`, lọc non-finite & cache `blake2b` cho `error_heatmap`.
4. **Kiểm thử tự động đã xác minh:**
   - `tests/test_overnight_bugfixes.py`: **11/11 PASS** (gồm test metric DTU tổng hợp, upload 413, concurrency, behind-camera warp, COLMAP edge cases).
   - `tests/test_cv11_platform.py`: **10/10 PASS** (end-to-end trên GPU RTX 3050 4 GB trong `1m32s`, peak VRAM `1.96 GB`).
   - `scan9` `CasMVSNet` `12v` `clean_strict`: **`F-score@2mm = 75.99%`**, `Acc@2mm = 77.36%`, `Overall = 1.8862 mm`, `119,999 faces`, `41.08s`.

*(Ghi chú: Đánh giá tách mặt bàn thực tế trên 4 cảnh DTU thô vs Laser GT được lưu trong [`outputs/CV11_Technical_Report.md`](./outputs/CV11_Technical_Report.md) và `experiments/cv_benchmark_suite.json` (`target_preserved_pct = 99.83%`, `real_table_removed_pct = 65.28%`, `mvs_noise_removed_pct = 5.77%`, `purity 43.06% → 62.76%`), thay thế hoàn toàn bài test giả lập cũ.)*

---

## 4. Cấu trúc thư mục chính

```text
cv11_solo/
├── backend/                  # FastAPI app, routers (system/video/animal), MVS inference & mesh reconstruction
│   ├── app.py
│   ├── mvs_infer_sparse.py   # CasMVSNet FP32 sparse-to-dense (2..49 views)
│   ├── mvsnet_classic.py     # MVSNetClassic (ECCV 2018)
│   ├── mesh_reconstruct.py   # Fusion, Poisson d=9, cos^6 reprojection, glTF export
│   └── run_dtu_scan.sh       # Wrapper đa env an toàn GPU + fallback
├── core/                     # config, gpu_scheduler, job_manager, experiment_manager, storage
├── pipelines/
│   ├── dtu_mvs/              # Loader 119 cảnh DTU Laser PFM, SparseSurf, PatchmatchMVS, COLMAP, Error Heatmap
│   ├── isolation/            # 2D/3D target & tabletop isolator (module thư viện)
│   ├── video/                # Video-to-3D pipeline modules
│   └── animal/               # AnimalResUNet3D shape completion modules
├── frontend/                 # Web Studio 2 tab (index.html + studio.js Three.js & Chart.js)
├── experiments/              # Script huấn luyện/benchmark + log CSV/JSON 70/70 lượt (charts/*.png sinh lại qua benchmark_cv_suite.py)
├── fallback_dtu/             # 6 file GLB dự phòng khởi động + metrics.json
├── checkpoints/              # 4 PyTorch checkpoints (.ckpt, tổng ~18 MB)
├── Poster.pdf                # Poster A3 hoàn chỉnh (1 trang PDF, 297×420 mm)
├── outputs/
│   ├── poster_cv11.html      # Poster A3 dọc (297×420 mm) nhúng sẵn Base64 8 ảnh thật
│   ├── poster_cv11_preview.png # Ảnh xem trước Poster A3 nhúng trực tiếp trong README
│   ├── poster_assets/        # 10 ảnh chụp thật dùng trong README & Poster (gồm Train/Val Loss)
│   ├── CV11_Technical_Report.md
│   └── CV11_Benchmark_Tables.tex
└── tests/                    # test_overnight_bugfixes.py (11/11) & test_cv11_platform.py (10/10)
```

---

## 5. Cài đặt & Khởi chạy

### Yêu cầu môi trường
- Windows + **WSL2 Ubuntu**, **NVIDIA GPU ≥ 4 GB VRAM** (đã kiểm chứng trên RTX 3050 Laptop 4 GB).
- 2 môi trường Python 3.10 tách biệt để tránh xung đột thư viện:
  - `~/cv11_envs/web_3d`: `fastapi`, `uvicorn`, `open3d`, `trimesh`, `scipy`, `matplotlib`, `numpy`, `pillow`, `httpx`
  - `~/cv11_envs/casmvs_pt`: `torch` (CUDA 12.1), `torchvision`, `opencv-python`, `plyfile`, `numpy`, `pillow`
- `colmap` (cho ảnh chụp ngoài không có hiệu chuẩn sẵn).

### Dữ liệu lớn không đưa lên GitHub (giới hạn dung lượng Git)
Các thư mục/tệp sau bị loại trong `.gitignore` — tải và đặt đúng vị trí nếu muốn huấn luyện/chạy toàn bộ 119 cảnh:
- `dtu_training/mvs_training/dtu/` (Official MVSNet/CasMVSNet DTU: `Rectified/`, `Depths/`, `Cameras/`)
- `data_dtu/dtu_test/` (22 cảnh DTU test `1600×1200`)
- `checkpoints/tf_model_dtu/` (139 MB legacy TF1, không bắt buộc cho luồng PyTorch)

### Chạy Web Studio
```bash
cd /mnt/d/học/thigiacmaytinh/cv11_solo
/home/msi13/cv11_envs/web_3d/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
- Giao diện chính: **`http://127.0.0.1:8000`**
- Poster A3 (in trực tiếp / Save as PDF): **`http://127.0.0.1:8000/outputs/poster_cv11.html`** *(hoặc mở trực tiếp file `outputs/poster_cv11.html`)*

### Chạy kiểm thử & tái lập benchmark
```bash
# 11 bài kiểm thử hồi quy (CPU/GPU nhẹ)
/home/msi13/cv11_envs/web_3d/bin/python tests/test_overnight_bugfixes.py

# 10 bộ kiểm thử nghiệm thu E2E (khi server đang chạy cổng 8000)
/home/msi13/cv11_envs/web_3d/bin/python tests/test_cv11_platform.py

# Tái lập benchmark / huấn luyện học lặp
/home/msi13/cv11_envs/casmvs_pt/bin/python -u experiments/iterative_ml_trainer.py --track all
/home/msi13/cv11_envs/web_3d/bin/python -u experiments/benchmark_cv_suite.py
```

---

## 6. Tài liệu kỹ thuật liên quan
- [`CONSTRAINTS.md`](./CONSTRAINTS.md) · [`PROJECT_AUDIT.md`](./PROJECT_AUDIT.md) · [`ARCHITECTURE.md`](./ARCHITECTURE.md) · [`IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md) · [`MODEL_SELECTION.md`](./MODEL_SELECTION.md) · [`DATASET_POLICY.md`](./DATASET_POLICY.md) · [`AGENT_HANDOFF.md`](./AGENT_HANDOFF.md)
- [`docs/ADR-002_SparseSurf_Integration.md`](./docs/ADR-002_SparseSurf_Integration.md) · [`docs/ADR-003_Official_DTU_Training_Integration.md`](./docs/ADR-003_Official_DTU_Training_Integration.md)
