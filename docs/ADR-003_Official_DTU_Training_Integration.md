# ADR-003: Official MVSNet/CasMVSNet DTU Training Set (`dtu_training`) Integration & Exact Sub-Pixel Laser PFM Protocol

- **Status:** Accepted & Implemented
- **Date:** 2026-12-29
- **Context:** CV-11 3D Reconstruction & AI Completion Platform (`D:\học\thigiacmaytinh\cv11_solo`)
- **Hardware Target:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), Windows + WSL2 Ubuntu

---

## 1. Problem & Context
Prior to this upgrade, only the 22 scenes of `data_dtu/dtu_test` were available locally. As a temporary measure, earlier iterative training used a 7-scan internal proxy split (`scan4..scan23`) supervised by 49-view CasMVSNet teacher depth maps (`DTU-Local-49v-Proxy`), while reserving `scan9, scan24, scan114` as held-out test scenes.

The user has now extracted the **official Yao Yao MVSNet / CasMVSNet DTU preprocessed dataset** (~25 GB) at:
- Windows: `D:\học\thigiacmaytinh\cv11_solo\dtu_training\mvs_training\dtu\`
- WSL2: `/mnt/d/học/thigiacmaytinh/cv11_solo/dtu_training/mvs_training/dtu/`

Verified contents on disk:
1. **`Rectified/scan{id}_train/rect_{vid+1:03d}_{light:d}_r5000.png`** — **119 scenes** × **49 viewpoints** × **7 lighting conditions (`light_idx = 0..6`)** = **343 rectified PNGs per scene** at **`640×512`** RGB resolution (`40,817` images total).
2. **`Depths/scan{id}_train/depth_map_{vid:04d}.pfm` & `depth_visual_{vid:04d}.png`** — **119 scenes** × **49 laser-scanned ground-truth depth maps** (`.pfm`, float32 millimeters) and binary observation masks (`> 10`) at **`160×128`** (`1/4` resolution).
3. **`Cameras/train/{vid:08d}_cam.txt` & `Cameras/pair.txt`** — Exact extrinsics (`4×4`) and `1/4`-scale intrinsics (`K_160x128`: `fx=361.54125, fy=360.3975, cx=82.900625, cy=66.383875`), derived from center-cropping `1600×1200 -> 800×600 -> 640×512` and scaling by `1/4` to `160×128`.

---

## 2. Mathematical Discovery: Exact Sub-Pixel Origin Alignment (`s3[0::4, 0::4]`)
In `Cameras/train/*_cam.txt`, the principal point is shifted via `(cx_800 - 80) / 4.0` (integer pixel origin `(0, 0)` mapping), which means pixel `(r, c)` of `depth_map_XXXX.pfm` (`128×160`) corresponds **exactly** to pixel `(4*r, 4*c)` of the `512×640` `Rectified` image — **not** the `4×4` block center `(4*r + 1.5, 4*c + 1.5)`!

We verified this empirically on `scan3_train` (3 views, official CasMVSNet checkpoint):
| Stage-3 (`512×640`) Sampling vs Laser `.pfm` (`128×160`) | MAE (mm) | Median Error (mm) | Inlier `< 2 mm` (%) |
| :--- | :---: | :---: | :---: |
| **`pred_s3[:, 0::4, 0::4]` (Exact integer-origin grid)** | **5.438 mm** | **0.737 mm** | **77.48%** |
| `pred_s3[:, 1::4, 1::4]` (`+1 px` shift) | 5.688 mm | 0.962 mm | 73.68% |
| `cv2.INTER_AREA` (`+1.5 px` block-center shift) | 5.905 mm | 1.141 mm | 69.69% |
| `cv2.INTER_NEAREST` upsampling GT to `640×512` | 5.992 mm | 1.152 mm | 69.14% |
| `pred_s3[:, 2::4, 2::4]` (`+2 px` shift) | 6.137 mm | 1.298 mm | 66.77% |

**Architectural Decision 1 (Sub-Pixel Exact Supervision):**
- All multi-stage MVS supervision against `dtu_training/mvs_training/dtu/Depths/*.pfm` evaluates:
  - Stage 1 (`128×160`) directly against `gt_pfm` (`128×160`),
  - Stage 2 (`256×320`) at exact lattice points `pred_s2[:, 0::2, 0::2]` against `gt_pfm`,
  - Stage 3 (`512×640`) at exact lattice points `pred_s3[:, 0::4, 0::4]` against `gt_pfm` (plus bilinear edge-gradient consistency).
- When converting a `dtu_training` scan to full `640×512` inference format (`K_640x512`), `K_train[:2, :]` is multiplied by exactly **`4.0`** (`K[0,0]=1446.165, K[0,2]=331.6025, K[1,1]=1441.59, K[1,2]=265.5355`), matching CasMVSNet's `stage3_pjmats[:, 1, :2, :] = proj_matrices[:, 1, :2, :] * 4`.

---

## 3. Architectural Decision 2: Official CVPR/ECCV Zero-Leakage 79 / 18 / 22 Split
We enforce the exact canonical Yao Yao MVSNet / CasMVSNet split across all **119 DTU scenes**:
- **Official Train Split (79 scenes):** `scan2, 6, 7, 8, 14, 16, 18, 19, 20, 22, 30, 31, 36, 39, 41, 42, 44, 45, 46, 47, 50, 51, 52, 53, 55, 57, 58, 60, 61, 63, 64, 65, 68, 69, 70, 71, 72, 74, 76, 83, 84, 85, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 107, 108, 109, 111, 112, 113, 115, 116, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128`.
- **Official Validation Split (18 scenes):** `scan3, 5, 17, 21, 28, 35, 37, 38, 40, 43, 56, 59, 66, 67, 82, 86, 106, 117`.
- **Official Held-Out Evaluation Split (22 scenes):** `scan1, 4, 9, 10, 11, 12, 13, 15, 23, 24, 29, 32, 33, 34, 48, 49, 62, 75, 77, 110, 114, 118` — **ZERO** of these 22 scenes are ever touched during training or validation!

Furthermore, because `dtu_training/mvs_training/dtu/Depths/scan{id}_train/depth_map_*.pfm` provides **true laser-scanned 3D ground truth** for every scene, we can also fuse the 49 true laser `.pfm` depth maps of any scene into an **Official Laser Ground-Truth 3D Point Cloud** (`laser_gt_ply`) for exact error heatmap inspection and quantitative benchmarking!

---

## 4. Architectural Decision 3: Unlocking All 119 DTU Scenes + Multi-Lighting (`0..6`) in Studio
Without duplicating a single image file onto disk:
- `pipelines/dtu_mvs/dtu_official_loader.py` creates a lightweight virtual/staged scan adapter (`< 15 ms` via POSIX symlinks for selected views + generated `cams/{vid:08d}_cam.txt` with `4.0 * K_train`) so **all 6 MVS algorithms** (`casmvsnet`, `casmvsnet_refined`, `casmvsnet_ft`, `sparsesurf`, `patchmatch`, `mvsnet`) and the Web Studio can reconstruct **any of the 119 DTU objects** (grouped cleanly into `Test · 22 cảnh`, `Val · 18 cảnh`, `Train · 79 cảnh`) and even compute **Laser `.pfm` 3D Error Heatmaps** on every single one of the 119 scenes!
- `.gitignore` explicitly excludes `dtu_training/`, `*.rar`, `*.zip`, and `*.tar.gz` so the 25 GB dataset is protected on `D:` and never staged in Git.
