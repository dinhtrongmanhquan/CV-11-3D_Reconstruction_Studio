# DATASET_POLICY.md — Chính sách Dữ liệu, License & Chống Rò rỉ Train/Test

## 1. Quy tắc Bắt buộc (Zero Data Leakage)
1. **Không bao giờ trộn dữ liệu Train, Validation và Test.**
2. **Mọi bảng đánh giá định lượng phải ghi rõ:** Tên dataset, phiên bản/nguồn, loại Ground Truth (`Official DTU Laser PFM Depth / Fused Laser Point Cloud` vs `49-view Teacher Proxy` vs `Synthetic Exact 3D Mesh`), tập split, số lượng mẫu và `random_seed`.
3. **Không đánh đồng hình học AI dự đoán với hình học quan sát thực tế** (`Observed` vs `Inferred` vs `Uncertain`).

## 2. Nhánh DTU MVS Chính thức (`dtu_training/` + `data_dtu/dtu_test/` — Trọn bộ 119 Cảnh)
- **Nguồn học thuật:** Aanæs et al., *Large-Scale Data for Multiple-View Stereopsis* (IJCV 2016 — Technical University of Denmark) & bộ tiền xử lý chuẩn Yao Yao et al., *MVSNet* (ECCV 2018) / Gu et al., *CasMVSNet* (CVPR 2020). License: Nghiên cứu học thuật phi thương mại.
- **Hai kho dữ liệu vật lý trên ổ `D:` (đã khóa trong `.gitignore`):**
  1. `dtu_training/mvs_training/dtu/` (**119 cảnh**, `40,817` ảnh `Rectified/` `640×512` đa điều kiện chiếu sáng `light 0..6`, `Cameras/train/` + `pair.txt`, và **5,831 bản đồ độ sâu quét Laser thật** `Depths/scan*_train/depth_map_*.pfm` + `depth_visual_*.png` ở lưới chuẩn `160×128`).
  2. `data_dtu/dtu_test/` (**22 cảnh kiểm thử độ phân giải cao** `1600×1200` + `cams/`).
- **Phân chia Split Chính thức CVPR/ECCV (100% Zero-Leakage giữa 79 Train / 18 Val / 22 Test):**
  - **Official Train (79 cảnh):** `scan2, 6, 7, 8, 14, 16, 18, 19, 20, 22, 30, 31, 36, 39, 41, 42, 44, 45, 46, 47, 50, 51, 52, 53, 55, 57, 58, 60, 61, 63, 64, 65, 68, 69, 70, 71, 72, 74, 76, 83, 84, 85, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 107, 108, 109, 111, 112, 113, 115, 116, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128`.
  - **Official Validation (18 cảnh):** `scan3, 5, 17, 21, 28, 35, 37, 38, 40, 43, 56, 59, 66, 67, 82, 86, 106, 117`.
  - **Official Held-Out Test (22 cảnh — TUYỆT ĐỐI KHÔNG DÙNG TRONG TRAIN/VAL):** `scan1, 4, 9, 10, 11, 12, 13, 15, 23, 24, 29, 32, 33, 34, 48, 49, 62, 75, 77, 110, 114, 118` (tập con benchmark tiêu biểu: `scan9, scan24, scan114`).
- **Giao thức Ground Truth 3D:**
  - Huấn luyện (`CasMVSNet-FT`, `MVSDepthRefinerNet`, `MVSNetClassic`) giám sát trực tiếp trên **bản đồ độ sâu Laser `.pfm` thật** của **79 cảnh Train** (đa góc nhìn `2/3/5v` + đa ánh sáng `light 0..6`), chọn trọng số tốt nhất trên **18 cảnh Val**.
  - Đánh giá hình học 3D trên tập Held-Out Test sử dụng **Đám mây điểm Laser Ground Truth** hợp nhất trực tiếp từ 49 bản đồ độ sâu Laser `.pfm` chính thức (`Official-DTU-Laser-PFM-GT`, được cache tự động tại `_cache/laser_gt_ply/`), thay thế hoàn toàn proxy cũ và đảm bảo chuẩn đo lường khách quan tuyệt đối cho cả 6 thuật toán.

## 3. Nhánh Video-to-3D (`outputs/video_jobs/`)
- Chấp nhận video người dùng tải lên (`MP4`, `MOV`, `AVI`) để xử lý cục bộ trên máy.
- Video kiểm thử hồi quy (`outputs/test_multi_object_video.mp4`) được tạo cục bộ từ dữ liệu có quyền sử dụng mở, không chứa dữ liệu cá nhân.

## 4. Nhánh Animal Shape Completion (`datasets/animals/`)
- **Bộ dữ liệu thực thi chuẩn & tự chủ trên RTX 3050 4 GB (`CV11-Animal3D-Synth-v1`, License: CC0 / Local Generated):**
  - **36 cá thể động vật 3D đa loài** (6 loài × 6 cá thể độc lập), chia nghiêm ngặt theo `individual_id`: **24 Train / 6 Val / 6 Held-Out Test** (không rò rỉ bất kỳ góc nhìn nào của cá thể Test sang Train/Val).
  - Các nguồn tham chiếu học thuật bên ngoài (`SMAL`, `Animal3D`, `DOVE`) được ghi rõ điều kiện license trong `datasets/registry.json`.

## 5. Quản lý Lưu trữ trên Ổ `D:`
- Toàn bộ cache thư viện (`TORCH_HOME`, `HF_HOME`, `YOLO_CONFIG_DIR`) và cache Laser GT (`_cache/laser_gt_ply/`) đặt tại `D:\học\thigiacmaytinh\cv11_solo\_cache\` để bảo vệ ổ `C:`.
