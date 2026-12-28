# PROJECT_AUDIT.md — Kiểm kê Hiện trạng Dự án CV-11 (Giai đoạn 1)

**Ngày kiểm kê:** 2026-12-28  
**Đường dẫn dự án:** `D:\học\thigiacmaytinh\cv11_solo` (WSL2 symlink: `~/cv11_solo`)

## 1. Cấu hình Phần cứng & Tài nguyên Thực tế
- **CPU:** Intel Core i5-12450H (8 nhân / 12 luồng).
- **RAM:** 15.7 GB tổng (khi Open3D chạy Poisson 49 view cần ~1.9–2.5 GB RAM; cần tránh nạp đồng thời nhiều khối voxel/mesh).
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU — **4096 MiB VRAM tổng**, Windows + trình duyệt chiếm ~1260 MiB → **ngân sách VRAM khả dụng thực tế trong WSL2 là ~2.5–2.7 GB**.
- **Ổ đĩa:** `C:` trống **20.5 GB** (không dùng để chứa cache/dataset mới), `D:` trống **84.0 GB** (lưu toàn bộ dữ liệu, cache, weights và outputs).
- **Công cụ hệ thống đã cài:** `colmap 3.12.6` *(lưu ý: biên dịch `without CUDA`, chỉ chạy Sparse SfM, không chạy `patch_match_stereo`)*, `ffmpeg`, `ffprobe`, `cloudflared`, `git`, `uv`.

## 2. Môi trường Python Độc lập
| Môi trường | Python | Gói đã cài đặt | Vai trò |
| :--- | :---: | :--- | :--- |
| `~/cv11_envs/web_3d` | 3.10.22 | `fastapi 0.162.5`, `uvicorn 0.54.0`, `open3d 0.20.0`, `trimesh 5.2.6`, `scipy 1.15.3`, `matplotlib 3.10.9`, `numpy 2.2.6`, `pillow 12.3.0`, `httpx 0.29.0` | API Web, Fusion, Meshing, Eval, Visualization |
| `~/cv11_envs/casmvs_pt` | 3.10.22 | `torch 2.5.1+cu121` (CUDA True), `torchvision 0.20.1+cu121`, `opencv-python 5.1.0.95`, `plyfile 1.1.5` | Suy luận & huấn luyện GPU (CasMVSNet, MVSNet, PatchmatchMVS, 3D Completion, Video AI) |

## 3. Thành phần Mã nguồn, Checkpoint & Dataset Đã Xác minh
- **Backend đang hoạt động:** `backend/app.py`, `backend/mvs_infer_sparse.py`, `backend/mesh_reconstruct.py`, `backend/convert_to_glb.py`, `backend/run_dtu_scan.sh`, `backend/run_cv11_job.sh`, `backend/neural_completion_3d.py` *(chưa train)*, `backend/mvsnet_classic.py` *(chưa train)*.
- **Frontend:** `frontend/index.html` (đang phục vụ live trên `http://localhost:8000` cho nhánh DTU `2..49` ảnh).
- **Checkpoints (`150 MB`):** `checkpoints/casmvsnet_dtu.ckpt` (`11 MB`, PyTorch — hoạt động tốt); `checkpoints/tf_model_dtu/` (`139 MB`, TensorFlow 1.x — chưa có env TF 1.x).
- **Dataset DTU (`1.5 GB`):**
  - `data_dtu/dtu_test/`: 22 cảnh DTU test (`scan1..scan118`), mỗi cảnh 49 ảnh + camera calibration + `pair.txt`.
  - `data_dtu/ml_dataset/` *(xác nhận `build_ml_dataset.py` đã hoàn tất trong 689.5s)*: 22 file `complete_ply/*_49v.ply` (`916 MB`), 22 `voxels/*_gt.npz` + 132 `voxels/*_partial_*.npz` (`7.8 MB`, `96³`), 11 thư mục `depth_gt/` (`39 MB`).
- **Benchmark hiện trạng:** `experiments/dtu_subset_logs.csv` đang rỗng (chỉ có header). `eval_dtu_metrics.py` đã kiểm chứng chạy thành công trên `jobs/65ab2eeb/fused.ply` vs `scan9_49v.ply` (`Acc=0.9595mm`, `Comp=1.4567mm`, `Overall=1.2081mm`).

## 4. Lỗi Ẩn & Điểm Cần Khắc Phục Ngay
1. **Chưa có Git repository:** Cần khởi tạo ngay trước mọi chỉnh sửa.
2. **`backend/run_cv11_job.sh` dòng 91 kiểm tra `eval.py` không tồn tại:** Repo `CasMVSNet` dùng `test.py` (không có `eval.py`), làm mọi lượt upload ảnh thực tế rơi về fallback.
3. **`colmap 3.12.6` thiếu CUDA:** Không chạy được `colmap patch_match_stereo` → dùng COLMAP cho Sparse SfM và dùng **PatchmatchMVS (PyTorch CUDA)** + **CasMVSNet** + **MVSNetClassic** để so sánh đa thuật toán MVS.
4. **Phình dung lượng `jobs/` (`440 MB`, 26 job):** Cần thêm cơ chế quản lý storage & dọn dẹp tự động trong `core/storage.py`.
5. **Đo thực tế VRAM FP16 trên RTX 3050 4 GB (`batch_size=1`):**
   - `MVSNetClassic` (512×384, D=64, 3v train): `1.07 GB` alloc / `1.25 GB` reserved — An toàn.
   - `CasMVSNet` (512×384, 3v train): `1.88 GB` alloc / `1.97 GB` reserved — An toàn.
   - `ResUNet3DCompletion` (`96³`, `base_ch=24` train): `2.09 GB` alloc / `2.49 GB` reserved — Khuyến nghị dùng `base_ch=16..20` hoặc `80³` để luôn dư biên an toàn dưới `2.0 GB`.
   - `CasMVSNet` (896×672, 5v infer FP32): `1.56 GB` alloc / `3.07 GB` reserved — Bật FP16 AMP để giữ dưới `1.8 GB`.
