# MODEL_SELECTION.md — Lựa chọn Mô hình Tối ưu cho RTX 3050 4 GB VRAM

**Giới hạn phần cứng đo thực tế:** RTX 3050 Laptop 4096 MiB tổng (~2.5–2.7 GB VRAM khả dụng trong WSL2 khi Windows + trình duyệt đang mở).  
**Nguyên tắc:** Ưu tiên độ chính xác hình học, không dùng mô hình đòi 12–24 GB VRAM; chạy tuần tự 1 model GPU/lúc qua `core/gpu_scheduler.py` và bật FP16 AMP.

| Tác vụ | Mô hình chọn triển khai | VRAM ước tính / đo thực tế | Lý do chọn & Phương án thay thế |
| :--- | :--- | :---: | :--- |
| **MVS Baseline (Chính)** | **`CasMVSNet`** (`casmvsnet_dtu.ckpt`, FP16/FP32) | `1.5–1.9 GB` *(đã đo)* | Độ chính xác cao, phân tầng coarse-to-fine nhẹ VRAM, đã chạy ổn định trên 2..49 ảnh. |
| **MVS So sánh #1** | **`PatchmatchMVS`** (PyTorch CUDA multi-scale PatchMatch + adaptive propagation) | `~1.0–1.3 GB` | Thay thế hoàn hảo cho `colmap patch_match_stereo` (bản apt không có CUDA), chạy nhanh, nhẹ VRAM, cho phép so sánh trực tiếp với `CasMVSNet` trên cùng đầu vào. |
| **MVS So sánh #2** | **`MVSNetClassic`** (Single-stage 3D-CNN, `D=64`) | `1.07 GB` *(đã đo)* | Baseline lịch sử ECCV 2018 đúng yêu cầu CV-11 để đối chiếu chất lượng và VRAM với `CasMVSNet`. |
| **Camera Pose (Ảnh ngoài & Video)** | **`COLMAP 3.12.6`** (CPU Sparse SfM: SIFT + Matcher + Mapper + Undistorter) | `0 GB VRAM` (CPU) | Bản apt đã có sẵn, ổn định cho ước lượng pose (có timeout 120s + `--mask_path` cho vật thể video). |
| **Video Object Detection & Instance Mask** | **`YOLOv8n` + `YOLOv8n-seg`** (`ultralytics`, ~6.7 MB) | `~0.35 GB` | Cực nhẹ, chạy >60 FPS, phát hiện đa vật thể (xe, bàn, ghế, chó, mèo, ngựa...) kèm mask & hỗ trợ chọn bằng click hoặc tên lớp văn bản. |
| **Video Object Tracking** | **`ByteTrack` (tích hợp Ultralytics) + Color/IoU Re-ID** | `~0.05 GB` (CPU) | Giữ ID ổn định qua các frame, phát hiện mất dấu/che khuất, hỗ trợ người dùng chọn lại vật thể. Fallback: OpenCV CSRT + Optical Flow khi cần. |
| **Video Segmentation tinh biên** | **`YOLOv8n-seg` + OpenCV GrabCut / Guided Mask Refinement** | `~0.35 GB` (hoặc CPU) | Tránh nặng VRAM của `SAM 2 Large` (~6 GB); giữ biên hình học sắc nét, xuất đủ Object Mask, Background Mask, BBox, ID, Confidence. *(Tùy chọn nâng cấp: `SAM 2.1 Tiny` FP16 ~1.1 GB nếu người dùng muốn cài thêm).* |
| **Animal Shape Completion (3D AI)** | **`ResUNet3DCompletion`** (`base_ch=20`, lưới `64³..96³`, FP16 AMP + 3D Dice/BCE + Color L1) | `~1.4–2.0 GB` *(đã đo)* | Học trực tiếp hình dạng & màu 3D, chạy vừa khít RTX 3050 4 GB; đầu ra xác suất `occ_prob ∈ [0,1]` cho phép phân lớp tự nhiên 3 vùng **`Observed / Inferred / Uncertain`**. |
| **Animal Completion Baseline** | **Screened Poisson Geometric Baseline** (Open3D CPU) | `0 GB VRAM` (CPU) | Làm mốc đối chiếu định lượng (Trước AI vs Sau AI Completion) trên cùng tập Test động vật. |
