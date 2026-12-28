# ARCHITECTURE.md — Kiến trúc Hệ thống CV-11 (Modular + Adapter)

## 1. Nguyên tắc Kiến trúc
- **Bảo toàn 100% mã nguồn hiện tại:** Giữ nguyên gốc `D:\học\thigiacmaytinh\cv11_solo`, giữ nguyên `backend/` đang hoạt động và nối các nhánh mới thông qua **module mới (`core/`, `pipelines/`) + adapter tương thích ngược**.
- **Tách biệt môi trường & Quản lý GPU đơn luồng:** Mọi tác vụ GPU chạy qua `core/gpu_scheduler.py` (`asyncio.Lock` + subprocess cô lập) bảo đảm **không bao giờ nạp đồng thời 2 mô hình lớn trên RTX 3050 4 GB**.
- **Tái sử dụng lõi 3D:** Nhánh **Image**, **Video** và **Animal** đều chuẩn hóa đầu ra về cùng định dạng chuẩn (`images/`, `masks/`, `cams/` hoặc `COLMAP sparse/0` → MVS → Point Cloud Fusion → Mesh Reconstruction → Provenance Tagging → Export **GLB / OBJ / PLY**).

## 2. Luồng Dữ liệu Tổng thể

```text
[1. INPUT]
   ├── Multi-Image Upload / DTU Scan (2..49 ảnh)
   ├── Video Upload (MP4/MOV/AVI + Trim + Click-to-Select Object)
   └── Animal Input (Images / Video / Partial PLY / Test Animal Split)
            │
            ▼
[2. PREPROCESSING & OBJECT ISOLATION]
   ├── Image Quality Checker (Blur Laplacian, Duplicate pHash, View Diversity)
   ├── Video Pipeline: YOLOv8n Detect -> Click Select -> ByteTrack Track
   │                   -> YOLOv8n-seg / GrabCut Mask -> Smart Frame Selector
   │                   -> Camera vs Object Motion Classifier (Stable Pose Window)
   └── Animal Pipeline: Animal Detect/Seg -> Pose Stability -> Partial 3D
            │
            ▼
[3. 3D RECONSTRUCTION (SHARED MVS CORE)]
   ├── Camera Estimation: DTU Calib OR COLMAP 3.12.6 Sparse SfM (masked)
   ├── Multi-Algorithm MVS (PyTorch CUDA FP16):
   │      • CasMVSNet (Baseline chính)
   │      • PatchmatchMVS (PyTorch CUDA multi-scale PatchMatch stereo)
   │      • MVSNetClassic (Single-stage 3D-CNN)
   └── Multi-View Geometric Fusion + Depth/Confidence Maps + Point Cloud
            │
            ▼
[4. AI SHAPE COMPLETION & 3-ZONE PROVENANCE]
   ├── ResUNet3DCompletion (PyTorch 3D-CNN trained on split dataset)
   ├── Strict Provenance Classification per 3D vertex:
   │      • Observed Geometry  (Green — trực tiếp từ ảnh/video)
   │      • Inferred Geometry  (Amber — AI dự đoán độ tin cậy >= 0.65)
   │      • Uncertain Geometry (Red   — độ tin cậy thấp 0.40..0.65 / vùng biên)
   └── Screened Poisson + Sharp Multi-View RGB Reprojection
            │
            ▼
[5. EXPORT & WEB STUDIO]
   ├── Export: result.glb (true color), result_provenance.glb (3 vùng),
   │           result_pcd.glb (point cloud), result.obj, result.ply
   └── FastAPI + Multi-Tab WebGL Studio (Three.js + Dashboard + Training Monitor)
```

## 3. Phân rã Module (Tương thích ngược với `backend/`)
```text
cv11_solo/
├── backend/                     # Giữ nguyên code cũ, thêm router/adapter gọi core & pipelines
├── core/
│   ├── config.py                # Đường dẫn D:, biến cache TORCH/HF/YOLO, giới hạn VRAM 4GB
│   ├── gpu_scheduler.py         # Khóa GPU tuần tự, theo dõi nvidia-smi realtime, giải phóng VRAM
│   ├── job_manager.py           # Quản lý vòng đời job, progress, cancel, log hợp nhất
│   ├── storage.py               # Giới hạn dung lượng jobs/outputs, dọn rác an toàn
│   ├── registry.py              # Dataset Registry (nguồn, license, split, checksum)
│   └── experiment_manager.py    # Experiment Registry (model, seed, GPU/VRAM, metrics, commit)
├── pipelines/
│   ├── dtu_mvs/
│   │   ├── image_quality.py     # Kiểm tra mờ (Laplacian), trùng lặp (dHash), đa dạng góc
│   │   ├── export_3d.py         # Xuất chuẩn GLB (color/provenance/pcd) + OBJ + PLY
│   │   └── algorithms/
│   │       └── patchmatch_mvs.py# PatchmatchMVS PyTorch CUDA để so sánh với CasMVSNet
│   ├── video/
│   │   ├── ingest.py            # ffprobe/ffmpeg metadata, preview, trim khoảng thời gian
│   │   ├── object_detection.py  # YOLOv8n/v8n-seg phát hiện đa vật thể
│   │   ├── object_selection.py  # Chọn vật thể bằng click (x,y), ID hoặc tên lớp văn bản
│   │   ├── tracking.py          # ByteTrack / IoU+Hist tracking + phát hiện mất dấu & re-select
│   │   ├── segmentation.py      # Tách Object Mask / Background Mask / BBox / Confidence
│   │   ├── frame_quality.py     # Chấm điểm nét, mờ, trùng lặp, kích thước vật thể, góc nhìn mới
│   │   ├── extract_frames.py    # Chọn frame thông minh + cho phép thêm/bỏ thủ công
│   │   ├── camera_motion.py     # Phân biệt chuyển động camera vs vật thể động + cảnh báo thiếu góc
│   │   └── video_to_3d.py       # Chuyển đổi dữ liệu video đã tách -> COLMAP + MVS pipeline
│   └── animal/
│       ├── dataset_builder.py   # Tạo & quản lý bộ 3D động vật tách cá thể (Train/Val/Test)
│       ├── segmentation.py      # Phát hiện & tách mask động vật
│       ├── pose.py              # Ước lượng ổn định tư thế & trục chuẩn động vật
│       ├── completion.py        # Huấn luyện & suy luận ResUNet3DCompletion + phân tách 3 vùng
│       └── evaluation.py        # Chamfer, F-score, IoU, P2S, Missing-Acc, Observed-Preservation
├── datasets/animals/            # Dữ liệu nhánh Animal (raw/processed/splits/registry.json)
├── experiments/                 # Logs, Registry, biểu đồ 300-DPI
├── frontend/                    # Web Studio 6 khu vực + Three.js 3D Viewer
├── outputs/                     # Kết quả xuất chuẩn & báo cáo
└── tests/                       # Bộ kiểm thử tự động 14 tiêu chí nghiệm thu
```
