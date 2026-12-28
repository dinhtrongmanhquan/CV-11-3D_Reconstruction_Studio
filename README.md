# CV-11 · Multi-Modal 3D Reconstruction & AI Shape Completion Platform

Nền tảng nghiên cứu và thực nghiệm tái tạo hình dạng 3D chất lượng hình học cao từ **nhiều ảnh**, **video đa vật thể (chọn riêng 1 vật thể)** và **AI Shape Completion nhánh động vật** với phân tách minh bạch 3 vùng **Observed / Inferred / Uncertain**, tối ưu trọn vẹn cho **NVIDIA RTX 3050 Laptop 4 GB VRAM** trên Windows + WSL2 Ubuntu.

---

## 1. Kiến trúc Hệ thống & Tài liệu Kỹ thuật

Toàn bộ tài liệu phân tích, kiến trúc và chính sách khoa học được lưu ngay tại thư mục gốc dự án:
- [`PROJECT_AUDIT.md`](./PROJECT_AUDIT.md) — Kiểm toán thực tế phần cứng, môi trường, dữ liệu và điểm gãy.
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Kiến trúc module hóa (`core/`, `pipelines/`, `backend/routers/`) + adapter bảo toàn 100% pipeline cũ.
- [`IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md) — Lộ trình triển khai 6 giai đoạn & ma trận 14 tiêu chí nghiệm thu.
- [`MODEL_SELECTION.md`](./MODEL_SELECTION.md) — Chọn mô hình, giới hạn VRAM đo thực tế trên RTX 3050 4 GB và phương án dự phòng.
- [`DATASET_POLICY.md`](./DATASET_POLICY.md) — Chính sách chia tập chống data leakage (DTU & Animal) và minh bạch nhãn benchmark.

### Cấu trúc Module Chính
```text
cv11_solo/
├── core/                        # Config D:-cache, GPU Scheduler Lock, Job Manager, Storage, Registries
├── backend/                     # FastAPI app.py, routers (system/video/animal), MVS & Meshing scripts
├── pipelines/
│   ├── dtu_mvs/                 # Image Quality Checker, COLMAP->Scan, PatchmatchMVS CUDA, MVSNetClassic, Export GLB/OBJ/PLY
│   ├── video/                   # FFmpeg Ingest, YOLOv8n-seg Detect, Click/Text Select, Tracking, Segmentation, Smart Frames, Motion, Video-to-3D
│   └── animal/                  # CV11-Animal3D-Synth-v1 Builder, Segmentation, Pose, AnimalResUNet3D Completion, 6-Metric Evaluation
├── datasets/                    # registry.json + animals/ (strict 24 Train / 6 Val / 6 Test per-individual split)
├── models/                      # video/yolov8n-seg.pt + animals/animal_completion3d.ckpt
├── checkpoints/                 # casmvsnet_dtu.ckpt + mvsnet_sparse_finetuned.ckpt
├── experiments/                 # CSV training/benchmark logs, experiment_registry.json, charts/*.png
├── frontend/                    # Web Studio 6 tab (index.html + studio.js + Three.js WebGL Viewer)
└── tests/                       # Bộ kiểm thử tự động 14 tiêu chí nghiệm thu
```

---

## 2. Khởi chạy Web Studio (6 Khu vực Chức năng)

Mở terminal WSL2 Ubuntu:
```bash
cd /home/msi13/cv11_solo
/home/msi13/cv11_envs/web_3d/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
Mở trình duyệt tại **`http://127.0.0.1:8000`** để sử dụng đầy đủ 6 tab:
1. **Dashboard**: Trạng thái GPU/VRAM realtime (`nvidia-smi`), RAM/Disk (`C:` & `D:`), GPU Scheduler Lock, Dataset Registry, lịch sử jobs và nút dọn dẹp an toàn.
2. **Image 3D**: Tái tạo từ 22 cảnh DTU (`2–49` ảnh, chọn góc nhìn, so sánh trực tiếp `CasMVSNet` vs `PatchmatchMVS CUDA` vs `MVSNetClassic`) hoặc Upload 2–49 ảnh thực tế (kiểm tra mờ/trùng/đa dạng góc -> COLMAP 3.12.6 Sparse SfM -> MVS).
3. **Video 3D**: Upload MP4/MOV/AVI -> Trim thời gian -> Phát hiện đa vật thể (`YOLOv8n-seg`) -> Click trực tiếp hoặc nhập văn bản chọn **đúng 1 vật thể** -> Tracking giữ ID -> Segmentation tách nền -> Phân tích chuyển động camera vs vật thể động -> Smart Frame Selection (thêm/bỏ thủ công) -> Dựng 3D riêng vật thể đó.
4. **Animal Completion**: Nhánh AI độc lập (`AnimalResUNet3D`, 0.42 GB VRAM) hoàn thiện hình dạng 3D động vật từ dữ liệu thiếu, so sánh Before / After và hiển thị rõ 3 vùng **Observed (Xanh lá)** / **Inferred (Cam)** / **Uncertain (Đỏ)** kèm 6 chỉ số định lượng.
5. **3D Model Viewer (Three.js WebGL)**: Xoay/Zoom/Pan, đổi nền, chỉnh ánh sáng, bật/tắt **Wireframe**, chuyển **Mesh / Provenance / Before / Point Cloud**, tải xuống **.GLB / .OBJ / .PLY**.
6. **Training & Benchmarks**: Theo dõi log huấn luyện, bảng so sánh DTU đa thuật toán, bảng 6 chỉ số Animal Completion, Experiment Registry và biểu đồ chất lượng cao.

*(Tùy chọn truy cập từ điện thoại: `cloudflared tunnel --url http://localhost:8000`)*

---

## 3. Huấn luyện lại & Chạy Benchmark Định lượng

```bash
cd /home/msi13/cv11_solo

# 1. Huấn luyện MVSNetClassic (chỉ dùng local_train_scans, KHÔNG chạm scan9/24/114)
/home/msi13/cv11_envs/casmvs_pt/bin/python experiments/train_mvsnet_classic.py --epochs 5

# 2. Chạy benchmark so sánh 3 thuật toán MVS trên held-out DTU (scan9, scan24, scan114)
/home/msi13/cv11_envs/web_3d/bin/python experiments/benchmark_mvs_algorithms.py

# 3. Xây dựng dataset động vật tách cá thể & huấn luyện AnimalResUNet3D
/home/msi13/cv11_envs/web_3d/bin/python pipelines/animal/dataset_builder.py --res 64
/home/msi13/cv11_envs/casmvs_pt/bin/python pipelines/animal/completion.py train --epochs 24

# 4. Đánh giá 6 chỉ số Animal Completion trên 6 cá thể Held-Out Test
/home/msi13/cv11_envs/casmvs_pt/bin/python pipelines/animal/evaluation.py
```

---

## 4. Kiểm thử Tự động 14 Tiêu chí Nghiệm thu

Đảm bảo server FastAPI đang chạy trên cổng `8000`, sau đó chạy:
```bash
/home/msi13/cv11_envs/web_3d/bin/python /home/msi13/cv11_solo/tests/test_cv11_platform.py
```

---

## 5. Giới hạn Khoa học & Tối ưu Phần cứng (RTX 3050 4 GB)
- **Tách môi trường:** `web_3d` (FastAPI/Open3D/Trimesh) và `casmvs_pt` (PyTorch 2.5.1+cu121 / YOLOv8n-seg / CasMVSNet / AnimalResUNet3D) tách biệt hoàn toàn, chạy tuần tự qua `GPUScheduler` Lock (không bao giờ nạp đồng thời 2 model lớn).
- **Bảo vệ ổ C:**: Mọi cache (`TORCH_HOME`, `HF_HOME`, `YOLO_CONFIG_DIR`, `MPLCONFIGDIR`) đều được chuyển hướng sang `D:\học\thigiacmaytinh\cv11_solo\_cache\`.
- **Minh bạch benchmark:** Các chỉ số DTU cục bộ được đo so với **49-view dense teacher proxy** (`DTU-Local-49v-Proxy`) và luôn ghi chú rõ khác biệt so với Official DTU Laser STL + ObsMask.
