# CV-11 — Tái tạo hình dạng vật thể 3D từ ảnh đa góc nhìn không đầy đủ (Solo)

Dự án triển khai thực tế đề tài **CV-11**:
- **Trọng tâm nghiên cứu:** Đánh giá & fine-tune **MVSNet** (2 / 3 / 5 view) và so sánh với **CasMVSNet** trên tập cảnh **DTU** (`uniform` vs `random`) theo các chỉ số **Accuracy, Completeness, Chamfer Distance, VRAM**.
- **Hệ thống demo:** Web mobile (`<model-viewer>`) → FastAPI (`GPU_LOCK` chống OOM) → COLMAP → MVSNet/CasMVSNet → Open3D Poisson Meshing + Decimate `.glb` → tự động Fallback DTU an toàn.

---

## Cấu trúc thư mục

```text
cv11_solo/
├── backend/
│   ├── app.py                # FastAPI: serve frontend, /api/reconstruct, /api/jobs, /api/metrics, GPU_LOCK
│   ├── run_cv11_job.sh       # Pipeline WSL2: COLMAP (timeout 120s) -> MVS (retry low_mem) -> GLB + Fallback
│   └── convert_to_glb.py     # Chuyển Point Cloud (.ply) hoặc Mesh -> Poisson Mesh -> Decimate <=70k -> .glb
├── frontend/
│   └── index.html            # Web mobile: nén ảnh, chụp/chọn 2-5 ảnh, đổi model/view, hiển thị metric DTU
├── fallback_dtu/
│   ├── casmvsnet_{2,3,5}v.glb
│   ├── mvsnet_{2,3,5}v.glb
│   └── metrics.json          # Số liệu DTU tương ứng hiển thị trực tiếp trên web
├── experiments/
│   ├── dtu_subset_logs.csv   # Bảng log 54 lượt chạy DTU
│   ├── eval_dtu_metrics.py   # Tính Accuracy / Completeness / Chamfer (chuẩn DTU KD-Tree + ObsMask)
│   ├── view_sampler.py       # Sinh pair.txt cho chế độ uniform vs random (seed=42)
│   └── plot_results.py       # Xuất bảng Markdown + 3 biểu đồ 300-DPI cho Word & Poster A1
├── cloud_notebooks/
│   └── cv11_dtu_benchmark_kaggle.ipynb  # Notebook chạy trọn bộ DTU + Fine-tune trên Kaggle/Colab 16 GB VRAM
├── checkpoints/              # Lưu checkpoint .ckpt tải về từ Kaggle/Colab
└── logs/
    └── jobs_history.csv      # Lịch sử job demo (stage, fallback, thời gian)
```

---

## Cách chạy nhanh trên WSL2 Ubuntu

### 1. Cài COLMAP (chỉ chạy 1 lần trong terminal WSL2 — cần nhập mật khẩu `sudo`)
```bash
sudo apt update && sudo apt install -y colmap
```

### 2. Khởi động Web Demo + Cloudflare Tunnel
```bash
cd ~/cv11_solo
~/cv11_envs/web_3d/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
Mở terminal WSL2 thứ 2 để lấy link HTTPS mở trực tiếp trên điện thoại:
```bash
~/.local/bin/cloudflared tunnel --url http://localhost:8000
```

### 3. Chạy thực nghiệm DTU 16 GB VRAM (Ngày 2 → Ngày 5)
1. Tải file `cloud_notebooks/cv11_dtu_benchmark_kaggle.ipynb` lên **Kaggle Notebook** (bật Accelerator: `GPU T4 x2` hoặc `GPU P100` + bật `Internet`) hoặc **Google Colab** (`T4 GPU`).
2. Chạy tuần tự các cell để:
   - Tải DTU subset (`scan9`, `scan24`, `scan114` + tập train nhỏ + Ground Truth STL).
   - Fine-tune `MVSNet` cho chế độ ít góc nhìn (2/3/5 view).
   - Chạy đủ ma trận `3 cảnh × 3 số view × 2 cách chọn góc (uniform/random) × 3 mô hình`.
   - Xuất `cv11_cloud_outputs.zip` gồm `dtu_subset_logs.csv`, 3 biểu đồ `.png`, `mvsnet_finetuned.ckpt`, 6 file `.glb` và `metrics.json`.
3. Giải nén kết quả về đúng thư mục `D:\học\thigiacmaytinh\cv11_solo\` (đè vào `fallback_dtu/`, `experiments/`, `checkpoints/`).
