# IMPLEMENTATION_PLAN.md — Lộ trình Triển khai 6 Giai đoạn (CV-11)

| Giai đoạn | Mục tiêu chính | Đầu ra kiểm chứng được | Kiểm thử bắt buộc |
| :--- | :--- | :--- | :--- |
| **GĐ 1** *(Xong)* | Audit thực tế, không sửa code | `PROJECT_AUDIT.md`, đo VRAM thực tế 4 GB | `api/health`, `eval_dtu_metrics`, VRAM bench |
| **GĐ 2** *(Đang làm)* | Bảo toàn Git + 5 tài liệu thiết kế | `.git` commit gốc + 5 file `.md` | `git status`, `git log` |
| **GĐ 3** | Nền tảng `core/` + Vá Image-to-3D + `PatchmatchMVS` + Xuất GLB/OBJ/PLY | `core/*`, `pipelines/dtu_mvs/*`, sửa `run_cv11_job.sh` (`test.py`), chạy so sánh thuật toán MVS & ghi Experiment Registry | Upload ảnh thật chạy qua COLMAP+MVS; xuất đủ `.glb/.obj/.ply`; benchmark so sánh `CasMVSNet` vs `PatchmatchMVS` |
| **GĐ 4** | Video-to-3D MVP hoàn chỉnh | `pipelines/video/*` + API `/api/video/*` (upload, detect, click select, track, segment, smart frames, manual edit, camera motion, reconstruct) | Test đầu-cuối trên video MP4 đa vật thể (chọn đúng 1 vật thể → tách mask → chọn frame → dựng 3D → xuất GLB/OBJ/PLY) |
| **GĐ 5** | Nhánh Animal Shape Completion + 3 vùng `Observed / Inferred / Uncertain` | `pipelines/animal/*`, `datasets/animals/`, checkpoint `animal_completion3d.ckpt`, bảng đánh giá 6 chỉ số tách cá thể | Đo đủ `Chamfer, F-score, IoU, P2S, Missing-Acc, Observed-Preservation`; kiểm chứng file `result_provenance.glb` 3 màu rõ ràng |
| **GĐ 6** | Web Studio 6 khu vực + Three.js 3D Viewer + Training Monitor + Audit cuối | Giao diện 6 tab đầy đủ (Dashboard, Image, Video, Animal, 3D Viewer wireframe/pcd/provenance/export, Training Monitor) + `tests/test_cv11_platform.py` | Pass toàn bộ **14/14 tiêu chí nghiệm thu** trên RTX 3050 4 GB |
