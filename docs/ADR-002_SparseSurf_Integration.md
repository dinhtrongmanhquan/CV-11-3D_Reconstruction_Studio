# ADR-002 · Tích hợp Thuật toán SparseSurf (AAAI 2026) vào Nền tảng CV-11

- **Trạng thái:** Accepted & Implemented
- **Ngày:** 2026-12-29
- **Nguồn gốc:** [`https://github.com/miya-oi/SparseSurf.git`](https://github.com/miya-oi/SparseSurf.git) (cloned tại `~/cv11_repos/SparseSurf`, commit `HEAD`)
- **Bài báo gốc:** *SparseSurf: Sparse-View 3D Gaussian Splatting for Surface Reconstruction* (Meiying Gu et al., AAAI 2026, Vol. 40, No. 6, pp. 4311–4319)

---

## 1. Kiểm toán Thực tế Mã nguồn & Ràng buộc Phần cứng (RTX 3050 4 GB + WSL2)

| Thành phần trong `miya-oi/SparseSurf` | Kiểm chứng thực tế trên máy | Quyết định Kiến trúc |
| :--- | :--- | :--- |
| `utils/vismvsnet.pt` (4.76 MB) + `utils/feat_utils.py` (`FeatExt`) | Có sẵn ngay trong repo; trích xuất 3 tầng đặc trưng sâu 32 kênh (`1/8, 1/4, 1/2`), tốn `< 0.35 GB` VRAM | **Tái sử dụng trực tiếp 100%** từ `~/cv11_repos/SparseSurf` |
| `utils/loss_utils.py` (`l1_loss`, `ssim`, `loss_depth_smoothness`) & `utils/graphics_utils.py` (`normal_from_depth_image`) | Chạy thuần PyTorch CUDA, tương thích `torch 2.5.1+cu121` | **Import trực tiếp** từ repo gốc |
| `submodules/diff-plane-rasterization` & `submodules/simple-knn` | WSL2 Ubuntu không có `nvcc` hệ thống (`nvidia-cuda-nvcc-cu12` PyPI chỉ chứa `ptxas`), đồng thời `g++ 15.2.0` vượt giới hạn compiler hỗ trợ của CUDA 12.1 | **Thay tầng rasterizer C++/CUDA bằng bộ tối ưu hóa trường độ sâu–pháp tuyến phẳng khả vi thuần PyTorch CUDA** (0 phụ thuộc `nvcc`, an toàn tuyệt đối trên RTX 3050) |
| `utils/FoundationStereo` (`ViT-Large`, ~1.5 GB checkpoint riêng) | Không đi kèm repo; đỉnh VRAM 5–7 GB vượt trần RTX 3050 4 GB | **Thay bằng SGTA 4GB-safe** kết hợp đặc trưng `vismvsnet.pt` đa tỷ lệ + chuẩn hóa pháp tuyến từ độ sâu + kiểm tra nhất quán đa góc nhìn (`< 1.3 GB` VRAM) |

---

## 2. Kiến trúc Thuật toán `sparsesurf` trong CV-11

Tệp triển khai: `pipelines/dtu_mvs/algorithms/sparsesurf_mvs.py` (không sửa bất kỳ file nào trong repo gốc `~/cv11_repos/SparseSurf`).

1. **Khởi tạo Hình học Đa tỷ lệ bằng `vismvsnet.pt` (`FeatExt` của SparseSurf):**
   - Tầng 1 (`H/8`, 96 lớp sâu): Khớp tương quan cosine đặc trưng 32 kênh chuẩn hóa đa góc nhìn → độ sâu thô `D1`.
   - Tầng 2 (`H/4`, 25 lớp tinh chỉnh cục bộ): Quét mặt phẳng đồng dạng quanh `D1` trên đặc trưng `f2` → `D2`.
   - Tầng 3 (`H/2`, 17 lớp siêu mịn): Quét mặt phẳng tinh trên đặc trưng `f3` kết hợp soft-argmin sub-pixel → độ sâu khởi tạo `D3` & bản đồ tin cậy đa góc.
2. **Tối ưu Hóa Bề mặt Theo Cảnh (SparseSurf SGTA + PFEGC — 45 vòng Adam thuần PyTorch CUDA):**
   - **PFEGC (`utils/feat_utils.py`):** Cưỡng bức nhất quán cosine đặc trưng 32 kênh `vismvsnet.pt` giữa góc tham chiếu, các góc lân cận và **góc nhìn giả (pseudo-view)** nội suy.
   - **Photometric L1 + SSIM (`utils/loss_utils.py`):** Tối ưu khớp kết cấu RGB đa góc nhìn `0.8 * L1 + 0.2 * (1 - SSIM)`.
   - **SGTA Geometry–Texture & Normal Alignment (`normal_from_depth_image` + `loss_depth_smoothness`):** Ràng buộc mượt độ sâu có trọng số biên ảnh `exp(-|∇I|)` và nhất quán pháp tuyến bề mặt 3D giữa các góc nhìn.
   - **Multi-View Reprojection Consistency:** Phạt sai lệch độ sâu tái chiếu 2 chiều để loại bỏ điểm bay ngoài vật thể.
3. **Hợp đồng Giao tiếp Thống nhất CV-11:**
   - Xuất đúng định dạng `depth_*.npy`, `prob_*.npy`, `rgb_*.png`, `cam_*.npz`, `meta.json` để nối liền mạch vào:
     - `backend/mesh_reconstruct.py` (`clean_smooth` / `clean_strict` / `watertight`),
     - `backend/run_dtu_scan.sh`, `backend/run_cv11_job.sh`, `backend/app.py`,
     - Giao diện 2 tab (`01 · Dựng 3D` & `02 · So sánh Thuật toán & Biểu đồ ML` + Dual Synced 3D Comparator `A ↔ B`),
     - Bộ benchmark định lượng **6 thuật toán** trên 3 cảnh Held-Out (`scan9, scan24, scan114`).

---

## 3. Tiêu chí Nghiệm thu
1. `sparsesurf` chạy độc lập hoàn toàn từ `~/cv11_repos/SparseSurf/utils/vismvsnet.pt` (không dùng checkpoint CasMVSNet), đỉnh VRAM **`<= 2.0 GB`** trên RTX 3050 4 GB, thời gian dựng 3–5 ảnh **`<= 30 giây`**.
2. Xuất hiện đầy đủ trong danh sách thuật toán Tab 1, Dual Comparator Tab 2, bảng `%` 6 thuật toán, 4 đồ thị Chart.js, biểu đồ PNG và Báo cáo `.MD`/`.TEX`.
3. Chạy thử thực tế và kiểm chứng định lượng trên đủ 3 cảnh Held-Out (`scan9, scan24, scan114`) so sánh công bằng với 5 thuật toán còn lại; bộ kiểm thử tự động đạt 100%.
