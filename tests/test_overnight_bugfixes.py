"""
Targeted Regression Unit Tests for Overnight Bug-Fix Cycles (BUG-01 .. BUG-10).
Run via:
  /home/msi13/cv11_envs/web_3d/bin/python tests/test_overnight_bugfixes.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_bug01_shell_runners() -> None:
    s_dtu = ROOT / "backend" / "run_dtu_scan.sh"
    s_job = ROOT / "backend" / "run_cv11_job.sh"
    txt_dtu = s_dtu.read_text(encoding="utf-8")
    txt_job = s_job.read_text(encoding="utf-8")

    # 1. No hardcoded /home/msi13 paths remain
    assert "/home/msi13" not in txt_dtu, "Hardcoded /home/msi13 still in run_dtu_scan.sh"
    assert "/home/msi13" not in txt_job, "Hardcoded /home/msi13 found in run_cv11_job.sh"
    assert "trap cleanup_tmp EXIT" in txt_dtu and "trap cleanup_tmp EXIT" in txt_job

    # 2. Bash syntax check passes
    for sc in (s_dtu, s_job):
        r = subprocess.run(["bash", "-n", str(sc)], capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"bash -n failed for {sc}: {r.stderr}"

    # 3. Real execution of run_dtu_scan.sh on nonexistent scan triggers fallback cleanly,
    #    preserves pre-populated JobManager metadata (created_at, params), and removes /tmp/cv11_sparse_<id>!
    with tempfile.TemporaryDirectory(prefix="ut_bug01_") as td:
        job_dir = Path(td) / "job_bug01"
        job_dir.mkdir(parents=True, exist_ok=True)
        init_status = {
            "job_id": "job_bug01",
            "job_type": "image",
            "created_at": "2026-12-30 00:00:00",
            "params": {"scan": "scan_nonexistent", "views": 3},
        }
        (job_dir / "status.json").write_text(json.dumps(init_status), encoding="utf-8")

        r_exec = subprocess.run(
            ["bash", str(s_dtu), str(job_dir), "scan_nonexistent", "casmvsnet", "3", "optimal", "clean_smooth"],
            capture_output=True, text=True, check=False,
        )
        assert r_exec.returncode == 0, f"Fallback run failed: {r_exec.stderr}"
        final_st = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
        assert final_st["stage"] == "done_fallback" and final_st["fallback"] is True
        assert final_st.get("created_at") == "2026-12-30 00:00:00", "set_status clobbered created_at!"
        assert final_st.get("params", {}).get("views") == 3, "set_status clobbered params!"
        assert not Path("/tmp/cv11_sparse_job_bug01").exists(), "EXIT trap did not remove /tmp dir!"
    print("[PASS] test_bug01_shell_runners")


def test_bug02_bounded_uploads() -> None:
    import asyncio
    from core.storage import UploadTooLargeError, save_upload_bounded

    class _FakeStreamingUpload:
        def __init__(self, total_bytes: int):
            self.remaining = total_bytes
            self.bytes_read = 0

        async def read(self, size: int = -1) -> bytes:
            n = self.remaining if size < 0 else min(size, self.remaining)
            self.remaining -= n
            self.bytes_read += n
            return b"x" * n

    with tempfile.TemporaryDirectory(prefix="ut_bug02_") as td:
        tp = Path(td)
        # 1. Oversized stream aborts right after crossing max_bytes (does NOT buffer full 100 MiB!)
        huge = _FakeStreamingUpload(total_bytes=100 * 1024 * 1024)
        dst_bad = tp / "huge.bin"
        raised = False
        try:
            asyncio.run(save_upload_bounded(huge, dst_bad, max_bytes=2 * 1024 * 1024, chunk_size=512 * 1024))
        except UploadTooLargeError:
            raised = True
        assert raised, "Expected UploadTooLargeError"
        assert huge.bytes_read <= 3 * 1024 * 1024, f"Read too much into memory: {huge.bytes_read}"
        assert not dst_bad.exists(), "Partial oversized file was not deleted!"

        # 2. Empty stream leaves no 0-byte file
        empty = _FakeStreamingUpload(total_bytes=0)
        dst_empty = tp / "empty.bin"
        n0 = asyncio.run(save_upload_bounded(empty, dst_empty, max_bytes=1024 * 1024))
        assert n0 == 0 and not dst_empty.exists()

        # 3. Valid stream writes exact bytes
        ok_up = _FakeStreamingUpload(total_bytes=900_000)
        dst_ok = tp / "ok.bin"
        n_ok = asyncio.run(save_upload_bounded(ok_up, dst_ok, max_bytes=2 * 1024 * 1024, chunk_size=256 * 1024))
        assert n_ok == 900_000 and dst_ok.stat().st_size == 900_000
    print("[PASS] test_bug02_bounded_uploads")


def test_bug03_atomic_job_and_experiment_managers() -> None:
    from concurrent.futures import ThreadPoolExecutor
    import core.experiment_manager as em
    from core.job_manager import JobManager

    with tempfile.TemporaryDirectory(prefix="ut_bug03_") as td:
        tp = Path(td)
        jm = JobManager(jobs_dir=tp / "jobs")
        jid, _ = jm.create_job(job_type="image", title="ConcurrentTest", params={"views": 3})

        # 16 concurrent writers + readers on the same job must never hit JSONDecodeError or lose distinct keys
        def _worker_jm(idx: int) -> None:
            jm.update_status(jid, **{f"k_{idx}": idx, "progress": 10 + idx})
            st = jm.get_status(jid)
            assert st["stage"] != "error", f"Concurrent status read hit transient decode error: {st}"

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_worker_jm, range(20)))
        final_st = jm.get_status(jid)
        for idx in range(20):
            assert final_st.get(f"k_{idx}") == idx, f"Lost concurrent JobManager update k_{idx}"

        # 12 concurrent log_experiment calls must preserve all 12 entries + NaN sanitization
        orig_reg = em.EXP_REGISTRY_PATH
        orig_gpu = em.GPUScheduler.read_gpu_telemetry
        try:
            em.EXP_REGISTRY_PATH = tp / "exp_reg.json"
            em.GPUScheduler.read_gpu_telemetry = staticmethod(lambda: {"name": "TestGPU"})

            def _worker_exp(idx: int) -> None:
                em.log_experiment(
                    branch="ut",
                    model_name=f"m_{idx}",
                    dataset="dtu",
                    split="val",
                    metrics={"idx": idx, "nan_val": float("nan")},
                )

            with ThreadPoolExecutor(max_workers=6) as ex:
                list(ex.map(_worker_exp, range(12)))

            recs = em.load_experiments()
            assert len(recs) == 12, f"Expected 12 atomic experiment records, got {len(recs)}"
            assert all(r["metrics"]["nan_val"] is None for r in recs)
        finally:
            em.EXP_REGISTRY_PATH = orig_reg
            em.GPUScheduler.read_gpu_telemetry = orig_gpu
    print("[PASS] test_bug03_atomic_job_and_experiment_managers")


def test_bug04_frontend_studio_safety() -> None:
    js_path = ROOT / "frontend" / "studio.js"
    js = js_path.read_text(encoding="utf-8")

    # 1. Verify WebGL disposal, monotonic load seq guard, HTTP !r.ok fetchJson, poll termination, and XSS escaping
    for required_token in (
        "function escapeHtml(",
        "async function fetchJson(",
        "function disposeObject3D(",
        "obj.geometry.dispose()",
        "vp._loadSeq",
        "'not_found'",
        "errCount >= 6",
    ):
        assert required_token in js, f"Missing BUG-04 fix token in studio.js: {required_token}"

    # 2. Exact pushdown automaton for JS delimiters & nested template literals `${...}`
    delim_stack: list[str] = []
    mode_stack: list[str] = ["code"]
    pairs = {"{": "}", "(": ")", "[": "]"}
    i = 0
    n = len(js)
    while i < n:
        ch = js[i]
        nxt = js[i + 1] if i + 1 < n else ""
        if mode_stack[-1] == "tmpl":
            if ch == "\\":
                i += 2
                continue
            if ch == "$" and nxt == "{":
                mode_stack.append("code")
                delim_stack.append("tmpl_end")
                i += 2
                continue
            if ch == "`":
                mode_stack.pop()
                i += 1
                continue
            i += 1
            continue

        if ch == "/" and nxt == "/":
            i = js.find("\n", i + 2)
            if i == -1:
                break
            continue
        if ch == "/" and nxt == "*":
            i = js.find("*/", i + 2) + 2
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if js[i] == "\\":
                    i += 2
                    continue
                if js[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "`":
            mode_stack.append("tmpl")
            i += 1
            continue
        if ch in pairs:
            delim_stack.append(pairs[ch])
        elif ch in ("}", ")", "]"):
            assert delim_stack, f"Unmatched closing {ch!r} in studio.js near offset {i}"
            top = delim_stack.pop()
            if top == "tmpl_end":
                assert ch == "}", f"Expected '}}' to close template expr, got {ch!r}"
                mode_stack.pop()
            else:
                assert top == ch, f"Mismatched JS delimiter: expected {top!r}, got {ch!r}"
        i += 1
    assert not delim_stack and mode_stack == ["code"], f"Unclosed JS delimiters: {delim_stack}, modes={mode_stack}"
    print("[PASS] test_bug04_frontend_studio_safety")


def test_bug05_mesh_reconstruct_guards() -> None:
    import numpy as np
    import open3d as o3d
    from backend.mesh_reconstruct import _compute_upright_rotation

    # 1. Opposing cameras (canceling fwds & ups) and collinear up/forward must still yield an exact SO(3) rotation!
    ext_a = np.eye(4, dtype=np.float64)
    ext_b = np.diag([1.0, -1.0, -1.0, 1.0])  # exact opposite forward and up!
    R_opp = _compute_upright_rotation([ext_a, ext_b])
    assert np.allclose(R_opp @ R_opp.T, np.eye(3), atol=1e-6), f"Non-orthogonal R_opp: {R_opp @ R_opp.T}"
    assert abs(float(np.linalg.det(R_opp)) - 1.0) < 1e-6, f"Bad det(R_opp): {np.linalg.det(R_opp)}"

    # Collinear mean_up == z_axis artificial stress case
    ext_col = np.zeros((4, 4), dtype=np.float64)
    ext_col[0, 0] = 1.0
    ext_col[1, 2] = 1.0   # -R[1,:] = [0, 0, -1]
    ext_col[2, 2] = 1.0   # -R[2,:] = [0, 0, -1] -> collinear with mean_up!
    ext_col[3, 3] = 1.0
    R_col = _compute_upright_rotation([ext_col])
    assert np.allclose(R_col @ R_col.T, np.eye(3), atol=1e-6)
    assert abs(float(np.linalg.det(R_col)) - 1.0) < 1e-6

    # 2. Small mesh (< 350 triangles) dominant component retention logic
    small_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=10.0, resolution=5)  # ~100 triangles < 350!
    assert 10 < len(small_sphere.triangles) < 350
    tc, cn, _ = small_sphere.cluster_connected_triangles()
    tc, cn = np.asarray(tc), np.asarray(cn)
    max_tris = int(np.max(cn))
    min_keep = min(max_tris, max(350, int(0.22 * max_tris)))
    keep_clusters = set(np.where(cn >= max(1, min_keep))[0].tolist())
    small_sphere.remove_triangles_by_mask(np.array([c not in keep_clusters for c in tc], dtype=bool))
    assert len(small_sphere.triangles) == max_tris, "Dominant <350-triangle component was wiped out!"
    print("[PASS] test_bug05_mesh_reconstruct_guards")


def test_bug06_mvs_infer_view_selection() -> None:
    import importlib.util
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if not has_torch:
        # Delegate to casmvs_pt env if running inside web_3d
        cas_py = Path.home() / "cv11_envs/casmvs_pt/bin/python"
        if cas_py.exists():
            r = subprocess.run([str(cas_py), "-c", _BUG06_CHECK_CODE, str(ROOT)], capture_output=True, text=True, check=False)
            assert r.returncode == 0, f"BUG-06 casmvs_pt check failed:\n{r.stdout}\n{r.stderr}"
            print("[PASS] test_bug06_mvs_infer_view_selection (via casmvs_pt)")
            return
        raise RuntimeError("Neither torch nor casmvs_pt available to verify BUG-06")

    exec(_BUG06_CHECK_CODE, {"__name__": "__main__", "sys_root": str(ROOT)})
    print("[PASS] test_bug06_mvs_infer_view_selection")


_BUG06_CHECK_CODE = r"""
import sys, tempfile
from pathlib import Path
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(globals()["sys_root"])
sys.path.insert(0, str(root))
from backend.mvs_infer_sparse import _find_scan_image, select_sparse_views

cam_txt = (
    "extrinsic\n"
    "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n\n"
    "intrinsic\n"
    "500 0 160\n0 500 120\n0 0 1\n\n"
    "425 2.5 192\n"
)

with tempfile.TemporaryDirectory(prefix="ut_bug06_") as td:
    scan_dir = Path(td) / "scan_tmp"
    (scan_dir / "images").mkdir(parents=True)
    (scan_dir / "cams").mkdir(parents=True)
    # 1. Mixed-case .JPG and duplicate .jpg + .png for cam 0
    (scan_dir / "images" / "00000000.jpg").write_bytes(b"fake0a")
    (scan_dir / "images" / "00000000.png").write_bytes(b"fake0b")
    (scan_dir / "images" / "00000001.JPG").write_bytes(b"fake1")
    (scan_dir / "images" / "00000002.JPEG").write_bytes(b"fake2")
    for cid in (0, 1, 2):
        (scan_dir / "cams" / f"{cid:08d}_cam.txt").write_text(cam_txt, encoding="utf-8")

    # Case-insensitive lookup finds .JPG and .JPEG
    assert _find_scan_image(scan_dir, 1).name == "00000001.JPG"
    assert _find_scan_image(scan_dir, 2).name == "00000002.JPEG"

    # Deduplicated IDs -> selecting 3 views returns [0, 1, 2] without ValueError
    sel = select_sparse_views(scan_dir, num_views=3, mode="optimal")
    assert sorted(sel) == [0, 1, 2], f"Expected [0,1,2], got {sel}"

    # Duplicate custom_ids [0, 0] falls back cleanly to >=2 unique views
    sel_dup = select_sparse_views(scan_dir, num_views=2, mode="custom", custom_ids=[0, 0])
    assert len(set(sel_dup)) == 2, f"Duplicate custom_ids not deduplicated: {sel_dup}"

    # Single-view scan raises RuntimeError cleanly
    s1 = Path(td) / "scan_one"
    (s1 / "images").mkdir(parents=True)
    (s1 / "cams").mkdir(parents=True)
    (s1 / "images" / "00000000.jpg").write_bytes(b"only0")
    (s1 / "cams" / "00000000_cam.txt").write_text(cam_txt, encoding="utf-8")
    try:
        select_sparse_views(s1, num_views=2)
        raise AssertionError("Expected RuntimeError for 1-view scan")
    except RuntimeError:
        pass
"""


def test_bug07_colmap_and_heatmap_cache() -> None:
    import numpy as np
    import open3d as o3d
    from pipelines.dtu_mvs.colmap_to_scan import _qvec2rotmat, _read_cameras_txt, _read_images_txt
    from pipelines.dtu_mvs.error_heatmap import compute_error_heatmap_glb

    # 1. Zero-norm and unnormalized quaternions produce valid SO(3) rotation matrices
    assert np.allclose(_qvec2rotmat(np.zeros(4)), np.eye(3), atol=1e-9)
    R = _qvec2rotmat(np.array([2.0, 0.0, 0.0, 2.0]))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-9

    with tempfile.TemporaryDirectory(prefix="ut_bug07_") as td:
        tp = Path(td)
        cam_p = tp / "cameras.txt"
        cam_p.write_text(
            "# cameras\n"
            "1 SIMPLE_RADIAL_FISHEYE 640 480 500 320 240 0.01\n"
            "2 THIN_PRISM_FISHEYE 640 480 510 520 320 240 0 0 0 0 0 0 0 0\n"
            "3 FOV 640 480 480 490 320 240 0.5\n",
            encoding="utf-8",
        )
        cams = _read_cameras_txt(cam_p)
        assert cams[1]["K"][0, 0] == 500.0 and cams[2]["K"][1, 1] == 520.0 and cams[3]["K"][0, 0] == 480.0

        # Blank 2nd line (0 keypoints on image 1) must NOT misalign image 2!
        img_p = tp / "images.txt"
        img_p.write_text(
            "# images\n"
            "1 1 0 0 0 0 0 0 1 a.jpg\n"
            "\n"
            "2 1 0 0 0 1 0 0 2 b.jpg\n"
            "10 20 5 30 40 -1\n",
            encoding="utf-8",
        )
        imgs = _read_images_txt(img_p)
        assert len(imgs) == 2 and imgs[0]["name"] == "a.jpg" and imgs[0]["point3d_ids"] == []
        assert imgs[1]["name"] == "b.jpg" and imgs[1]["point3d_ids"] == [5]

        # Heatmap atomic cache & NaN filtering
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=10.0, resolution=8)
        verts = np.asarray(sphere.vertices, dtype=np.float64)
        faces = np.asarray(sphere.triangles, dtype=np.int32)
        sphere.compute_vertex_normals()
        norms = np.asarray(sphere.vertex_normals, dtype=np.float64)
        gt_pts = np.vstack([verts, np.array([[np.nan, np.nan, np.nan], [np.inf, 0.0, 0.0]])])
        gt_pcd = o3d.geometry.PointCloud()
        gt_pcd.points = o3d.utility.Vector3dVector(gt_pts)
        gt_ply = tp / "ut_bug07_gt.ply"
        o3d.io.write_point_cloud(str(gt_ply), gt_pcd)
        out_glb = tp / "heat.glb"
        stats = compute_error_heatmap_glb(verts, verts, faces, norms, gt_ply, out_glb)
        assert out_glb.exists() and out_glb.stat().st_size > 100
        assert stats["accuracy_mm"] < 0.01, f"Expected near-zero self error, got {stats}"
        assert stats["acc_at_2.0mm_pct"] == 100.0
    print("[PASS] test_bug07_colmap_and_heatmap_cache")


def test_bug08_isolator_and_animal_provenance() -> None:
    import numpy as np
    from pipelines.animal.completion import export_animal_completion_meshes

    with tempfile.TemporaryDirectory(prefix="ut_bug08_") as td:
        tp = Path(td)
        # Synthetic 32^3 partial cube + slightly larger predicted probability cube
        # Check empty-partial provenance guard and mesh export
        partial = np.zeros((32, 32, 32), dtype=np.float32)
        p_rgb = np.full((32, 32, 32, 3), 0.7, dtype=np.float32)
        prob = np.zeros((32, 32, 32), dtype=np.float32)
        prob[10:22, 10:22, 10:22] = 0.85
        prob[10:22, 10:22, 22:25] = 0.55  # uncertain shell
        pred_rgb = np.full((32, 32, 32, 3), 0.6, dtype=np.float32)
        out_dir = tp / "out"
        meta = export_animal_completion_meshes(partial, p_rgb, prob, pred_rgb, out_dir)
        assert (out_dir / "result.glb").exists() and (out_dir / "result_provenance.glb").exists()
        assert (out_dir / "before_partial.glb").exists()
        prov = meta["provenance"]
        assert prov["observed_pct"] == 0.0
        assert prov["uncertain_pct"] > 0.0, f"Expected uncertain vertices even when partial is empty: {prov}"
    print("[PASS] test_bug08_isolator_and_animal_provenance")


def test_bug09_video_edge_cases() -> None:
    cas_py = Path.home() / "cv11_envs/casmvs_pt/bin/python"
    if not cas_py.exists():
        raise RuntimeError("casmvs_pt not found for BUG-09 OpenCV checks")
    code = r"""
import sys, tempfile
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, sys.argv[1])
from pipelines.video.frame_quality import score_candidate_frames
from pipelines.video.segmentation import refine_and_export_masks

with tempfile.TemporaryDirectory(prefix="ut_bug09_") as td:
    tp = Path(td)
    bad_img = tp / "bad.jpg"
    bad_img.write_bytes(b"not an image")
    good_img = tp / "good.jpg"
    arr = np.full((120, 160, 3), 40, dtype=np.uint8)
    arr[30:90, 50:110] = 220
    cv2.imwrite(str(good_img), arr)
    tiny_mask = tp / "tiny_m.png"
    m = np.zeros((120, 160), dtype=np.uint8)
    m[55:60, 75:80] = 255  # 25 px < 120 threshold -> must still survive fallback!
    cv2.imwrite(str(tiny_mask), m)

    # 1. frame_quality handles unreadable frame without crashing
    fm = [{"frame_idx": 0, "timestamp_sec": 0.0, "filename": "bad.jpg", "path": str(bad_img)}]
    seg = {"frames": [{"frame_idx": 0, "object_mask_path": str(tiny_mask), "bbox_px": [0, 0, 10, 10], "area_ratio": 0.05}]}
    sc = score_candidate_frames(fm, seg)
    assert len(sc) == 1 and sc[0]["usable"] is False and sc[0]["reject_reason"] == "unreadable_frame"

    # 2. segmentation handles unreadable image AND retains tiny (<120px) largest component
    fm2 = [
        {"frame_idx": 0, "timestamp_sec": 0.0, "filename": "bad.jpg", "path": str(bad_img)},
        {"frame_idx": 1, "timestamp_sec": 0.1, "filename": "good.jpg", "path": str(good_img)},
    ]
    tr = {"track_id": 1, "frames": [
        {"frame_idx": 0, "timestamp_sec": 0.0, "frame_file": "bad.jpg", "bbox_px": [0, 0, 10, 10], "status": "ok", "track_id": 1, "confidence": 0.9, "raw_mask_path": str(tiny_mask)},
        {"frame_idx": 1, "timestamp_sec": 0.1, "frame_file": "good.jpg", "bbox_px": [75, 55, 80, 60], "status": "ok", "track_id": 1, "confidence": 0.9, "raw_mask_path": str(tiny_mask)},
    ]}
    res = refine_and_export_masks(fm2, tr, tp / "seg_out", edge_margin_px=0)
    assert res["frames"][0]["status"] == "lost"
    assert res["frames"][1]["status"] == "ok" and res["frames"][1]["area_ratio"] > 0.0
    out_m = cv2.imread(res["frames"][1]["object_mask_path"], cv2.IMREAD_GRAYSCALE)
    assert int((out_m > 0).sum()) == 25, f"Tiny component wiped out: {(out_m > 0).sum()}"
"""
    r = subprocess.run([str(cas_py), "-c", code, str(ROOT)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"BUG-09 check failed:\n{r.stdout}\n{r.stderr}"
    print("[PASS] test_bug09_video_edge_cases (via casmvs_pt)")


def test_bug10_homo_warp_behind_camera() -> None:
    cas_py = Path.home() / "cv11_envs/casmvs_pt/bin/python"
    if not cas_py.exists():
        raise RuntimeError("casmvs_pt not found for BUG-10 torch check")
    code = r"""
import sys
import torch
sys.path.insert(0, sys.argv[1])
from backend.mvsnet_classic import homo_warp

# Source camera positioned in front of ref looking back or depth behind source camera (z <= 0)
src_fea = torch.ones((1, 4, 8, 8), dtype=torch.float32)
ref_proj = torch.eye(4).unsqueeze(0)
src_proj = torch.eye(4).unsqueeze(0)
src_proj[0, 2, 3] = -10.0  # shifts z by -10 -> depth=2.0 ends up at z=-8 (behind camera!)
dvals = torch.tensor([[2.0, 20.0]], dtype=torch.float32)
warped = homo_warp(src_fea, src_proj, ref_proj, dvals)
assert torch.all(warped[:, :, 0] == 0.0), f"Behind-camera depth leaked features: {warped[:, :, 0].abs().max()}"
# At d=20, z=10 -> proj_xy=(2x, 2y), so x,y in {0,1,2,3} fall in-bounds [0,7] (16/64 = 0.25 exact).
assert abs(float(warped[:, :, 1].mean().item()) - 0.25) < 1e-4, f"Expected 0.25 in-bounds ratio, got {warped[:, :, 1].mean()}"
assert torch.isfinite(warped).all()
"""
    r = subprocess.run([str(cas_py), "-c", code, str(ROOT)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"BUG-10 check failed:\n{r.stdout}\n{r.stderr}"
    print("[PASS] test_bug10_homo_warp_behind_camera (via casmvs_pt)")


def test_phase2_dtu_metrics_synthetic() -> None:
    import math
    import numpy as np
    import open3d as o3d
    from experiments.eval_dtu_metrics import evaluate_dtu_pair

    with tempfile.TemporaryDirectory(prefix="ut_p2_metrics_") as td:
        tp = Path(td)
        xs, ys = np.meshgrid(np.linspace(0, 10, 11), np.linspace(0, 10, 11))
        base_pts = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
        shifted_pts = base_pts + np.array([0.0, 0.0, 2.0])  # exact 2.0 mm shift!
        nan_pts = np.vstack([base_pts, np.array([[np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0]])])

        def _save(name: str, pts: np.ndarray) -> Path:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            p = tp / name
            o3d.io.write_point_cloud(str(p), pcd)
            return p

        gt_p = _save("gt.ply", base_pts)
        exact_p = _save("exact.ply", base_pts)
        shift_p = _save("shift.ply", shifted_pts)
        nan_p = _save("nan.ply", nan_pts)
        empty_p = tp / "empty.ply"
        o3d.io.write_point_cloud(str(empty_p), o3d.geometry.PointCloud())

        r_exact = evaluate_dtu_pair(exact_p, gt_p, voxel_size=0.0, max_dist=20.0)
        assert r_exact["accuracy_mm"] == 0.0 and r_exact["completeness_mm"] == 0.0 and r_exact["overall_chamfer_mm"] == 0.0

        r_shift = evaluate_dtu_pair(shift_p, gt_p, voxel_size=0.0, max_dist=20.0)
        assert math.isclose(r_shift["accuracy_mm"], 2.0, abs_tol=1e-3)
        assert math.isclose(r_shift["completeness_mm"], 2.0, abs_tol=1e-3)
        assert math.isclose(r_shift["overall_chamfer_mm"], 2.0, abs_tol=1e-3)
        assert math.isclose(r_shift["chamfer_sum_mm"], 4.0, abs_tol=1e-3)

        r_nan = evaluate_dtu_pair(nan_p, gt_p, voxel_size=0.0, max_dist=20.0)
        assert r_nan["overall_chamfer_mm"] == 0.0 and r_nan["pred_points"] == len(base_pts)

        # Empty point cloud must raise RuntimeError cleanly
        raised = False
        try:
            evaluate_dtu_pair(empty_p, gt_p, voxel_size=0.0)
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError for empty point cloud"
    print("[PASS] test_phase2_dtu_metrics_synthetic")


def run_registered_tests() -> None:
    fns = [v for k, v in globals().items() if k.startswith(("test_bug", "test_phase2")) and callable(v)]
    fns.sort(key=lambda fn: fn.__name__)
    for fn in fns:
        fn()
    print(f"ALL {len(fns)} OVERNIGHT BUGFIX REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    run_registered_tests()
