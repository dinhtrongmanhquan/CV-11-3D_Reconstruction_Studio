#!/usr/bin/env bash
set -u

JOB_DIR="$1"
MODEL="${2:-casmvsnet}"           # casmvsnet | casmvsnet_refined | casmvsnet_ft | sparsesurf | patchmatch | mvsnet
VIEWS="${3:-5}"
COMPLETION="${4:-clean_smooth}"   # clean_smooth | clean_strict | strict | balanced | watertight
TARGET_PROMPT="${5:-}"            # Optional text prompt: e.g. "dog", "bottle", "chair", "mô hình"
ISOLATE_TARGET="${6:-1}"          # 1 = 2D Target Masking + 3D RANSAC Table & DBSCAN Clutter Removal

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
STATUS="$JOB_DIR/status.json"
VIS_DIR="$JOB_DIR/vis"
JOB_ID="$(basename "$JOB_DIR")"

WEB_PY="${WEB_PY:-$HOME/cv11_envs/web_3d/bin/python}"
[ -x "$WEB_PY" ] || WEB_PY="$(command -v python3)"
CAS_PY="${CAS_PY:-$HOME/cv11_envs/casmvs_pt/bin/python}"
CASMVS_CKPT="${CASMVS_CKPT:-$PROJECT_ROOT/checkpoints/casmvsnet_dtu.ckpt}"
CASMVS_FT_CKPT="${CASMVS_FT_CKPT:-$PROJECT_ROOT/checkpoints/casmvsnet_iterative_best.ckpt}"
REFINER_CKPT="${REFINER_CKPT:-$PROJECT_ROOT/checkpoints/depth_refiner_best.ckpt}"
MVSNET_CKPT="${MVSNET_CKPT:-$PROJECT_ROOT/checkpoints/mvsnet_sparse_finetuned.ckpt}"

export TORCH_HOME="$PROJECT_ROOT/_cache/torch"
export YOLO_CONFIG_DIR="$PROJECT_ROOT/_cache/ultralytics"
export MPLCONFIGDIR="$PROJECT_ROOT/_cache/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
export QT_QPA_PLATFORM="offscreen"

mkdir -p "$VIS_DIR" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

set_status() {
  "$WEB_PY" - "$STATUS" "$1" "$2" "$3" "/jobs/$JOB_ID/result.glb" "/jobs/$JOB_ID/vis" "${4:-0}" "${5:-20}" <<'PY'
import json, os, sys, tempfile, time
from pathlib import Path
p, st, fb, msg, url, vis_base, vis_ready, prog = sys.argv[1:9]
st_path = Path(p)
st_path.parent.mkdir(parents=True, exist_ok=True)
prev = {}
try:
    with open(st_path, "r", encoding="utf-8") as f:
        prev = json.load(f)
except Exception:
    pass
prev.update({
    "job_id": st_path.parent.name,
    "stage": st,
    "progress": int(prog),
    "fallback": fb == "true",
    "message": msg,
    "glb_url": url,
    "vis_base": vis_base if vis_ready == "1" else prev.get("vis_base"),
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
})
with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(st_path.parent), prefix=".status_", suffix=".tmp", delete=False) as tf:
    json.dump(prev, tf, ensure_ascii=False, indent=2)
    tmp_name = tf.name
os.replace(tmp_name, st_path)
PY
}

use_fallback() {
  local reason="$1"
  local fb="$PROJECT_ROOT/fallback_dtu/casmvsnet_3v.glb"
  cp "$fb" "$JOB_DIR/result.glb" 2>/dev/null || true
  set_status "done_fallback" "true" "$reason" "0" "100"
  exit 0
}

if ! command -v colmap >/dev/null 2>&1; then
  use_fallback "Chưa cài COLMAP trong WSL2 -> bật cảnh DTU dự phòng"
fi

TMP_WORK="/tmp/cv11_colmap_${JOB_ID}"
cleanup_tmp() {
  if [ -n "${TMP_WORK:-}" ] && [ -d "$TMP_WORK" ]; then
    "$WEB_PY" -c 'import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$TMP_WORK" 2>/dev/null || true
  fi
}
trap cleanup_tmp EXIT
cleanup_tmp
mkdir -p "$TMP_WORK/images" "$TMP_WORK/sparse" "$TMP_WORK/undistorted" "$TMP_WORK/sparse_txt" "$TMP_WORK/scan" "$TMP_WORK/infer"
cp "$JOB_DIR/images/"* "$TMP_WORK/images/" 2>/dev/null || true

# Step 0 (Optional/Default): 2D Target-Only Multi-View Masking (tách đúng vật thể, bỏ bàn gỗ & đồ xung quanh!)
if [ "$ISOLATE_TARGET" = "1" ]; then
  set_status "isolate_2d" "false" "Bước 0/4: Đang tách đúng đối tượng mục tiêu trên mọi góc ảnh (loại bỏ bàn & đồ xung quanh)..." "0" "12"
  mkdir -p "$JOB_DIR/target_masks"
  ISO_ARGS=(
    "$PROJECT_ROOT/pipelines/isolation/target_isolator.py"
    --images-dir "$TMP_WORK/images"
    --out-masks-dir "$JOB_DIR/target_masks"
    --preview-out "$VIS_DIR/isolation_preview.jpg"
  )
  if [ -n "$TARGET_PROMPT" ]; then
    ISO_ARGS+=(--target-prompt "$TARGET_PROMPT")
  fi
  "$CAS_PY" "${ISO_ARGS[@]}" > "$JOB_DIR/isolate.log" 2>&1 || true
fi

# Step 1: Full-scene COLMAP 3.12.6 Sparse SfM (gets rock-solid camera pose from static scene features!)
set_status "colmap_pose" "false" "Bước 1/4: Đang ước lượng Camera Pose bằng COLMAP 3.12.6 Sparse SfM..." "0" "28"

timeout 60 colmap feature_extractor \
  --database_path "$TMP_WORK/database.db" \
  --image_path "$TMP_WORK/images" \
  --ImageReader.single_camera 1 \
  --SiftExtraction.use_gpu 0 \
  --SiftExtraction.max_image_size 1600 \
  --SiftExtraction.max_num_features 4096 > "$JOB_DIR/colmap.log" 2>&1
RC_FE=$?

if [ $RC_FE -eq 0 ]; then
  timeout 45 colmap exhaustive_matcher \
    --database_path "$TMP_WORK/database.db" \
    --SiftMatching.use_gpu 0 >> "$JOB_DIR/colmap.log" 2>&1
  RC_MA=$?
else
  RC_MA=1
fi

if [ $RC_MA -eq 0 ]; then
  timeout 60 colmap mapper \
    --database_path "$TMP_WORK/database.db" \
    --image_path "$TMP_WORK/images" \
    --output_path "$TMP_WORK/sparse" \
    --Mapper.min_num_matches 12 >> "$JOB_DIR/colmap.log" 2>&1
  RC_MP=$?
else
  RC_MP=1
fi

if [ $RC_MP -ne 0 ] || [ ! -d "$TMP_WORK/sparse/0" ]; then
  cleanup_tmp
  use_fallback "COLMAP không ước lượng được pose (ảnh thiếu vân hoặc góc quá xa) -> bật cảnh DTU dự phòng"
fi

colmap image_undistorter \
  --image_path "$TMP_WORK/images" \
  --input_path "$TMP_WORK/sparse/0" \
  --output_path "$TMP_WORK/undistorted" \
  --output_type COLMAP \
  --max_image_size 1280 >> "$JOB_DIR/colmap.log" 2>&1

colmap model_converter \
  --input_path "$TMP_WORK/undistorted/sparse" \
  --output_path "$TMP_WORK/sparse_txt" \
  --output_type TXT >> "$JOB_DIR/colmap.log" 2>&1

"$WEB_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/colmap_to_scan.py" \
  --images-dir "$TMP_WORK/undistorted/images" \
  --sparse-txt-dir "$TMP_WORK/sparse_txt" \
  --out-scan-dir "$TMP_WORK/scan" >> "$JOB_DIR/colmap.log" 2>&1
RC_CONV=$?

if [ $RC_CONV -ne 0 ] || [ ! -f "$TMP_WORK/scan/colmap_meta.json" ]; then
  cleanup_tmp
  use_fallback "Lỗi chuẩn hóa camera COLMAP sang định dạng MVS -> bật DTU dự phòng"
fi

cp "$TMP_WORK/scan/colmap_meta.json" "$JOB_DIR/colmap_meta.json" 2>/dev/null || true

# Step 2: Run GPU MVS
set_status "mvs_infer" "false" "Bước 2/4: Đang chạy ${MODEL} trên GPU..." "0" "50"

MVS_ARGS=(
  --scan-dir "$TMP_WORK/scan"
  --out-dir "$TMP_WORK/infer"
  --vis-dir "$VIS_DIR"
  --views "$VIEWS"
  --mode optimal
  --max-w 640
  --max-h 480
)

if [ "$MODEL" = "patchmatch" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/patchmatch_mvs.py" "${MVS_ARGS[@]}" > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
elif [ "$MODEL" = "sparsesurf" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/sparsesurf_mvs.py" "${MVS_ARGS[@]}" > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
elif [ "$MODEL" = "mvsnet" ] && [ -s "$MVSNET_CKPT" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/mvsnet_infer.py" "${MVS_ARGS[@]}" --ckpt "$MVSNET_CKPT" --max-w 384 --max-h 288 > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
elif [ "$MODEL" = "casmvsnet_ft" ] || [ "$MODEL" = "casmvsnet_refined" ]; then
  USE_CKPT="$CASMVS_CKPT"
  [ -s "$CASMVS_FT_CKPT" ] && USE_CKPT="$CASMVS_FT_CKPT"
  REF_ARGS=()
  if [ "$MODEL" = "casmvsnet_refined" ] && [ -s "$REFINER_CKPT" ]; then
    REF_ARGS+=(--refiner-ckpt "$REFINER_CKPT")
  fi
  "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${MVS_ARGS[@]}" --ckpt "$USE_CKPT" "${REF_ARGS[@]}" > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
else
  "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${MVS_ARGS[@]}" --ckpt "$CASMVS_CKPT" > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
fi

if [ $MVS_RC -ne 0 ] || [ ! -f "$TMP_WORK/infer/meta.json" ]; then
  cleanup_tmp
  use_fallback "Lỗi suy luận ${MODEL} -> bật cảnh DTU dự phòng (xem mvs.log)"
fi

# Apply 2D Target-Only Masks to MVS probability maps BEFORE 3D Fusion so ONLY the requested object is reconstructed!
if [ "$ISOLATE_TARGET" = "1" ] && [ -d "$JOB_DIR/target_masks" ]; then
  "$CAS_PY" - "$TMP_WORK/infer" "$TMP_WORK/scan/colmap_meta.json" "$JOB_DIR/target_masks" >> "$JOB_DIR/isolate.log" 2>&1 <<'PY'
import json, sys
from pathlib import Path
import cv2, numpy as np
infer_dir, cm_path, mask_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cm = json.loads(cm_path.read_text(encoding="utf-8"))
for rec in cm.get("records", []):
    idx = int(rec["idx"])
    mpath = mask_dir / f"{rec['orig_name']}.png"
    pfile = infer_dir / f"prob_{idx:08d}.npy"
    if not mpath.exists() or not pfile.exists():
        continue
    prob = np.load(pfile)
    h, w = prob.shape[:2]
    m = cv2.resize(cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST) > 127
    if np.mean(m) >= 0.015:
        np.save(pfile, np.where(m, prob, 0.0).astype(np.float32))
PY
fi

# Step 3-4: Clean Pure-Geometry Fusion + 3D RANSAC Table & DBSCAN Clutter Removal + Export
set_status "convert_glb" "false" "Bước 3–4/4: Đang lọc mặt bàn 3D (RANSAC) & cụm lạ (DBSCAN), dựng bề mặt sạch (${COMPLETION})..." "1" "78"

MESH_ARGS=(
  "$PROJECT_ROOT/backend/mesh_reconstruct.py"
  --infer-dir "$TMP_WORK/infer"
  --vis-dir "$VIS_DIR"
  --dst-glb "$JOB_DIR/result.glb"
  --completion "$COMPLETION"
  --poisson-depth 8
  --max-faces 48000
  --save-ply "$JOB_DIR/fused.ply"
)
if [ "$ISOLATE_TARGET" = "0" ]; then
  MESH_ARGS+=(--no-isolate)
fi

"$WEB_PY" "${MESH_ARGS[@]}" > "$JOB_DIR/glb.log" 2>&1
MRC=$?

cleanup_tmp

if [ $MRC -ne 0 ] || [ ! -s "$JOB_DIR/result.glb" ]; then
  use_fallback "Lỗi dựng mesh từ ảnh thực tế -> bật cảnh DTU dự phòng (xem glb.log)"
fi

"$WEB_PY" - "$STATUS" "$JOB_DIR/result_meta.json" "$JOB_DIR/colmap_meta.json" "$JOB_ID" "$MODEL" "$COMPLETION" <<'PY'
import json, os, sys, tempfile, time
from pathlib import Path
st_path, meta_path, cm_path, job_id, model, comp = sys.argv[1:7]
st_file = Path(st_path)
prev = json.loads(st_file.read_text(encoding="utf-8")) if st_file.exists() else {}
meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if Path(meta_path).exists() else {}
cm = json.loads(Path(cm_path).read_text(encoding="utf-8")) if Path(cm_path).exists() else {}
n_reg = cm.get("registered_images", meta.get("views_used", "?"))
n_pts3d = cm.get("total_sparse_points3d", "?")
sec = meta.get("total_sec", "?")
iso = meta.get("isolation_stats") or {}
iso_txt = f" · lọc {iso.get('total_non_target_removed_pct', 0)}% bàn/nhiễu" if iso else ""
prev.update({
    "job_id": job_id,
    "stage": "done",
    "progress": 100,
    "fallback": False,
    "glb_url": f"/jobs/{job_id}/result.glb",
    "provenance_glb_url": f"/jobs/{job_id}/result_provenance.glb",
    "pcd_glb_url": f"/jobs/{job_id}/result_pcd.glb",
    "cameras_url": f"/jobs/{job_id}/cameras_3d.json" if (st_file.parent / "cameras_3d.json").exists() else None,
    "isolation_preview_url": f"/jobs/{job_id}/vis/isolation_preview.jpg" if (st_file.parent / "vis/isolation_preview.jpg").exists() else None,
    "obj_url": f"/jobs/{job_id}/result.obj",
    "ply_url": f"/jobs/{job_id}/result.ply",
    "vis_base": f"/jobs/{job_id}/vis",
    "triptych_url": f"/jobs/{job_id}/vis/pipeline_triptych.png",
    "vis_entries": meta.get("vis_entries", []),
    "provenance": meta.get("provenance"),
    "mesh_diagnostics": meta.get("mesh_diagnostics"),
    "isolation_stats": iso if iso else None,
    "camera_coverage": meta.get("camera_coverage"),
    "colmap_summary": {"registered_images": n_reg, "sparse_points3d": n_pts3d},
    "message": f"Hoàn tất tái tạo 3D sạch [{model}] ({n_reg} ảnh COLMAP · {n_pts3d} điểm · {comp}{iso_txt}) trong {sec}s",
    "metrics": meta,
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
})
with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(st_file.parent), prefix=".status_", suffix=".tmp", delete=False) as tf:
    json.dump(prev, tf, ensure_ascii=False, indent=2)
    tmp_name = tf.name
os.replace(tmp_name, st_file)
PY
