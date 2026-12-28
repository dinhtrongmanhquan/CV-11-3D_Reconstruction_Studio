#!/usr/bin/env bash
set -u

JOB_DIR="$1"
MODEL="${2:-casmvsnet}"     # casmvsnet | patchmatch | mvsnet
VIEWS="${3:-5}"
COMPLETION="${4:-watertight}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
STATUS="$JOB_DIR/status.json"
VIS_DIR="$JOB_DIR/vis"
JOB_ID="$(basename "$JOB_DIR")"

WEB_PY="${WEB_PY:-$HOME/cv11_envs/web_3d/bin/python}"
[ -x "$WEB_PY" ] || WEB_PY="$(command -v python3)"
CAS_PY="${CAS_PY:-$HOME/cv11_envs/casmvs_pt/bin/python}"
CASMVS_CKPT="${CASMVS_CKPT:-$PROJECT_ROOT/checkpoints/casmvsnet_dtu.ckpt}"
MVSNET_CKPT="${MVSNET_CKPT:-$PROJECT_ROOT/checkpoints/mvsnet_sparse_finetuned.ckpt}"

export TORCH_HOME="$PROJECT_ROOT/_cache/torch"
export MPLCONFIGDIR="$PROJECT_ROOT/_cache/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
export QT_QPA_PLATFORM="offscreen"

mkdir -p "$VIS_DIR" "$TORCH_HOME" "$MPLCONFIGDIR"

set_status() {
  "$WEB_PY" - "$STATUS" "$1" "$2" "$3" "/jobs/$JOB_ID/result.glb" "/jobs/$JOB_ID/vis" "${4:-0}" "${5:-20}" <<'PY'
import json, sys, time
p, st, fb, msg, url, vis_base, vis_ready, prog = sys.argv[1:9]
prev = {}
try:
    with open(p, "r", encoding="utf-8") as f:
        prev = json.load(f)
except Exception:
    pass
prev.update({
    "job_id": p.split("/")[-2],
    "stage": st,
    "progress": int(prog),
    "fallback": fb == "true",
    "message": msg,
    "glb_url": url,
    "vis_base": vis_base if vis_ready == "1" else prev.get("vis_base"),
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
})
with open(p, "w", encoding="utf-8") as f:
    json.dump(prev, f, ensure_ascii=False, indent=2)
PY
}

use_fallback() {
  local reason="$1"
  local fb=""
  for cand in \
    "$PROJECT_ROOT/fallback_dtu/${MODEL}_3v.glb" \
    "$PROJECT_ROOT/fallback_dtu/casmvsnet_3v.glb" \
    "$PROJECT_ROOT/fallback_dtu/mvsnet_3v.glb"; do
    if [ -s "$cand" ]; then
      fb="$cand"
      break
    fi
  done
  if [ -z "$fb" ]; then
    set_status "error" "true" "Thiếu file dự phòng ($reason)" "0" "100"
    exit 1
  fi
  cp "$fb" "$JOB_DIR/result.glb"
  set_status "done_fallback" "true" "$reason" "0" "100"
  exit 0
}

if ! command -v colmap >/dev/null 2>&1; then
  use_fallback "Chưa cài COLMAP trong WSL2 -> bật cảnh DTU dự phòng"
fi

# 1. Stage on /tmp (pure ASCII path) for COLMAP 3.12.6 Sparse SfM
set_status "colmap_pose" "false" "Bước 1/4: Đang ước lượng Camera Pose bằng COLMAP 3.12.6 Sparse SfM (tối đa 120s)..." "0" "20"

TMP_WORK="/tmp/cv11_colmap_${JOB_ID}"
rm -rf "$TMP_WORK"
mkdir -p "$TMP_WORK/images" "$TMP_WORK/sparse" "$TMP_WORK/undistorted" "$TMP_WORK/sparse_txt" "$TMP_WORK/scan" "$TMP_WORK/infer"
cp "$JOB_DIR/images/"* "$TMP_WORK/images/" 2>/dev/null || true

MASK_FLAG=()
if [ -d "$JOB_DIR/masks" ] && [ "$(ls -A "$JOB_DIR/masks" 2>/dev/null | wc -l)" -gt 0 ]; then
  mkdir -p "$TMP_WORK/masks"
  cp "$JOB_DIR/masks/"* "$TMP_WORK/masks/" 2>/dev/null || true
  MASK_FLAG=(--ImageReader.mask_path "$TMP_WORK/masks")
fi

# Extract SIFT features (CPU mode since Ubuntu COLMAP lacks CUDA; SIFT CPU on 2..20 images takes ~2-6s)
timeout 60 colmap feature_extractor \
  --database_path "$TMP_WORK/database.db" \
  --image_path "$TMP_WORK/images" \
  --ImageReader.single_camera 1 \
  --SiftExtraction.use_gpu 0 \
  --SiftExtraction.max_image_size 1600 \
  --SiftExtraction.max_num_features 4096 \
  "${MASK_FLAG[@]}" > "$JOB_DIR/colmap.log" 2>&1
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
  rm -rf "$TMP_WORK"
  use_fallback "COLMAP không ước lượng được pose (ảnh thiếu vân hoặc góc quá xa) -> bật cảnh DTU dự phòng"
fi

# Undistort images to clean pinhole cameras + export TXT model for colmap_to_scan.py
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
  rm -rf "$TMP_WORK"
  use_fallback "Lỗi chuẩn hóa camera COLMAP sang định dạng MVS -> bật DTU dự phòng"
fi

cp "$TMP_WORK/scan/colmap_meta.json" "$JOB_DIR/colmap_meta.json" 2>/dev/null || true

# 2. Run GPU MVS (CasMVSNet baseline | PatchmatchMVS | MVSNetClassic) using unified engine!
set_status "mvs_infer" "false" "Bước 2/4: Đã xong COLMAP Pose → đang chạy ${MODEL} trên GPU (4 GB VRAM safe)..." "0" "45"

MVS_ARGS=(
  --scan-dir "$TMP_WORK/scan"
  --out-dir "$TMP_WORK/infer"
  --vis-dir "$VIS_DIR"
  --views "$VIEWS"
  --mode optimal
  --max-w 768
  --max-h 576
)

if [ "$MODEL" = "patchmatch" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/patchmatch_mvs.py" "${MVS_ARGS[@]}" > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
elif [ "$MODEL" = "mvsnet" ] && [ -s "$MVSNET_CKPT" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/mvsnet_infer.py" "${MVS_ARGS[@]}" --ckpt "$MVSNET_CKPT" > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
else
  "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${MVS_ARGS[@]}" --ckpt "$CASMVS_CKPT" > "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
  if [ $MVS_RC -ne 0 ]; then
    set_status "mvs_retry_lowmem" "false" "Thử lại ở độ phân giải 512×384 (tiết kiệm VRAM)..." "0" "55"
    "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" --scan-dir "$TMP_WORK/scan" --out-dir "$TMP_WORK/infer" --vis-dir "$VIS_DIR" --views "$VIEWS" --mode optimal --max-w 512 --max-h 384 --ckpt "$CASMVS_CKPT" >> "$JOB_DIR/mvs.log" 2>&1
    MVS_RC=$?
  fi
fi

if [ $MVS_RC -ne 0 ] || [ ! -f "$TMP_WORK/infer/meta.json" ]; then
  rm -rf "$TMP_WORK"
  use_fallback "Lỗi suy luận ${MODEL} -> bật cảnh DTU dự phòng (xem mvs.log)"
fi

# 3. Fusion + Completion + Multi-Format Export (GLB, Provenance GLB, PointCloud GLB, OBJ, PLY)
set_status "convert_glb" "false" "Bước 3–4/4: Đang hợp nhất Point Cloud, hoàn thiện bề mặt (${COMPLETION}) & xuất GLB/OBJ/PLY..." "1" "75"

"$WEB_PY" "$PROJECT_ROOT/backend/mesh_reconstruct.py" \
  --infer-dir "$TMP_WORK/infer" \
  --vis-dir "$VIS_DIR" \
  --dst-glb "$JOB_DIR/result.glb" \
  --completion "$COMPLETION" \
  --poisson-depth 8 \
  --max-faces 60000 \
  --save-ply "$JOB_DIR/fused.ply" > "$JOB_DIR/glb.log" 2>&1
MRC=$?

rm -rf "$TMP_WORK"

if [ $MRC -ne 0 ] || [ ! -s "$JOB_DIR/result.glb" ]; then
  use_fallback "Lỗi dựng mesh từ ảnh thực tế -> bật cảnh DTU dự phòng (xem glb.log)"
fi

"$WEB_PY" - "$STATUS" "$JOB_DIR/result_meta.json" "$JOB_DIR/colmap_meta.json" "$JOB_ID" "$MODEL" "$COMPLETION" <<'PY'
import json, sys, time
from pathlib import Path
st_path, meta_path, cm_path, job_id, model, comp = sys.argv[1:7]
prev = json.loads(Path(st_path).read_text(encoding="utf-8")) if Path(st_path).exists() else {}
meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if Path(meta_path).exists() else {}
cm = json.loads(Path(cm_path).read_text(encoding="utf-8")) if Path(cm_path).exists() else {}
n_reg = cm.get("registered_images", meta.get("views_used", "?"))
n_pts3d = cm.get("total_sparse_points3d", "?")
sec = meta.get("total_sec", "?")
prev.update({
    "job_id": job_id,
    "stage": "done",
    "progress": 100,
    "fallback": False,
    "glb_url": f"/jobs/{job_id}/result.glb",
    "provenance_glb_url": f"/jobs/{job_id}/result_provenance.glb",
    "pcd_glb_url": f"/jobs/{job_id}/result_pcd.glb",
    "obj_url": f"/jobs/{job_id}/result.obj",
    "ply_url": f"/jobs/{job_id}/result.ply",
    "vis_base": f"/jobs/{job_id}/vis",
    "triptych_url": f"/jobs/{job_id}/vis/pipeline_triptych.png",
    "vis_entries": meta.get("vis_entries", []),
    "provenance": meta.get("provenance"),
    "colmap_summary": {"registered_images": n_reg, "sparse_points3d": n_pts3d},
    "message": f"Hoàn tất tái tạo 3D thực tế [{model}] ({n_reg} ảnh COLMAP · {n_pts3d} điểm sparse · {comp}) trong {sec}s",
    "metrics": meta,
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
})
Path(st_path).write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
PY
