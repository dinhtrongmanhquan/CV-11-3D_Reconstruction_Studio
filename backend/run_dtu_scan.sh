#!/usr/bin/env bash
set -u

JOB_DIR="$1"
SCAN="$2"
MODEL="${3:-casmvsnet}"           # casmvsnet | casmvsnet_refined | casmvsnet_ft | sparsesurf | patchmatch | mvsnet
VIEWS="${4:-5}"
SAMPLING="${5:-optimal}"
COMPLETION="${6:-clean_smooth}"   # clean_smooth (silky, 0 fake back-shell) | clean_strict | balanced | watertight
IMAGE_IDS="${7:-}"
ISOLATE_TARGET="${8:-0}"          # 0 = keep full DTU multi-object scene | 1 = RANSAC table & DBSCAN single-target isolation
CUSTOM_SCAN_DIR="${9:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -n "$CUSTOM_SCAN_DIR" ] && [ -d "$CUSTOM_SCAN_DIR" ]; then
  SCAN_DIR="$CUSTOM_SCAN_DIR"
else
  SCAN_DIR="$PROJECT_ROOT/data_dtu/dtu_test/$SCAN"
fi
STATUS="$JOB_DIR/status.json"
VIS_DIR="$JOB_DIR/vis"
JOB_ID="$(basename "$JOB_DIR")"
WEB_PY="${WEB_PY:-$HOME/cv11_envs/web_3d/bin/python}"
[ -x "$WEB_PY" ] || WEB_PY="$(command -v python3)"
CAS_PY="${CAS_PY:-$HOME/cv11_envs/casmvs_pt/bin/python}"
[ -x "$CAS_PY" ] || CAS_PY="$WEB_PY"
CAS_CKPT="${CAS_CKPT:-$PROJECT_ROOT/checkpoints/casmvsnet_dtu.ckpt}"
CAS_FT_CKPT="${CAS_FT_CKPT:-$PROJECT_ROOT/checkpoints/casmvsnet_iterative_best.ckpt}"
REFINER_CKPT="${REFINER_CKPT:-$PROJECT_ROOT/checkpoints/depth_refiner_best.ckpt}"
MVSNET_CKPT="${MVSNET_CKPT:-$PROJECT_ROOT/checkpoints/mvsnet_sparse_finetuned.ckpt}"

export TORCH_HOME="$PROJECT_ROOT/_cache/torch"
export HF_HOME="$PROJECT_ROOT/_cache/hf"
export MPLCONFIGDIR="$PROJECT_ROOT/_cache/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"

mkdir -p "$VIS_DIR" "$TORCH_HOME" "$MPLCONFIGDIR"

TMP_OUT="/tmp/cv11_sparse_${JOB_ID}"
cleanup_tmp() {
  if [ -n "${TMP_OUT:-}" ] && [ -d "$TMP_OUT" ]; then
    "$WEB_PY" -c 'import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$TMP_OUT" 2>/dev/null || true
  fi
}
trap cleanup_tmp EXIT
cleanup_tmp
mkdir -p "$TMP_OUT"

set_status() {
  "$WEB_PY" - "$STATUS" "$1" "$2" "$3" "/jobs/$JOB_ID/result.glb" "/jobs/$JOB_ID/vis" "${4:-0}" "${5:-25}" <<'PY'
import json, os, sys, tempfile, time
from pathlib import Path
p, st, fb, msg, url, vis_base, vis_ready, prog = sys.argv[1:9]
st_path = Path(p)
st_path.parent.mkdir(parents=True, exist_ok=True)
prev = {}
if st_path.exists():
    try:
        prev = json.loads(st_path.read_text(encoding="utf-8"))
    except Exception:
        prev = {}
prev.update({
    "job_id": st_path.parent.name,
    "job_type": prev.get("job_type", "image"),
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

set_status "mvs_infer" "false" "Bước 1–2/4: Đang chạy ${MODEL} trên ${SCAN} (${VIEWS} ảnh, ${SAMPLING}) → sinh Depth & Confidence Map..." "0" "30"

COMMON_ARGS=(
  --scan-dir "$SCAN_DIR"
  --out-dir "$TMP_OUT"
  --vis-dir "$VIS_DIR"
  --views "$VIEWS"
  --mode "$SAMPLING"
)
if [ -n "$IMAGE_IDS" ]; then
  COMMON_ARGS+=(--image-ids "$IMAGE_IDS")
fi

if [ "$MODEL" = "patchmatch" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/patchmatch_mvs.py" "${COMMON_ARGS[@]}" > "$JOB_DIR/mvs.log" 2>&1
  RC=$?
elif [ "$MODEL" = "sparsesurf" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/sparsesurf_mvs.py" "${COMMON_ARGS[@]}" > "$JOB_DIR/mvs.log" 2>&1
  RC=$?
elif [ "$MODEL" = "mvsnet" ] && [ -s "$MVSNET_CKPT" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/mvsnet_infer.py" "${COMMON_ARGS[@]}" --ckpt "$MVSNET_CKPT" --max-w 384 --max-h 288 > "$JOB_DIR/mvs.log" 2>&1
  RC=$?
elif [ "$MODEL" = "casmvsnet_ft" ] || [ "$MODEL" = "casmvsnet_refined" ]; then
  USE_CKPT="$CAS_CKPT"
  [ -s "$CAS_FT_CKPT" ] && USE_CKPT="$CAS_FT_CKPT"
  REF_ARGS=()
  if [ "$MODEL" = "casmvsnet_refined" ] && [ -s "$REFINER_CKPT" ]; then
    REF_ARGS+=(--refiner-ckpt "$REFINER_CKPT")
  fi
  "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${COMMON_ARGS[@]}" --ckpt "$USE_CKPT" "${REF_ARGS[@]}" > "$JOB_DIR/mvs.log" 2>&1
  RC=$?
else
  "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${COMMON_ARGS[@]}" --ckpt "$CAS_CKPT" > "$JOB_DIR/mvs.log" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${COMMON_ARGS[@]}" --ckpt "$CAS_CKPT" --max-w 512 --max-h 384 >> "$JOB_DIR/mvs.log" 2>&1
    RC=$?
  fi
fi

if [ $RC -ne 0 ] || [ ! -f "$TMP_OUT/meta.json" ]; then
  cleanup_tmp
  use_fallback "${MODEL} lỗi trên ${SCAN} -> dùng cảnh DTU dự phòng (xem mvs.log)"
fi

set_status "convert_glb" "false" "Bước 3–4/4: Đang lọc bàn/nhiễu 3D, dựng bề mặt sạch (${COMPLETION}) & xuất Error Heatmap + Frustums..." "1" "70"

MESH_ARGS=(
  "$PROJECT_ROOT/backend/mesh_reconstruct.py"
  --infer-dir "$TMP_OUT"
  --vis-dir "$VIS_DIR"
  --dst-glb "$JOB_DIR/result.glb"
  --completion "$COMPLETION"
  --poisson-depth 9
  --max-faces 120000
  --save-ply "$JOB_DIR/fused.ply"
)
if [ "$ISOLATE_TARGET" = "0" ]; then
  MESH_ARGS+=(--no-isolate)
fi

"$WEB_PY" "${MESH_ARGS[@]}" > "$JOB_DIR/glb.log" 2>&1
MRC=$?

cleanup_tmp

if [ $MRC -ne 0 ] || [ ! -s "$JOB_DIR/result.glb" ]; then
  use_fallback "Lỗi dựng mesh ${SCAN} -> dùng cảnh DTU dự phòng (xem glb.log)"
fi

"$WEB_PY" - "$STATUS" "$JOB_DIR/result_meta.json" "$JOB_ID" "$SCAN" "$MODEL" "$VIEWS" "$COMPLETION" <<'PY'
import json, os, sys, tempfile, time
from pathlib import Path
st_path, meta_path, job_id, scan, model, views, comp = sys.argv[1:8]
st_file = Path(st_path)
prev = {}
if st_file.exists():
    try:
        prev = json.loads(st_file.read_text(encoding="utf-8"))
    except Exception:
        prev = {}
meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if Path(meta_path).exists() else {}
n_used = meta.get("views_used", views)
sec = meta.get("total_sec", "?")
err = meta.get("self_consistency_mm", "?")
hm = meta.get("error_heatmap") or {}
f2 = hm.get("f_score_2mm_pct")
f2_txt = f" · F-score@2mm {f2}%" if f2 is not None else ""
prev.update({
    "job_id": job_id,
    "job_type": prev.get("job_type", "image"),
    "title": f"{scan} [{model}] ({n_used}v · {comp})",
    "stage": "done",
    "progress": 100,
    "fallback": False,
    "glb_url": f"/jobs/{job_id}/result.glb",
    "provenance_glb_url": f"/jobs/{job_id}/result_provenance.glb",
    "error_heatmap_glb_url": f"/jobs/{job_id}/result_error_heatmap.glb" if (st_file.parent / "result_error_heatmap.glb").exists() else None,
    "pcd_glb_url": f"/jobs/{job_id}/result_pcd.glb",
    "cameras_url": f"/jobs/{job_id}/cameras_3d.json" if (st_file.parent / "cameras_3d.json").exists() else None,
    "obj_url": f"/jobs/{job_id}/result.obj",
    "ply_url": f"/jobs/{job_id}/result.ply",
    "vis_base": f"/jobs/{job_id}/vis",
    "triptych_url": f"/jobs/{job_id}/vis/pipeline_triptych.png",
    "vis_entries": meta.get("vis_entries", []),
    "provenance": meta.get("provenance"),
    "mesh_diagnostics": meta.get("mesh_diagnostics"),
    "isolation_stats": meta.get("isolation_stats"),
    "error_heatmap": hm if hm else None,
    "camera_coverage": meta.get("camera_coverage"),
    "message": f"Hoàn tất {scan} [{model}] ({n_used} ảnh · {comp}) trong {sec}s · sai số {err} mm{f2_txt}",
    "metrics": meta,
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
})
with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(st_file.parent), prefix=".status_", suffix=".tmp", delete=False) as tf:
    json.dump(prev, tf, ensure_ascii=False, indent=2)
    tmp_name = tf.name
os.replace(tmp_name, st_file)
PY
