#!/usr/bin/env bash
set -u

JOB_DIR="$1"
SCAN="$2"
MODEL="${3:-casmvsnet}"   # casmvsnet | patchmatch | mvsnet
VIEWS="${4:-3}"
SAMPLING="${5:-optimal}"
COMPLETION="${6:-watertight}"
IMAGE_IDS="${7:-}"

PROJECT_ROOT="/home/msi13/cv11_solo"
SCAN_DIR="$PROJECT_ROOT/data_dtu/dtu_test/$SCAN"
STATUS="$JOB_DIR/status.json"
VIS_DIR="$JOB_DIR/vis"
JOB_ID="$(basename "$JOB_DIR")"
WEB_PY="/home/msi13/cv11_envs/web_3d/bin/python"
CAS_PY="/home/msi13/cv11_envs/casmvs_pt/bin/python"
CAS_CKPT="$PROJECT_ROOT/checkpoints/casmvsnet_dtu.ckpt"
MVSNET_CKPT="$PROJECT_ROOT/checkpoints/mvsnet_sparse_finetuned.ckpt"

export TORCH_HOME="$PROJECT_ROOT/_cache/torch"
export HF_HOME="$PROJECT_ROOT/_cache/hf"
export MPLCONFIGDIR="$PROJECT_ROOT/_cache/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"

mkdir -p "$VIS_DIR" "$TORCH_HOME" "$MPLCONFIGDIR"

set_status() {
  "$WEB_PY" - "$STATUS" "$1" "$2" "$3" "/jobs/$JOB_ID/result.glb" "/jobs/$JOB_ID/vis" "${4:-0}" "${5:-25}" <<'PY'
import json, sys, time
p, st, fb, msg, url, vis_base, vis_ready, prog = sys.argv[1:9]
payload = {
    "job_id": p.split("/")[-2],
    "job_type": "image",
    "stage": st,
    "progress": int(prog),
    "fallback": fb == "true",
    "message": msg,
    "glb_url": url,
    "vis_base": vis_base if vis_ready == "1" else None,
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}
with open(p, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
PY
}

use_fallback() {
  local reason="$1"
  local fb="$PROJECT_ROOT/fallback_dtu/${MODEL}_${VIEWS}v.glb"
  [ -s "$fb" ] || fb="$PROJECT_ROOT/fallback_dtu/casmvsnet_3v.glb"
  cp "$fb" "$JOB_DIR/result.glb" 2>/dev/null || true
  set_status "done_fallback" "true" "$reason" "0" "100"
  exit 0
}

TMP_OUT="/tmp/cv11_sparse_${JOB_ID}"
rm -rf "$TMP_OUT"
mkdir -p "$TMP_OUT"

# 1. Dispatch MVS algorithm (CasMVSNet baseline | PatchmatchMVS CUDA | MVSNetClassic)
set_status "mvs_infer" "false" "Bước 1–2/4: Đang chạy ${MODEL} trên ${SCAN} (${VIEWS} ảnh, ${SAMPLING}) → sinh Depth & Probability Map..." "0" "30"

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
elif [ "$MODEL" = "mvsnet" ] && [ -s "$MVSNET_CKPT" ]; then
  "$CAS_PY" "$PROJECT_ROOT/pipelines/dtu_mvs/algorithms/mvsnet_infer.py" "${COMMON_ARGS[@]}" --ckpt "$MVSNET_CKPT" > "$JOB_DIR/mvs.log" 2>&1
  RC=$?
else
  "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${COMMON_ARGS[@]}" --ckpt "$CAS_CKPT" > "$JOB_DIR/mvs.log" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    set_status "mvs_retry_lowmem" "false" "Thử lại ở độ phân giải nhẹ 512×384 để tiết kiệm VRAM..." "0" "40"
    "$CAS_PY" "$PROJECT_ROOT/backend/mvs_infer_sparse.py" "${COMMON_ARGS[@]}" --ckpt "$CAS_CKPT" --max-w 512 --max-h 384 >> "$JOB_DIR/mvs.log" 2>&1
    RC=$?
  fi
fi

if [ $RC -ne 0 ] || [ ! -f "$TMP_OUT/meta.json" ]; then
  rm -rf "$TMP_OUT"
  use_fallback "${MODEL} lỗi trên ${SCAN} -> dùng cảnh DTU dự phòng (xem mvs.log)"
fi

set_status "convert_glb" "false" "Bước 3–4/4: Đã xong Depth & Probability Map → lọc nền, hoàn thiện (${COMPLETION}) & xuất GLB/OBJ/PLY + 3-Zone Provenance..." "1" "70"

"$WEB_PY" "$PROJECT_ROOT/backend/mesh_reconstruct.py" \
  --infer-dir "$TMP_OUT" \
  --vis-dir "$VIS_DIR" \
  --dst-glb "$JOB_DIR/result.glb" \
  --completion "$COMPLETION" \
  --poisson-depth 9 \
  --max-faces 60000 \
  --save-ply "$JOB_DIR/fused.ply" > "$JOB_DIR/glb.log" 2>&1
MRC=$?

rm -rf "$TMP_OUT"

if [ $MRC -ne 0 ] || [ ! -s "$JOB_DIR/result.glb" ]; then
  use_fallback "Lỗi dựng mesh ${SCAN} -> dùng cảnh DTU dự phòng (xem glb.log)"
fi

"$WEB_PY" - "$STATUS" "$JOB_DIR/result_meta.json" "$JOB_ID" "$SCAN" "$MODEL" "$VIEWS" "$COMPLETION" <<'PY'
import json, sys, time
from pathlib import Path
st_path, meta_path, job_id, scan, model, views, comp = sys.argv[1:8]
meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if Path(meta_path).exists() else {}
n_used = meta.get("views_used", views)
sec = meta.get("total_sec", "?")
err = meta.get("self_consistency_mm", "?")
inp = meta.get("inpainted_ratio_pct", 0)
payload = {
    "job_id": job_id,
    "job_type": "image",
    "title": f"{scan} ({model}, {n_used}v)",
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
    "message": f"Hoàn tất {scan} [{model}] ({n_used} ảnh · {comp}) trong {sec}s · sai số {err} mm · tự bổ sung {inp}% vùng thiếu",
    "metrics": meta,
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}
Path(st_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY
