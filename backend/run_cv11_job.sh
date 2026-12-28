#!/usr/bin/env bash
set -u

JOB_DIR="$1"
MODEL="${2:-casmvsnet}"   # mvsnet | casmvsnet
VIEWS="${3:-3}"           # 2 | 3 | 5

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
STATUS="$JOB_DIR/status.json"
JOB_ID="$(basename "$JOB_DIR")"

# Python executables (ưu tiên venv nhẹ trong ~/cv11_envs để tránh xung đột thư viện)
WEB_PY="${WEB_PY:-$HOME/cv11_envs/web_3d/bin/python}"
[ -x "$WEB_PY" ] || WEB_PY="$(command -v python3)"

CAS_PY="${CAS_PY:-$HOME/cv11_envs/casmvs_pt/bin/python}"
MVS_PY="${MVS_PY:-$HOME/cv11_envs/mvs_pt/bin/python}"

# Đường dẫn repo MVS local (để trống nếu chỉ chạy COLMAP + fallback hoặc chưa cài weights local)
CASMVS_REPO="${CASMVS_REPO:-$HOME/cv11_repos/cascade-stereo/CasMVSNet}"
CASMVS_CKPT="${CASMVS_CKPT:-$PROJECT_ROOT/checkpoints/casmvsnet_dtu.ckpt}"
MVSNET_REPO="${MVSNET_REPO:-$HOME/cv11_repos/MVSNet_pytorch}"
MVSNET_CKPT="${MVSNET_CKPT:-$PROJECT_ROOT/checkpoints/mvsnet_finetuned.ckpt}"

set_status() {
  local stage="$1"
  local fb="$2"
  local msg="$3"
  "$WEB_PY" - "$STATUS" "$stage" "$fb" "$msg" "/jobs/$JOB_ID/result.glb" <<'PY'
import json, sys
path, stage, fb, msg, glb_url = sys.argv[1:6]
data = {
    "stage": stage,
    "fallback": fb.lower() == "true",
    "message": msg,
    "glb_url": glb_url,
}
with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
PY
}

use_fallback() {
  local reason="$1"
  local fb=""
  for cand in \
    "$PROJECT_ROOT/fallback_dtu/${MODEL}_${VIEWS}v.glb" \
    "$PROJECT_ROOT/fallback_dtu/${MODEL}_3v.glb" \
    "$PROJECT_ROOT/fallback_dtu/casmvsnet_3v.glb" \
    "$PROJECT_ROOT/fallback_dtu/mvsnet_3v.glb"; do
    if [ -s "$cand" ]; then
      fb="$cand"
      break
    fi
  done

  if [ -z "$fb" ]; then
    set_status "error" "true" "Thiếu file dự phòng trong fallback_dtu/ ($reason)"
    exit 1
  fi

  cp "$fb" "$JOB_DIR/result.glb"
  set_status "done_fallback" "true" "$reason"
  exit 0
}

# 1. COLMAP camera pose (có giới hạn thời gian 120s tránh treo máy)
if ! command -v colmap >/dev/null 2>&1; then
  use_fallback "Chưa cài COLMAP trong WSL2 -> bật cảnh DTU dự phòng"
fi

set_status "colmap_pose" "false" "Đang ước lượng camera pose bằng COLMAP (tối đa 120s)..."
mkdir -p "$JOB_DIR/colmap"

# Chạy trên /tmp để tránh lỗi ký tự tiếng Việt (học) với COLMAP C++
TMP_COLMAP="/tmp/cv11_colmap_${JOB_ID}"
rm -rf "$TMP_COLMAP"
mkdir -p "$TMP_COLMAP/images"
cp "$JOB_DIR/images/"*.jpg "$TMP_COLMAP/images/" 2>/dev/null || true

timeout 120 colmap automatic_reconstructor \
  --image_path "$TMP_COLMAP/images" \
  --workspace_path "$TMP_COLMAP" \
  --quality low \
  --dense 0 > "$JOB_DIR/colmap.log" 2>&1
POSE_RC=$?

if [ $POSE_RC -ne 0 ] || [ ! -d "$TMP_COLMAP/sparse/0" ]; then
  rm -rf "$TMP_COLMAP"
  use_fallback "COLMAP không ước lượng được pose hoặc quá 120s -> bật DTU dự phòng"
fi

cp -r "$TMP_COLMAP/sparse" "$JOB_DIR/colmap/" 2>/dev/null || true

# 2. Chạy MVSNet / CasMVSNet theo env tách biệt + tự thử lại chế độ nhẹ nếu OOM (4 GB VRAM)
set_status "mvs_infer" "false" "Đang chạy ${MODEL} (${VIEWS} view)..."

run_mvs() {
  local mode="$1"  # normal | low_mem
  local max_h=720
  local max_w=960
  if [ "$mode" = "low_mem" ]; then
    max_h=480
    max_w=640
  fi

  if [ "$MODEL" = "casmvsnet" ] && [ -x "$CAS_PY" ] && [ -f "$CASMVS_REPO/eval.py" ] && [ -f "$CASMVS_CKPT" ]; then
    "$CAS_PY" "$CASMVS_REPO/colmap2mvsnet.py" \
      --dense_folder "$TMP_COLMAP" \
      --max_d 192 \
      --save_folder "$TMP_COLMAP/mvs_input" && \
    "$CAS_PY" "$CASMVS_REPO/eval.py" \
      --dataset general_eval \
      --batch_size 1 \
      --num_view "$VIEWS" \
      --testpath "$TMP_COLMAP/mvs_input" \
      --loadckpt "$CASMVS_CKPT" \
      --outdir "$TMP_COLMAP/mvs_out" \
      --max_h "$max_h" --max_w "$max_w" && \
    cp "$TMP_COLMAP/mvs_out/"*.ply "$JOB_DIR/fused.ply"
    return $?
  elif [ "$MODEL" = "mvsnet" ] && [ -x "$MVS_PY" ] && [ -f "$MVSNET_REPO/eval.py" ] && [ -f "$MVSNET_CKPT" ]; then
    "$MVS_PY" "$MVSNET_REPO/eval.py" \
      --dataset general_eval \
      --batch_size 1 \
      --num_view "$VIEWS" \
      --testpath "$TMP_COLMAP/mvs_input" \
      --loadckpt "$MVSNET_CKPT" \
      --outdir "$TMP_COLMAP/mvs_out" && \
    cp "$TMP_COLMAP/mvs_out/"*.ply "$JOB_DIR/fused.ply"
    return $?
  else
    echo "Local MVS repo/checkpoint chưa được cấu hình (CASMVS_CKPT=$CASMVS_CKPT)" >&2
    return 2
  fi
}

run_mvs "normal" >> "$JOB_DIR/mvs.log" 2>&1
MVS_RC=$?
if [ $MVS_RC -eq 1 ]; then
  set_status "mvs_retry_lowmem" "false" "Thiếu VRAM (4 GB) -> thử lại ở độ phân giải nhẹ..."
  run_mvs "low_mem" >> "$JOB_DIR/mvs.log" 2>&1
  MVS_RC=$?
fi

rm -rf "$TMP_COLMAP"

if [ $MVS_RC -ne 0 ] || [ ! -s "$JOB_DIR/fused.ply" ]; then
  use_fallback "Chưa có checkpoint MVS local hoặc OOM -> bật cảnh DTU dự phòng"
fi

# 3. Dựng bề mặt từ Point Cloud (.ply) + decimate + chuẩn hóa trục -> .glb
set_status "convert_glb" "false" "Đang dựng mesh & nén sang GLB cho điện thoại..."
"$WEB_PY" "$PROJECT_ROOT/backend/convert_to_glb.py" \
  "$JOB_DIR/fused.ply" \
  "$JOB_DIR/result.glb" \
  --max-faces 70000 \
  --poisson-depth 8 >> "$JOB_DIR/glb.log" 2>&1 || \
  use_fallback "Lỗi chuyển đổi PLY sang GLB -> bật cảnh DTU dự phòng"

set_status "done" "false" "Hoàn tất tái tạo 3D (Demo ảnh thực tế — chỉ kiểm tra trực quan)"
