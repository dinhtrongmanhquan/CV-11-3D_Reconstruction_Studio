"""
Video Ingest, Metadata Probing, Trimming & Frame Sampling (CV-11).
Supports MP4, MOV, AVI, MKV, WebM via ffprobe/ffmpeg + OpenCV fallback.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read video metadata (fps, duration, resolution, total_frames, codec) using ffprobe."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video không tồn tại: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
        raise ValueError(f"Định dạng video chưa hỗ trợ: {video_path.suffix}")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,codec_name,duration",
        "-show_entries", "format=duration,size",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe lỗi: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError("Không tìm thấy luồng video hợp lệ trong tệp.")
    st = streams[0]
    fmt = data.get("format", {})

    fps_str = st.get("r_frame_rate", "30/1")
    if "/" in fps_str:
        num, den = fps_str.split("/", 1)
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(fps_str or 30.0)

    duration = float(st.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = st.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        total_frames = int(nb_frames_raw)
    else:
        total_frames = max(1, int(round(duration * fps)))
    if duration <= 0 and total_frames > 0:
        duration = total_frames / max(fps, 1.0)

    return {
        "filename": video_path.name,
        "path": str(video_path),
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
        "fps": round(fps, 3),
        "duration_sec": round(duration, 3),
        "total_frames": total_frames,
        "codec": st.get("codec_name", "unknown"),
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
    }


def extract_working_frames(
    video_path: Path,
    out_dir: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    sample_fps: float = 3.0,
    max_frames: int = 90,
    max_dim: int = 960,
) -> dict[str, Any]:
    """
    Decode trimmed video segment into uniformly sampled working frames (JPEG) using ffmpeg.
    Keeps RAM & disk bounded on 4GB laptop hardware while preserving crisp detail for tracking & SfM.
    """
    meta = probe_video(video_path)
    dur = meta["duration_sec"]
    t_start = max(0.0, min(float(start_sec), max(dur - 0.1, 0.0)))
    t_end = dur if (end_sec is None or end_sec <= t_start) else min(float(end_sec), dur)
    clip_dur = max(0.1, t_end - t_start)

    # Cap effective FPS so total decoded working frames <= max_frames
    eff_fps = min(sample_fps, max_frames / clip_dur)
    eff_fps = max(0.5, min(eff_fps, meta["fps"] if meta["fps"] > 0 else 30.0))

    frames_dir = out_dir / "working_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("frame_*.jpg"):
        old.unlink(missing_ok=True)

    # Scale preserving aspect ratio if larger than max_dim (divisible by 2 for codecs)
    vf = f"fps={eff_fps:.4f},scale='if(gt(iw,ih),min(iw,{max_dim}),-2)':'if(gt(iw,ih),-2,min(ih,{max_dim}))'"
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{t_start:.3f}",
        "-to", f"{t_end:.3f}",
        "-i", str(video_path),
        "-vf", vf,
        "-q:v", "2",
        "-frames:v", str(max_frames),
        str(frames_dir / "frame_%04d.jpg"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg extract lỗi: {res.stderr[-400:]}")

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_files:
        raise RuntimeError("Không trích xuất được khung hình nào từ đoạn video đã chọn.")

    records = []
    for idx, fp in enumerate(frame_files):
        ts = t_start + idx / eff_fps
        records.append({
            "frame_idx": idx,
            "filename": fp.name,
            "path": str(fp),
            "timestamp_sec": round(min(ts, t_end), 3),
        })

    out_meta = {
        "video": meta,
        "start_sec": round(t_start, 3),
        "end_sec": round(t_end, 3),
        "effective_fps": round(eff_fps, 3),
        "num_frames": len(records),
        "frames": records,
    }
    (out_dir / "ingest_meta.json").write_text(json.dumps(out_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_meta
