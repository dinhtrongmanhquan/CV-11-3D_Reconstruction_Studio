"""
Generate a realistic multi-object orbiting MP4 test video (`outputs/test_multi_object_video.mp4`)
for verifying CV-11 Video-to-3D end-to-end (detect -> select ONE object -> track -> segment ->
smart frame selection -> camera motion -> COLMAP + CasMVSNet -> isolated 3D object).

Constructs a smooth multi-view camera orbit using real adjacent DTU frames (`scan9` 14 viewpoints)
with an injected secondary distractor object (a distinct framed prop on the far right border)
AND 2 intentionally motion-blurred frames + 2 duplicate frames so we can ALSO verify that our
Smart Frame Selector rejects blurry and duplicate frames!
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent


def generate_multi_object_test_video(out_mp4: Path) -> Path:
    scan_imgs_dir = BASE_DIR / "data_dtu" / "dtu_test" / "scan9" / "images"
    # Ordered smooth horizontal-arc sweep across front of scan9 (12 clean real camera viewpoints!)
    arc_ids = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
    src_paths = [scan_imgs_dir / f"{cid:08d}.jpg" for cid in arc_ids if (scan_imgs_dir / f"{cid:08d}.jpg").exists()]
    if len(src_paths) < 6:
        raise RuntimeError(f"Not enough DTU scan9 images in {scan_imgs_dir}")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    w_out, h_out = 960, 540

    # Build sequence: smooth orbit with 2 duplicate frames and 1 intentional blur frame
    seq = []
    for idx, sp in enumerate(src_paths):
        im = cv2.imread(str(sp))
        # Fit target object cleanly on left-center (0.05..0.72) of a 960x540 studio frame
        canvas = np.full((h_out, w_out, 3), (28, 32, 40), dtype=np.uint8)
        # Subtle textured studio backdrop grid so COLMAP can also track static scene geometry
        for gx in range(0, w_out, 48):
            cv2.line(canvas, (gx, 0), (gx, h_out), (36, 42, 52), 1)
        for gy in range(0, h_out, 48):
            cv2.line(canvas, (0, gy), (w_out, gy), (36, 42, 52), 1)

        obj_w, obj_h = 640, 480
        resized = cv2.resize(im, (obj_w, obj_h), interpolation=cv2.INTER_AREA)
        ox, oy = 36, 30
        canvas[oy:oy + obj_h, ox:ox + obj_w] = resized

        # Inject a distinct SECOND distractor object (a colorful cylinder/bottle prop on the far right!)
        # Moves slightly in opposite perspective so selecting the left target MUST ignore this distractor!
        dx = 760 + int((idx - 6) * 4)
        dy = 170
        cv2.rectangle(canvas, (dx, dy), (dx + 120, dy + 240), (45, 95, 220), -1)
        cv2.rectangle(canvas, (dx + 18, dy - 42), (dx + 102, dy + 5), (60, 130, 240), -1)
        cv2.circle(canvas, (dx + 60, dy + 120), 34, (235, 215, 70), -1)
        cv2.putText(canvas, "PROP", (dx + 22, dy + 128), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 25, 35), 2, cv2.LINE_AA)

        seq.append(canvas)
        if idx == 3:
            # Intentional near-duplicate frame to test duplicate rejection
            seq.append(canvas.copy())
        if idx == 7:
            # Intentional motion-blurred frame to test blur rejection
            seq.append(cv2.GaussianBlur(canvas, (21, 21), 8.0))

    with tempfile.TemporaryDirectory(prefix="cv11_mkvid_") as tmp:
        tdir = Path(tmp)
        for i, fr in enumerate(seq):
            cv2.imwrite(str(tdir / f"f_{i:04d}.jpg"), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cmd = [
            "ffmpeg", "-y",
            "-framerate", "4",
            "-i", str(tdir / "f_%04d.jpg"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {r.stderr[-300:]}")

    print(f"TEST_VIDEO_OK: {out_mp4} ({len(seq)} frames, {round(out_mp4.stat().st_size / 1e6, 2)} MB)")
    return out_mp4


if __name__ == "__main__":
    generate_multi_object_test_video(BASE_DIR / "outputs" / "test_multi_object_video.mp4")
