"""
Unified CLI bridge for Video-to-3D stages (invoked in `casmvs_pt` env by FastAPI `web_3d` backend).
Subcommands:
  - detect      : run multi-object detection on a specified working frame
  - track       : select target object (click/id/text) -> track -> segment -> motion analysis -> smart frame selection
  - reselect    : re-run smart keyframe selection with a new target frame count
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipelines.video.camera_motion import analyze_camera_and_object_motion  # noqa: E402
from pipelines.video.extract_frames import select_smart_keyframes  # noqa: E402
from pipelines.video.frame_quality import score_candidate_frames  # noqa: E402
from pipelines.video.object_detection import detect_objects_in_frame  # noqa: E402
from pipelines.video.object_selection import select_target_object  # noqa: E402
from pipelines.video.segmentation import refine_and_export_masks  # noqa: E402
from pipelines.video.tracking import track_selected_object  # noqa: E402


def cmd_detect(args: argparse.Namespace) -> None:
    session_dir = args.session_dir
    ingest = json.loads((session_dir / "ingest_meta.json").read_text(encoding="utf-8"))
    frames = ingest["frames"]
    fidx = max(0, min(int(args.frame_idx), len(frames) - 1))
    frame_path = Path(frames[fidx]["path"])
    det_dir = session_dir / f"detect_f{fidx:04d}"
    res = detect_objects_in_frame(frame_path, det_dir, conf_thres=args.conf)
    res["frame_idx"] = fidx
    res["detect_subdir"] = det_dir.name
    (session_dir / "latest_detect.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VIDEO_DETECT_OK:", json.dumps({k: v for k, v in res.items() if k != "detections"}, ensure_ascii=False))


def cmd_track(args: argparse.Namespace) -> None:
    session_dir = args.session_dir
    ingest = json.loads((session_dir / "ingest_meta.json").read_text(encoding="utf-8"))
    frames = ingest["frames"]
    fidx = max(0, min(int(args.frame_idx), len(frames) - 1))
    det_dir = session_dir / f"detect_f{fidx:04d}"
    if not (det_dir / "detections.json").exists():
        detect_objects_in_frame(Path(frames[fidx]["path"]), det_dir, conf_thres=0.22)
    dets = json.loads((det_dir / "detections.json").read_text(encoding="utf-8"))

    click_xy = (args.click_x, args.click_y) if (args.click_x is not None and args.click_y is not None) else None
    selection = select_target_object(
        image_path=Path(frames[fidx]["path"]),
        detections_result=dets,
        detect_dir=det_dir,
        det_id=args.det_id,
        click_xy=click_xy,
        text_query=args.text_query,
    )
    (session_dir / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    tracking = track_selected_object(frames, selection, anchor_frame_idx=fidx, out_dir=session_dir, track_id=1)
    seg = refine_and_export_masks(frames, tracking, out_dir=session_dir, edge_margin_px=4)
    motion = analyze_camera_and_object_motion(frames, seg, out_dir=session_dir)
    scored = score_candidate_frames(frames, seg, blur_threshold=args.blur_thres)

    stable_win = tuple(motion["stable_window"]) if motion.get("motion_type") == "moving_or_deforming_object" and motion.get("stable_window") else None
    manifest = select_smart_keyframes(scored, out_dir=session_dir, target_count=args.target_frames, stable_window=stable_win)

    summary = {
        "selection": selection,
        "tracking_stability_pct": tracking["tracking_stability_pct"],
        "tracked_frames": tracking["tracked_frames"],
        "lost_frames": tracking["lost_frames"],
        "needs_reselect": tracking["needs_reselect"],
        "valid_segmented_frames": seg["valid_segmented_frames"],
        "motion_type": motion["motion_type"],
        "estimated_sweep_deg": motion["estimated_sweep_deg"],
        "warnings": motion["warnings"],
        "selected_count": manifest["selected_count"],
        "selected_frame_indices": manifest["selected_frame_indices"],
    }
    print("VIDEO_TRACK_OK:", json.dumps(summary, ensure_ascii=False))


def cmd_reselect(args: argparse.Namespace) -> None:
    session_dir = args.session_dir
    ingest = json.loads((session_dir / "ingest_meta.json").read_text(encoding="utf-8"))
    seg = json.loads((session_dir / "segmentation.json").read_text(encoding="utf-8"))
    motion = json.loads((session_dir / "camera_motion.json").read_text(encoding="utf-8")) if (session_dir / "camera_motion.json").exists() else {}
    scored = score_candidate_frames(ingest["frames"], seg, blur_threshold=args.blur_thres)
    stable_win = tuple(motion["stable_window"]) if motion.get("motion_type") == "moving_or_deforming_object" and motion.get("stable_window") else None
    manifest = select_smart_keyframes(scored, out_dir=session_dir, target_count=args.target_frames, stable_window=stable_win)
    print("VIDEO_RESELECT_OK:", json.dumps({"selected_count": manifest["selected_count"], "selected_frame_indices": manifest["selected_frame_indices"]}, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description="CV-11 Video Session CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_det = sub.add_parser("detect")
    p_det.add_argument("--session-dir", type=Path, required=True)
    p_det.add_argument("--frame-idx", type=int, default=0)
    p_det.add_argument("--conf", type=float, default=0.22)
    p_det.set_defaults(func=cmd_detect)

    p_tr = sub.add_parser("track")
    p_tr.add_argument("--session-dir", type=Path, required=True)
    p_tr.add_argument("--frame-idx", type=int, default=0)
    p_tr.add_argument("--det-id", type=int, default=None)
    p_tr.add_argument("--click-x", type=float, default=None)
    p_tr.add_argument("--click-y", type=float, default=None)
    p_tr.add_argument("--text-query", type=str, default=None)
    p_tr.add_argument("--target-frames", type=int, default=12)
    p_tr.add_argument("--blur-thres", type=float, default=35.0)
    p_tr.set_defaults(func=cmd_track)

    p_re = sub.add_parser("reselect")
    p_re.add_argument("--session-dir", type=Path, required=True)
    p_re.add_argument("--target-frames", type=int, default=12)
    p_re.add_argument("--blur-thres", type=float, default=35.0)
    p_re.set_defaults(func=cmd_reselect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
