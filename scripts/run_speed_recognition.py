"""Recognize a target face and estimate walking speed from bounding-box motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recognition_utils import (
    frame_number,
    recognize_frames,
    save_results_csv,
    speed_from_boxes,
)


MODEL_NAMES = [
    "VGG-Face",
    "Facenet",
    "Facenet512",
    "OpenFace",
    "DeepFace",
    "DeepID",
    "ArcFace",
    "Dlib",
    "SFace",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="Folder containing ordered crowd frames.")
    parser.add_argument("--references", type=Path, required=True, help="Folder containing reference face images.")
    parser.add_argument("--ground-truth", type=Path, default=None, help="Optional ground-truth txt file.")
    parser.add_argument("--model", default="Facenet512", choices=MODEL_NAMES, help="DeepFace recognition model.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/speed_recognition"), help="Output folder.")
    parser.add_argument("--fps", type=float, default=30.0, help="Video frame rate.")
    parser.add_argument(
        "--average-face-length-cm",
        type=float,
        default=21.4,
        help="Approximate real-world face length used for pixel-to-centimeter conversion.",
    )
    parser.add_argument("--first-frame", default=None, help="Optional first frame name for speed calculation.")
    parser.add_argument("--middle-frame", default=None, help="Optional middle frame name for face-height calibration.")
    parser.add_argument("--last-frame", default=None, help="Optional last frame name for speed calculation.")
    parser.add_argument("--draw-boxes", action="store_true", help="Save frames with predicted bounding boxes.")
    return parser.parse_args()


def recognized_rows_by_frame(rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(row["frame"]): row for row in rows if row.get("status") == "recognized"}


def choose_speed_frames(rows: list[dict[str, object]], args: argparse.Namespace) -> tuple[str, str, str]:
    recognized = sorted(
        [str(row["frame"]) for row in rows if row.get("status") == "recognized"],
        key=lambda name: (frame_number(name), name.lower()),
    )
    if len(recognized) < 3:
        raise RuntimeError("At least three recognized frames are required for speed calculation.")

    first = args.first_frame or recognized[0]
    middle = args.middle_frame or recognized[len(recognized) // 2]
    last = args.last_frame or recognized[-1]
    missing = [name for name in (first, middle, last) if name not in recognized]
    if missing:
        raise RuntimeError(f"Requested speed frame(s) were not recognized: {missing}")
    return first, middle, last


def row_box(row: dict[str, object]) -> tuple[int, int, int, int]:
    return int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = recognize_frames(
        frame_dir=args.frames,
        reference_dir=args.references,
        model_name=args.model,
        ground_truth_path=args.ground_truth,
        output_dir=args.output_dir / "annotated_frames",
        draw_boxes=args.draw_boxes,
    )
    results_path = args.output_dir / f"{args.model}_speed_recognition_results.csv"
    save_results_csv(rows, results_path)

    first_name, middle_name, last_name = choose_speed_frames(rows, args)
    by_frame = recognized_rows_by_frame(rows)
    first_number = frame_number(first_name)
    last_number = frame_number(last_name)
    delta_frames = last_number - first_number
    if delta_frames <= 0:
        delta_frames = len([row for row in rows if row.get("status") == "recognized"]) - 1

    speed = speed_from_boxes(
        first_box=row_box(by_frame[first_name]),
        middle_box=row_box(by_frame[middle_name]),
        last_box=row_box(by_frame[last_name]),
        delta_frames=delta_frames,
        fps=args.fps,
        average_face_length_cm=args.average_face_length_cm,
    )
    summary = {
        "model": args.model,
        "frames": str(args.frames),
        "references": str(args.references),
        "ground_truth": str(args.ground_truth) if args.ground_truth else None,
        "first_frame": first_name,
        "middle_frame": middle_name,
        "last_frame": last_name,
        "delta_frames": delta_frames,
        "fps": args.fps,
        "average_face_length_cm": args.average_face_length_cm,
        **speed,
    }

    summary_path = args.output_dir / f"{args.model}_speed_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Saved recognition results: {results_path}")
    print(f"Saved speed summary: {summary_path}")
    print(f"Estimated speed: {speed['speed_kmh']:.3f} km/h")


if __name__ == "__main__":
    main()
