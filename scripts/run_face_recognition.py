"""Run target-person recognition on a folder of crowd frames."""

from __future__ import annotations

import argparse
from pathlib import Path

from recognition_utils import recognition_rate, recognize_frames, save_results_csv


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
    parser.add_argument("--frames", type=Path, required=True, help="Folder containing video/crowd frames.")
    parser.add_argument("--references", type=Path, required=True, help="Folder containing reference face images.")
    parser.add_argument("--ground-truth", type=Path, default=None, help="Optional ground-truth txt file.")
    parser.add_argument("--model", default="Facenet512", choices=MODEL_NAMES, help="DeepFace recognition model.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/face_recognition"), help="Output folder.")
    parser.add_argument("--draw-boxes", action="store_true", help="Save frames with predicted bounding boxes.")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU threshold for recognition-rate scoring.")
    return parser.parse_args()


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
        iou_threshold=args.iou_threshold,
    )
    results_path = args.output_dir / f"{args.model}_recognition_results.csv"
    save_results_csv(rows, results_path)

    rate = recognition_rate(rows)
    summary_path = args.output_dir / f"{args.model}_summary.txt"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Model: {args.model}\n")
        handle.write(f"Frames: {args.frames}\n")
        handle.write(f"References: {args.references}\n")
        handle.write(f"Ground truth: {args.ground_truth}\n")
        handle.write(f"Results CSV: {results_path}\n")
        if rate is None:
            handle.write("Recognition rate: not computed; no matching ground-truth rows were provided.\n")
        else:
            handle.write(f"Recognition rate at IoU >= {args.iou_threshold}: {rate * 100:.2f}%\n")

    print(f"Saved results: {results_path}")
    print(f"Saved summary: {summary_path}")
    if rate is not None:
        print(f"Recognition rate: {rate * 100:.2f}%")


if __name__ == "__main__":
    main()
