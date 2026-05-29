"""Shared utilities for homogeneous-crowd face recognition experiments."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from deepface import DeepFace
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

try:
    from mtcnn.mtcnn import MTCNN
except ImportError:  # pragma: no cover - depends on mtcnn package version
    from mtcnn import MTCNN


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(directory: Path) -> list[Path]:
    """Return image files sorted by frame number when possible."""
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    images = [p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        raise FileNotFoundError(f"No image files found in: {directory}")
    return sorted(images, key=lambda p: (frame_number(p.name), p.name.lower()))


def frame_number(name: str) -> int:
    """Extract the first integer from a frame name, or a large fallback."""
    match = re.search(r"(\d+)", name)
    return int(match.group(1)) if match else 10**12


def load_ground_truth(path: Path | None) -> dict[str, tuple[int, int, int, int]]:
    """Load tab-delimited ground-truth boxes: frame.jpg<TAB>x,y,w,h."""
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth file does not exist: {path}")

    boxes: dict[str, tuple[int, int, int, int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                image_name, raw_box = stripped.split("\t", maxsplit=1)
                values = [int(v.strip()) for v in raw_box.split(",")]
            except ValueError as exc:
                raise ValueError(f"Invalid ground-truth row {line_number}: {line!r}") from exc
            if len(values) != 4:
                raise ValueError(f"Expected 4 bounding-box values on row {line_number}: {line!r}")
            boxes[image_name] = tuple(values)
    return boxes


def clamp_box(box: Iterable[int], width: int, height: int) -> tuple[int, int, int, int]:
    """Clamp an MTCNN box to valid image coordinates."""
    x, y, w, h = [int(round(v)) for v in box]
    x = max(0, x)
    y = max(0, y)
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def crop_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return image[y : y + h, x : x + w]


def embedding_vector(image: np.ndarray, model_name: str) -> np.ndarray:
    """Get a 1-D DeepFace embedding from a cropped face image."""
    representation = DeepFace.represent(
        img_path=image,
        model_name=model_name,
        enforce_detection=False,
    )
    if isinstance(representation, list):
        representation = representation[0]
    if isinstance(representation, dict):
        representation = representation["embedding"]
    return np.asarray(representation, dtype=np.float32).reshape(-1)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return float("-inf")
    return float(np.dot(a, b) / denominator)


def iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = box_a
    x2, y2, w2, h2 = box_b
    poly_a = Polygon([[x1, y1], [x1 + w1, y1], [x1 + w1, y1 + h1], [x1, y1 + h1]])
    poly_b = Polygon([[x2, y2], [x2 + w2, y2], [x2 + w2, y2 + h2], [x2, y2 + h2]])
    union_area = poly_a.union(poly_b).area
    return 0.0 if union_area == 0 else float(poly_a.intersection(poly_b).area / union_area)


def build_reference_embeddings(reference_dir: Path, model_name: str, detector: MTCNN) -> list[np.ndarray]:
    """Detect one face per reference image and embed it."""
    embeddings: list[np.ndarray] = []
    for image_path in list_images(reference_dir):
        image = np.asarray(Image.open(image_path).convert("RGB"))
        detections = detector.detect_faces(image)
        if not detections:
            raise RuntimeError(f"No face detected in reference image: {image_path}")
        height, width = image.shape[:2]
        box = clamp_box(detections[0]["box"], width, height)
        embeddings.append(embedding_vector(crop_box(image, box), model_name))
        print(f"Reference embedded: {image_path.name}")
    return embeddings


def recognize_frames(
    frame_dir: Path,
    reference_dir: Path,
    model_name: str,
    ground_truth_path: Path | None = None,
    output_dir: Path | None = None,
    draw_boxes: bool = False,
    iou_threshold: float = 0.5,
) -> list[dict[str, object]]:
    """Recognize the target person in each frame using reference-image voting."""
    detector = MTCNN()
    reference_embeddings = build_reference_embeddings(reference_dir, model_name, detector)
    ground_truth = load_ground_truth(ground_truth_path)
    frames = list_images(frame_dir)
    output_dir = output_dir or Path("results")
    if draw_boxes:
        output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    for frame_path in frames:
        image = np.asarray(Image.open(frame_path).convert("RGB"))
        height, width = image.shape[:2]
        detections = detector.detect_faces(image)

        face_boxes: list[tuple[int, int, int, int]] = []
        face_embeddings: list[np.ndarray] = []
        for detection in detections:
            box = clamp_box(detection["box"], width, height)
            face_boxes.append(box)
            face_embeddings.append(embedding_vector(crop_box(image, box), model_name))

        if not face_embeddings:
            results.append({"frame": frame_path.name, "status": "no_face_detected"})
            print(f"No face detected: {frame_path.name}")
            continue

        votes: list[int] = []
        score_totals: dict[int, list[float]] = defaultdict(list)
        for reference_embedding in reference_embeddings:
            scores = [cosine_similarity(reference_embedding, face_embedding) for face_embedding in face_embeddings]
            best_index = int(np.argmax(scores))
            votes.append(best_index)
            score_totals[best_index].append(scores[best_index])

        vote_counts = Counter(votes)
        max_votes = max(vote_counts.values())
        candidates = [idx for idx, count in vote_counts.items() if count == max_votes]
        selected_index = max(candidates, key=lambda idx: float(np.mean(score_totals[idx])))
        selected_box = face_boxes[selected_index]
        mean_similarity = float(np.mean(score_totals[selected_index]))

        row: dict[str, object] = {
            "frame": frame_path.name,
            "status": "recognized",
            "selected_face_index": selected_index,
            "x": selected_box[0],
            "y": selected_box[1],
            "w": selected_box[2],
            "h": selected_box[3],
            "votes": vote_counts[selected_index],
            "reference_images": len(reference_embeddings),
            "mean_similarity": mean_similarity,
        }

        if frame_path.name in ground_truth:
            frame_iou = iou(selected_box, ground_truth[frame_path.name])
            row["iou"] = frame_iou
            row["correct_at_iou_threshold"] = frame_iou >= iou_threshold

        if draw_boxes:
            annotated = Image.fromarray(image)
            draw = ImageDraw.Draw(annotated)
            x, y, w, h = selected_box
            draw.rectangle([(x, y), (x + w, y + h)], outline="lime", width=4)
            annotated.save(output_dir / frame_path.name)

        results.append(row)
        print(f"Recognized: {frame_path.name}")
    return results


def save_results_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def recognition_rate(rows: list[dict[str, object]]) -> float | None:
    evaluated = [row for row in rows if "correct_at_iou_threshold" in row]
    if not evaluated:
        return None
    correct = sum(bool(row["correct_at_iou_threshold"]) for row in evaluated)
    return correct / len(evaluated)


def speed_from_boxes(
    first_box: tuple[int, int, int, int],
    middle_box: tuple[int, int, int, int],
    last_box: tuple[int, int, int, int],
    delta_frames: int,
    fps: float,
    average_face_length_cm: float,
) -> dict[str, float]:
    """Estimate walking speed from matched face boxes in two frames."""
    if middle_box[3] <= 0:
        raise ValueError("Middle-frame bounding-box height must be positive.")
    if fps <= 0:
        raise ValueError("FPS must be positive.")
    if delta_frames <= 0:
        raise ValueError("delta_frames must be positive.")

    centimeters_per_pixel = average_face_length_cm / middle_box[3]
    pixel_distance = math.dist((first_box[0], first_box[1]), (last_box[0], last_box[1]))
    elapsed_seconds = delta_frames / fps
    distance_meters = (pixel_distance * centimeters_per_pixel) / 100.0
    speed_mps = distance_meters / elapsed_seconds
    return {
        "centimeters_per_pixel": centimeters_per_pixel,
        "pixel_distance": pixel_distance,
        "elapsed_seconds": elapsed_seconds,
        "distance_meters": distance_meters,
        "speed_mps": speed_mps,
        "speed_kmh": speed_mps * 3.6,
    }
