"""
Batch liveness inference.

Scans a folder of images, runs the CDCN liveness predictor on each one and
writes the results to a CSV file. Re-running the script skips images that are
already in the output CSV, so an interrupted run can simply be restarted.

Example:
    python batch_inference.py \
        --input-dir data/images \
        --output-csv results.csv \
        --checkpoint weights/cdcn_best.pth \
        --model-root models/insightface \
        --threshold 0.15
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import cv2
from insightface.app import FaceAnalysis

from cdcn_predict import LiveSpoofPredictor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_FIELDS = ["filename", "status", "score", "label"]

logger = logging.getLogger("batch_inference")


def parse_args():
    p = argparse.ArgumentParser(description="Batch face liveness inference")
    p.add_argument("--input-dir", required=True, type=Path, help="Folder containing images")
    p.add_argument("--output-csv", required=True, type=Path, help="Where to write the results")
    p.add_argument("--checkpoint", required=True, type=Path, help="Path to the CDCN .pth checkpoint")
    p.add_argument("--model-root", required=True, type=Path,
                   help="Root folder of the InsightFace model pack (contains models/antelopev2)")
    p.add_argument("--threshold", required=True, type=float,
                   help="Liveness score threshold (score >= threshold -> LIVE)")
    p.add_argument("--recursive", action="store_true", help="Search sub-folders as well")
    p.add_argument("--max-retries", type=int, default=3, help="Retries per image on unexpected errors")
    p.add_argument("--retry-wait", type=float, default=2.0, help="Seconds to wait between retries")
    p.add_argument("--flush-every", type=int, default=100, help="Flush the CSV every N images")
    return p.parse_args()


def build_detector(model_root: Path):
    app = FaceAnalysis(
        name="antelopev2",
        root=str(model_root),
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_thresh=0.3, det_size=(224, 224))
    return app.models["detection"]


def list_images(input_dir: Path, recursive: bool):
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in input_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_done(output_csv: Path):
    """Filenames already present in the output CSV (for resuming)."""
    if not output_csv.exists():
        return set()
    with output_csv.open(newline="", encoding="utf-8") as f:
        return {row["filename"] for row in csv.DictReader(f)}


def classify_image(predictor, path: Path, threshold: float):
    """Run one image through the predictor and return a result row."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return {"filename": path.name, "status": "unreadable_image", "score": "", "label": ""}

    result = predictor.predict(img, threshold=threshold)
    status = result["Status"]

    if status == "success":
        pred = result["prediction"]
        return {
            "filename": path.name,
            "status": "success",
            "score": f"{pred['score']:.6f}",
            "label": pred["label"],
        }

    # "No face detected" / "No image found"
    return {"filename": path.name, "status": status, "score": "", "label": ""}


def classify_with_retry(predictor, path, threshold, max_retries, retry_wait):
    """Retry unexpected errors (e.g. transient I/O); give up after max_retries."""
    for attempt in range(1, max_retries + 1):
        try:
            return classify_image(predictor, path, threshold)
        except Exception as exc:
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, max_retries, path.name, exc)
            if attempt < max_retries:
                time.sleep(retry_wait)
    return {"filename": path.name, "status": "error", "score": "", "label": ""}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if not args.input_dir.is_dir():
        logger.error("Input directory not found: %s", args.input_dir)
        return 1
    if not args.checkpoint.is_file():
        logger.error("Checkpoint not found: %s", args.checkpoint)
        return 1

    images = list_images(args.input_dir, args.recursive)
    done = load_done(args.output_csv)
    todo = [p for p in images if p.name not in done]
    logger.info("Found %d images, %d already processed, %d to do", len(images), len(done), len(todo))
    if not todo:
        return 0

    detector = build_detector(args.model_root)
    predictor = LiveSpoofPredictor(detector, checkpoint_path=str(args.checkpoint))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output_csv.exists() or args.output_csv.stat().st_size == 0
    counts = {}

    with args.output_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()

        for i, path in enumerate(todo, start=1):
            row = classify_with_retry(predictor, path, args.threshold, args.max_retries, args.retry_wait)
            writer.writerow(row)
            key = row["label"] or row["status"]
            counts[key] = counts.get(key, 0) + 1

            if i % args.flush_every == 0:
                f.flush()
                logger.info("Processed %d/%d", i, len(todo))

    logger.info("Done. Summary: %s", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
