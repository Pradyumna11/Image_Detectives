"""
Confidence-threshold sweep for YOLOv8 + ByteTrack.

For each detection confidence threshold, this script:
  1. tracks videos/real_video.mp4 (frames 1-300 of uav0000086_00000_v)
     exactly as export_tracking.py does,
  2. scores the predictions exactly as evaluate_tracking.py does
     (pedestrian-only, IoU >= 0.5, ignored regions removed),
  3. records MOTA, IDF1, ID switches, false positives, misses
     and end-to-end tracking FPS.

The confidence 0.30 row should reproduce the existing
evaluate_tracking.py result (MOTA 18.43%, IDF1 41.13%).

Output:
  tracking_results/confidence_sweep/predictions_conf_<c>.csv
  final_results/confidence_tracking_summary.csv  (read by dashboard.py)

Run:
  python run_confidence_sweep.py
"""

from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch

# Compatibility fix for motmetrics with NumPy 2.x
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import motmetrics as mm
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "runs/detect/runs/train/visdrone_full/weights/best.pt"
)

VIDEO_PATH = BASE_DIR / "videos/real_video.mp4"

GT_PATH = (
    BASE_DIR
    / "videos/visdrone_mot/VisDrone2019-MOT-val"
    / "annotations/uav0000086_00000_v.txt"
)

CONFIDENCES = [0.10, 0.20, 0.25, 0.30]

FIRST_FRAME, LAST_FRAME = 1, 300

IMAGE_SIZE = 640

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

PRED_DIR = BASE_DIR / "tracking_results" / "confidence_sweep"
PRED_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = (
    BASE_DIR / "final_results" / "confidence_tracking_summary.csv"
)
SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. TRACKING (same procedure as export_tracking.py)
# ============================================================

def run_tracking(confidence):
    """Track the video at one confidence threshold."""

    # A fresh model per run, so no tracker state carries over
    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    rows = []
    frame_number = 0

    start_time = time.perf_counter()

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        results = model.track(
            frame,
            tracker="bytetrack.yaml",
            persist=True,
            device=DEVICE,
            conf=confidence,
            imgsz=IMAGE_SIZE,
            verbose=False,
        )

        for result in results:

            if result.boxes is None or result.boxes.id is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                rows.append({
                    "frame": frame_number,
                    "track_id": int(box.id.item()),
                    "x": x1,
                    "y": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                    "confidence": float(box.conf.item()),
                    "class_id": int(box.cls.item()),
                })

    cap.release()

    elapsed = time.perf_counter() - start_time

    columns = [
        "frame", "track_id", "x", "y",
        "width", "height", "confidence", "class_id",
    ]

    predictions = pd.DataFrame(rows, columns=columns)

    predictions.to_csv(
        PRED_DIR / f"predictions_conf_{confidence:.2f}.csv",
        index=False,
    )

    fps = frame_number / elapsed if elapsed > 0 else 0.0

    return predictions, frame_number, fps


# ============================================================
# 2. EVALUATION (same procedure as evaluate_tracking.py)
# ============================================================

def load_ground_truth():

    gt = pd.read_csv(
        GT_PATH,
        header=None,
        names=[
            "frame", "track_id", "x", "y",
            "width", "height", "score",
            "class_id", "truncation", "occlusion",
        ],
    )

    gt = gt[gt["frame"].between(FIRST_FRAME, LAST_FRAME)]

    gt_ped = gt[
        (gt["class_id"] == 1)
        & (gt["score"] == 1)
        & (gt["track_id"] > 0)
    ].copy()

    ignored = gt[
        (gt["class_id"] == 0)
        | (gt["score"] == 0)
    ]

    return gt_ped, ignored


def ignored_prediction(box, regions):
    """True if over half of the box lies inside an ignored region."""

    x, y, w, h = box
    area = w * h

    if area <= 0:
        return True

    for _, region in regions.iterrows():

        ix1 = max(x, region["x"])
        iy1 = max(y, region["y"])
        ix2 = min(x + w, region["x"] + region["width"])
        iy2 = min(y + h, region["y"] + region["height"])

        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        if intersection / area > 0.5:
            return True

    return False


def evaluate(predictions, gt_ped, ignored):

    pred = predictions[
        predictions["frame"].between(FIRST_FRAME, LAST_FRAME)
    ]

    pred_ped = pred[pred["class_id"] == 0].copy()

    acc = mm.MOTAccumulator(auto_id=True)

    for frame in range(FIRST_FRAME, LAST_FRAME + 1):

        frame_gt = gt_ped[gt_ped["frame"] == frame]
        frame_pred = pred_ped[pred_ped["frame"] == frame].copy()
        frame_ignored = ignored[ignored["frame"] == frame]

        if not frame_ignored.empty and not frame_pred.empty:

            keep = [
                not ignored_prediction(
                    [row["x"], row["y"], row["width"], row["height"]],
                    frame_ignored,
                )
                for _, row in frame_pred.iterrows()
            ]

            frame_pred = frame_pred.loc[keep]

        gt_boxes = frame_gt[
            ["x", "y", "width", "height"]
        ].to_numpy(dtype=float).reshape(-1, 4)

        pred_boxes = frame_pred[
            ["x", "y", "width", "height"]
        ].to_numpy(dtype=float).reshape(-1, 4)

        # IoU threshold 0.5
        distances = mm.distances.iou_matrix(
            gt_boxes, pred_boxes, max_iou=0.5
        )

        acc.update(
            frame_gt["track_id"].astype(int).tolist(),
            frame_pred["track_id"].astype(int).tolist(),
            distances,
        )

    mh = mm.metrics.create()

    summary = mh.compute(
        acc,
        metrics=[
            "num_frames", "mota", "idf1", "num_switches",
            "num_false_positives", "num_misses", "num_objects",
        ],
        name="sweep",
    )

    return summary.iloc[0]


# ============================================================
# 3. RUN THE SWEEP
# ============================================================

def main():

    for path in (MODEL_PATH, VIDEO_PATH, GT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Device:", DEVICE)

    gt_ped, ignored = load_ground_truth()

    rows = []

    for confidence in CONFIDENCES:

        print(f"\nConfidence {confidence:.2f}: tracking...")

        predictions, frames, fps = run_tracking(confidence)

        print(f"Confidence {confidence:.2f}: evaluating...")

        m = evaluate(predictions, gt_ped, ignored)

        rows.append({
            "Confidence": confidence,
            "Frames": int(m["num_frames"]),
            "MOTA (%)": round(100 * m["mota"], 2),
            "IDF1 (%)": round(100 * m["idf1"], 2),
            "ID Switches": int(m["num_switches"]),
            "False Positives": int(m["num_false_positives"]),
            "Misses": int(m["num_misses"]),
            "GT Observations": int(m["num_objects"]),
            "Tracking FPS": round(fps, 2),
        })

        print(pd.DataFrame([rows[-1]]).to_string(index=False))

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False)

    print("\n===== CONFIDENCE SWEEP =====")
    print(summary.to_string(index=False))
    print("\nSaved:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
