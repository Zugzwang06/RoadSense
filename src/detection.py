"""RoadSense, Milestone 1: road-user detection and tracking.

Given a dashcam video, find vehicles and pedestrians with YOLO, give each a
persistent track ID with ByteTrack, and save:

* an annotated video (boxes + track IDs), and
* a CSV with one row per detection (frame, timestamp, track ID, class,
  confidence, box coordinates).

Detection is deliberately kept separate from hazard assessment, so the model
or the risk logic can be replaced later without touching the other part.

Run from the project root:

    python src/detection.py
    python src/detection.py --video data/sample_videos/clip.mp4 --max-frames 300
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import pandas as pd

# COCO class IDs that matter for road safety, mapped to readable names.
ROAD_USER_CLASSES = {
    0: "pedestrian",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# BGR colours for drawing (OpenCV uses BGR, not RGB).
CLASS_COLORS = {
    "pedestrian": (0, 140, 255),
    "bicycle": (255, 200, 0),
    "car": (80, 220, 80),
    "motorcycle": (255, 80, 200),
    "bus": (255, 120, 60),
    "truck": (60, 60, 255),
}

COLUMNS = [
    "frame",
    "timestamp",
    "track_id",
    "object_class",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_records(frame_number, fps, boxes_xyxy, class_ids, confidences, track_ids):
    """Turn one frame's raw model output into a list of plain-dict records.

    Kept as a pure function (no model, no video) so it is easy to unit test.
    ``frame`` is 0-based. ``track_id`` is None when the tracker has not
    assigned an ID yet.
    """
    records = []
    for box, class_id, confidence, track_id in zip(
        boxes_xyxy, class_ids, confidences, track_ids
    ):
        x1, y1, x2, y2 = (float(v) for v in box)
        records.append(
            {
                "frame": frame_number,
                "timestamp": frame_number / fps,
                "track_id": int(track_id) if track_id is not None else None,
                "object_class": ROAD_USER_CLASSES[int(class_id)],
                "confidence": float(confidence),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "center_x": (x1 + x2) / 2,
                "center_y": (y1 + y2) / 2,
            }
        )
    return records


def records_to_dataframe(records):
    """Build the detections DataFrame, with fixed columns even when empty."""
    dataframe = pd.DataFrame(records, columns=COLUMNS)
    # Nullable integer so missing track IDs stay blank instead of becoming NaN floats.
    dataframe["track_id"] = dataframe["track_id"].astype("Int64")
    return dataframe


def draw_detections(frame, records):
    """Draw boxes and labels for one frame's records onto a copy of the frame."""
    annotated = frame.copy()
    for record in records:
        color = CLASS_COLORS.get(record["object_class"], (255, 255, 255))
        p1 = (int(record["x1"]), int(record["y1"]))
        p2 = (int(record["x2"]), int(record["y2"]))
        cv2.rectangle(annotated, p1, p2, color, 2)

        track = "?" if record["track_id"] is None else record["track_id"]
        label = f"#{track} {record['object_class']} {record['confidence']:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        top = max(p1[1] - text_h - baseline - 4, 0)
        cv2.rectangle(
            annotated,
            (p1[0], top),
            (p1[0] + text_w + 6, top + text_h + baseline + 4),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (p1[0] + 3, top + text_h + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return annotated


STABLE_TRACK_FRAMES = 10  # a track this long counts as "stable"
SHORT_TRACK_FRAMES = 5  # tracks shorter than this are likely fragments


def summarize(detections, frames_processed):
    """Quick quality numbers that map onto the Milestone 1 checklist.

    Track length is measured in frames. Many very short tracks usually mean
    the tracker lost an object and started a new ID (ID fragmentation), so the
    median alone can look bad even when the main objects track fine. We report
    the longest track and the share of detections in stable tracks too.
    """
    summary = {
        "frames_processed": int(frames_processed),
        "total_detections": int(len(detections)),
        "frames_with_detections": 0,
        "frames_without_detections": int(frames_processed),
        "unique_tracks": 0,
        "median_track_length_frames": 0,
        "longest_track_frames": 0,
        "short_tracks": 0,
        "stable_detection_share": 0.0,
        "detections_without_track_id": 0,
        "detections_per_class": {},
    }
    if detections.empty:
        return summary

    tracked = detections.dropna(subset=["track_id"])
    lengths = tracked.groupby("track_id")["frame"].nunique()
    in_stable = tracked["track_id"].map(lengths) >= STABLE_TRACK_FRAMES
    frames_with = int(detections["frame"].nunique())
    summary.update(
        frames_with_detections=frames_with,
        frames_without_detections=int(frames_processed - frames_with),
        unique_tracks=int(lengths.shape[0]),
        median_track_length_frames=(
            float(lengths.median()) if not lengths.empty else 0
        ),
        longest_track_frames=int(lengths.max()) if not lengths.empty else 0,
        short_tracks=int((lengths < SHORT_TRACK_FRAMES).sum()),
        stable_detection_share=(
            round(float(in_stable.sum()) / len(detections), 3)
        ),
        detections_without_track_id=int(detections["track_id"].isna().sum()),
        detections_per_class=detections["object_class"].value_counts().to_dict(),
    )
    return summary


class RoadSenseDetector:
    """YOLO detection + ByteTrack tracking for road users."""

    def __init__(
        self,
        model_name="yolov8n.pt",
        confidence=0.3,
        tracker="bytetrack.yaml",
        image_size=640,
        device=None,
        model=None,
    ):
        # ``model`` lets tests inject a fake; normally we load a pretrained YOLO.
        if model is None:
            from ultralytics import YOLO

            model = YOLO(model_name)
        self.model = model
        self.confidence = confidence
        self.tracker = tracker
        self.image_size = image_size
        self.device = device
        self.last_run = {}

    def _detect_frame(self, frame, frame_number, fps):
        """Run detection + tracking on one frame and return its records."""
        results = self.model.track(
            frame,
            # persist=True keeps tracker state between frames. The first frame
            # starts a fresh tracker so IDs never leak in from a previous video.
            persist=frame_number > 0,
            tracker=self.tracker,
            classes=list(ROAD_USER_CLASSES),
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []  # frames with nothing detected are normal, not an error

        boxes_xyxy = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        if boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
        else:
            track_ids = [None] * len(class_ids)

        return build_records(
            frame_number, fps, boxes_xyxy, class_ids, confidences, track_ids
        )

    def process_video(self, video_path, output_path, max_frames=None, verbose=True):
        """Detect and track road users in a video.

        Writes the annotated video to ``output_path`` and returns a DataFrame
        with one row per detection.
        """
        video_path = Path(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {video_path}\n"
                "Put a dashcam clip there (see README, 'Getting footage')."
            )

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open the video: {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 0:
            fps = 30.0
            print("Warning: video reports no FPS, assuming 30.")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not create output video: {output_path}")

        records = []
        frame_number = 0
        started = time.time()

        try:
            while True:
                if max_frames is not None and frame_number >= max_frames:
                    break
                success, frame = capture.read()
                if not success:
                    break

                frame_records = self._detect_frame(frame, frame_number, fps)
                records.extend(frame_records)
                writer.write(draw_detections(frame, frame_records))
                frame_number += 1

                if verbose and frame_number % 30 == 0:
                    of_total = f"/{total_frames}" if total_frames > 0 else ""
                    print(f"  processed frame {frame_number}{of_total}")
        finally:
            capture.release()
            writer.release()

        if frame_number == 0:
            raise ValueError(f"No frames could be read from: {video_path}")

        elapsed = time.time() - started
        self.last_run = {
            "frames": frame_number,
            "fps": fps,
            "seconds": elapsed,
            "processing_fps": frame_number / elapsed if elapsed > 0 else 0.0,
        }
        return records_to_dataframe(records)


def main():
    parser = argparse.ArgumentParser(description="RoadSense detection + tracking")
    parser.add_argument(
        "--video", default=str(PROJECT_ROOT / "data/sample_videos/test.mp4")
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs/annotated_videos/test_annotated.mp4"),
    )
    parser.add_argument(
        "--csv", default=str(PROJECT_ROOT / "outputs/reports/detections.csv")
    )
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    detector = RoadSenseDetector(model_name=args.model, confidence=args.conf)
    detections = detector.process_video(
        video_path=args.video,
        output_path=args.output,
        max_frames=args.max_frames,
    )

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    detections.to_csv(csv_path, index=False)

    run = detector.last_run
    summary = summarize(detections, run["frames"])
    print()
    print(f"Frames processed:           {summary['frames_processed']} "
          f"({run['processing_fps']:.1f} frames/s on this machine)")
    print(f"Total detections:           {summary['total_detections']}")
    print(f"Frames with detections:     {summary['frames_with_detections']}")
    print(f"Frames without detections:  {summary['frames_without_detections']}")
    print(f"Unique track IDs:           {summary['unique_tracks']}")
    print(f"Median / longest track:     {summary['median_track_length_frames']} / "
          f"{summary['longest_track_frames']} frames")
    print(f"Short tracks (<{SHORT_TRACK_FRAMES} frames):   {summary['short_tracks']} "
          "(many = IDs being lost and reassigned)")
    print(f"Detections in stable tracks: {summary['stable_detection_share']:.0%} "
          f"(tracks of {STABLE_TRACK_FRAMES}+ frames)")
    print(f"Detections w/o track ID:    {summary['detections_without_track_id']}")
    print(f"Detections per class:       {summary['detections_per_class']}")
    print(f"Annotated video: {args.output}")
    print(f"Detections CSV:  {csv_path}")
    print("Processing complete.")


if __name__ == "__main__":
    main()
