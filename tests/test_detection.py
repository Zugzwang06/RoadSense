import cv2
import numpy as np
import pandas as pd
import pytest

from src.detection import (
    COLUMNS,
    RoadSenseDetector,
    build_records,
    draw_detections,
    records_to_dataframe,
    summarize,
)


# ---------- pure unit tests (no model, no video) ----------

def test_build_records_fields_and_center():
    records = build_records(
        frame_number=30,
        fps=30.0,
        boxes_xyxy=[(10, 20, 50, 100)],
        class_ids=[2],
        confidences=[0.9],
        track_ids=[4],
    )
    assert len(records) == 1
    r = records[0]
    assert r["frame"] == 30
    assert r["timestamp"] == pytest.approx(1.0)
    assert r["track_id"] == 4
    assert r["object_class"] == "car"
    assert r["center_x"] == 30 and r["center_y"] == 60


def test_build_records_allows_missing_track_id():
    records = build_records(0, 30.0, [(0, 0, 10, 10)], [0], [0.5], [None])
    assert records[0]["track_id"] is None
    assert records[0]["object_class"] == "pedestrian"


def test_empty_records_give_dataframe_with_all_columns():
    df = records_to_dataframe([])
    assert list(df.columns) == COLUMNS
    assert df.empty


def test_missing_track_ids_stay_missing_not_float():
    records = build_records(0, 30.0, [(0, 0, 1, 1), (2, 2, 3, 3)], [2, 2], [0.5, 0.6], [7, None])
    df = records_to_dataframe(records)
    assert df["track_id"].isna().sum() == 1
    assert df["track_id"].iloc[0] == 7


def test_summarize_empty_and_nonempty():
    empty = summarize(records_to_dataframe([]), frames_processed=10)
    assert empty["total_detections"] == 0 and empty["frames_without_detections"] == 10

    records = []
    for f in range(5):
        records += build_records(f, 30.0, [(0, 0, 10, 10)], [2], [0.8], [1])
    s = summarize(records_to_dataframe(records), frames_processed=8)
    assert s["unique_tracks"] == 1
    assert s["median_track_length_frames"] == 5
    assert s["longest_track_frames"] == 5
    assert s["frames_without_detections"] == 3
    assert s["short_tracks"] == 0  # one track of 5 frames is not "short" (<5)


def test_draw_detections_handles_no_records_and_unknown_track():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert draw_detections(frame, []).shape == frame.shape
    rec = build_records(0, 30.0, [(5, 5, 50, 50)], [2], [0.7], [None])
    out = draw_detections(frame, rec)
    assert out.sum() > 0  # something was drawn
    assert frame.sum() == 0  # original untouched


def test_missing_video_gives_clear_error(tmp_path):
    detector = RoadSenseDetector(model=object())
    with pytest.raises(FileNotFoundError, match="Video not found"):
        detector.process_video(tmp_path / "nope.mp4", tmp_path / "out.mp4")


# ---------- integration tests (need the real YOLO weights) ----------

@pytest.fixture(scope="module")
def real_detector():
    try:
        return RoadSenseDetector(model_name="yolov8n.pt")
    except Exception as exc:  # no weights and no internet
        pytest.skip(f"YOLO weights unavailable: {exc}")


def test_pipeline_end_to_end_on_synthetic_video(real_detector, tmp_path):
    from tests.synthetic import make_synthetic_video

    video = make_synthetic_video(tmp_path / "synthetic.mp4")
    out = tmp_path / "annotated.mp4"
    df = real_detector.process_video(video, out, verbose=False)

    # output video exists, opens, and has the same number of frames
    assert out.is_file()
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == real_detector.last_run["frames"]
    cap.release()

    # schema and content
    assert list(df.columns) == COLUMNS
    assert {"bus", "pedestrian"} & set(df["object_class"])

    # blank frames in the middle produced no detections and no crash
    blank = df[(df["frame"] >= 47) & (df["frame"] <= 58)]
    assert blank.empty

    # IDs persist while objects move: the high-confidence objects (the bus and
    # the clearly visible pedestrians) keep one ID across a whole segment.
    # Low-confidence detections can still fragment, so we do not assert on the median.
    summary = summarize(df, real_detector.last_run["frames"])
    assert summary["longest_track_frames"] >= 40
    assert summary["stable_detection_share"] >= 0.5


def test_second_video_starts_with_fresh_tracker(real_detector, tmp_path):
    from tests.synthetic import make_synthetic_video

    video = make_synthetic_video(tmp_path / "v.mp4", moving_frames=10, blank_frames=2)
    first = real_detector.process_video(video, tmp_path / "a.mp4", verbose=False)
    second = real_detector.process_video(video, tmp_path / "b.mp4", verbose=False)
    # same input twice -> same first-frame IDs, so no state leaked between runs
    a = set(first[first["frame"] == 0]["track_id"].dropna())
    b = set(second[second["frame"] == 0]["track_id"].dropna())
    assert a == b
