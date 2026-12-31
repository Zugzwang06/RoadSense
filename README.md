# RoadSense

Dashcam video analysis for potentially hazardous road interactions.
Planned hazard types: pedestrian–vehicle collision risk, unsafe following
distance, lane-change conflict.

**Status: Milestone 1 (detection + tracking).** Hazard logic comes next.

## What Milestone 1 does

Given a dashcam video, RoadSense detects vehicles and pedestrians with YOLO,
gives each a persistent track ID with ByteTrack, and saves:

- `outputs/annotated_videos/test_annotated.mp4` — boxes + track IDs
- `outputs/reports/detections.csv` — one row per detection

CSV columns: `frame` (0-based), `timestamp` (seconds), `track_id` (blank if the
tracker hasn't assigned one yet), `object_class`, `confidence`,
`x1,y1,x2,y2` (pixels), `center_x`, `center_y`.

Classes kept: pedestrian, bicycle, car, motorcycle, bus, truck.

## Setup (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Run

```bash
# 1. Put a clip at data/sample_videos/test.mp4 (see "Getting footage"), then:
python src/detection.py

# Options
python src/detection.py --video data/sample_videos/other.mp4 --max-frames 300 --conf 0.4
```

The first run downloads the `yolov8n.pt` weights (about 6 MB).

### No footage yet? Smoke-test the pipeline

```bash
python tests/synthetic.py      # writes data/sample_videos/synthetic_test.mp4
python src/detection.py --video data/sample_videos/synthetic_test.mp4
```

That video is a photo of a bus and pedestrians slid across a gray background,
with blank frames in the middle. It is **not** dashcam footage. It only proves
the pipeline runs, IDs persist while things move, and empty frames don't crash.

## Tests

```bash
pytest
```

Unit tests need no model. Two integration tests run the real YOLO model on the
synthetic video and are skipped if the weights can't be downloaded.

## Milestone 1 checklist

| Check | How to verify | Verified so far |
|---|---|---|
| Loads a dashcam video | run on your clip | synthetic only |
| Vehicles/pedestrians get boxes | open the annotated video | synthetic only |
| Same object keeps its ID across consecutive frames | watch IDs; check "longest track" and "stable tracks" in the summary | synthetic only |
| Annotated video saves and plays | open it; test reads it back frame for frame | yes (tests) |
| CSV has frame, timestamp, class, confidence, coordinates | open the CSV; schema test | yes (tests) |
| Frames with no detections don't crash | blank-frame segment in the synthetic video | yes (tests) |

The end-of-run summary prints frames processed, detections, unique track IDs,
median/longest track length, short tracks, and the share of detections that
belong to stable tracks (10+ frames).

## Design decisions to be able to explain

- **Detection and hazard logic are separate modules** so either can be replaced.
- **ByteTrack** associates detections across frames (motion prediction + box
  overlap) and also uses low-confidence detections, which helps keep tracks
  alive through partial occlusion. It does not use appearance features, so it
  is fast but can swap or lose IDs in crowds or after long occlusions.
- **`persist=True` after the first frame** keeps tracker state between frames;
  the first frame starts a fresh tracker so IDs don't leak between videos.
- **Confidence threshold 0.3** keeps more small or distant road users than the
  default would, at the cost of more flicker. Tune it against real footage.
- **`yolov8n`** (the smallest model) is the starting point for speed. A larger
  model is the first thing to try if detection quality is the bottleneck.

## Known limitations

- Track IDs can change after an object disappears or is heavily occluded, and
  low-confidence detections that flicker on and off can be split into many
  short tracks. This showed up in the synthetic test: one low-confidence
  pedestrian got a new ID every few frames while the bus and clearer
  pedestrians kept stable IDs. Later modules need to tolerate this.
- Everything is in pixels. Real-world distance and speed need calibration
  (a later milestone).
- The output uses the `mp4v` codec, which plays in QuickTime/VLC but may not
  play inside a web browser or Streamlit. We'll re-encode to H.264 when we
  build the dashboard.

## Getting footage

Use footage you have permission to process. Good starting points:

- **DashStream** (YouTube) raw dashcam clips. Check each video's description
  for reuse terms and keep a note of the license.
- **BDD100K** (large, research use): diverse driving footage; don't download
  everything for a first test.
- YouTube search with the **Creative Commons** filter, then confirm the license
  on the video page.

Start with a 1–3 minute, clear-daylight, continuous urban clip, not an
accident compilation.

## Project layout

```
RoadSense/
├── data/{sample_videos,evaluation}/
├── outputs/{annotated_videos,reports}/
├── src/detection.py
├── tests/{test_detection.py,synthetic.py}
├── requirements.txt, requirements-dev.txt, pytest.ini
└── README.md
```

Planned next: `motion_analysis.py`, `hazard_detection.py`, `risk_scoring.py`,
`visualization.py`, `app.py`.
