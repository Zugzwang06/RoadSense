"""Build a synthetic smoke-test video (NOT dashcam footage).

It slides a photo that ships with Ultralytics (a bus with pedestrians) across
a plain background, then inserts blank frames, then repeats. That lets us check
that the pipeline runs end to end, that IDs persist while objects move, and
that empty frames do not crash anything, without needing real footage.

    python tests/synthetic.py                       # writes data/sample_videos/synthetic_test.mp4
"""

import sys
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 960, 540, 15


def make_synthetic_video(output_path, moving_frames=45, blank_frames=15):
    from ultralytics.utils import ASSETS

    image = cv2.imread(str(ASSETS / "bus.jpg"))
    if image is None:
        raise RuntimeError("Could not load the Ultralytics sample image.")
    scale = HEIGHT / image.shape[0]
    image = cv2.resize(image, None, fx=scale, fy=scale)
    img_h, img_w = image.shape[:2]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    background = np.full((HEIGHT, WIDTH, 3), 110, dtype=np.uint8)

    def moving_segment():
        for i in range(moving_frames):
            frame = background.copy()
            x = int(80 + 8 * i)  # drifts right, like relative motion
            frame[0:img_h, x : x + img_w] = image
            writer.write(frame)

    moving_segment()
    for _ in range(blank_frames):  # nothing to detect here
        writer.write(background)
    moving_segment()
    writer.release()
    return output_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = make_synthetic_video(root / "data/sample_videos/synthetic_test.mp4")
    print(f"Wrote {out}")
