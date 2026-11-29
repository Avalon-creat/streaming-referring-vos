"""Reading frames from a video file or a directory of images, and writing videos."""

import re
from collections.abc import Iterator
from pathlib import Path

import cv2
import imageio
import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def iter_frames(source: str | Path, max_frames: int | None = None) -> Iterator[Image.Image]:
    """Yield the frames of a video as RGB images, in order.

    Args:
        source: a video file, or a directory of image files sorted by name.
        max_frames: stop after this many frames.
    """
    source = Path(source)
    frames = _iter_image_dir(source) if source.is_dir() else _iter_video_file(source)
    for index, frame in enumerate(frames):
        if max_frames is not None and index >= max_frames:
            break
        yield frame


def frame_rate(source: str | Path, default: float = 24.0) -> float:
    """The frame rate of a video file, or `default` for a directory of images."""
    source = Path(source)
    if source.is_dir():
        return default
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return fps if fps > 0 else default


class VideoWriter:
    """Writes RGB frames to an H.264 video file."""

    def __init__(self, path: str | Path, fps: float):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # macro_block_size=1 keeps the frame size as given instead of padding it.
        self._writer = imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1)

    def write(self, frame: np.ndarray) -> None:
        # H.264 needs even dimensions; repeat the last row or column if one is odd.
        height, width = frame.shape[:2]
        if height % 2 or width % 2:
            frame = np.pad(frame, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")
        self._writer.append_data(frame)

    def close(self) -> None:
        self._writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def _iter_image_dir(directory: Path) -> Iterator[Image.Image]:
    paths = [p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    for path in sorted(paths, key=_natural_key):
        yield Image.open(path).convert("RGB")


def _iter_video_file(path: Path) -> Iterator[Image.Image]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            yield Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()


def _natural_key(path: Path) -> list:
    """Sort key that orders 'frame2' before 'frame10'."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]
