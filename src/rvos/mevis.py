"""Access to one split of the MeViS dataset.

Expected layout of the split directory (as produced by
`scripts/download_mevis.sh`):

    JPEGImages/<video_id>/<frame>.jpg
    meta_expressions_v2.json
    mask_dict.json
"""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_utils


@dataclass(frozen=True)
class Expression:
    """One referring sentence of a video, with the objects it refers to."""

    video_id: str
    expression_id: str
    text: str
    # Ids of the referred objects within the video. Empty if the sentence
    # refers to nothing in the video.
    object_ids: tuple[int, ...]
    # Key of each referred object's masks in `mask_dict.json`.
    annotation_ids: tuple[int, ...]


class MevisSplit:
    """Videos, referring expressions and ground-truth masks of a MeViS split."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        with open(self.root / "meta_expressions_v2.json") as f:
            self._videos = json.load(f)["videos"]

    @cached_property
    def _mask_dict(self) -> dict:
        with open(self.root / "mask_dict.json") as f:
            return json.load(f)

    def video_ids(self) -> list[str]:
        return sorted(self._videos)

    def frames_dir(self, video_id: str) -> Path:
        return self.root / "JPEGImages" / video_id

    def num_frames(self, video_id: str) -> int:
        return len(self._videos[video_id]["frames"])

    def expressions(self, video_id: str) -> list[Expression]:
        return [
            Expression(
                video_id=video_id,
                expression_id=expression_id,
                text=entry["exp"],
                object_ids=tuple(entry["obj_id"]),
                annotation_ids=tuple(entry["anno_id"]),
            )
            for expression_id, entry in self._videos[video_id]["expressions"].items()
        ]

    def object_masks(self, expression: Expression) -> dict[int, list[np.ndarray]]:
        """Per-frame boolean masks of each object the expression refers to."""
        return {
            object_id: self._decode(annotation_id)
            for object_id, annotation_id in zip(expression.object_ids, expression.annotation_ids)
        }

    def target_masks(self, expression: Expression) -> list[np.ndarray]:
        """Per-frame ground truth of the expression: the union of its objects' masks."""
        per_object = list(self.object_masks(expression).values())
        if not per_object:
            height, width = self._frame_size(expression.video_id)
            empty = np.zeros((height, width), dtype=bool)
            return [empty] * self.num_frames(expression.video_id)
        return [np.logical_or.reduce(frame_masks) for frame_masks in zip(*per_object)]

    def _decode(self, annotation_id: int) -> list[np.ndarray]:
        """Decode one object's run-length encoded masks, one per frame."""
        encoded = self._mask_dict[str(annotation_id)]
        size = next(rle["size"] for rle in encoded if rle is not None)
        return [
            mask_utils.decode(rle).astype(bool) if rle is not None else np.zeros(size, dtype=bool)
            for rle in encoded
        ]

    def _frame_size(self, video_id: str) -> tuple[int, int]:
        """(height, width) of the video, read from any of its annotations."""
        for entry in self._videos[video_id]["expressions"].values():
            for annotation_id in entry["anno_id"]:
                for rle in self._mask_dict[str(annotation_id)]:
                    if rle is not None:
                        return tuple(rle["size"])
        raise ValueError(f"no annotated object in video {video_id}")
