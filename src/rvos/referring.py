from dataclasses import replace

import cv2
import numpy as np
from PIL import Image

from rvos.language import shrink_frame as _shrink
from rvos.streaming import FrameInstances
from rvos.visualization import draw_marks


def _marked_frame(
    frame: Image.Image, instances: FrameInstances, max_side: int, label_placement: str
) -> Image.Image:
    """A small copy of the frame with every track outlined and numbered.

    The marks are drawn after shrinking, so that the numbers stay readable.
    """
    small = _shrink(frame, max_side)
    small_masks = np.zeros((len(instances.masks), small.height, small.width), dtype=bool)
    for k, mask in enumerate(instances.masks):
        small_masks[k] = cv2.resize(
            mask.astype(np.uint8), small.size, interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    marked = draw_marks(np.asarray(small), replace(instances, masks=small_masks), label_placement)
    return Image.fromarray(marked)
