"""Region similarity (J) and boundary accuracy (F) for binary masks.

Both follow the DAVIS benchmark definitions, which MeViS, Ref-YouTube-VOS and
Ref-DAVIS use for evaluation.
"""

import math

import cv2
import numpy as np
from skimage.morphology import disk


def region_similarity(prediction: np.ndarray, target: np.ndarray) -> float:
    """J: intersection over union of two boolean masks.

    Two empty masks agree perfectly, so their score is 1.
    """
    union = np.logical_or(prediction, target).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(prediction, target).sum() / union)


def boundary_accuracy(
    prediction: np.ndarray, target: np.ndarray, tolerance: float = 0.008
) -> float:
    """F: F-measure between the boundaries of two boolean masks.

    A boundary pixel counts as matched if the other mask has a boundary pixel
    within a distance of `tolerance` times the image diagonal.
    """
    radius = math.ceil(tolerance * np.linalg.norm(prediction.shape))
    kernel = disk(radius).astype(np.uint8)

    pred_boundary = _mask_boundary(prediction)
    target_boundary = _mask_boundary(target)
    pred_near = cv2.dilate(pred_boundary.astype(np.uint8), kernel).astype(bool)
    target_near = cv2.dilate(target_boundary.astype(np.uint8), kernel).astype(bool)

    num_pred = pred_boundary.sum()
    num_target = target_boundary.sum()
    if num_pred == 0 and num_target == 0:
        return 1.0
    if num_pred == 0 or num_target == 0:
        return 0.0

    precision = (pred_boundary & target_near).sum() / num_pred
    recall = (target_boundary & pred_near).sum() / num_target
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels of a mask whose right, lower or lower-right neighbour differs from them."""
    mask = mask.astype(bool)
    right = np.zeros_like(mask)
    below = np.zeros_like(mask)
    diagonal = np.zeros_like(mask)
    right[:, :-1] = mask[:, 1:]
    below[:-1, :] = mask[1:, :]
    diagonal[:-1, :-1] = mask[1:, 1:]

    boundary = (mask ^ right) | (mask ^ below) | (mask ^ diagonal)
    # The last row and column have no lower or right neighbour to compare with.
    boundary[-1, :] = mask[-1, :] ^ right[-1, :]
    boundary[:, -1] = mask[:, -1] ^ below[:, -1]
    boundary[-1, -1] = False
    return boundary
