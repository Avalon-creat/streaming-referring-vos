"""Match the detections of one frame against the tracks propagated to that frame.

The detector looks at the current frame only: it returns one mask per instance
it finds, with a confidence score, but no identity. The tracker carries the
instances it already knows forward from earlier frames: it returns one mask per
track, each with a persistent id. `associate` compares the two sets and reports
how they relate. Everything that keeps the set of tracks up to date (starting
tracks, noticing lost or drifting tracks, spotting duplicates) is decided from
its result.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AssociationConfig:
    """Thresholds for `associate`. The defaults are the values SAM 3 uses."""

    # A detection can start a new track only if its score is at least this high.
    new_detection_score: float = 0.7
    # A detection whose IoU with some track reaches this value belongs to that
    # track, so it is not a new object.
    detection_match_iou: float = 0.1
    # A track counts as confirmed by the detector on this frame only if some
    # detection overlaps it with at least this IoU.
    track_match_iou: float = 0.5


@dataclass(frozen=True)
class Association:
    """How the detections of one frame relate to the existing tracks."""

    # Detection index -> ids of the tracks that this detection belongs to.
    # More than one id means several tracks sit on the same object.
    matches: dict[int, list[int]]
    # Indices of detections that should start a new track.
    new_detections: list[int]
    # Ids of tracks that predict a non-empty mask no detection confirms.
    unmatched_tracks: list[int]
    # Ids of tracks whose predicted mask is empty on this frame.
    empty_tracks: list[int]


def associate(
    det_masks: torch.Tensor,
    det_scores: torch.Tensor,
    track_masks: torch.Tensor,
    track_ids: list[int],
    config: AssociationConfig = AssociationConfig(),
) -> Association:
    """Compare the detections of one frame with the propagated tracks.

    Args:
        det_masks: boolean tensor of shape (N, H, W), one mask per detection.
        det_scores: float tensor of shape (N,), detection confidence in [0, 1].
        track_masks: boolean tensor of shape (M, H, W), one mask per track,
            same H and W as `det_masks`.
        track_ids: the M track ids, in the order of `track_masks`.
        config: matching thresholds.

    Returns:
        The relation between detections and tracks. Either N or M may be zero.
    """
    iou = pairwise_iou(det_masks, track_masks)  # (N, M)

    # Which tracks each detection belongs to.
    belongs = iou >= config.detection_match_iou
    matches = {
        d: [track_ids[m] for m in torch.nonzero(row).flatten().tolist()]
        for d, row in enumerate(belongs)
        if row.any()
    }

    # A new object is a confident detection that belongs to no track.
    is_new = (det_scores >= config.new_detection_score) & ~belongs.any(dim=1)

    # A track is unmatched if it predicts something that no detection confirms.
    is_empty = ~track_masks.flatten(1).any(dim=1)
    is_confirmed = (iou >= config.track_match_iou).any(dim=0)
    is_unmatched = ~is_empty & ~is_confirmed

    return Association(
        matches=matches,
        new_detections=torch.nonzero(is_new).flatten().tolist(),
        unmatched_tracks=[track_ids[m] for m in torch.nonzero(is_unmatched).flatten().tolist()],
        empty_tracks=[track_ids[m] for m in torch.nonzero(is_empty).flatten().tolist()],
    )


def pairwise_iou(masks_a: torch.Tensor, masks_b: torch.Tensor) -> torch.Tensor:
    """Intersection over union between every mask in one set and every mask in another.

    Args:
        masks_a: boolean tensor of shape (N, H, W).
        masks_b: boolean tensor of shape (M, H, W).

    Returns:
        Float tensor of shape (N, M). Pairs whose union is empty get IoU 0.
    """
    a = masks_a.flatten(1).float()
    b = masks_b.flatten(1).float()
    intersection = a @ b.T
    union = a.sum(dim=1)[:, None] + b.sum(dim=1)[None, :] - intersection
    return intersection / union.clamp(min=1)
