"""Contract tests for `rvos.association.associate`.

Every case is unambiguous: masks either coincide exactly or do not touch, and
scores are far from the thresholds, so the tests hold for any reasonable choice
of thresholds.
"""

import torch

from rvos.association import AssociationConfig, associate, pairwise_iou

SIZE = 32


def square(top: int, left: int, side: int = 8) -> torch.Tensor:
    mask = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    mask[top : top + side, left : left + side] = True
    return mask


def empty() -> torch.Tensor:
    return torch.zeros(SIZE, SIZE, dtype=torch.bool)


def stack(*masks: torch.Tensor) -> torch.Tensor:
    if not masks:
        return torch.zeros(0, SIZE, SIZE, dtype=torch.bool)
    return torch.stack(masks)


def test_identical_masks_are_matched():
    result = associate(
        det_masks=stack(square(2, 2)),
        det_scores=torch.tensor([0.95]),
        track_masks=stack(square(2, 2)),
        track_ids=[7],
    )
    assert result.matches == {0: [7]}
    assert result.new_detections == []
    assert result.unmatched_tracks == []
    assert result.empty_tracks == []


def test_confident_detection_away_from_all_tracks_is_new():
    result = associate(
        det_masks=stack(square(2, 2), square(20, 20)),
        det_scores=torch.tensor([0.95, 0.95]),
        track_masks=stack(square(2, 2)),
        track_ids=[7],
    )
    assert result.matches == {0: [7]}
    assert result.new_detections == [1]


def test_low_score_detection_away_from_all_tracks_is_ignored():
    result = associate(
        det_masks=stack(square(20, 20)),
        det_scores=torch.tensor([0.05]),
        track_masks=stack(square(2, 2)),
        track_ids=[7],
    )
    assert result.matches == {}
    assert result.new_detections == []


def test_track_without_any_detection_is_unmatched():
    result = associate(
        det_masks=stack(square(20, 20)),
        det_scores=torch.tensor([0.95]),
        track_masks=stack(square(2, 2)),
        track_ids=[7],
    )
    assert result.unmatched_tracks == [7]
    assert result.empty_tracks == []


def test_track_with_empty_mask_is_empty_not_unmatched():
    result = associate(
        det_masks=stack(square(2, 2)),
        det_scores=torch.tensor([0.95]),
        track_masks=stack(square(2, 2), empty()),
        track_ids=[7, 9],
    )
    assert result.matches == {0: [7]}
    assert result.empty_tracks == [9]
    assert result.unmatched_tracks == []


def test_two_tracks_on_the_same_detection_are_both_reported():
    result = associate(
        det_masks=stack(square(2, 2)),
        det_scores=torch.tensor([0.95]),
        track_masks=stack(square(2, 2), square(2, 2)),
        track_ids=[3, 5],
    )
    assert sorted(result.matches[0]) == [3, 5]
    assert result.unmatched_tracks == []


def test_without_tracks_every_confident_detection_is_new():
    result = associate(
        det_masks=stack(square(2, 2), square(20, 20)),
        det_scores=torch.tensor([0.95, 0.95]),
        track_masks=stack(),
        track_ids=[],
    )
    assert result.matches == {}
    assert sorted(result.new_detections) == [0, 1]
    assert result.unmatched_tracks == []
    assert result.empty_tracks == []


def test_without_detections_tracks_are_unmatched_or_empty():
    result = associate(
        det_masks=stack(),
        det_scores=torch.zeros(0),
        track_masks=stack(square(2, 2), empty()),
        track_ids=[7, 9],
    )
    assert result.matches == {}
    assert result.new_detections == []
    assert result.unmatched_tracks == [7]
    assert result.empty_tracks == [9]


def test_partial_overlap_follows_the_thresholds():
    # Two 8x8 squares shifted by 4 columns: IoU = 32 / 96 = 1/3.
    result = associate(
        det_masks=stack(square(2, 6)),
        det_scores=torch.tensor([0.95]),
        track_masks=stack(square(2, 2)),
        track_ids=[7],
        config=AssociationConfig(detection_match_iou=0.1, track_match_iou=0.5),
    )
    # Enough overlap for the detection to belong to the track (so it is not new) ...
    assert result.matches == {0: [7]}
    assert result.new_detections == []
    # ... but not enough for the track to count as confirmed by the detector.
    assert result.unmatched_tracks == [7]


def test_pairwise_iou_values():
    iou = pairwise_iou(stack(square(2, 2), square(20, 20)), stack(square(2, 6), empty()))
    assert iou.shape == (2, 2)
    assert torch.allclose(iou, torch.tensor([[1 / 3, 0.0], [0.0, 0.0]]))
