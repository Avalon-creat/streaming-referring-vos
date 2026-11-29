import numpy as np
import pytest

from rvos.metrics import boundary_accuracy, region_similarity


def square(top: int, left: int, side: int, size: int = 64) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    mask[top : top + side, left : left + side] = True
    return mask


def empty(size: int = 64) -> np.ndarray:
    return np.zeros((size, size), dtype=bool)


def test_identical_masks_score_one():
    mask = square(10, 10, 20)
    assert region_similarity(mask, mask) == 1.0
    assert boundary_accuracy(mask, mask) == 1.0


def test_two_empty_masks_score_one():
    assert region_similarity(empty(), empty()) == 1.0
    assert boundary_accuracy(empty(), empty()) == 1.0


def test_empty_against_non_empty_scores_zero():
    mask = square(10, 10, 20)
    assert region_similarity(empty(), mask) == 0.0
    assert region_similarity(mask, empty()) == 0.0
    assert boundary_accuracy(empty(), mask) == 0.0
    assert boundary_accuracy(mask, empty()) == 0.0


def test_region_similarity_of_shifted_squares():
    # 20x20 squares shifted by 10 columns: intersection 200, union 600.
    assert region_similarity(square(10, 10, 20), square(10, 20, 20)) == pytest.approx(1 / 3)


def test_disjoint_masks_score_zero():
    assert region_similarity(square(2, 2, 10), square(40, 40, 10)) == 0.0
    assert boundary_accuracy(square(2, 2, 10), square(40, 40, 10)) == 0.0


def test_boundary_accuracy_tolerates_a_one_pixel_shift():
    # The tolerance radius for a 64x64 image is 1 pixel.
    assert boundary_accuracy(square(10, 10, 20), square(10, 11, 20)) > 0.95
