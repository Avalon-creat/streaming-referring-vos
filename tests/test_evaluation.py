"""Tests for summarising scores. None of them runs a model."""

import pytest

from rvos.evaluation import ExpressionScore, summarise


def make_score(frame_j, frame_f, num_targets=1, truth=(0,), selections=()):
    return ExpressionScore(
        video_id="video",
        expression_id="0",
        text="a sentence",
        num_targets=num_targets,
        phrase="object",
        num_frames=len(frame_j),
        j=sum(frame_j) / len(frame_j),
        f=sum(frame_f) / len(frame_f),
        upper_bound_j=1.0,
        upper_bound_f=1.0,
        upper_bound_track_ids=list(truth),
        track_ids=[0, 1],
        selections=[list(selection) for selection in selections],
        seconds=1.0,
        frame_j=list(frame_j),
        frame_f=list(frame_f),
    )


def test_scores_over_a_part_of_the_video():
    score = make_score(frame_j=[0, 0, 1, 1, 1, 1], frame_f=[0, 0, 0, 0, 1, 1])
    assert score.j_and_f_over(0, 1 / 3) == pytest.approx(0.0)
    assert score.j_and_f_over(1 / 3, 2 / 3) == pytest.approx(0.5)
    assert score.j_and_f_over(2 / 3, 1) == pytest.approx(1.0)


def test_a_part_of_a_very_short_video_is_at_least_one_frame():
    score = make_score(frame_j=[0.5, 1.0], frame_f=[0.5, 1.0])
    assert score.j_and_f_over(0, 1 / 3) == pytest.approx(0.5)


def test_an_answer_is_right_if_it_names_exactly_the_best_tracks():
    score = make_score(
        frame_j=[1.0],
        frame_f=[1.0],
        truth=(0, 1),
        selections=[(0, [1, 0]), (8, [0]), (16, [0, 1, 2]), (24, [])],
    )
    assert score.answers_right() == [True, False, False, False]


def test_summary_groups_by_number_of_targets():
    none = make_score([1.0, 1.0], [1.0, 1.0], num_targets=0, truth=(), selections=[(0, [])])
    one = make_score([0.0, 1.0], [0.0, 0.0], num_targets=1, selections=[(0, [1]), (8, [0])])
    summary = summarise([none, one])

    assert set(summary) == {"all", "no_target", "one_target"}
    assert summary["all"]["expressions"] == 2
    assert summary["all"]["J"] == pytest.approx(0.75)
    assert summary["one_target"]["J&F"] == pytest.approx(0.25)
    assert summary["one_target"]["answers_right"] == pytest.approx(0.5)
    assert summary["all"]["questions"] == 3
    assert summary["all"]["answers_right"] == pytest.approx(2 / 3, abs=1e-4)
