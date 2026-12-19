import numpy as np
import pytest

from whoop_check import judge, wall


def traces(left_covered, right_covered, n=100):
    """Left corner fixed at 10, right at 30, with the share of frames the face covered each one."""
    overlap = np.zeros((n, 2), dtype=bool)
    overlap[:round(left_covered * n), 0] = True
    overlap[:round(right_covered * n), 1] = True
    return {"bg_overlap": overlap,
            "background_left": np.full((n, 3), 10.0), "background_right": np.full((n, 3), 30.0)}


def test_wall_pools_both_corners_when_they_are_clear():
    corners, trace = wall(traces(0.0, 0.1))
    assert corners == ["background_left", "background_right"]
    assert np.allclose(trace, 20.0)


def test_wall_leaves_out_a_corner_the_face_covered():
    corners, trace = wall(traces(0.5, 0.0))
    assert corners == ["background_right"]
    assert np.allclose(trace, 30.0)


def test_wall_refuses_when_the_head_covers_both_corners():
    with pytest.raises(ValueError):
        wall(traces(0.2, 0.3))


def test_a_wall_beating_with_the_face_voids_the_check_even_on_a_match():
    assert judge(face_bpm=73.0, wall_bpm=75.0, whoop=73.0) == (True, False)


def test_a_clean_wall_lets_the_face_decide():
    assert judge(face_bpm=74.0, wall_bpm=120.0, whoop=73.0) == (False, True)
    assert judge(face_bpm=63.0, wall_bpm=120.0, whoop=76.0) == (False, False)
