import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
from geometry import depth_errors, summarize_depth  # noqa: E402

K = np.array([[10.0, 0, 5], [0, 10, 5], [0, 0, 1]])
IDENTITY = np.eye(4)


def test_fog_hole_and_correct_depth_are_told_apart():
    points = np.array([[-1.0, 0, 4], [0, 0, 4], [1, 0, 4], [0, 1, 4]])
    depth, alpha = np.full((10, 10), 4.0), np.ones((10, 10))
    depth[5, 2] = 1.0   # prvý bod: niečo pred ním visí / first point: something floats in front of it
    alpha[5, 5] = 0.1   # druhý bod: nič sa nevykreslilo / second point: nothing was drawn
    result = summarize_depth([depth_errors(depth, alpha, points, IDENTITY, K)])
    assert result == {"fog_share": 0.25, "hole_share": 0.25, "depth_error": 0.0}


def test_points_outside_image_or_behind_camera_are_ignored():
    points = np.array([[0.0, 0, 4], [100, 0, 4], [0, 0, -4]])
    rows = depth_errors(np.full((10, 10), 4.0), np.ones((10, 10)), points, IDENTITY, K)
    assert rows.tolist() == [[1.0, 1.0]]


def test_camera_translation_changes_depth():
    viewmat = np.eye(4)
    viewmat[2, 3] = 2  # kamera posunutá o 2 dozadu / camera moved back by 2
    rows = depth_errors(np.full((10, 10), 6.0), np.ones((10, 10)), np.array([[0.0, 0, 4]]), viewmat, K)
    assert rows[0, 0] == 1


def test_view_without_points_gives_none():
    empty = depth_errors(np.ones((4, 4)), np.ones((4, 4)), np.zeros((0, 3)), IDENTITY, K)
    assert summarize_depth([empty]) == {"fog_share": None, "hole_share": None, "depth_error": None}
