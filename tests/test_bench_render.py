"""SK: Prevod kamery COLMAP na pózu viewera v gpu/bench_render.py (bez GPU).

EN: Conversion of a COLMAP camera to a viewer pose in gpu/bench_render.py (no GPU).
"""
import pytest

from gpu.bench_render import pct, viewmat_to_pose
from gpu.render_server import pose_to_viewmat


@pytest.mark.parametrize("pose", [(0, 0, 5, 0, 0), (1.5, -2, 3, 37, -20), (-4, 1, 0.5, -120, 65), (3.6, 0, -0.2, 83.3, 13.8)])
def test_viewmat_to_pose_inverts_server_pose(pose):
    assert viewmat_to_pose(pose_to_viewmat(*pose)) == pytest.approx(pose, abs=1e-9)


def test_pct_is_nearest_rank():
    assert pct([4, 1, 3, 2], .5) == 2
    assert pct(range(1, 101), .95) == 95
