import numpy as np
import pytest

from slam.geometry import compose, inverse, between, transform_points, wrap_angle, arc_motion
from slam.world import office_world as default_world   # geometry tests use the 12 x 8 m office layout


def test_compose_inverse_is_identity():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-np.pi, np.pi)])
        assert np.allclose(compose(a, inverse(a)), 0, atol=1e-12)


def test_between_undoes_compose():
    rng = np.random.default_rng(1)
    for _ in range(100):
        a = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-np.pi, np.pi)])
        b = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-np.pi, np.pi)])
        d = between(a, compose(a, b))
        assert np.allclose(d[:2], b[:2]) and abs(wrap_angle(d[2] - b[2])) < 1e-12


def test_transform_points_known_values():
    pts = np.array([[1.0, 0.0], [0.0, 2.0]])          # 2xN: (1,0) and (0,2)
    out = transform_points([10, 20, np.pi / 2], pts)
    assert np.allclose(out, [[10, 8], [21, 20]])


def test_arc_motion_straight_limit():
    assert np.allclose(arc_motion(1.0, 1e-12), [1, 0, 0])
    assert np.allclose(arc_motion(1.0, 1e-6), [1, 0, 1e-6], atol=1e-6)


@pytest.mark.parametrize("angle,expected", [
    (0.0, 6.0),            # right outer wall at x=12
    (np.pi, 6.0),          # left outer wall at x=0
    (np.pi / 2, 1.3),      # partition wall at y=2.6
    (-np.pi / 2, 1.3),     # bottom wall at y=0
])
def test_raycast_walls(angle, expected):
    w = default_world()
    r, hit = w.raycast([6.0, 1.3], np.array([angle]), 20.0)
    assert hit[0] and r[0] == pytest.approx(expected, abs=1e-9)


def test_raycast_circle_and_max_range():
    w = default_world()
    r, hit = w.raycast([10.3, 4.0], np.array([np.pi / 2]), 20.0)
    assert hit[0] and r[0] == pytest.approx(6.4 - 0.7 - 4.0, abs=1e-9)   # pillar bottom edge
    r, hit = w.raycast([6.0, 1.3], np.array([0.0]), 3.0)
    assert not hit[0] and r[0] == 3.0


def test_collides():
    w = default_world()
    assert w.collides([6.0, 2.6], 0.18)       # on the partition wall
    assert w.collides([10.3, 6.4], 0.18)      # inside the pillar
    assert not w.collides([6.0, 1.3], 0.18)   # middle of the corridor
