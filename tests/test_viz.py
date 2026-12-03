"""Smoke test: the viewer draws every frame without crashing, from the very first step."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

from slam.config import SimConfig  # noqa: E402
from slam.sim import Simulation  # noqa: E402
from slam.viz import Viewer  # noqa: E402


def test_viewer_draws_from_first_frame():
    pygame.init()
    cfg = SimConfig()
    cfg.frontend.loop_mode = "oracle"
    sim = Simulation(cfg)
    viewer = Viewer(sim, pygame.Surface((1320, 720)))
    status = {"mode": "KEYS", "speed": 1, "paused": False, "message": ""}
    for k in range(400):            # step 0 (empty trails) through a few pose drops
        viewer.draw(status)
        sim.step(1.0, 0.8 if k > 200 else 0.0)
    viewer.layers = {k: False for k in viewer.layers}
    viewer.draw(status)
