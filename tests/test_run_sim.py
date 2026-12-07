"""Saved run folders are named after what actually drove the run."""
from types import SimpleNamespace

from run_sim import Driver
from slam.config import SimConfig
from slam.sim import Simulation


def test_run_name_follows_what_drove():
    sim = Simulation(SimConfig())
    d = Driver(sim, SimpleNamespace(mode="path"), None)
    for _ in range(10):
        sim.step(*d.command())
    assert d.run_name == "autopilot"
    d.autopilot = None                                   # an arrow key turns the autopilot off
    assert d.run_name == "autopilot"                     # still named after what drove so far
    sim.step(*d.command({"up": True, "down": False, "left": False, "right": False}))
    assert d.run_name == "autopilot-keys"


def test_idle_keys_do_not_count():
    sim = Simulation(SimConfig())
    d = Driver(sim, SimpleNamespace(mode="keys"), None)
    sim.step(*d.command({"up": False, "down": False, "left": False, "right": False}))
    assert d.run_name == "keys"                          # falls back to the current driver


def test_replay_keeps_the_saved_loop_mode(tmp_path):
    """--replay without --loops reproduces the run's own loop closures exactly."""
    import numpy as np
    from run_sim import make_sim
    from slam.controllers import WaypointController
    from slam.recorder import load_commands, save_run

    cfg = SimConfig()
    cfg.frontend.loop_mode = "oracle"
    sim = Simulation(cfg)
    auto = WaypointController(cfg.route(), cfg.robot, laps=2)
    while not auto.done:
        sim.step(*auto.command(sim.robot.pose))
    folder = save_run(sim, str(tmp_path / "run"), "autopilot")

    replay = load_commands(folder)
    args = SimpleNamespace(seed=None, loops=None, no_noise=False)
    again = make_sim(args, replay)
    for v, w in replay["commands"]:
        again.step(v, w)
    loops = [(e.i, e.j) for e in sim.graph.edges if e.kind != "odom"]
    assert len(loops) > 0
    assert [(e.i, e.j) for e in again.graph.edges if e.kind != "odom"] == loops
    assert np.allclose([e.z for e in again.graph.edges], [e.z for e in sim.graph.edges])
