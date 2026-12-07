"""Run the SLAM simulator. Every run is saved automatically to its own folder in runs/.

    python run_sim.py                          # drive with the arrow keys
    python run_sim.py --mode path              # autopilot drives two laps
    python run_sim.py --replay runs/sample     # replay a saved run exactly
    python run_sim.py --mode path --headless   # no window, just simulate and save
    python run_sim.py --mode path --headless --save runs/sample --loops oracle
"""
import argparse
import os
import sys
import time

from slam.config import SimConfig
from slam.sim import Simulation
from slam.controllers import KeyboardController, WaypointController
from slam.recorder import save_run, load_commands, new_run_dir, worth_saving
from slam import graph_metrics as gm

SPEEDS = [1, 2, 4, 8]


def parse_args():
    p = argparse.ArgumentParser(description="Pose graph SLAM simulator")
    p.add_argument("--mode", choices=["keys", "path"], default="keys")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--replay", help="a saved run folder (or its replay.json) to replay exactly")
    p.add_argument("--loops", choices=["off", "oracle", "icp"], default=None,
                   help="loop-closure mode at start (default off, or the replayed run's own mode)")
    p.add_argument("--no-noise", action="store_true")
    p.add_argument("--headless", action="store_true", help="no window, just simulate")
    p.add_argument("--seconds", type=float, default=120.0, help="headless: how long to simulate")
    p.add_argument("--save", help="save the run to this folder instead of a new one in runs/")
    p.add_argument("--no-save", action="store_true", help="don't save this run")
    p.add_argument("--screenshot", help="render one frame to this PNG at the end (works headless)")
    p.add_argument("--size", default="1320x780")
    return p.parse_args()


def make_sim(args, replay=None):
    # a replay restores the saved settings so the run comes out identical (unless --seed or --loops overrides)
    cfg = SimConfig.from_dict(replay["config"]) if replay and "config" in replay else SimConfig()
    if args.seed is not None:
        cfg.seed = args.seed
    elif replay:
        cfg.seed = replay["seed"]
    if args.loops is not None:
        cfg.frontend.loop_mode = args.loops
    sim = Simulation(cfg)
    if args.no_noise:
        sim.set_noise(False)
    return sim


class Driver:
    """Decides (v, w) each physics step: replay file, autopilot, or arrow keys."""

    def __init__(self, sim, args, replay):
        self.sim = sim
        self.replay = replay["commands"] if replay else None
        self.i = 0
        self.keys = KeyboardController(sim.cfg.robot)
        self.autopilot = None
        self.used = set()          # what actually drove this run (names its save folder)
        if args.mode == "path" and not replay:
            self.start_autopilot()

    def start_autopilot(self):
        self.autopilot = WaypointController(self.sim.cfg.route(), self.sim.cfg.robot, laps=self.sim.cfg.laps)

    @property
    def label(self):
        if self.replay is not None:
            return "REPLAY"
        return "AUTOPILOT" if self.autopilot else "KEYS"

    @property
    def run_name(self):
        """'autopilot', 'keys', 'autopilot-keys' or 'replay': what drove the run, not just what drives now."""
        return "-".join(sorted(self.used)) or self.label.lower()

    @property
    def finished(self):
        if self.replay is not None:
            return self.i >= len(self.replay)
        return self.autopilot is not None and self.autopilot.done

    def command(self, arrows=None):
        if self.replay is not None:
            self.used.add("replay")
            v, w = self.replay[self.i] if self.i < len(self.replay) else (0.0, 0.0)
            self.i += 1
            return v, w
        if self.autopilot:
            self.used.add("autopilot")
            return self.autopilot.command(self.sim.robot.pose)
        if arrows and any(arrows.values()):
            self.used.add("keys")
        return self.keys.command(self.sim.robot.pose, **(arrows or {}))


def summary(sim):
    m = sim.metrics()
    rec = sim.recorder
    stuck_s = sum(rec.stuck) * sim.cfg.dt
    max_err = max((abs(complex(*(o[:2] - t[:2]))) for o, t in zip(rec.odom, rec.true)), default=0.0)
    lines = [
        f"simulated {m['t']:.1f} s, {len(rec)} steps, seed {sim.cfg.seed}",
        f"keyframes {m['nodes']}, odometry edges {m['odom_edges']}, loop edges {m['loop_edges']} ({sim.cfg.frontend.loop_mode})",
        f"independent loops {m['independent_loops']}, spanning trees {gm.format_tree_count(m['trees_log10'])}",
        f"odometry error now {m['odom_pos_err']:.2f} m / {m['odom_head_err']:.1f} deg, worst {max_err:.2f} m",
        f"time stuck on walls {stuck_s:.1f} s",
        f"SLAM estimate: {sim.estimator.status}",
    ]
    return "\n".join(lines)


def screenshot(sim, path, size, status):
    import pygame
    from slam.viz import Viewer
    if not pygame.display.get_init():
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
    canvas = pygame.Surface((size[0] * 2, size[1] * 2))       # 2x for a crisp image
    viewer = Viewer(sim, canvas, scale=2)
    viewer.draw(status)
    pygame.image.save(canvas, path)
    print(f"screenshot -> {path}")


def run_headless(args, size):
    replay = load_commands(args.replay) if args.replay else None
    sim = make_sim(args, replay)
    driver = Driver(sim, args, replay)
    if args.mode == "keys" and not replay:
        print("headless keys mode has nobody pressing keys; use --mode path or --replay", file=sys.stderr)
    steps = int(round(args.seconds / sim.cfg.dt)) if not replay else len(replay["commands"])
    t0 = time.time()
    for _ in range(steps):
        if driver.finished:
            break
        sim.step(*driver.command())
    print(summary(sim))
    print(f"(ran in {time.time() - t0:.1f} s wall time)")
    status = {"mode": driver.label, "speed": 1, "paused": False, "message": ""}
    if not args.no_save:
        folder = save_run(sim, args.save or new_run_dir(mode=driver.run_name), driver.run_name)
        screenshot(sim, os.path.join(folder, "final.png"), size, status)
        print(f"saved run -> {folder}")
    if args.screenshot:
        screenshot(sim, args.screenshot, size, status)


def run_gui(args, size):
    import pygame
    from slam.viz import Viewer, LAYERS
    from slam.hidpi_window import Window
    pygame.init()
    window = Window("Pose graph SLAM sim", size)          # full Retina resolution on Macs
    replay = load_commands(args.replay) if args.replay else None
    sim = make_sim(args, replay)
    driver = Driver(sim, args, replay)
    viewer = Viewer(sim, window.screen, scale=window.scale)
    clock = pygame.time.Clock()
    speed_i, paused, message = 0, False, ""
    sim_debt = 0.0
    running = True
    state = {"dir": None, "save_arg_used": False}

    def autosave(why):
        """Save the current run to its folder (same folder every time for this run)."""
        if args.no_save or not worth_saving(sim):
            return None
        if state["dir"] is None:
            if args.save and not state["save_arg_used"]:
                state["dir"], state["save_arg_used"] = args.save, True
            else:
                state["dir"] = new_run_dir(mode=driver.run_name)
        folder = save_run(sim, state["dir"], driver.run_name)
        pygame.image.save(window.screen, os.path.join(folder, "final.png"))
        print(f"saved run ({why}) -> {folder}")
        return folder

    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_SPACE:
                    paused = not paused
                elif k == pygame.K_p and driver.replay is None:
                    if driver.autopilot:
                        driver.autopilot, message = None, "autopilot off"
                    else:
                        driver.start_autopilot()
                        message = "autopilot on"
                elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed_i = min(speed_i + 1, len(SPEEDS) - 1)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed_i = max(speed_i - 1, 0)
                elif pygame.K_1 <= k < pygame.K_1 + len(LAYERS):
                    name = LAYERS[k - pygame.K_1][0]
                    viewer.layers[name] = not viewer.layers[name]
                elif k == pygame.K_n:
                    sim.set_noise(not sim.cfg.odom.noise)
                    message = f"noise {'on' if sim.cfg.odom.noise else 'off'}"
                elif k == pygame.K_l:
                    sim.cycle_loop_mode()
                elif k == pygame.K_o:
                    sim.estimator.run()
                    message = f"optimizer: {sim.estimator.status}"
                elif k == pygame.K_r:
                    saved = autosave("reset")                  # keep the run we're leaving
                    state["dir"] = None
                    sim = make_sim(args, replay)
                    driver = Driver(sim, args, replay)
                    viewer.set_sim(sim)
                    message = f"saved {saved}, reset (same seed)" if saved else "reset (same seed)"
                elif k == pygame.K_s:
                    saved = autosave("S key")
                    message = f"saved {saved}" if saved else "nothing to save yet"

        pressed = pygame.key.get_pressed()
        arrows = {"up": pressed[pygame.K_UP], "down": pressed[pygame.K_DOWN],
                  "left": pressed[pygame.K_LEFT], "right": pressed[pygame.K_RIGHT]}
        if driver.autopilot and any(arrows.values()):
            driver.autopilot, message = None, "autopilot off (arrow key pressed)"

        # run as many physics steps as real time has passed (times the speed setting),
        # so the robot moves at true speed even if drawing can't keep up with 60 fps
        elapsed = min(clock.tick(60) / 1000.0, 0.1)
        if not paused:
            sim_debt += elapsed * SPEEDS[speed_i]
            while sim_debt >= sim.cfg.dt:
                sim_debt -= sim.cfg.dt
                if driver.finished:
                    paused, message = True, ("replay finished" if driver.replay is not None else "route finished")
                    break
                sim.step(*driver.command(arrows))
        else:
            sim_debt = 0.0

        viewer.draw({"mode": driver.label, "speed": SPEEDS[speed_i], "paused": paused, "message": message})
        window.present()
    autosave("window closed")                                  # every run is saved without pressing anything
    window.close()
    pygame.quit()


def main():
    args = parse_args()
    size = tuple(int(v) for v in args.size.lower().split("x"))
    if args.headless:
        run_headless(args, size)
    else:
        run_gui(args, size)


if __name__ == "__main__":
    main()
