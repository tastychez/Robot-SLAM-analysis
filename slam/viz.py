"""Everything pygame draws: one white room view, in the plain style of the MathWorks SLAM Tech Talk.

In the same room: the real robot (green), where odometry thinks it is (gray), the pose graph
the robot builds (small pose circles, pink odometry "springs", blue loop closures) and each
pose's lidar scan as gray dots drawn where the robot believes it took it.
The simulation itself never imports this file.
"""
import math
import os
import numpy as np
import pygame
import pygame.freetype as ft
import pygame.gfxdraw as gfx

from .geometry import transform_points
from . import information

# ---------- palette (light) ----------
WHITE = (255, 255, 255)
INK = (28, 28, 32)
MUTED = (108, 112, 120)
FAINT = (168, 171, 178)
RULE = (228, 230, 234)
GREEN = (102, 194, 84)
GRAY = (190, 190, 190)
BLUE = (59, 130, 246)
SPRING = (204, 126, 158)
LOOP = (37, 99, 235)
RED = (226, 64, 72)
AMBER = (214, 120, 10)
STUCK_BG = (254, 228, 228)
STUCK_FG = (185, 28, 28)

NODE = (214, 214, 218)
SCAN_DOT = (150, 152, 160)

LAYERS = [("true", "Real robot", GREEN), ("odom", "Odometry estimate + its pose graph + scan points", GRAY),
          ("est", "SLAM estimate", BLUE), ("lidar", "Lidar flash", RED), ("trails", "Trails", FAINT),
          ("graph", "Pose graph at the real poses", SPRING)]
ODOM_EDGE = (178, 178, 182)        # the odometry pose graph is drawn in gray, under the real one
ODOM_LOOP = (150, 178, 236)
SCAN_FLASH_S = 0.8     # how long a lidar scan stays visible after it fires
# At start: real robot, lidar and the pose graph at the real poses. The odometry estimate, its pose
# graph and its scan points are still computed and saved; press 2 to show them.
LAYERS_OFF_AT_START = {"odom", "trails"}


def mix(a, b, t):
    """Blend color a toward color b by t (0..1)."""
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


# ---------- fonts ----------
_MAC = "/System/Library/Fonts/"


def _load_font(candidates, sysnames, bold=False):
    for path, index in candidates:
        if os.path.exists(path):
            try:
                f = ft.Font(path, 12, font_index=index)
                f.origin = True
                return f
            except Exception:
                pass
    f = ft.SysFont(sysnames, 12, bold=bold)
    f.origin = True
    return f


class Fonts:
    def __init__(self):
        ft.init()
        avenir = _MAC + "Avenir Next.ttc"   # face 7 regular, 5 medium, 2 demibold
        self.regular = _load_font([(avenir, 7)], "segoeui,helveticaneue,arial")
        self.medium = _load_font([(avenir, 5)], "segoeui,helveticaneue,arial")
        self.bold = _load_font([(avenir, 2)], "segoeuisemibold,segoeui,helveticaneue,arial", bold=True)


# ---------- antialiased primitives ----------
def aa_circle(surf, color, center, r):
    x, y, r = int(round(center[0])), int(round(center[1])), max(1, int(round(r)))
    gfx.filled_circle(surf, x, y, r, color)
    gfx.aacircle(surf, x, y, r, color)


def aa_ring(surf, color, center, r, width):
    x, y = round(center[0]), round(center[1])
    pygame.draw.circle(surf, color, (x, y), round(r), max(1, round(width)))
    gfx.aacircle(surf, x, y, round(r), color)
    if r - width > 1:
        gfx.aacircle(surf, x, y, round(r - width + 1), color)


def aa_poly(surf, color, pts):
    pts = [(round(p[0]), round(p[1])) for p in pts]
    gfx.filled_polygon(surf, pts, color)
    gfx.aapolygon(surf, pts, color)


def thick_line(surf, color, p1, p2, width):
    (x1, y1), (x2, y2) = p1, p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return
    if width <= 1.2:
        pygame.draw.aaline(surf, color, p1, p2)
        return
    nx, ny = -dy / L * width / 2, dx / L * width / 2
    aa_poly(surf, color, [(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])
    aa_circle(surf, color, p1, width / 2)
    aa_circle(surf, color, p2, width / 2)


class Panel:
    """One drawing area that maps world meters onto a rectangle of the screen."""

    def __init__(self, rect, world, scale):
        self.rect = rect
        self.world = world
        self.scale = scale
        self.ox = rect.x + (rect.w - world.width * scale) / 2
        self.oy = rect.y + (rect.h - world.height * scale) / 2

    def px(self, x, y):
        return (self.ox + x * self.scale, self.oy + (self.world.height - y) * self.scale)

    def pts(self, P):
        """2xN world points -> (N, 2) screen points."""
        return np.column_stack([self.ox + P[0] * self.scale, self.oy + (self.world.height - P[1]) * self.scale])


class Viewer:
    def __init__(self, sim, screen, scale=1.0):
        self.screen = screen
        self.s = float(scale)
        self.layers = {k: k not in LAYERS_OFF_AT_START for k, _, _ in LAYERS}
        self.fonts = Fonts()
        self._text_cache = {}
        self.set_sim(sim)

    def u(self, v):
        return v * self.s

    # ---------- setup ----------
    def set_sim(self, sim):
        self.sim = sim
        W, H = self.screen.get_size()
        u = self.u
        gap, top, info_h = u(24), u(52), u(104)
        pw, ph = W - 2 * gap, H - top - info_h
        world = sim.world
        margin = 0.8   # meters around the room, so a drifting estimate stays visible
        scale = min(pw / (world.width + 2 * margin), ph / (world.height + 2 * margin))
        self.view = Panel(pygame.Rect(round(gap), round(top), round(pw), round(ph)), world, scale)
        self.info_y = top + ph
        self.static = self._render_static()
        self.bg, self.bg_key = self.static, None
        self._cert, self._cert_key = None, None

    # ---------- text ----------
    def text(self, s, x, y, size=14, color=INK, face="regular", align="left", surf=None):
        """Draw text with its baseline at y. Returns the text width.

        Rendered text is cached, because rendering fonts every frame was most of the frame time.
        """
        img, rect = self._text_img(s, size, color, face)
        w = rect.width
        if align == "right":
            x -= w
        elif align == "center":
            x -= w / 2
        (surf or self.screen).blit(img, (round(x + rect.x), round(y - rect.y)))
        return w

    def _text_img(self, s, size, color, face):
        key = (s, size, color, face)
        hit = self._text_cache.get(key)
        if hit is None:
            if len(self._text_cache) > 800:
                self._text_cache.clear()
            hit = getattr(self.fonts, face).render(s, color, size=self.u(size))
            self._text_cache[key] = hit
        return hit

    # ---------- static parts ----------
    def _render_static(self):
        surf = pygame.Surface(self.screen.get_size())
        surf.fill(WHITE)
        world, P, u = self.sim.world, self.view, self.u
        wall = u(3)
        for x1, y1, x2, y2 in world.segments:
            thick_line(surf, INK, P.px(x1, y1), P.px(x2, y2), wall)
        for cx, cy, r in world.circles:
            aa_ring(surf, INK, P.px(cx, cy), r * P.scale + wall / 2, wall)
        pygame.draw.line(surf, RULE, (u(24), self.info_y), (surf.get_width() - u(24), self.info_y), max(1, int(self.s)))
        # 1 m scale bar just under the room's bottom-left corner
        bx, by = P.px(0, 0)[0], P.px(0, 0)[1] + u(22)
        pygame.draw.line(surf, FAINT, (bx, by), (bx + P.scale, by), max(1, round(u(2))))
        self.text("1 m", bx + P.scale + u(6), by + u(4), 11, FAINT, "regular", surf=surf)
        return surf

    # ---------- robots ----------
    def _robot(self, panel, pose, fill, r_scale=1.0):
        c = panel.px(pose[0], pose[1])
        r = max(self.u(10), self.sim.cfg.robot.radius * panel.scale) * r_scale
        aa_circle(self.screen, INK, c, r)
        aa_circle(self.screen, fill, c, r - max(1.5, self.u(1.6)))
        tip = (c[0] + r * math.cos(pose[2]), c[1] - r * math.sin(pose[2]))
        thick_line(self.screen, INK, c, tip, max(1.5, self.u(2)))

    # ---------- left panel ----------
    def _trail(self, panel, poses, color):
        if len(poses) < 2:
            return
        P = np.asarray(poses)[::3, :2]
        if len(P) < 2:
            P = np.asarray(poses)[[0, -1], :2]
        pts = [tuple(p) for p in panel.pts(P.T)]
        pygame.draw.aalines(self.screen, color, False, pts)

    def _lidar_flash(self):
        sim = self.sim
        age = sim.t - getattr(sim, "scan_time", -1e9)
        if age > SCAN_FLASH_S or sim.scan.points.shape[1] == 0:
            return
        fade = age / SCAN_FLASH_S                      # 0 = just fired, 1 = gone
        P = self.view
        hits = P.pts(transform_points(sim.scan_pose, sim.scan.points))
        origin = P.px(*sim.scan_pose[:2])
        ray = mix(RED, WHITE, 0.8 + 0.2 * fade)
        for h in hits:
            pygame.draw.aaline(self.screen, ray, origin, h)
        if fade < 0.6:                 # hit dots stay red-ish, then vanish (fading to white looked like holes in the walls)
            dot = mix(RED, WHITE, 0.15 + 0.6 * fade)
            for h in hits:
                aa_circle(self.screen, dot, h, self.u(2))

    # ---------- pose graph and the robot's map ----------
    def _background(self):
        """Room + every pose's scan dots at its odometry pose, baked into one image that only changes
        when the graph does."""
        g = self.sim.graph
        want = g.version if self.layers["odom"] else None     # scan points go with the odometry layer
        if self.bg_key != want:
            if want is None:
                self.bg = self.static
            else:
                bg = self.static.copy()
                bg.set_clip(self.view.rect)
                r = max(1, round(self.u(1.2)))
                for node in g.nodes:
                    if node.scan is None or node.scan.shape[1] == 0:
                        continue
                    for x, y in self.view.pts(transform_points(node.odom_pose, node.scan)).astype(int):
                        gfx.filled_circle(bg, int(x), int(y), r, (*SCAN_DOT, 140))
                bg.set_clip(None)
                self.bg = bg
            self.bg_key = want
        return self.bg

    def _graph(self, which, edge_color, loop_color, dot_color, edge_w=1.6, loop_w=1.4):
        """Draw the pose graph with every node at its real ("true"), odometry ("odom") or SLAM ("est") pose.

        Same nodes and edges each time, only the positions change. At the real poses the loop closures
        line up, at the odometry poses they stretch across the drift.
        """
        g, V = self.sim.graph, self.view
        if not g.nodes:
            return
        if which == "true":
            if any(n.true_pose is None for n in g.nodes):
                return
            P = np.array([n.true_pose for n in g.nodes])
        elif which == "odom":
            P = np.array([n.odom_pose for n in g.nodes])
        else:
            P = g.poses()
        Q = V.pts(P[:, :2].T)
        for e in g.edges:                   # loop closures first and thin, so the path reads on top of them
            if e.kind != "odom":
                thick_line(self.screen, loop_color, Q[e.i], Q[e.j], self.u(loop_w))
        for e in g.edges:
            if e.kind == "odom":
                thick_line(self.screen, edge_color, Q[e.i], Q[e.j], self.u(edge_w))
        for q in Q:
            aa_circle(self.screen, WHITE, q, self.u(4.5))
            aa_circle(self.screen, dot_color, q, self.u(3.2))

    def _estimate_dots(self):
        """Where SLAM thinks each pose is: a small blue dot. Sitting on the pink dot = SLAM got it right."""
        g = self.sim.graph
        if not g.nodes:
            return
        for q in self.view.pts(g.poses()[:, :2].T):
            aa_circle(self.screen, WHITE, q, self.u(3.3))
            aa_circle(self.screen, BLUE, q, self.u(2.3))

    def _estimate_ring(self, pose):
        """The SLAM estimate of the robot as a blue ring, drawn over the green robot so both stay visible."""
        c = self.view.px(pose[0], pose[1])
        r = max(self.u(10), self.sim.cfg.robot.radius * self.view.scale) * 1.45
        aa_ring(self.screen, BLUE, c, r, max(2, self.u(2.4)))

    # ---------- frame ----------
    def draw(self, status):
        sim, scr, V = self.sim, self.screen, self.view
        scr.blit(self._background(), (0, 0))
        m = sim.metrics()

        scr.set_clip(V.rect)
        if self.layers["trails"]:
            self._trail(V, sim.recorder.true, mix(GREEN, WHITE, 0.35))
            self._trail(V, sim.recorder.odom, mix(GRAY, WHITE, 0.1))
        if self.layers["odom"]:          # key 2: the graph the robot thinks it made (gray), under the rest
            self._graph("odom", ODOM_EDGE, ODOM_LOOP, ODOM_EDGE, 1.3)
        if self.layers["graph"]:         # key 6: the same graph at the real poses
            self._graph("true", SPRING, LOOP, SPRING)
        if self.layers["est"] and getattr(sim.estimator, "available", False):
            self._estimate_dots()        # key 3: SLAM's estimate of every pose (once the optimizer has run)
        if self.layers["lidar"]:
            self._lidar_flash()
        if self.layers["odom"]:
            self._robot(V, m["odom"], GRAY)
            self._offscreen_marker(m["odom"], GRAY, m["odom_pos_err"])
        if self.layers["true"]:
            self._robot(V, m["true"], GREEN)
        if self.layers["est"] and m["est"] is not None:
            self._estimate_ring(m["est"])
        if m["stuck"]:
            self._stuck_banner()
        scr.set_clip(None)

        self._header(m, status)
        self._info(m, status)

    def _offscreen_marker(self, pose, color, err):
        """If a robot has drifted out of view, point at it from the edge of the view."""
        V, u = self.view, self.u
        x, y = V.px(pose[0], pose[1])
        pad = u(26)
        inner = V.rect.inflate(-2 * pad, -2 * pad)
        if V.rect.inflate(-u(4), -u(4)).collidepoint(x, y):     # still (mostly) on screen
            return
        cx, cy = V.rect.center
        dx, dy = x - cx, y - cy
        t = min((inner.w / 2) / abs(dx) if dx else 1e9, (inner.h / 2) / abs(dy) if dy else 1e9)
        mx, my = cx + dx * t, cy + dy * t
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        size = u(11)
        tip = (mx + ux * size, my + uy * size)
        back = (mx - ux * size * 0.6, my - uy * size * 0.6)
        side = (-uy * size * 0.75, ux * size * 0.75)
        aa_poly(self.screen, MUTED, [tip, (back[0] + side[0], back[1] + side[1]), (back[0] - side[0], back[1] - side[1])])
        label = f"odometry estimate {err:.1f} m away"
        w = self.fonts.medium.get_rect(label, size=u(12)).width
        # label sits beside the arrow, on the side facing the middle of the view, above it
        lx = mx - w - u(18) if ux > 0.3 else (mx + u(18) if ux < -0.3 else mx - w / 2)
        ly = my - u(18) if uy > -0.3 else my + u(30)
        box = pygame.Rect(round(lx - u(8)), round(ly - u(15)), round(w + u(16)), round(u(22)))
        pygame.draw.rect(self.screen, WHITE, box, border_radius=round(u(11)))
        pygame.draw.rect(self.screen, RULE, box, max(1, int(self.s)), border_radius=round(u(11)))
        self.text(label, lx, ly, 12, MUTED, "medium")

    def _stuck_banner(self):
        u, P = self.u, self.view
        msg = "Stuck on a wall. Wheels still turning, odometry still counting."
        w = self.fonts.medium.get_rect(msg, size=u(13)).width + u(24)
        rect = pygame.Rect(round(P.rect.centerx - w / 2), round(P.rect.y + u(6)), round(w), round(u(30)))
        pygame.draw.rect(self.screen, STUCK_BG, rect, border_radius=round(u(15)))
        self.text(msg, rect.centerx, rect.y + u(20), 13, STUCK_FG, "medium", "center")

    def _header(self, m, st):
        u, W = self.u, self.screen.get_width()
        self.text("SLAM using pose graph optimization", u(24), u(36), 20, INK, "bold")
        parts = [st["mode"].capitalize(), f"{st['speed']}x speed", f"{m['t']:.1f} s"]
        if not self.sim.cfg.odom.noise:
            parts.append("noise off")
        x = W - u(24)
        if st["paused"]:
            x -= self.text("PAUSED", x, u(36), 14, AMBER, "bold", "right") + u(14)
        self.text("   ".join(parts), x, u(36), 14, MUTED, "regular", "right")

    def _info(self, m, st):
        u, W, L = self.u, self.screen.get_width(), self.layers
        y0 = self.info_y
        x = u(24)
        # graph numbers show with the pose graph (key 6), drift with the odometry estimate (key 2)
        tiles = []
        if L["graph"]:
            tiles += [("Poses", f"{m['nodes']}", u(78)), ("Loop closures", f"{m['loop_edges']}", u(118)),
                      ("Spanning trees", None, u(172))]
            cert = self._certainty()
            if cert is not None:   # gain over odometry only: the real certainty and what spanning trees predict
                tiles += [("Certainty gained", f"+{max(0.0, cert[0]):.1f}", u(132)),
                          ("Tree prediction", f"+{max(0.0, cert[1]):.1f}", u(124))]
        if L["odom"]:
            tiles.append(("Odometry drift", f"{m['odom_pos_err']:.2f} m", u(124)))
        if tiles:
            for label, value, w in tiles:
                self.text(label, x, y0 + u(28), 12.5, MUTED)
                if value is None:
                    self._tree_count(x, y0 + u(58), m["trees_log10"])
                else:
                    self.text(value, x, y0 + u(58), 22, INK, "medium")
                x += w
            x += u(30)

        # legend of what's on screen: wraps into rows, and the rows are centered in the strip
        legend = [("circle", GREEN, "Real robot"),
                  ("ring", BLUE, "SLAM estimate" + ("" if m["est"] is not None else " (after 1st loop closure)")),
                  ("ray", RED, self._lidar_label())]
        if L["graph"]:
            legend += [("node", SPRING, "Pose graph (real poses)"), ("line", LOOP, "Loop closure")]
        if L["est"] and m["est"] is not None:
            legend.append(("dot", BLUE, "SLAM estimate of each pose"))
        if L["odom"]:
            legend += [("circle", GRAY, "Odometry estimate"), ("node", ODOM_EDGE, "Pose graph (odometry)"),
                       ("dots", SCAN_DOT, "Lidar points")]
        rows, lx = [[]], x
        for item in legend:
            w = u(42) + self._text_img(item[2], 12.5, MUTED, "regular")[1].width
            if lx + w - u(18) > W - u(24) and rows[-1]:
                rows.append([])
                lx = x
            rows[-1].append(item)
            lx += w
        step = u(24) if len(rows) <= 2 else u(21)
        ly0 = y0 + u(46) - (len(rows) - 1) * step / 2
        placed = [(item, r) for r, row in enumerate(rows) for item in row]
        lx, last_row = x, 0
        for (kind, color, label), r in placed:
            if r != last_row:
                lx, last_row = x, r
            ly = ly0 + r * step
            mid = (lx + u(7), ly - u(4))
            if kind == "circle":
                aa_circle(self.screen, INK, mid, u(6.5))
                aa_circle(self.screen, color, mid, u(5))
            elif kind == "ring":
                aa_ring(self.screen, color, mid, u(6.5), max(2, u(2.2)))
            elif kind == "dot":
                aa_circle(self.screen, SPRING, mid, u(3.4))
                aa_circle(self.screen, color, mid, u(2.3))
            elif kind == "ray":
                for ang in (-0.6, 0.0, 0.6):
                    tip = (lx + u(14) * math.cos(ang), ly - u(4) - u(14) * math.sin(ang))
                    pygame.draw.aaline(self.screen, mix(color, WHITE, 0.45), (lx, ly - u(4)), tip)
                    aa_circle(self.screen, color, tip, u(1.8))
            elif kind == "node":
                thick_line(self.screen, color, (lx, ly - u(4)), (lx + u(14), ly - u(4)), u(1.6))
                aa_circle(self.screen, color, mid, u(3.2))
            elif kind == "line":
                thick_line(self.screen, color, (lx, ly - u(4)), (lx + u(14), ly - u(4)), u(2.2))
            else:
                for dx in (1, 6, 11):
                    aa_circle(self.screen, color, (lx + u(dx), ly - u(4) + u(dx % 3)), u(1.4))
            lx += u(24) + self.text(label, lx + u(22), ly, 12.5, MUTED) + u(18)

        # keys and the latest event
        keys = ("Arrows move    P autopilot    Space pause    + − speed    2 odometry estimate + its pose graph    "
                "6 pose graph    L loop closures    R reset    S save")
        self.text(keys, u(24), self.screen.get_height() - u(11), 12, FAINT)
        msgs = list(self.sim.events) + ([st["message"]] if st.get("message") else [])
        if msgs:
            self.text(msgs[-1], W - u(24), self.screen.get_height() - u(11), 12, MUTED, "regular", "right")

    def _certainty(self):
        """(gain in log det I, gain in 2 tau_p + tau_theta) over odometry only, at the true poses.

        log det I is how certain the map can be (slam/information.py). With odometry only the graph is a
        path, a tree, so its log det I equals its spanning tree bound exactly, and both gains start at 0.
        Recomputed only when the graph changes.
        """
        g = self.sim.graph
        if self._cert_key != g.version:
            self._cert_key, self._cert = g.version, None
            if len(g.nodes) >= 2 and all(n.true_pose is not None for n in g.nodes):
                try:
                    poses = information.true_poses(g)
                    odom = [e for e in g.edges if e.kind == "odom"]
                    base = information.safe_logdet(
                        information.information_matrix(poses, [(e.i, e.j) for e in odom], [e.info for e in odom]))
                    self._cert = (information.logdet_information(g) - base, information.tree_bound(g) - base)
                except (ValueError, np.linalg.LinAlgError):
                    self._cert = None
        return self._cert

    def _lidar_label(self):
        deg = round(math.degrees(self.sim.cfg.lidar.fov))
        return "Lidar scan (360°)" if deg >= 360 else f"Lidar scan ({deg}° front)"

    def _tree_count(self, x, y, log10_count):
        if log10_count == -math.inf:
            self.text("0", x, y, 22, INK, "medium")
            return
        if log10_count < 7:
            self.text(f"{round(10 ** log10_count):,}", x, y, 22, INK, "medium")
            return
        exp = math.floor(log10_count)
        x += self.text(f"{10 ** (log10_count - exp):.2f} × 10", x, y, 22, INK, "medium")
        self.text(f"{exp}", x + self.u(2), y - self.u(11), 13, INK, "medium")
