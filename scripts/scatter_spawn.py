"""
Collision-free scatter of rectilinear parts (FMB pegs) on the table.

Footprints come from the MuJoCo model files (box geoms), so dimensions are never
scaled: every part is placed at scale 1.0, upright in its task-config orientation
or (spawn.fallen) in one of its stable resting poses, with a random yaw. Placement is rejection sampling of oriented rectangles (SAT test)
against each other and against the static obstacles (board, fixture, bins), with
the whole rectangle inside the reachable x/y range (or the spawn.region polygon)
and clear of the spawn.keep_out convex polygons (e.g. the arm at its home pose).
"""

import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw]


def quat_rot(q, v):
    w, x, y, z = q
    p = quat_mul(quat_mul(q, [0.0, *v]), [w, -x, -y, -z])
    return p[1:]


def yaw_quat(yaw):
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _euler_quat(e, degrees):
    if degrees:
        e = [math.radians(v) for v in e]
    q = [1.0, 0.0, 0.0, 0.0]
    for angle, axis in zip(e, ([1, 0, 0], [0, 1, 0], [0, 0, 1])):
        s = math.sin(angle / 2.0)
        q = quat_mul(q, [math.cos(angle / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])
    return q


def _floats(s, default):
    return [float(v) for v in s.split()] if s else list(default)


def _box_geoms(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    comp = root.find("compiler")
    degrees = comp is None or comp.get("angle", "degree") != "radian"
    wb = root.find("worldbody")
    if wb is None:
        return []
    boxes = []
    for g in wb.iter("geom"):
        if g.get("type") != "box" or g.get("class") == "vis" or g.get("contype") == "0":
            continue
        size = _floats(g.get("size"), [0, 0, 0])
        pos = _floats(g.get("pos"), [0, 0, 0])
        if g.get("quat"):
            q = _floats(g.get("quat"), [1, 0, 0, 0])
        elif g.get("euler"):
            q = _euler_quat(_floats(g.get("euler"), [0, 0, 0]), degrees)
        else:
            q = [1.0, 0.0, 0.0, 0.0]
        n = math.sqrt(sum(c * c for c in q)) or 1.0
        boxes.append((pos, size, [c / n for c in q]))
    return boxes


def footprint(xml_path: Path, q_default):
    """Axis-aligned xy footprint of the part in its default orientation, relative
    to the body origin: (cx, cy, hx, hy, zmin). None if the model has no boxes."""
    boxes = _box_geoms(xml_path)
    if not boxes:
        return None
    xs, ys, zs = [], [], []
    for pos, size, q in boxes:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    c = quat_rot(q, [sx * size[0], sy * size[1], sz * size[2]])
                    c = [c[i] + pos[i] for i in range(3)]
                    c = quat_rot(q_default, c)
                    xs.append(c[0]); ys.append(c[1]); zs.append(c[2])
    return ((max(xs) + min(xs)) / 2.0, (max(ys) + min(ys)) / 2.0,
            (max(xs) - min(xs)) / 2.0, (max(ys) - min(ys)) / 2.0, min(zs))


class Rect:
    __slots__ = ("x", "y", "hx", "hy", "th")

    def __init__(self, x, y, hx, hy, th):
        self.x, self.y, self.hx, self.hy, self.th = x, y, hx, hy, th

    @classmethod
    def from_pose(cls, fp, x, y, yaw):
        cx, cy, hx, hy, _ = fp
        c, s = math.cos(yaw), math.sin(yaw)
        return cls(x + c * cx - s * cy, y + s * cx + c * cy, hx, hy, yaw)

    def axes(self):
        c, s = math.cos(self.th), math.sin(self.th)
        return (c, s), (-s, c)

    def corners(self):
        (ux, uy), (vx, vy) = self.axes()
        return [(self.x + a * self.hx * ux + b * self.hy * vx,
                 self.y + a * self.hx * uy + b * self.hy * vy)
                for a in (-1, 1) for b in (-1, 1)]

    def overlaps(self, other, gap):
        dx, dy = other.x - self.x, other.y - self.y
        a_u, a_v = self.axes()
        b_u, b_v = other.axes()
        for ax, ay in (a_u, a_v, b_u, b_v):
            ra = self.hx * abs(a_u[0] * ax + a_u[1] * ay) + self.hy * abs(a_v[0] * ax + a_v[1] * ay)
            rb = other.hx * abs(b_u[0] * ax + b_u[1] * ay) + other.hy * abs(b_v[0] * ax + b_v[1] * ay)
            if abs(dx * ax + dy * ay) >= ra + rb + gap:
                return False
        return True

    def inside(self, x_range, y_range):
        return all(x_range[0] <= cx <= x_range[1] and y_range[0] <= cy <= y_range[1]
                   for cx, cy in self.corners())

    def outline(self):
        c = self.corners()
        return [c[0], c[1], c[3], c[2]]

    def inside_polygon(self, poly):
        return all(point_in_polygon(cx, cy, poly) for cx, cy in self.corners() + [(self.x, self.y)])


def convex_overlap(a_pts, b_pts, gap):
    for pts in (a_pts, b_pts):
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            ax, ay = y1 - y2, x2 - x1
            norm = math.hypot(ax, ay)
            if norm == 0.0:
                continue
            ax, ay = ax / norm, ay / norm
            pa = [px * ax + py * ay for px, py in a_pts]
            pb = [px * ax + py * ay for px, py in b_pts]
            if max(pa) + gap <= min(pb) or max(pb) + gap <= min(pa):
                return False
    return True


def point_in_polygon(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def obstacle_rects(obstacles):
    """obstacles: list of (footprint, pos, quat) for the static task parts."""
    rects = []
    for fp, pos, quat in obstacles:
        if fp is None or pos is None:
            continue
        rects.append(Rect.from_pose(fp, pos[0], pos[1], yaw_of(quat)))
    return rects


def scatter(parts, obstacles, spawn, rng, tries_per_part=400, restarts=300, deadline=None):
    """parts: list of dicts with 'name' and 'fp'. Returns {name: (x, y, yaw)} or None.
    Larger parts are placed first; a failed part restarts the whole layout. Gives up when
    time.perf_counter() passes deadline (checked before every restart)."""
    region = spawn.get("region")
    keep_out = spawn.get("keep_out", [])
    if region:
        x_range = [min(p[0] for p in region), max(p[0] for p in region)]
        y_range = [min(p[1] for p in region), max(p[1] for p in region)]
    else:
        x_range = spawn["x_range"]
        y_range = spawn["y_range"]
    yaw_range = spawn.get("yaw_range", [0.0, 2.0 * math.pi])
    gap_obj = float(spawn.get("object_gap", 0.04))
    gap_obs = float(spawn.get("obstacle_gap", 0.03))
    order = sorted(parts, key=lambda p: -(p["fp"][2] * p["fp"][3]))

    for _ in range(restarts):
        if deadline is not None and time.perf_counter() > deadline:
            return None
        placed, out = [], {}
        for part in order:
            for _ in range(tries_per_part):
                x = rng.uniform(*x_range)
                y = rng.uniform(*y_range)
                yaw = rng.uniform(*yaw_range)
                r = Rect.from_pose(part["fp"], x, y, yaw)
                if not (r.inside_polygon(region) if region else r.inside(x_range, y_range)):
                    continue
                if any(r.overlaps(o, gap_obs) for o in obstacles):
                    continue
                if any(convex_overlap(r.outline(), k, gap_obs) for k in keep_out):
                    continue
                if any(r.overlaps(p, gap_obj) for p in placed):
                    continue
                placed.append(r)
                out[part["name"]] = (x, y, yaw)
                break
            else:
                break
        if len(out) == len(order):
            return out
    return None


def _quat_mat(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def _mat_quat(R):
    """(w, x, y, z), w >= 0."""
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]
    else:
        i = max(range(3), key=lambda k: R[k][k])
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i][i] - R[j][j] - R[k][k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (R[k][j] - R[j][k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j][i] + R[i][j]) / s
        q[1 + k] = (R[k][i] + R[i][k]) / s
    n = math.sqrt(sum(c * c for c in q))
    q = [c / n for c in q]
    return q if q[0] >= 0 else [-c for c in q]


def resting_poses(xml_path: Path, min_prob: float = 0.005):
    """Stable resting poses of a part, the same model as the regrasp planner (teleop-nudge
    teleop_nudge/regrasp/part.py): convex hull of the collision boxes with the volume-weighted
    centre of mass, trimesh.poses.compute_stable_poses, poses below min_prob dropped, poses that
    are equal up to the part's rotational symmetry merged. Returns a list of
    {"prob", "upright", "up", "quats"} with the upright class first, then by probability; every
    quat turns the body frame into that resting orientation (equal bodies, one per symmetry),
    any yaw about world z on top of it is free."""
    try:
        import networkx
        import numpy as np
        import scipy.spatial
        import trimesh
    except ImportError as e:
        raise ImportError("spawn.fallen needs trimesh, scipy and networkx (pip install trimesh scipy networkx)") from e
    boxes = _box_geoms(xml_path)
    if not boxes:
        return []
    c = np.array([b[0] for b in boxes], dtype=float)
    h = np.array([b[1] for b in boxes], dtype=float)
    r = np.array([_quat_mat(b[2]) for b in boxes], dtype=float)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    corners = (c[:, None, :] + np.einsum("nij,nkj->nki", r, signs[None] * h[:, None, :])).reshape(-1, 3)
    vol = np.prod(2.0 * h, axis=1)
    com = (c * vol[:, None]).sum(axis=0) / vol.sum()
    syms = [np.eye(3)]
    if np.allclose(np.abs(r), np.eye(3)[None].repeat(len(r), 0), atol=1e-6):
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        cb = 0.5 * (lo + hi)
        syms = []
        for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            for sg in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1), (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)):
                S = np.zeros((3, 3))
                for i in range(3):
                    S[i, perm[i]] = sg[i]
                if np.linalg.det(S) < 0.5:
                    continue
                c2 = (c - cb) @ S.T + cb
                h2 = np.abs(h @ S.T)
                if all(np.any(np.all(np.abs(c - ci) < 1e-4, axis=1) & np.all(np.abs(h - hi_) < 1e-4, axis=1))
                       for ci, hi_ in zip(c2, h2)):
                    syms.append(S)
    hull = trimesh.convex.convex_hull(corners)
    Ts, probs = trimesh.poses.compute_stable_poses(hull, center_mass=com, sigma=0.0, n_samples=1, threshold=0.0)
    classes = []
    ez = np.array([0.0, 0.0, 1.0])
    for T, p in zip(Ts, probs):
        if p < min_prob:
            continue
        R = np.asarray(T)[:3, :3]
        up = R[2]
        hit = next((k for k in classes if any(np.dot(S @ k["up"], up) > 0.999 for S in syms)), None)
        if hit is not None:
            hit["prob"] += float(p)
            continue
        classes.append({"prob": float(p), "up": up, "R": R,
                        "upright": any(np.dot(S @ ez, up) > 0.999 for S in syms)})
    out = []
    for k in classes:
        quats = []
        for S in syms:
            q = _mat_quat((k["R"] @ S).tolist())
            if not any(abs(sum(a * b for a, b in zip(q, o))) > 1.0 - 1e-9 for o in quats):
                quats.append(q)
        out.append({"prob": k["prob"], "upright": k["upright"], "up": [float(v) for v in k["up"]], "quats": quats})
    out.sort(key=lambda k: (not k["upright"], -k["prob"]))
    return out


def draw_fallen(rests, min_pose_prob, rng):
    """A fallen resting pose drawn by probability among the classes that are not upright and have at
    least min_pose_prob, a random symmetric copy of it: (class index, quat); None if there is none."""
    cands = [(i, k) for i, k in enumerate(rests) if not k["upright"] and k["prob"] >= min_pose_prob]
    if not cands:
        return None
    total = sum(k["prob"] for _, k in cands)
    u = rng.random() * total
    for i, k in cands:
        u -= k["prob"]
        if u <= 0.0:
            break
    return i, k["quats"][rng.randrange(len(k["quats"]))]
