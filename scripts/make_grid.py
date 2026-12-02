"""
Write a grid file for episode_config_server.py --spawn-mode grid from a task config's spawn: block.

  python scripts/make_grid.py config/tasks/sorting.yaml --nx 5 --ny 5 --yaw 0 --out config/grids/sorting_5x5.yaml
  python scripts/make_grid.py config/tasks/sorting.yaml --random 25 --seed 0 --out config/grids/sorting_random25_s0.yaml
  python scripts/make_grid.py config/tasks/sorting.yaml --nx 5 --ny 5 --yaw 0 --fill-parcels 3 --seed 0 --out config/grids/sorting_5x5_fill3.yaml

Grid poses are cell centers of x_range x y_range (row-major, x outer, y inner), so grid_index = ix * ny + iy.
Poses closer than spawn.min_bin_dist to a bin are kept (random mode never spawns there) and
flagged with in_spawn_support: false; --respect-bins drops them instead. Random poses are
uniform in the ranges with the same bin exclusion as random mode.

--fill-parcels K turns every entry into a K+1 object layout: the grid pose is the probe, the next K
role=object bodies are placed uniformly in x_range x y_range, bin-clear (min_bin_dist) and at least
min_object_dist from each other and from the probe, with yaw and scale from yaw_range/scale_range.
The filler rng is seeded by (--seed, probe x/y in mm), so a probe pose gets the same layout in every
grid file that contains it, and every repeat of an entry is identical.
"""

import argparse
import math
import random
import sys
from pathlib import Path

import yaml


def load_task(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def role_objects(task: dict) -> list:
    return [o for o in task.get("objects", []) if o.get("role") == "object" and not o.get("spare")]


def bin_xy(task: dict) -> list:
    out = []
    for o in task.get("objects", []):
        pos = (o.get("pose") or {}).get("position")
        if o.get("role") == "bin" and pos:
            out.append((float(pos[0]), float(pos[1])))
    return out


def centers(lo: float, hi: float, n: int) -> list:
    step = (hi - lo) / n
    return [lo + step * (i + 0.5) for i in range(n)]


def bin_clear(x: float, y: float, bins: list, min_bin: float) -> bool:
    return all(math.hypot(x - bx, y - by) >= min_bin for bx, by in bins)


def grid_entries(spawn: dict, obj: str, bins: list, nx: int, ny: int, yaw: float,
                 respect_bins: bool) -> list:
    z = float(spawn["z"])
    min_bin = float(spawn.get("min_bin_dist", 0.0))
    entries = []
    for ix, x in enumerate(centers(*spawn["x_range"], nx)):
        for iy, y in enumerate(centers(*spawn["y_range"], ny)):
            ok = bin_clear(x, y, bins, min_bin)
            if respect_bins and not ok:
                continue
            entries.append({
                "object": obj,
                "position": [round(x, 4), round(y, 4), z],
                "yaw": yaw,
                "scale": 1.0,
                "cell": [ix, iy],
                "in_spawn_support": ok,
            })
    return entries


def fill_parcels(entries: list, spawn: dict, names: list, bins: list, k: int, seed: int,
                 max_tries: int = 20000) -> list:
    z = float(spawn["z"])
    min_bin = float(spawn.get("min_bin_dist", 0.0))
    min_obj = float(spawn.get("min_object_dist", 0.0))
    yaw_range = spawn.get("yaw_range", [0.0, 2 * math.pi])
    scale_range = spawn.get("scale_range", [1.0, 1.0])
    pose_keys = ("object", "position", "yaw", "scale")
    out = []
    for i, e in enumerate(entries):
        others = [n for n in names if n != e["object"]]
        if k > len(others):
            raise ValueError(f"--fill-parcels {k}: only {len(others)} other role=object bodies")
        px, py = e["position"][0], e["position"][1]
        rng = random.Random(f"{seed}:{round(px * 1000)}:{round(py * 1000)}")
        placed = [(px, py)]
        objects = [{key: e[key] for key in pose_keys}]
        for name in others[:k]:
            for _ in range(max_tries):
                x = rng.uniform(*spawn["x_range"])
                y = rng.uniform(*spawn["y_range"])
                if bin_clear(x, y, bins, min_bin) and all(math.hypot(x - qx, y - qy) >= min_obj for qx, qy in placed):
                    break
            else:
                raise RuntimeError(f"entry {i}: no collision-free pose for {name} after {max_tries} tries")
            placed.append((x, y))
            objects.append({
                "object": name,
                "position": [round(x, 4), round(y, 4), z],
                "yaw": round(rng.uniform(*yaw_range), 4),
                "scale": round(rng.uniform(*scale_range), 4),
            })
        rest = {key: v for key, v in e.items() if key not in pose_keys}
        out.append({"objects": objects, "probe": e["object"], **rest})
    return out


def random_entries(spawn: dict, obj: str, bins: list, k: int, seed: int, yaw) -> list:
    rng = random.Random(seed)
    z = float(spawn["z"])
    min_bin = float(spawn.get("min_bin_dist", 0.0))
    yaw_range = spawn.get("yaw_range", [0.0, 2 * math.pi])
    entries = []
    while len(entries) < k:
        x = rng.uniform(*spawn["x_range"])
        y = rng.uniform(*spawn["y_range"])
        if not bin_clear(x, y, bins, min_bin):
            continue
        entries.append({
            "object": obj,
            "position": [round(x, 4), round(y, 4), z],
            "yaw": float(yaw) if yaw is not None else round(rng.uniform(*yaw_range), 4),
            "scale": 1.0,
            "in_spawn_support": True,
        })
    return entries


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write a spawn grid file from a task config's spawn: ranges")
    ap.add_argument("task", help="Task config yaml with a spawn: block, e.g. config/tasks/sorting.yaml")
    ap.add_argument("--out", required=True, help="Output grid file (.yaml or .json)")
    ap.add_argument("--object", default=None, help="role=object name to place (default: first non-spare)")
    ap.add_argument("--nx", type=int, default=5)
    ap.add_argument("--ny", type=int, default=5)
    ap.add_argument("--yaw", type=float, default=None,
                    help="Fixed yaw in rad for every pose (grid default 0.0; random default: sampled from yaw_range)")
    ap.add_argument("--random", type=int, default=None, metavar="K",
                    help="Write K uniform random poses instead of a grid")
    ap.add_argument("--seed", type=int, default=0, help="Seed for --random and --fill-parcels")
    ap.add_argument("--fill-parcels", type=int, default=0, metavar="K",
                    help="Add K more role=object bodies per entry at seeded, collision-free, bin-clear in-spec poses")
    ap.add_argument("--respect-bins", action="store_true",
                    help="Drop grid poses closer than spawn.min_bin_dist to a bin")
    args = ap.parse_args(argv)

    task_path = Path(args.task)
    task = load_task(task_path)
    spawn = task.get("spawn")
    if not spawn or "x_range" not in spawn or "y_range" not in spawn or "z" not in spawn:
        print(f"{task_path}: needs spawn.x_range, spawn.y_range, spawn.z", file=sys.stderr)
        return 1
    objs = role_objects(task)
    names = [o["name"] for o in objs]
    obj = args.object or (names[0] if names else None)
    if obj not in names:
        print(f"{task_path}: object {obj!r} not among role=object names {names}", file=sys.stderr)
        return 1
    bins = bin_xy(task)

    if args.random is not None:
        entries = random_entries(spawn, obj, bins, args.random, args.seed, args.yaw)
        gen = {"kind": "random", "k": args.random, "seed": args.seed, "yaw": args.yaw}
    else:
        yaw = 0.0 if args.yaw is None else args.yaw
        entries = grid_entries(spawn, obj, bins, args.nx, args.ny, yaw, args.respect_bins)
        gen = {"kind": "grid", "nx": args.nx, "ny": args.ny, "yaw": yaw,
               "respect_bins": args.respect_bins}
    if not entries:
        print("no poses left", file=sys.stderr)
        return 1
    if args.fill_parcels > 0:
        try:
            entries = fill_parcels(entries, spawn, names, bins, args.fill_parcels, args.seed)
        except (ValueError, RuntimeError) as e:
            print(str(e), file=sys.stderr)
            return 1
        gen["fill_parcels"] = args.fill_parcels
        gen["fill_seed"] = args.seed

    doc = {
        "task": task_path.as_posix(),
        "generator": gen,
        "spawn": {k: spawn[k] for k in ("x_range", "y_range", "z", "min_bin_dist", "min_object_dist") if k in spawn},
        "entries": entries,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        if out.suffix == ".json":
            import json
            json.dump(doc, f, indent=1)
        else:
            yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=None)
    n_out = sum(not e["in_spawn_support"] for e in entries)
    print(f"wrote {len(entries)} poses to {out}" + (f" ({n_out} outside random-mode support)" if n_out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
