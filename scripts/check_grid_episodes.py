"""
Check recorded episodes against the grid file they were served from.

  python scripts/check_grid_episodes.py logs/ config/grids/sorting_2x2.yaml [--served-log served.csv]

Per episode folder: grid_index / repeat_index from arm_*_meta.csv (episode_config row), or, for
logs from a binary without those columns, from the server's --served-log joined by seed.
Then the first scene.csv row of that seed is compared to the grid pose of every entry object.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import yaml


def episode_config(folder: Path) -> dict | None:
    for name in ("arm_left_meta.csv", "arm_right_meta.csv", "intention_log_meta.csv"):
        path = folder / name
        if not path.exists():
            continue
        with open(path) as f:
            for row in csv.DictReader(f, delimiter=";"):
                if row.get("event") == "episode_config" and row.get("seed"):
                    return row
    return None


def grid_cell(folder: Path, served: dict) -> tuple[int, int, int] | None:
    """(seed, grid_index, repeat_index) for an episode folder, or None if it was not a grid episode."""
    row = episode_config(folder)
    if row is None:
        return None
    seed = int(row["seed"])
    gi, ri = (row.get("grid_index") or "").strip(), (row.get("repeat_index") or "").strip()
    if gi and ri:
        return seed, int(gi), int(ri)
    if seed in served:
        return (seed,) + served[seed]
    return None


def spawn_row(folder: Path, seed: int) -> dict | None:
    path = folder / "scene.csv"
    if not path.exists():
        return None
    with open(path) as f:
        for row in csv.DictReader(f, delimiter=";"):
            if row.get("seed") and int(float(row["seed"])) == seed:
                return row
    return None


def logged_positions(row: dict) -> dict:
    out = {}
    for i in range(16):
        name = row.get(f"obj{i}_name")
        if name:
            out[name] = tuple(float(row[f"obj{i}_{c}"]) for c in "xyz")
    return out


def load_entries(path: Path) -> list:
    with open(path) as f:
        data = yaml.safe_load(f)
    entries = data.get("entries") if isinstance(data, dict) else data
    out = []
    for e in entries:
        items = e if isinstance(e, list) else e.get("objects", [e]) if isinstance(e, dict) else [e]
        out.append(items)
    return out


def load_served(path) -> dict:
    if not path:
        return {}
    with open(path) as f:
        return {int(r["seed"]): (int(r["grid_index"]), int(r["repeat_index"]))
                for r in csv.DictReader(f, delimiter=";")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("log_root", help="Folder containing episode folders NNN/")
    ap.add_argument("grid_file")
    ap.add_argument("--served-log", default=None)
    ap.add_argument("--tol-xy", type=float, default=0.01, help="Allowed xy error in m (default 0.01)")
    args = ap.parse_args(argv)

    entries = load_entries(Path(args.grid_file))
    served = load_served(args.served_log)
    n_ok = n_bad = 0
    order = []
    for folder in sorted(p for p in Path(args.log_root).iterdir() if p.is_dir()):
        cell = grid_cell(folder, served)
        if cell is None:
            print(f"{folder.name}: no grid cell (not a grid episode)")
            continue
        seed, gi, ri = cell
        order.append((gi, ri))
        row = spawn_row(folder, seed)
        if row is None:
            print(f"{folder.name}: grid {gi}/{ri} seed {seed}: no scene.csv row")
            n_bad += 1
            continue
        logged = logged_positions(row)
        errs = []
        for it in entries[gi]:
            gx, gy, gz = it["position"]
            lx, ly, lz = logged.get(it["object"], (math.nan,) * 3)
            errs.append((it["object"], math.hypot(lx - gx, ly - gy), lz - gz))
        ok = all(e <= args.tol_xy for _, e, _ in errs)
        n_ok += ok
        n_bad += not ok
        detail = ", ".join(f"{n} dxy={e * 1000:.1f}mm dz={dz * 1000:+.1f}mm" for n, e, dz in errs)
        print(f"{folder.name}: grid_index={gi} repeat_index={ri} seed={seed} {'OK' if ok else 'MISMATCH'} {detail}")
    print(f"order: {order}")
    print(f"{n_ok} ok, {n_bad} mismatched")
    return 0 if n_bad == 0 and n_ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
