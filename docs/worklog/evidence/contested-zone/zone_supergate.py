"""SuperGate legal rate by strike point (offset from the -0.275 split, height) and by the hand that swung.

    python zone_supergate.py <by-ball.csv or SuperGate native folder> [...]

y_from_split = strike_y - HOME_y(world -0.7625) - (-0.275); negative = forehand side. side 1 = forehand swing.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HOME_Y, SPLIT, TABLE_Z = -0.7625, -0.275, 0.76


def rows(src):
    p = Path(src)
    files = sorted(p.glob("env-*-results.csv")) if p.is_dir() else [p]
    for f in files:
        with f.open(encoding="utf-8-sig", newline="") as s:
            for r in csv.DictReader(s):
                if r.get("started", "1") == "1" and r["strike_y"] not in ("", "nan"):
                    yield r


ybins = [-9, -0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 9]
zbins = [0, 1.0, 1.15, 1.30, 9]
for src in sys.argv[1:]:
    data = list(rows(src))
    y = np.array([float(r["strike_y"]) - HOME_Y - SPLIT for r in data])
    z = np.array([float(r["strike_z"]) + TABLE_Z for r in data])  # strike_z is above the table top
    side = np.array([int(float(r["side"])) for r in data])
    legal = np.array([int(r["legal"]) for r in data])
    print(f"== {src}: {len(data)} balls, legal {legal.sum()}")
    print("cell: balls (FH swings/BH swings)  legal% FH | BH")
    print("y-from-split \\ z  " + "".join(f"{f'[{a:.2f},{b:.2f})':>32s}" for a, b in zip(zbins[:-1], zbins[1:])))
    for a, b in zip(ybins[:-1], ybins[1:]):
        cells = []
        for c, d in zip(zbins[:-1], zbins[1:]):
            m = (y >= a) & (y < b) & (z >= c) & (z < d)
            fh, bh = m & (side == 1), m & (side == -1)
            if m.sum() == 0:
                cells.append("-")
                continue
            rate = lambda k: f"{legal[k].mean() * 100:3.0f}%" if k.sum() else "  - "
            cells.append(f"{m.sum():4d} ({fh.sum():3d}/{bh.sum():3d}) {rate(fh)} | {rate(bh)}")
        print(f"[{a:+.2f},{b:+.2f})".ljust(18) + "".join(f"{c:>32s}" for c in cells))

