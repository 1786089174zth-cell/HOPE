"""Which backhand to use in the forced-backhand zone? Teacher coverage of candidate rules on a question bank.

    python zone_rule_coverage.py <repo> <unused> <split: heldout|train> [z_min, default 1.0]

Zone: HOME y in [split-0.20, split], world z >= z_min, and the stroke tree picks a forehand.
Candidates: the tree at the y mirrored about the split (forehand result -> stand backhand), or a fixed backhand.
"""
import sys
from pathlib import Path

import numpy as np
import torch

repo, checkpoint, split = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
pkg = repo / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools"), str(pkg / "tools/real"), str(pkg / "tools/supergate")]
from supermimic_hope.core import mixed_six  # noqa: E402
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE, teacher_arrays  # noqa: E402

SPLIT, WIDTH = -0.275, 0.20
ZMIN = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
bank, adapter, raw, teacher, professor, offset = mixed_six.load_bank(split, True, True)
verified, _ = mixed_six.ik_eligibility(split, raw, None if split == "heldout" else
                                       "0c536c22947b0a79ccebc67fc0ad0a2d13978c6323c3db1b59b4b39698469fe7")
pairs, _ = teacher_arrays(split, raw, verified)
sel = StrokeSelector(mixed_six.sha(TREE))
pos, vel = bank["target_position_offset"], bank["target_velocity"]
x = np.column_stack((pos[:, 1:], vel)).astype(np.float32)
base = sel.predict(x)
zone = (x[:, 0] >= np.float32(SPLIT - WIDTH)) & (x[:, 0] <= np.float32(SPLIT)) & (x[:, 1] >= np.float32(ZMIN))
fh = zone & (base % 2 == 0)
mx = x.copy()
mx[:, 0] = np.float32(2 * SPLIT) - x[:, 0]
mirror = sel.predict(mx)
mirror = np.where(mirror % 2 == 0, 1, mirror)
rows = np.flatnonzero(fh)
elig = verified[rows]
print(f"{split}: {len(raw)} rows, zone {zone.sum()}, zone with tree forehand {len(rows)} (eligible {elig.sum()})")
print("tree forehand families in zone:", np.bincount(base[rows], minlength=6).tolist())
print("mirrored backhand families   :", np.bincount(mirror[rows], minlength=6).tolist())
print("eligible rows with a teacher for -> any BH %.1f%%" % (100 * pairs[rows[elig]][:, 1::2].any(1).mean()))
for name, fam in (("mirrored tree", mirror[rows]), ("fixed 1", np.full(len(rows), 1)),
                  ("fixed 3", np.full(len(rows), 3)), ("fixed 5", np.full(len(rows), 5))):
    ok = pairs[rows, fam] != 0
    print(f"  {name:14s} teacher kept {ok[elig].mean()*100:5.1f}% of eligible ({(~ok[elig]).sum()} lose eligibility)")
