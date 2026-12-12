"""Check the hold reached the actor: compare saved public commands and states between two arms.

    python compare_public.py <run dir> 0 2
"""
import sys
from pathlib import Path

import numpy as np

root, a, b = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
files = sorted((root / f"hold{a}").glob("continuous-*.npz"))
col_rows = other_rows = state_rows = flights = 0
max_state = 0.0
for fa in files:
    fb = root / f"hold{b}" / fa.name
    with np.load(fa) as za, np.load(fb) as zb:
        pa, pb = za["public"], zb["public"]  # (flights, ticks, columns)
        flights += len(pa)
        col_rows += int(np.any(pa[..., 11] != pb[..., 11], axis=1).sum())
        other_rows += int(np.any(np.delete(pa, 11, -1) != np.delete(pb, 11, -1), axis=(1, 2)).sum())
        diff = np.abs(za["history_state"] - zb["history_state"]).reshape(len(pa), -1).max(1)
        state_rows += int((diff > 0).sum())
        max_state = max(max_state, float(diff.max()))
print(f"{flights} flights: column 11 differs in {col_rows}, other public columns differ in {other_rows}, "
      f"robot state differs in {state_rows} (max |dq| {max_state:.4g})")
