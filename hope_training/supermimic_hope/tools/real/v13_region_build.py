"""Build public, train-only regions from previously checked V13 motion trials."""
import argparse
from pathlib import Path
import numpy as np
from supermimic_hope.core.ft48_region import Region, quantize


def build(fit, guard, stream):
    for rows in (fit['row'], stream['row']):
        if len(np.unique(rows)) != len(rows) or (((rows * 2654435761 % 2**32) % 5) == 0).any():
            raise ValueError('Duplicate or heldout region source')
    if not np.array_equal(fit['row'], guard['row']):
        raise ValueError('V13 calibration order')
    n = len(fit['row'])
    scores = np.zeros((n, 3, 4), dtype=np.int16)
    codes, errors = guard['codes'], guard['errors']
    for a, f in enumerate([0, 2, 4]):
        j = np.flatnonzero(guard['family'] == f)
        i = guard['index'][j]
        if not (fit['stage'][i, f] == 12).all() or not (codes[j, 0] == 5).all():
            raise ValueError('Unverified region teacher')
        before, after = codes[i, 1:], codes[j, 1:]
        accurate = (codes[i, 0] == 5) & np.all(errors[j]-errors[i] <= [1, .08, 5], 1)
        gain = (after == 5).sum(1) - (before == 5).sum(1)
        hazard = (after == 4).sum(1) - (before == 4).sum(1)
        scores[i, a] = np.c_[np.ones(len(j)), accurate, gain.clip(-4, 4), hazard.clip(-4, 4)]
    # Each physical flight has unit weight. The neutral pose contributes once.
    packet, lead = stream['pack'][:, 0], stream['lead'][:, 0]
    use = ((packet[:, 8] == -1) & (packet[:, 9] > 0) & (packet[:, 1] >= -.34)
           & (packet[:, 1] <= -.10) & (packet[:, 2] >= 1.25) & (packet[:, 2] < 1.40)
           & (lead >= .34))
    x = quantize(np.c_[fit['q'][:, :3], fit['cmd']])
    y = quantize(np.c_[packet[use, 1:6], lead[use], packet[use, 7]])
    return Region(np.c_[x, scores.reshape(n, -1)].astype('i2'),
                  np.c_[y, stream['available'][use, ::2]].astype('i2'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('rev4', type=Path)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    with np.load(args.root/'stream-train.npz') as s, np.load(args.rev4/'fit-train.npz') as d, \
            np.load(args.rev4/'guard-train.npz') as g:
        rule = build(dict(d), dict(g), dict(s))
    with (args.root/'public.npz').open('xb') as out:
        np.savez_compressed(out, samples=rule.samples.astype('i2'), risk=rule.risk.astype('i2'))
