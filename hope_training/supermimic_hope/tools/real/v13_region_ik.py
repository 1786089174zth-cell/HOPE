"""Re-fit each new command from nearby robust training poses. The public route
is frozen before any IK or contact computations. No heldout output is published.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from v13_forehand_fit import retry, engines, v
from v13_forehand_guard import trial, GUARD, Direct
from supermimic_hope.core.ft48_region import Region


class Neighbors:
    def __init__(self, x, rows):
        self.tree = cKDTree(x)
        self.rows = rows

    def query(self, x, k):
        dist, idx = self.tree.query(x, k=k+1)
        # For a training example do not use its own pose as a neighbor.
        order = np.argsort(self.rows[idx] == self.exclude[:, None], axis=1, kind='stable')
        return dist, np.take_along_axis(idx, order[:, :k], axis=1)


def seed_bank(root):
    d = dict(np.load(root/'fit-train.npz'))
    g = dict(np.load(root/'guard-train.npz'))
    if (((d['row'] * 2654435761 % 2**32) % 5) == 0).any() or not np.array_equal(g['row'], d['row']):
        raise ValueError('Invalid training neighbors')
    pools = {}
    for f in (0, 2, 4):
        j = np.flatnonzero((g['family'] == f) & (g['codes'][:, 0] == 5)
                           & ((g['codes'][:, 1:] == 5).sum(1) >= 19)
                           & ~(g['codes'][:, 1:] == 4).any(1)
                           & (g['errors'][:, 0] < 4) & (g['errors'][:, 1] <= .32))
        i = g['index'][j]
        if len(i) >= 9:
            pools[f] = (g['params'][j], Neighbors(v.features(d['q'][i, :3], d['cmd'][i]), d['row'][i]))
    return pools


def routes(rule, d):
    x = np.c_[d['q'][:, :3], d['cmd']]
    sign = 1-2*(d['family'] % 2)
    return np.stack([rule.choose(x, d['notice'], np.full(len(x), p), sign) for p in range(3)])


def fit(clock, hold, pools, standard, rule, root, baseline, split):
    d = dict(np.load(root/f'fixed-{split}.npz'))
    if not np.all(((d['row']*2654435761 % 2**32) % 5 == 0) == (split == 'heldout')):
        raise ValueError('Incorrect teacher split')
    selected = routes(rule, d)
    # Different starting postures can call for different strokes on one row.
    ix, f = np.where((selected[:, :, None] == np.arange(1, 7)).any(0))
    old = dict(np.load(baseline/f'fit-{split}.npz'))
    n = len(ix)
    prm = np.full((n, 17), np.nan, 'f4')
    here = np.flatnonzero(np.isin(d['row'][ix], old['row']))
    there = np.searchsorted(old['row'], d['row'][ix[here]])
    prm[here] = old['params'][there, f[here]]
    if not np.array_equal(d['q'][ix[here]], old['q'][there]):
        raise ValueError('Fixed command mismatch')
    neighbor = np.full_like(prm, np.nan)
    ranks = np.zeros(n, int)
    seed_rows = np.full(n, -1, dtype='i8')
    for style in np.unique(f):
        use = np.flatnonzero(f == style)
        for start in range(0, len(use), 128):
            j = use[start:start+128]
            sub = {k: d[k][ix[j]] for k in ('q', 'cmd', 'notice', 'row')}
            grade = np.zeros((len(j), 6), 'i1')
            rank = np.full_like(grade, 127)
            par = np.full((len(j), 6, 17), np.nan, 'f4')
            if style in pools:
                pool = pools[style][1]
                pool.exclude = sub['row']
                retry(clock, pools, sub, grade, par, rank, count=8, families=[style])
                passed = grade[:, style] == v.PASS
                near = pool.query(v.features(sub['q'][:, :3], sub['cmd']), 8)[1]
                seed_rows[j[passed]] = pool.rows[near[passed, rank[passed, style]-1]]
                ranks[j[passed]] = rank[passed, style]
                neighbor[j] = par[:, style]
            missing = ~(np.isfinite(prm[j]).all(1) | np.isfinite(neighbor[j]).all(1))
            if missing.any():
                retry(clock, standard, {k: x[missing] for k, x in sub.items()},
                      np.zeros_like(grade[missing]), (fallback := np.full_like(par[missing], np.nan)),
                      np.full_like(rank[missing], 127), count=32, families=[style])
                prm[j[missing]] = fallback[:, style]
    candidates = np.stack([prm, neighbor], 1)
    a, b = np.where(np.isfinite(candidates).all(2))
    codes, err = trial(clock, hold, d, ix[a], f[a], candidates[a, b], np.zeros((len(a), 22), 'f4'),
                       np.broadcast_to(GUARD, (len(a), 21, 3)))
    if not np.all(codes[:, 0] == 5):
        raise ValueError('Lost original physical return')
    order = np.lexsort((b, err[:, 1], err[:, 0], (codes == 4).sum(1), -(codes == 5).sum(1)))
    used, first = np.unique(a[order], return_index=True)
    best = order[first]
    print(split, 'overrides', n, 'verified', len(best), 'neighbor solved', int((ranks>0).sum()),
          'chosen', b[best].sum(), 'only neighbor', np.isnan(prm[used, 0]).sum(), flush=True)
    print('unresolved', d['row'][ix[np.setdiff1d(np.arange(n),used)]], flush=True)
    ii = ix[used]
    v.atomic_npz(root/f'ik-{split}.npz', **{k:d[k][ii] for k in ('row','q','cmd','notice','family')},
                 new=f[used].astype('i8'), params=candidates[used, b[best]], probes=codes[best], errors=err[best],
                 seed=seed_rows[used], rank=ranks[used], neighbor=b[best])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('rev4', type=Path)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    rule = Region(**dict(np.load(args.root/'public.npz')))
    clock, standard, eng = engines(args.root/'build', 12)
    clock.table_y, clock.native = -.34, eng[-.34]
    pools = seed_bank(args.rev4)
    print('seed pools', {k+1:len(a[0]) for k,a in pools.items()}, flush=True)
    for split in ('train', 'heldout'):
        fit(clock, Direct().hold, pools, standard, rule, args.root, args.rev4, split)
