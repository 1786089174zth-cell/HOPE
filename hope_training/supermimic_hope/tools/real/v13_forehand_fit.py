"""Multi-start forehand IK for the original paired FT48 fixed high boundary.

Only training teachers supply starting poses. No online or SuperGate inputs.
Use v13_fixed_direct.dump() to produce the two input files in cache.
"""
import argparse
from pathlib import Path

import numpy as np

from v13_teachers import constrained_rates, engines, fit, repair, v

FOREHANDS = (0, 2, 4)


def retry(clock, seeds, d, stage, params, rank, count=16, families=FOREHANDS):
    """Rescue rows with no standard forehand. First valid pose per style wins.

    Run the same four mode combinations for every starting pose, including
    the nearest, so rate correction alone isn't credited to multi-start.
    """
    q, cmd = d['q'], d['cmd']
    ids = np.flatnonzero(~(stage[:, ::2] == v.PASS).any(1))
    if not len(ids):
        return
    features = v.features(q[ids, :3], cmd[ids])
    for f in families:
        pool, tree = seeds[f]
        nearest = tree.query(features, k=count)[1]
        base = clock.base[f, v.STRIKE_FRAME]
        lo = np.maximum(-v.CAP, v.a3.QDES_LO[v.ADAPTED] - base[13+v.ADAPTED])
        hi = np.minimum(v.CAP, v.a3.QDES_HI[v.ADAPTED] - base[13+v.ADAPTED])
        j = list(v.ADAPTED).index(18)
        gate = clock.gate_pos[f].numpy()
        gate = gate[gate[:, 10] > .001]
        for corrected in (False, True):
            if corrected:
                lo[j] = max(lo[j], ((clock.lo.numpy()[j]-gate[:, j])/gate[:, 10]).max())
                hi[j] = min(hi[j], ((clock.hi.numpy()[j]-gate[:, j])/gate[:, 10]).min())
                if (lo > hi).any():
                    break
            for patch, lift in [(0., 0.), (-.038, .036)]:
                # Keep the smallest successful neighbor rank across modes.
                a, b = np.nonzero(np.arange(count)[None, :] + 1 < rank[ids, f, None])
                if not len(a):
                    continue
                row = ids[a]
                res = clock.native.fit_with_jacobian(
                    base, q[row, :3], cmd[row], pool[nearest[a, b], :10],
                    np.stack([lo, hi]), 1, patch, lift)
                if corrected:
                    constrained_rates(res, clock, f)
                prm = res[:, :17].astype('f4')
                grades, _ = clock.grade(f, prm, q[row], cmd[row], d['notice'][row],
                                        (res[:, 17] <= .04) & (res[:, 18] >= .985), res[:, 19] <= .32)
                np.maximum.at(stage[:, f], row, grades)
                ok = np.flatnonzero(grades == v.PASS)
                target, first = np.unique(row[ok], return_index=True)
                params[target, f] = prm[ok[first]]
                rank[target, f] = b[ok[first]] + 1


def build(clock, seeds, source, target, split):
    if target.exists():
        raise FileExistsError(target)
    with np.load(source, allow_pickle=False) as bank:
        right, z = -bank['q'][:, 1], bank['q'][:, 2]
        take = ((bank['family'] % 2 == 1) & (right >= .10) & (right < .34)
                & (z >= 1.25) & (z < 1.40))
        d = {k: bank[k][take] for k in bank.files}
    if not np.all(((d['row'] * 2654435761 % 2**32) % 5 == 0) == (split == 'heldout')):
        raise ValueError('Bad split')
    n = len(d['row'])
    stage = np.zeros((n, 6), np.int8)
    standard = stage.copy()
    rank = np.full_like(stage, 127)
    prm = np.full((n, 6, 17), np.nan, 'f4')
    for k in range(0, n, 384):
        sl = slice(k, k+384)
        sub = {name: a[sl] for name, a in d.items()}
        q = sub['q']
        x = dict(pos=q[:, :3], cmd=sub['cmd'], incoming=q[:, 3:9],
                 notice=sub['notice'], contact_offset=q[:, 9],
                 codes=np.broadcast_to(FOREHANDS, (len(q), 3)))
        grades, p = fit(clock, seeds, x)
        repair(clock, seeds, x, grades, p)
        standard[sl] = grades
        rank[sl][grades == v.PASS] = 1
        retry(clock, seeds, sub, grades, p, rank[sl])
        stage[sl], prm[sl] = grades, p
        print(split, k + len(q), n, 'standard / expanded',
              (standard[sl] == v.PASS).any(1).sum(), (grades == v.PASS).any(1).sum(), flush=True)
    if not np.array_equal(stage == v.PASS, np.isfinite(prm).all(2)):
        raise ValueError('Incomplete IK result')
    v.atomic_npz(target, **d, standard=standard, stage=stage, params=prm,
                 rank=np.where(stage == v.PASS, rank, 0), source_sha=v.digest(source))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--threads', type=int, default=12)
    args = parser.parse_args()
    work = args.output / 'build'
    work.mkdir(exist_ok=True, parents=True)
    clock, seeds, engines_by_home = engines(work, args.threads)
    clock.table_y, clock.native = -.34, engines_by_home[-.34]
    for split in ('heldout', 'train'):
        build(clock, seeds, args.cache/f'fixed-{split}.npz', args.output/f'fit-{split}.npz', split)
