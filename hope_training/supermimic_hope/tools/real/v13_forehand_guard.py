"""Compare V13 fixed backhands and verified forehands before publishing any labels.

Selection sees one nominal trial and 20 fixed guards only. Held-out trials and
random perturbations have no write path into the training asset.
"""
import argparse
from pathlib import Path

import numpy as np

from supermimic_hope.core.ft48_forehand import SCHEMA, approved
from supermimic_hope.core.mixed_six import FT48_SHA
from v13_certify_direct import ASSETS, Direct, INNER, engines, final_grid, frames, mesh, stats, v
from v13_direct_guard import EDGE
from v13_direct_diagonal import DIAGONAL

GUARD = np.vstack((np.zeros((1, 3)), INNER, EDGE, DIAGONAL)) * .001


def direct_labels(rows, split):
    with np.load(ASSETS/'v13_professor'/f'fixed-{split}.npz') as part:
        _, here, there = np.intersect1d(rows, part['row'], return_indices=True)
        labels = np.zeros((len(rows), 22), 'f4')
        labels[here] = part['label'][there]
        return labels


def trial(clock, hold, d, index, family, param, direct, noise):
    """Batched paired perturbations. Return codes and nominal errors only."""
    n, k = len(index), noise.shape[1]
    result = np.full((n, k), -1, 'i1')
    err = np.full((n, 3), np.nan)
    for f in range(6):
        for use_direct in (False, True):
            active = np.flatnonzero((family == f) & ((direct[:, 20] > 0) == use_direct))
            size = max(1, (900 if use_direct else 4096)//k)
            for a in range(0, len(active), size):
                jj = active[a:a+size]
                ids = index[jj]
                cmd = d['cmd'][ids].astype(float)
                p = param[jj]
                if use_direct:
                    lab = direct[jj]
                    grid = np.repeat(final_grid(lab, hold), k, axis=0)
                    st = frames(lab, np.array([-.10]), hold)
                    p = np.zeros_like(p)
                else:
                    grid = clock.mesh_grids[f]
                    st = clock.adapted(f, p, [v.STRIKE_FRAME - 5])
                b = np.repeat(d['q'][ids], k, axis=0)
                b[:, [9, 1, 2]] += noise[jj].reshape(-1, 3)
                c, hit = mesh(clock, f, np.repeat(p, k, axis=0), b,
                              np.repeat(d['notice'][ids], k), grid)
                result[jj] = c.reshape(-1, k)
                first = hit[::k]
                ok = np.isin(result[jj, 0], [1, 5])
                face = first[:, 10:13]
                angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(face, cmd), axis=1),
                                              (face * cmd).sum(1)))
                speed = np.linalg.norm(first[:, 7:10] - cmd, axis=1)
                pre = stats(clock, st, cmd, 1-2*(f % 2))[1][:, 0]
                err[jj[ok]] = np.c_[angle, speed, pre][ok]
    if (result < 0).any():
        raise ValueError("Skipped collision trial")
    return result, err


def run(clock, hold, root, split):
    with np.load(root/f'fit-{split}.npz') as bank:
        d = dict(bank)
    rows = d['row']
    if not np.all(((rows*2654435761 % 2**32) % 5 == 0) == (split == 'heldout')):
        raise ValueError("Wrong split")
    lab = direct_labels(rows, split)
    n = len(rows)
    i, f = np.nonzero(d['stage'] == v.PASS)
    if (f % 2).any():
        raise ValueError('Expected only forehands')
    idx = np.r_[np.arange(n), i]
    fam = np.r_[d['family'], f]
    prm = np.vstack((d['original'], d['params'][i, f]))
    direct = np.vstack((lab, np.zeros((len(i), 22), 'f4')))
    noise = np.broadcast_to(GUARD, (len(idx), len(GUARD), 3))
    codes, errors = trial(clock, hold, d, idx, fam, prm, direct, noise)
    if not (codes[n:, 0] == 5).all():
        raise ValueError('Candidate lost nominal return')
    compare = np.c_[i, n + np.arange(len(i))]
    good = approved(codes[compare], errors[compare], d['notice'][i])
    # Require a strict guard win, then prefer fewer arm/handle hits and better control.
    selected = np.arange(n)
    candidates = np.flatnonzero(good) + n
    order = candidates[np.lexsort((fam[candidates], errors[candidates, 1],
              errors[candidates, 0], (codes[candidates] == 4).sum(1),
              -(codes[candidates] == 5).sum(1)))]
    ix, first = np.unique(idx[order], return_index=True)
    selected[ix] = order[first]
    print(split, n, 'approved', len(ix), 'actions', np.bincount(fam[selected[ix]], minlength=6),
          'new starts', (d['rank'][ix, fam[selected[ix]]] > 1).sum(), flush=True)
    v.atomic_npz(root/f'guard-{split}.npz', index=idx, family=fam, params=prm, direct=direct,
                 codes=codes, errors=errors, selected=selected, row=rows, guard=GUARD)
    if split == 'train':
        pick = selected[ix]
        pairs = np.c_[ix, pick]
        v.atomic_npz(root/'fixed-train.npz', schema=SCHEMA, source=FT48_SHA,
                     bank=v.digest(ASSETS/'v12_bank.json'),
                     professor=v.digest(ASSETS/'v13_professor'/'index.json'),
                     **{k: d[k][ix] for k in ('row', 'family', 'original', 'cmd', 'q', 'notice')},
                     new=fam[pick], params=prm[pick], stage=d['stage'][ix, fam[pick]],
                     codes=codes[pairs], errors=errors[pairs], direct=lab[ix])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--threads', type=int, default=12)
    args = parser.parse_args()
    if (args.root/'fixed-train.npz').exists():
        raise FileExistsError("Use a fresh output directory")
    clock, _, by_home = engines(args.root/'build', args.threads)
    clock.table_y, clock.native = -.34, by_home[-.34]
    hold = Direct().hold
    for name in ('heldout', 'train'):
        run(clock, hold, args.root, name)
