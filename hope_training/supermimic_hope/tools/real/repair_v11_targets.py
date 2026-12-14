"""Repair only inconsistent FT48 training commands, under the unchanged scoring frame.

The V10 reference and its IK parameters stay in the same row/arm. The target
velocity is allowed to change only inside the public selector's original leaf
family. No held-out ID is used for fitting.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six as ms, verified_strokes as vs, task


def main(output):
    cfg = SimpleNamespace(**json.loads((Path(__file__).resolve().parents[2] /
        "configs/ft48_timing_fresh_s17.json").read_text())["task"])
    bank, _, raw, _, n, _ = ms.load_bank("train", True, True)
    eligible, _ = ms.ik_eligibility("train", raw, cfg.mixed_six_ik_sha256)
    pairs, params = vs.teacher_arrays("train", raw, eligible)
    x = np.column_stack((bank["target_position_offset"][:, 1:], bank["target_velocity"]))
    selector = vs.StrokeSelector(cfg.verified_selector_sha256, v11=True)
    family = selector.predict(x, zone=False).astype(np.int64)
    old = ms.sha(vs.ADAPTIVE_TREE)
    params = vs.add_adaptive_teachers(raw, vs.StrokeSelector(old).predict(x), pairs, params,
                                      old, cfg.adaptive_teacher_sha256)
    vs.apply_refinement(cfg, raw, family, pairs, params)
    _, reject = vs.apply_shared_ik(cfg, raw, family, pairs, params, n)
    family = selector.predict(x)
    keep = eligible[:n] & (pairs[np.arange(n), family[:n]] != 0)
    keep[reject] = False
    pos, incoming, spin, velocity = (torch.from_numpy(bank[k][:n]).float() for k in
        ("target_position_offset", "incoming_velocity", "incoming_spin", "target_velocity"))

    def margin(rows, vel):
        out, rotation = task.paddle_contact(incoming[rows], vel, torch.nn.functional.normalize(vel, dim=-1),
                                             spin[rows], with_spin=True)
        xy, clearance, landed = task.flight_landing(pos[rows], out, rotation, magnus=.003992791, net_x=1.95)
        slack = torch.stack((xy[:, 0]-1.95, 3.32-xy[:, 0], .7625-(xy[:, 1]+.34).abs(),
                             clearance, landed.float()), dim=-1)
        return slack.amin(1)

    pool = np.flatnonzero(keep)
    score = torch.cat([margin(r, velocity[r]) for r in np.array_split(pool, 32)])
    rows = pool[(score <= 0).numpy()]
    print(len(pool), "eligible,", len(rows), "inconsistent before repair")
    original = velocity[rows].numpy().copy()
    pending = rows
    for level in range(3):
        # Minimize the norm of the velocity correction at fixed contact position.
        # First vary only yaw. Widen locally in pitch and speed if necessary.
        if not len(pending):
            break
        if level == 0:
            offsets = [(a, 0, 1.) for a in np.arange(-12., 3.01, .25)]
        else:
            step = 1 if level == 1 else 2
            offsets = [(a, p, s) for a in range(-16*step, 9*step, step)
                       for p in range(-4*step, 5*step, step)
                       for s in (1., 1.-.07*step, 1.+.07*step)]
        yaw, pitch, scale = torch.tensor(offsets, dtype=torch.float32).T
        remain = []
        for start in range(0, len(pending), 10000//len(yaw)):
            r = pending[start:start+10000//len(yaw)]
            v = velocity[r]
            az = torch.atan2(v[:, 1], v[:, 0])[:, None] + yaw.deg2rad()
            el = torch.atan2(v[:, 2], v[:, :2].norm(dim=-1))[:, None] + pitch.deg2rad()
            u = torch.stack([az.cos()*el.cos(), az.sin()*el.cos(), el.sin()], dim=-1)
            u *= v.norm(dim=1)[:, None, None] * scale[None, :, None]
            index = np.repeat(r, len(yaw))
            cmd = u.flatten(0, 1)
            good = margin(index, cmd) > (.025 if level == 0 else .008)
            features = np.column_stack([x[index, :2], cmd.numpy()])
            good &= torch.from_numpy(selector.predict(features) == family[index])
            cost = (u - v[:, None]).square().sum(-1).masked_fill(~good.view(len(r), -1), torch.inf)
            ok, choice = cost.min(1)
            mask = ok.isfinite()
            velocity[r[mask.numpy()]] = u[mask, choice[mask]]
            remain.extend(r[~mask.numpy()])
        pending = np.array(remain, dtype=int)
        print("remaining", len(pending))
    new = velocity[rows].numpy()
    # Large target changes would invalidate the original V10 demonstration.
    # Keep those balls but remove their inconsistent directional supervision.
    skip = np.isin(rows, pending) | (np.linalg.norm(new-original, axis=-1) > .35)
    velocity[rows[skip]] = torch.from_numpy(original[skip])
    new = velocity[rows].numpy()
    print("physical-only targets", skip.sum())
    print("delta v percentiles", np.percentile(np.linalg.norm(new-original, axis=-1), [50, 95, 100]))
    after = torch.cat([margin(r, velocity[r]) for r in np.array_split(pool, 32)])
    np.testing.assert_array_equal(pool[(after <= 0).numpy()], rows[skip])
    np.savez_compressed(output, raw=raw[rows], old=original, velocity=new, family=family[rows],
                        skip=skip, source=ms.FT48_SHA, selector=cfg.verified_selector_sha256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
