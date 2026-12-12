"""Refit only failed fixed-shot V9 forehands, using the existing training bank."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_six_bank as verify


def recovery_grid(clock, f, amplitude):
    """Apply exactly the runtime position and slope corrections before Hermite sampling."""
    from scipy.interpolate import CubicHermiteSpline
    times = np.arange(139)*clock.dt - 1.2
    ticks = torch.arange(-60, 79, dtype=torch.float32)*clock.dt
    up, speed = verify.six.recovery_profile(ticks)
    curve = CubicHermiteSpline(times, (-amplitude*up).numpy(), (-amplitude*speed).numpy())
    t = np.arange(277)*.01 - 1.2
    shift, rate = curve(t), curve(t, 1)
    grid = clock.whole_grids[f].copy()
    grid[:, 7+13] += shift
    q, v = clock.gate_pos[f].clone(), clock.gate_vel[f].clone()
    q[:, 3] += clock.tensor(shift)
    v[:, 3] += clock.tensor(rate)
    return grid, q, v


def prep_limits(clock, f, params):
    """Every lead bucket can select this pair. Bound the full set at each 10 ms tick."""
    from scipy.interpolate import CubicHermiteSpline
    if not hasattr(clock, "prep_bounds"):
        clock.prep_bounds = {}
    if f not in clock.prep_bounds:
        task = clock.task
        count = 2*(verify.STRIKE_FRAME-5)
        times = np.arange(count)*clock.dt/2
        paths = [task.shared_base[f].lerp(task.fast_clip[f], w) for _, w in verify.six.SHARED_FOREHAND_BLENDS]
        paths.extend([task.clip[f], task.original_clip[f]])
        clips = torch.stack(paths).numpy().astype(float)
        curve = CubicHermiteSpline(np.arange(clips.shape[1])*clock.dt, clips[:, :, 13+verify.ADAPTED],
                                   clips[:, :, 44+verify.ADAPTED], axis=1)
        pos, rate = clock.tensor(curve(times)), clock.tensor(curve(times, 1))
        clock.prep_bounds[f] = (clock.lo-pos.amin(0), clock.hi-pos.amax(0),
                                -16.-rate.amin(0), 16.-rate.amax(0))
    qlo, qhi, vlo, vhi = clock.prep_bounds[f]
    p = clock.tensor(params)
    dv = torch.nn.functional.pad(p[:, 10:], (3, 0))

    def within(source, low, high):
        weights = source[:len(low), 10:]
        delta = weights[:, :1]*p[:, None, :10]+weights[:, 1:]*dv[:, None, :]
        return ((delta >= low-1e-5) & (delta <= high+1e-5)).all(dim=(1, 2))

    return (within(clock.gate_pos[f], qlo, qhi) & within(clock.gate_vel[f], vlo, vhi)).numpy()


def grade_with_recovery(clock, f, params, q, vel, lead):
    pose, speed = clock.exact_pose(f, params, q, vel)
    grade, _ = clock.grade(f, params, q, vel, lead, pose, speed)
    if not clock.task.cfg.professor_timing:  # v10 uses one preparation path for all notices
        grade[~prep_limits(clock, f, params)] = 3
    amps = np.zeros(len(grade), np.float32)
    old = clock.gate_pos[f], clock.gate_vel[f]
    try:
        for amp in (.12, .24, .36):
            pick = np.flatnonzero(grade == verify.PASS-1)
            if not len(pick):
                break
            grid, pos, rate = recovery_grid(clock, f, amp)
            clock.gate_pos[f], clock.gate_vel[f] = pos, rate
            clear = clock.native.clear(grid, params[pick]).astype(bool)
            mask = clear & clock.check_limits(f, params[pick])
            grade[pick[mask]] = verify.PASS
            amps[pick[mask]] = amp
            clock.gate_pos[f], clock.gate_vel[f] = old
    finally:
        clock.gate_pos[f], clock.gate_vel[f] = old
    return grade, amps


@torch.inference_mode()
def solve(recipe, native, output, threads):
    clock = verify.Clocks(recipe, native, threads, cpu=True, base_ik=True)
    task = clock.task
    if task.cfg.professor_timing:
        raise ValueError("This command rebuilds V9 fixed teachers only")
    assert task.cfg.shared_forehands and task.cfg.planner_replay_split == "train"
    for f in (2, 4):
        z = np.load(output/f"fixed{f+1}.npz")
        idx = np.flatnonzero(z["stage"] != verify.PASS)
        rows, params, q, vel, lead = [z[k][idx] for k in ("raw", "params", "question", "command", "notice")]
        ids = np.searchsorted(task.raw_bank_rows, rows)
        np.testing.assert_array_equal(task.raw_bank_rows[ids], rows)
        np.testing.assert_array_equal(task.teacher_params[task.teacher_pairs[ids, f].long()].numpy(), params)
        base = clock.base[f, verify.STRIKE_FRAME]
        upper = np.minimum(verify.CAP, verify.a3.QDES_HI[verify.ADAPTED]-base[13+verify.ADAPTED])
        lower = np.maximum(-verify.CAP, verify.a3.QDES_LO[verify.ADAPTED]-base[13+verify.ADAPTED])
        bounds = np.stack((lower, upper))
        if not len(rows):
            raise ValueError("Expected failed rows from the baseline audit")
        selected = params.copy()
        stage, liftout = grade_with_recovery(clock, f, params, q, vel, lead)
        ok = stage == verify.PASS
        print(f+1, 'recovery', ok.sum(), 'remain', (~ok).sum(), flush=True)
        recipes = [(0., 0., 0.), (.025, 0., 0.), (.045, 0., 0.), (.065, 0., 0.), (.08, 0., 0.)]
        recipes.extend((patch, tilt, dx) for dx in [-.012, -.022, -.032, 0., .010]
                       for patch in [.045, .07, .025, .085, 0.] for tilt in (0., .028, -.025))
        trials = [(patch, tilt, dx, 0., 0.) for patch, tilt, dx in recipes]
        trials.extend((0., 0., dx, dy, dz) for dz in (.045, .065, .08, .03, -.025)
                      for dx in (-.02, 0., -.035, .012)
                      for dy in (0., -.035, .035, -.06, .06))
        for patch, tilt, dx, dy, dz in trials:
            j = np.flatnonzero(~ok)
            if not len(j):
                break
            point = q[j, :3].copy()
            point += (dx, dy, dz)
            result = clock.native.fit(base, point, vel[j], params[j, :10], bounds, 1, patch, tilt)
            candidate = result[:, :17].astype(np.float32)
            stage, amps = grade_with_recovery(clock, f, candidate, q[j], vel[j], lead[j])
            keep = stage == verify.PASS
            selected[j[keep]] = candidate[keep]
            ok[j[keep]] = True
            liftout[j[keep]] = amps[keep]
            print(f+1, patch, tilt, dx, dy, dz, "new", keep.sum(), "remain", (~ok).sum(), flush=True)
        # Retry rare edge contacts with a bounded spread of initial postures.
        rng = np.random.default_rng(17+f)
        for iteration in range(18):
            left = np.flatnonzero(~ok)
            if not len(left):
                break
            j = np.repeat(left, 64)
            offsets = rng.uniform([-.042, -.076, -.035], [.016, .076, .082], (len(j), 3))
            point = q[j, :3]+offsets
            seed = np.clip(params[j, :10]+rng.normal(size=(len(j), 10))*.12, lower, upper)
            result = clock.native.fit(base, point, vel[j], seed, bounds, 1, 0., 0.)
            candidate = result[:, :17].astype(np.float32)
            stage, amps = grade_with_recovery(clock, f, candidate, q[j], vel[j], lead[j])
            for ix in left:
                keep = np.flatnonzero((j == ix) & (stage == verify.PASS))
                if len(keep):
                    best = keep[np.argmin(np.linalg.norm(offsets[keep], axis=1)+.05*amps[keep])]
                    selected[ix], liftout[ix], ok[ix] = candidate[best], amps[best], True
            print(f+1, 'restart', iteration, 'remain', (~ok).sum(), flush=True)
        verify.atomic_npz(output/f"phase{f+1}.npz", raw=rows, params=selected, amp=liftout, valid=ok)


def export_patch(recipe, output):
    import json
    cfg = json.loads(recipe.read_text())["task"]
    blocks = []
    for f in (2, 4):
        with np.load(output/f"phase{f+1}.npz") as z, np.load(output/f"fixed{f+1}.npz") as original:
            raw, params, ok, amp = z["raw"], z["params"], z["valid"], z["amp"]
            failed = original["stage"] != verify.PASS
            np.testing.assert_array_equal(original["raw"][failed], raw)
            previous = original["params"][failed]
            changed = (previous != params).any(axis=1)
            print(f+1, "new IK", (changed & ok).sum(), "lift only", (~changed & ok).sum(),
                  "lift total", (amp > 0).sum(), "excluded", raw[~ok], flush=True)
            blocks.append(dict(raw=raw, family=np.full(len(raw), f, np.int8), params=params,
                               previous=previous, valid=ok, amp=amp))
    patch = {key: np.concatenate([part[key] for part in blocks]) for key in blocks[0]}
    order = np.argsort(patch["raw"])
    target = output/"shared_ik.npz"
    verify.atomic_npz(target, selector=cfg["verified_selector_sha256"], ik=cfg["refined_ik_sha256"],
                      **{key: value[order] for key, value in patch.items()})
    print(target, verify.digest(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    build = args.output.resolve()/"build"
    build.mkdir(parents=True, exist_ok=True)
    solve(args.recipe, verify.compile_native(build), args.output, args.threads)
    export_patch(args.recipe, args.output)
