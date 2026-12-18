"""Opt-in V13 paired fixed training teachers. Never used as an evaluation router."""
import numpy as np
import torch

from .ft48_v13 import file_sha, safe_probes
from .mixed_six import ASSETS, FT48_SHA

ROOT = ASSETS / "v13_forehand"
MIN_NOTICE = .38  # original V11 nominal 3/5 style lock budget
SCHEMA = 1


def approved(codes, errors, lead):
    """Batch of N pairs, old/new x (nominal + 20 probes); degrees, m/s, degrees."""
    if (codes.shape != (len(lead), 2, 21) or errors.shape != (len(lead), 2, 3)
            or codes.dtype != np.int8 or np.any((codes < 0) | (codes > 6))):
        raise ValueError("Bad V13 hand comparison")
    old, new = codes[:, 0], codes[:, 1]
    guarded = safe_probes(old[:, 1:], new[:, 1:])
    gain = (new[:, 1:] == 5).sum(1) > (old[:, 1:] == 5).sum(1)
    accurate = (errors[:, 1] <= errors[:, 0] + [1., .08, 5.]).all(1)
    return (guarded & gain & accurate & np.isfinite(errors).all((1, 2))
            & (errors >= 0).all((1, 2)) & (lead >= MIN_NOTICE)
            & (old[:, 0] == 5) & (new[:, 0] == 5))


def fixed_family(route, row, family, stream, notice, original):
    # Row sampling, delayed notice, and the entire stream path precede this step.
    alt = route[row, 0]
    active = (~stream & (alt >= 0) & (family == route[row, 1])
              & (notice == original) & (notice >= MIN_NOTICE))
    return torch.where(active, alt, family)


def teacher_pair(route, row, family, stream, notice, original, pair):
    active = (~stream & (family == route[row, 0]) & (notice == original)
              & (notice >= MIN_NOTICE))
    return torch.where(active, route[row, 2], pair.long())


def attach(task, digest, root=ROOT):
    """Append certified IK parameters, preserving every original pair and pool."""
    cfg = task.cfg
    if cfg.planner_replay_split != "train":
        return
    path = root / "fixed-train.npz"
    if file_sha(path) != digest:
        raise ValueError("V13 fixed forehand checksum mismatch")
    with np.load(path, allow_pickle=False) as bank:
        if (int(bank["schema"]) != SCHEMA or str(bank["source"]) != FT48_SHA
                or str(bank["professor"]) != cfg.v13_refit_sha256 or str(bank["bank"]) != cfg.v12_bank):
            raise ValueError("Wrong V13 fixed teacher base")
        rows, old, new = bank["row"], bank["family"], bank["new"]
        n = len(rows)
        if (rows.ndim != 1 or not n or rows.dtype != np.int64 or not (np.diff(rows) > 0).all()
                or old.shape != (n,) or new.shape != (n,) or not np.isin(old, [1, 3, 5]).all()
                or not np.isin(new, [0, 2, 4]).all() or new.dtype != np.int64
                or ((rows * 2654435761 % 2**32) % 5 == 0).any()):
            raise ValueError("Invalid V13 forehand rows")
        keys = task.raw_bank_rows[:task.professor_count]
        index = np.searchsorted(keys, rows)
        if (index >= len(keys)).any() or not np.array_equal(keys[index], rows):
            raise ValueError("V13 row identity mismatch")
        dev = task.q_family.device
        idx = torch.as_tensor(index, device=dev)
        def same(t, a):
            return np.array_equal(t[idx].cpu().numpy(), a)
        q, lead = bank["q"], bank["notice"]
        if (not same(task.q_family, old) or not same(task.q_lead, lead)
                or not same(task.q_pos, q[:, :3]) or not same(task.q_vel, bank["cmd"])
                or not same(task.q_vin, q[:, 3:6]) or not same(task.q_spin, q[:, 6:9])
                or not (q[:, 9] == 0).all() or not same(task.professor_labels, bank["direct"])
                or not task.ik_supported[idx].all()):
            raise ValueError("Changed V13 question or original teacher")
        pairs = task.teacher_pairs[idx, task.q_family[idx]].long()
        if (not (pairs > 0).all() or
                not np.array_equal(task.teacher_params[pairs].cpu().numpy(), bank["original"])):
            raise ValueError("V13 fallback IK mismatch")
        p = bank["params"]
        if (p.shape != (n, 17) or p.dtype != np.float32 or not np.isfinite(p).all()
                or (np.abs(p[:, 10:]) > 10.00001).any() or not (bank["stage"] == 12).all()
                or not approved(bank["codes"], bank["errors"], lead).all()):
            raise ValueError("Uncertified V13 forehand")
        start = len(task.teacher_params)
        route = torch.full((len(task.q_family), 3), -1, device=dev, dtype=torch.long)
        route[idx] = torch.as_tensor(np.column_stack((new, old, np.arange(start, start+n))), device=dev)
        task.teacher_params = torch.cat((task.teacher_params, torch.as_tensor(p, device=dev)))
        if task.forehand_lift is not None:
            # The newly fitted six-motion references were certified with zero lift.
            if len(task.forehand_lift) != start:
                raise ValueError("V13 lift lookup is not aligned with the IK bank")
            task.forehand_lift = torch.cat((task.forehand_lift, task.forehand_lift.new_zeros(n)))
        task.fixed_forehands = route
