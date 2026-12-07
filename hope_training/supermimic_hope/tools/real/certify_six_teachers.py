"""Qualify each candidate training demonstration on the actual clip clock and fixed-HOME table."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG), str(PKG / "tools/supergate")]
from check_window_landing import score
from evaluate import from_dict
from supermimic_hope.core import mixed_six
from supermimic_hope.core.task import STRIKE_FRAME, FourStrokeTask, contacted_return
from supermimic_hope.core.trainer import TrainCfg, WarpSim


@torch.no_grad()
def run(config, output, fitted=None):
    cfg = from_dict(TrainCfg, json.loads(config.read_text()))
    if not cfg.task.mixed_six_revised or cfg.task.planner_replay_split != "train":
        raise ValueError("Use the revised six-stroke training recipe")
    cfg.task.causal_contract_sha256 = ""  # qualify against the assets being built
    # This verifier replays the committed reference. It can run before v3 assets exist.
    cfg.task.mixed_six_early_prepare = False
    worlds = 96
    sim = WarpSim(worlds, cfg.device, cfg.sim, seed=17)
    task = FourStrokeTask(sim, cfg.task, seed=17)
    task.reset(torch.arange(worlds, device=cfg.device))
    task.hold.zero_()
    task.causal_active.zero_()  # evaluate the known reference after the correct public stroke was selected
    task.jit_vel.zero_()
    task.jit_pos.zero_()
    if fitted is None:
        with np.load(mixed_six.ASSETS / "teachers.npz") as old, np.load(mixed_six.ASSETS / "stream_teachers_v2.npz") as extra:
            candidates = np.flatnonzero(np.isin(task.raw_bank_rows, np.union1d(old["raw"], extra["raw"])))
    else:
        with np.load(fitted) as data:
            fits = dict(data)
        raw = fits["raw"]
        candidates = np.searchsorted(task.raw_bank_rows, raw)
        if (len(raw) == 0 or np.any(np.diff(raw) <= 0) or np.any(candidates >= len(task.raw_bank_rows))
                or not np.array_equal(task.raw_bank_rows[candidates], raw)):
            raise ValueError("Each fitted demonstration must name a distinct, sorted training row")
        ix = torch.as_tensor(candidates, device=cfg.device)
        if not np.array_equal(task.q_family[ix].cpu().numpy(), fits["family"]):
            raise ValueError("Fitted motion family does not match the training row")
        for key, dest in (("delta_q", task.q_dq), ("delta_dq", task.q_ddq), ("waist", task.waist_adapter)):
            dest[ix] = torch.as_tensor(fits[key], dtype=dest.dtype, device=dest.device)
    offsets = {}
    for name in ("train", "train_boundary"):
        with mixed_six.flight_archive(name) as z:
            for raw, t in zip(z["rows"][z["match"]], z["truth"][z["match"], 0]):
                offsets[int(raw) + task.mixed_offset] = t - np.rint(t / task.dt) * task.dt
    stamps = np.arange(-5, 6)
    result = []
    for start in range(0, len(candidates), worlds):
        group = candidates[start:start + worlds]
        ix = torch.as_tensor(np.resize(group, worlds), device=cfg.device)
        # Recheck all candidates, including a previously rejected one after a refit.
        task.has_teacher[ix] = True
        task.row[:] = ix
        task.family[:] = task.q_family[ix]
        sign = torch.where(task.family % 2 == 0, 1., -1.)
        res = np.array([offsets.get(int(raw), 0.) for raw in task.raw_bank_rows[ix.cpu().numpy()]])
        offset = torch.as_tensor(res, device=cfg.device, dtype=task.q_pos.dtype)
        seen = torch.zeros_like(ix, dtype=torch.bool)
        legal = seen.clone()
        states = []
        previous = None
        for k in stamps:
            task.k.fill_(STRIKE_FRAME + int(k))
            state = task._reference()[0]
            states.append(state.cpu().numpy())
            racket = task.racket(task.kin(state), sign)
            if previous is not None:
                hit, landed, _ = contacted_return(task.q_pos[ix], task.q_vin[ix], task.q_spin[ix],
                    offset - float(k) * task.dt, previous, racket, task.dt)
                legal |= ~seen & landed
                seen |= hit
            previous = racket
        n = len(group)
        mesh = dict(touch=np.zeros((n, 1), bool), touch_time=np.full((n, 1), np.nan))
        score(stamps * task.dt, np.stack(states, 1)[:n], task.family[:n].cpu().numpy(),
              task.q_pos[ix][:n].cpu().numpy(), task.q_vin[ix][:n].cpu().numpy(), task.q_spin[ix][:n].cpu().numpy(),
              np.zeros(1), 1.95, mesh_result=mesh, arrival_offset=res[:n], table_y=-.34)
        result.extend(zip(task.raw_bank_rows[group], task.family[:n].cpu().numpy(), mesh["touch"][:,0],
                          mesh["legal"][:,0], seen[:n].cpu().numpy(), legal[:n].cpu().numpy()))
    fields = dict(zip(("raw", "family", "mesh_hit", "mesh_legal", "swept_hit", "swept_legal"), map(np.asarray, zip(*result))))
    valid = fields["swept_legal"] & fields["mesh_legal"]
    for stream in (False, True):
        mask = (fields["raw"] >= task.mixed_offset) == stream
        print("native" if stream else "static", np.bincount(fields["family"][mask & valid], minlength=6).tolist(),
              "of", np.bincount(fields["family"][mask], minlength=6).tolist(), flush=True)
    if fitted is not None:
        if not valid.any():
            raise ValueError("No fitted demonstration passed both physical scorers")
        fields = {k: v[valid] for k, v in {**fits, **fields}.items()}
    np.savez_compressed(output, **fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fitted", type=Path, help="Recheck candidate adapters and save only double-verified rows")
    args = parser.parse_args()
    run(args.config, args.output, args.fitted)
