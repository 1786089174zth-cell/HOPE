"""Preflight a completed expansion through the GPU training sampler, public tape and paired reference."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG))
import train
from evaluate import from_dict
from supermimic_hope.core import mixed_six as six
from supermimic_hope.core import verified_strokes
from supermimic_hope.core.expanded_flights import file_sha
from supermimic_hope.core.task import FourStrokeTask, STRIKE_FRAME
from supermimic_hope.core.trainer import TrainCfg, WarpSim


@torch.inference_mode()
def check(config, folder):
    os.environ["HOPE_EXPANDED_PLANNER_BANK"] = str(folder)
    cfg = from_dict(TrainCfg, json.loads(config.read_text()))
    cfg.task.verified_selector_sha256 = six.sha(verified_strokes.TREE)
    cfg.task.mixed_six_ik_sha256 = six.sha(six.ASSETS / "ik_eligibility.npz")
    cfg.task.expanded_planner_sha256 = file_sha(folder / "manifest.json")
    n = 6
    sim = WarpSim(n, cfg.device, cfg.sim, seed=17)
    task = FourStrokeTask(sim, cfg.task, seed=17)
    causal = task.causal
    raw = np.load(folder / "row.npy")
    ix = np.searchsorted(task.raw_bank_rows, raw)
    np.testing.assert_array_equal(task.raw_bank_rows[ix], raw)
    meta = json.loads((folder/"manifest.json").read_text())
    start = len(causal.raw_rows) - len(raw)
    np.testing.assert_array_equal(causal.raw_rows[start:], raw)
    np.testing.assert_array_equal(causal.rows[start:].cpu().numpy(), ix)
    idx = torch.arange(n, device=cfg.device)
    pools = torch.cat(causal.pools)
    real = pools[pools >= start]
    assert torch.equal(torch.sort(real).values, torch.arange(start, start+len(raw), device=cfg.device))
    teacher_counts = [int((pool >= start).sum()) for pool in task.stream_teacher_pools]
    codes = np.load(folder / "codes.npy")
    parameters = np.load(folder / "parameters.npy", mmap_mode="r")
    pairs = task.teacher_pairs
    for begin in range(0, len(ix), 2048):
        sl = slice(begin, min(len(ix),begin+2048))
        sampled_pairs = pairs[ix[sl]].cpu().numpy()
        available = np.isfinite(parameters[sl]).all(axis=2)
        np.testing.assert_array_equal(sampled_pairs != 0, available)
        np.testing.assert_array_equal(task.teacher_params[sampled_pairs[available]].cpu().numpy(), parameters[sl][available])
        for pose in range(codes.shape[1]):
            np.testing.assert_array_equal(causal.pose_tables[pose,start+sl.start:start+sl.stop,0,10].cpu().numpy(),
                                          codes[sl,pose] + 1)
    task.reset(idx)
    drawn = []
    for _ in range(100):
        task._new_mixed_question(idx)
        drawn.extend(task.causal_id[task.causal_active].tolist())
    drawn = [int(causal.raw_rows[i]) for i in drawn if i >= start]
    assert drawn
    examples = []
    for pose in range(codes.shape[1]):
        selected = [np.flatnonzero(codes[:,pose] == f)[0] for f in range(6)]
        trace = torch.as_tensor(start+np.asarray(selected),device=cfg.device)
        task.causal_id[:] = trace
        task.row[:] = causal.rows[trace]
        task.family[:] = task.q_family[task.row]
        task.causal_pose.fill_(pose)
        task.causal_active.fill_(True)
        task.hold.zero_()
        task.entry.fill_(-1)
        task.k.fill_(STRIKE_FRAME)
        task._tape = None
        tape = task.tape()
        assert tape["family"].tolist() == list(range(6))
        assert tape["hand_locked"].tolist() == list(range(1,7))
        assert tape["stroke_reference"].tolist() == [1.]*n
        for i in range(n):
            actual = (tape["ref"][i]-task.clip[i,STRIKE_FRAME]).cpu().numpy()
            joints = task.arm.cpu().numpy()
            waist = task.waist_joints.cpu().numpy()
            np.testing.assert_allclose(np.r_[actual[13+waist],actual[13+joints],actual[44+joints]],
                                       parameters[selected[i],i],atol=2e-5)
        action = torch.zeros(n,31,device=cfg.device)
        _,info = task.reward(tape["ref"],action,action,tape,detail=True)
        torch.testing.assert_close(info["terms"]["stroke_imitation"], torch.full((n,),cfg.task.stroke_imitation,device=cfg.device))
        examples.append(raw[selected].tolist())
    with six.flight_archive("heldout") as z:
        eval_rows = z["rows"][z["match"]] + task.mixed_offset
    if len(eval_rows)!=852 or np.intersect1d(eval_rows,raw).size:
        raise ValueError("Held-out suite differs")
    return dict(manifest=cfg.task.expanded_planner_sha256, bank_rows=task.bank_rows, new_rows=len(raw),
                total_unique_regular_drawable=int(np.unique(causal.raw_rows[pools.cpu().numpy()]).size),
                total_unique_regular_and_revision_drawable=int(np.unique(causal.raw_rows[torch.cat([pools,*causal.revisions]).cpu().numpy()]).size),
                total_unique_teacher_drawable=int(np.unique(causal.raw_rows[torch.cat(task.stream_teacher_pools).cpu().numpy()]).size),
                parents=meta["totals"]["parents"], new_regular_pool_by_family=[int((p>=start).sum()) for p in causal.pools],
                new_teacher_pool_by_family=teacher_counts, new_draws_in_600_mixed_questions=len(drawn),
                distinct_in_those_draws=len(set(drawn)), examples_by_pose=examples,
                heldout_continuous=len(eval_rows), envs=n, seed=17, updates=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("receipt", type=Path)
    args=parser.parse_args()
    report=check(args.config, args.bank)
    args.receipt.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
