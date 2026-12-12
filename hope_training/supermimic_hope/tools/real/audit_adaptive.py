"""Seeded v6/v7 sampler and open-loop PD audit. No actor, learning or physical ball score."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entry_replica import CpuSim, from_dict
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask
from supermimic_hope.core.task import STRIKE_FRAME


class Probe(CpuSim):
    @property
    def qpos(self):
        return torch.tensor(np.stack([d.qpos for d in self.data]), dtype=torch.float32)


@torch.inference_mode()
def audit(recipe):
    cfg = from_dict(TrainCfg, json.loads(recipe.read_text()))
    torch.manual_seed(cfg.seed)
    n = 24
    sim = Probe(n, "cpu", contact="training", friction=float(np.mean(cfg.sim.friction)), handoff=0,
                overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio})
    sim.cfg = cfg.sim
    sim.qids = torch.tensor(sim.ix["qpos"])
    task = FourStrokeTask(sim, cfg.task, seed=cfg.seed)
    ids = torch.arange(n)
    task.reset(ids)
    task.set_training_iteration(30000)
    assert task.adaptive and abs(float(task.face_width) - cfg.task.face_final_std) < 1e-6
    fixed = []
    for _ in range(128):
        task._new_mixed_question(ids)
        stream = task.causal_active
        assert torch.equal(task.notice[stream], task.causal.start[task.causal_id[stream]])
        assert (task.notice[~stream] <= task.q_lead[task.row[~stream]]).all()
        fixed.extend(task.notice[~stream].tolist())
    hist = np.histogram(np.rint(np.array(fixed) / task.dt), [0, 11, 13, 16, 20, np.inf])[0]
    assert (hist > 0).all(), (hist, task.dt, max(fixed), task.q_lead.max())
    report = dict(seed=cfg.seed, environments=n, fixed_notice_histogram=hist.tolist(),
                  fixed_notice_boundaries_ms=[220,260,320,400], stream_count=n*128-len(fixed),
                  fixed_teacher_counts=[len(a) for a in task.teacher_pools], trials=[])
    task.hold.zero_()
    task.entry.fill_(-1)
    task.jit_pos.zero_()
    task.jit_vel.zero_()
    if cfg.task.smooth_forehands:
        # Exercise both activation paths on the same model and the public (estimated) clock.
        task.causal_active.fill_(True)
        task.causal_id[:] = torch.cat([pool[:4] for pool in task.stream_teacher_pools])
        task.causal_pose.fill_(0)
        packets = task.causal.tables[task.causal_id]
        first = torch.where(packets[:, :, 9] > 0, torch.arange(packets.shape[1]), 0).amax(1)
        task.k[:] = STRIKE_FRAME - first
        task._tape = None
        expected = task.first_forecast[task.causal_id]
        torch.testing.assert_close(task.tape()["obs_tts"], expected)
        for tick in range(STRIKE_FRAME+1):
            task.k.fill_(tick)
            task._tape = None
            assert torch.isfinite(task.tape()["ref"]).all()
        report["stream_reference_frames"] = int(n*(STRIKE_FRAME+1))
    task.family[:] = ids // 4
    task.row[:] = torch.cat([pool[torch.randperm(len(pool))[:4]] for pool in task.teacher_pools])
    task.causal_active.zero_()
    task.direct.zero_()
    task.free.zero_()
    report["raw_rows"] = task.raw_bank_rows[task.row.numpy()].tolist()
    for ticks in (11, 12, 20, 30):
        task.notice.fill_(ticks*task.dt)
        for compact in ((0., .30) if ticks <= 12 and not cfg.task.smooth_forehands else (0.,)):
            sim.set_state(ids, task.hold_ref.expand(n, -1))
            task.cfg.compact_notice_s = compact
            peak = torch.zeros(n)
            for remaining in range(ticks, -1, -1):
                task.k.fill_(STRIKE_FRAME - remaining)
                task._tape = None
                tape = task.tape()
                ref = tape["ref"]
                peak = torch.maximum(peak, ref[:, 44+task.stroke_joints].abs().amax(1))
                if remaining:
                    sim.step(ref[:, 13:44].clamp(task.soft_lo, task.soft_hi))
            s = sim.state()
            zeros = torch.zeros((n, 31))
            rewards, info = task.reward(s, zeros, zeros, tape, detail=True)
            assert torch.isfinite(rewards).all() and "racket_steady" in info["terms"]
            penalty = info["terms"]["waist_overspeed"]
            assert ((penalty <= 0) & (penalty >= cfg.task.waist_overspeed)).all()
            assert not penalty[tape["public_face_sign"] > 0].any()
            angles = torch.rad2deg(info["racket_cos"].clamp(-1,1).acos())
            for f in range(6):
                j = task.family == f
                report["trials"].append(dict(stroke=f+1, notice_ms=20*ticks, compact=bool(compact),
                    peak_reference_rad_s=float(peak[j].max()), min_base_z_m=float(s[j,2].min()),
                    median_position_cm=float(info["racket_pos_err"][j].median()*100),
                    median_face_deg=float(angles[j].median())))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = audit(args.recipe)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in results.items() if k != "trials"})
