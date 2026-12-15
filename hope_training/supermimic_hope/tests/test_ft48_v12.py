"""V12 regression tests. No checkpoint, network, or GPU needed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from supermimic_hope.core import ft48_v12 as v
from supermimic_hope.core.task import contacted_return


def test_only_successful_full_size_smoke_can_launch(tmp_path, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    import train_ft48_v12 as launcher

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(__version__="test"))
    calls = []
    failure = True

    def fake_run(cmd, *, check):
        assert check and "--large" in cmd and cmd[cmd.index("--home") + 1] == "mixed"
        calls.append(cmd)
        if failure and "--smoke" in cmd:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(launcher, "subprocess", SimpleNamespace(run=fake_run))
    args = ["--output", str(tmp_path / "fresh"), "--wandb"]
    with pytest.raises(subprocess.CalledProcessError):
        launcher.launch(["--launch", *args])
    assert len(calls) == 3
    failure = False
    calls.clear()
    launcher.launch(["--verify-only", *args])
    assert len(calls) == 3
    calls.clear()
    launcher.launch(["--launch", *args])
    assert len(calls) == 4 and "--prepare" in calls[0] and "--check-only" in calls[1]
    assert "--smoke" in calls[2] and "--smoke" not in calls[3]
    assert calls[2][-2:] == [str(tmp_path / "fresh-smoke"), "--wandb"]
    assert calls[3][-2:] == [str(tmp_path / "fresh"), "--wandb"]


def test_ema_comparison_points_survive_full_training():
    from pathlib import Path

    from supermimic_hope.core.trainer import expired_checkpoints

    recipe = Path(__file__).resolve().parents[1] / "configs/ft48_v12_fresh_s17.json"
    cfg = json.loads(recipe.read_text())
    points = cfg["keep_iterations"]
    saves = [Path("model_1.pt"), Path("model_best.pt"), Path("model_2.pt.tmp")]
    for it in range(cfg["save_interval"], cfg["max_iterations"] + 1, cfg["save_interval"]):
        saves.append(Path(f"model_{it}.pt"))
        for old in expired_checkpoints(saves, cfg["keep_periodic"], points):
            saves.remove(old)
    assert set(saves) == {Path(f"model_{i}.pt") for i in (*points, 99000, 99500, 100000)} | {
        Path("model_best.pt"),
        Path("model_2.pt.tmp"),
    }
    assert {52500, 79000} <= set(points)
    assert not expired_checkpoints(saves, 0, ())


def test_sampling_is_conditional_and_preserves_profile():
    count = 96
    idx = torch.arange(count)
    x = SimpleNamespace(
        rows=idx,
        intercept=torch.zeros(count, 3),
        incoming=torch.zeros(count, 6),
        notice_lead=torch.tensor([0.18, 0.22, 0.28, 0.32, 0.41, 0.55]).repeat(16),
        pose_tables=torch.ones(3, count, 1, 12),
    )
    groups = (idx // 6) % 4
    x.intercept[:, 2] = torch.tensor([1.1, 1.3, 0.9, 1.1])[groups]
    x.incoming[:, 0] = torch.tensor([4.1, 4.1, 3.0, 3.0])[groups]
    gen = torch.Generator().manual_seed(17)
    for home in ("center", "offset", "mixed"):
        sampler = v.Sampler(x, 48, np.zeros(48), home, "train")
        for i, bound in enumerate((0, 10000, 30000, 70000)):
            sampler.update(bound)
            rows = sampler.draw(*torch.rand((2, 60000), generator=gen))
            if home != "mixed":
                assert (sampler.center[rows] == v.PROFILES[home]).all()
            assert np.allclose(np.bincount(groups[rows]) / len(rows), v.WEIGHTS[i], atol=0.008)
            assert np.allclose(np.bincount(sampler.bins[rows]) / len(rows), v.NOTICE, atol=0.008)


def test_independent_velocity_gradient_even_if_face_error_large():
    normal = torch.tensor([[0.5, 0.0, 0.8660254]], requires_grad=True)
    vel = torch.tensor([[1.1, 0.2, 0.0]], requires_grad=True)
    cmd = torch.tensor([[1.6, 0.0, 0.0]])
    active = torch.ones(1)
    r, _ = v.contact_bonus(normal, vel, cmd, active, torch.tensor([False]))
    r.backward()
    assert vel.grad[0, 0] > 0 and vel.grad[0, 1] < 0 and normal.grad[0, 2] < 0
    assert v.contact_bonus(normal, vel, cmd, active * 0, torch.tensor([True]))[0].item() == 0
    assert v.tracking(normal, vel, cmd, torch.tensor([0.11])).item() == 0


def test_profile_changes_only_legal_boundary_and_spin_affects_surface():
    q = torch.tensor([[0.58, 0.58, 1.1]]).repeat(2, 1)
    n = torch.tensor([[1.0, 0.0, 0.0]]).repeat(2, 1)
    v0 = torch.tensor([[3.0, 0.0, 2.0]]).repeat(2, 1)
    zero = q * 0
    pre = q + torch.tensor([-0.05, -0.04, 0.0])
    curr = q + torch.tensor([-0.01, -0.04, 0.0])
    impact = []
    hit, legal, xy, _ = contacted_return(
        q,
        -2 * n,
        zero,
        zero[:, 0],
        (pre, v0, n),
        (curr, v0, n),
        0.02,
        table_y=torch.tensor([0.0, -0.34]),
        angular=(zero, zero),
        physical_details=True,
        impact=impact,
    )
    assert hit.all() and torch.allclose(xy[0], xy[1])
    assert legal.tolist() == [True, False], xy
    spun = []
    contacted_return(
        q, -2 * n, zero, zero[:, 0], (pre, v0, n), (curr, v0, n), 0.02, angular=(n * 10, n * 10), impact=spun
    )
    assert torch.allclose(spun[1][:, 2] - impact[1][:, 2], torch.full((2,), 0.4), atol=0.002)


def test_missing_metrics_and_unplayed_attempts():
    totals = torch.zeros(14, 10)
    out = {}
    v.report(totals, out)
    assert "v12_mid_fast_legal_rate" not in out and "v12/mid_fast_legal_rate" not in out
    assert "v12/mid_fast_attempts" in out and not out["v12/mid_fast_attempts"]


def test_live_archive_lossless_integrity_and_split():
    meta = json.loads((v.ASSETS / "v12_bank.json").read_text())
    parents = set()
    for name, sha in meta["files"].items():
        for split in ("train", "heldout"):
            data = v.read_part(v.ASSETS / name, sha, split)
            assert not parents.intersection(data["parent"])
            parents.update(data["parent"])
            table = data["tables"]
            assert (table[:, :, 0, 10] == data["codes"] + 1).all()
            ticks = (table[:, :, :, 9] > 0).sum(-1) - 1
            assert np.allclose(
                ticks * 0.02 + data["contact_offset"][:, None], data["notice"][:, None], atol=1e-5
            )
            assert np.isfinite(data["parameters"][np.arange(len(table))[:, None], data["codes"]]).all()
    assert len(parents) == sum(sum(x["groups"]) for x in meta["splits"].values())
    with pytest.raises(ValueError, match="hash mismatch"):
        v.read_part(v.ASSETS / name, "f" * 64, "train")


def test_compact_exact_across_pose_and_chunk_boundaries():
    a = torch.arange(3 * 8195 * 2 * 2, dtype=torch.float32).reshape(3, 8195, 2, 2)
    a[:, ::2, 1] = a[:, ::2, 0]
    events, index = v.compact(a)
    assert torch.equal(events[index], a)
    assert len(events) < index.numel()


def test_mature_6144_training_distribution_and_handoff():
    import os

    if os.getenv("FT48_V12_GPU_TEST") != "1":
        pytest.skip("requires GPU and seed-17 replay input")
    from pathlib import Path

    import train  # noqa: F401 - set dependency paths as in the trainer
    from evaluate import from_dict
    from supermimic_hope.core.task import STRIKE_FRAME
    from supermimic_hope.core.trainer import FourStrokeTask, TrainCfg, WarpSim

    cfg = from_dict(
        TrainCfg,
        json.loads((Path(__file__).resolve().parents[1] / "configs/ft48_v12_fresh_s17.json").read_text()),
    )
    cfg.num_envs = 6144
    os.environ.update(HOPE_EXPERIMENT_TWO_PACKET="1", HOPE_COHERENT_TWO_PACKET="1")
    sim = WarpSim(cfg.num_envs, cfg.device, cfg.sim, seed=17)
    t = FourStrokeTask(sim, cfg.task, seed=17)
    ids = torch.arange(t.N, device=cfg.device)
    t.set_training_iteration(30000)
    t.reset(ids, initial=True)
    assert (t.notice_mix, t.rally_mix) == (0.0, 0.40)
    u = t.v12_sampler
    totals = torch.zeros((4, 6), device=cfg.device)
    for _ in range(24):
        t._new_mixed_question(ids)
        traces = t.causal_id[t.causal_active]
        group = u.group[traces]
        totals += torch.bincount(group * 6 + u.bins[traces], minlength=24).view(4, 6)
        assert (t.causal.rows[traces] == t.row[t.causal_active]).all()
        assert torch.equal(t.family[t.causal_active], t.q_family[t.causal.rows[traces]])
        # Wire code zero is valid for a flight without a public commitment.
        unknown = torch.zeros(t.N, 12, device=cfg.device)
        fallback = t._reference_family(unknown)
        assert torch.equal(fallback, t.family) and ((fallback >= 0) & (fallback < 6)).all()
    print("physical draws", totals.int().tolist())
    torch.testing.assert_close(
        totals.sum(1) / totals.sum(), totals.new_tensor(v.WEIGHTS[2]), rtol=0, atol=0.008
    )
    t.hold.zero_()
    t.wait.fill_(-1)
    t.k.fill_(STRIKE_FRAME + 5)
    before = t.flight_serial.clone()
    state = sim.state().clone()
    for step in range(7):
        t.advance()
        moved = (before != t.flight_serial).float().mean().item()
        if step == 0:
            assert moved == 0.0
        elif step < 6:
            assert 0.21 < moved < 0.29
        else:
            assert 0.36 < moved < 0.44
        assert torch.isfinite(t.tape()["obs_tvel"]).all()
    print("handoff fraction", moved, "peak memory MiB", torch.cuda.max_memory_allocated() / 2**20)
    torch.testing.assert_close(sim.state(), state)
