"""V11 rollout, clock and command invariants. No trained weights required."""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic_hope.core import ft48_v11 as v, mixed_six
from supermimic_hope.core.causal_stream import DATA, timeline
from supermimic_hope.core.task import STRIKE_FRAME, unplayed_steps

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RECIPE = json.loads((CONFIGS / "ft48_v11_fresh_s17.json").read_text())


def test_v10_motion_and_ik_unchanged_and_pose_clocks_shared():
    old = json.loads((CONFIGS / "ft48_timing_fresh_s17.json").read_text())["task"]
    cfg = RECIPE["task"]
    for k in old:
        if "ik_" in k or "sha256" in k or k in ("minimum_lead", "complete_lead", "waist_overspeed"):
            assert cfg[k] == old[k], k
    contract = v.receiver(json.loads((mixed_six.ASSETS / "contract_v2.json").read_text()))
    for pose in range(3):
        for f in (2, 4):
            assert contract["pose_lock_lead_s"][pose][f] == (.42 if pose == 2 else .38)
            assert contract["style_switch_lead_s"][pose][f] == (.38 if pose == 2 else .34)
    for key in ("targets", "packets"):
        with v.asset(key, cfg["v11_" + key]) as data:
            if key == "targets":
                assert data["skip"].sum() == 292 and len(data["raw"]) == 5943
                assert np.linalg.norm(data["old"] - data["velocity"], axis=1).max() <= .35
                assert np.array_equal(data["old"][data["skip"]], data["velocity"][data["skip"]])
            else:
                assert len(data["take"]) == 164763


def test_v11_edge_equality_and_local_override():
    cuts = [np.asarray(row, dtype="f4") for row in v.EDGES]
    rows = np.asarray(list(itertools.product(*[np.r_[a[0]-1, a] for a in cuts])), dtype="f4")
    np.testing.assert_array_equal(v.low_cells(rows), np.arange(len(rows)))
    for f in range(6):
        result = v.route(rows, np.full(len(rows), f))
        changed = np.flatnonzero(result != f)
        np.testing.assert_array_equal(changed, v.LOW if f in (0, 2) else [])
        assert (result[changed] == 1).all()


def test_notice_time_preserved_for_natural_short_balls_and_warmup():
    assert v.curriculum(9999) == (0., 0., 0.)
    assert v.curriculum(10000) == (.10, 0., 0.)
    assert v.curriculum(30000) == v.curriculum(100000) == (.20, .02, .25)
    lead = torch.tensor([.16, .25, .34, .48, .40, .35])
    ticks = torch.full((6,), 3)
    result = v.delayed_lead(lead, torch.arange(6), torch.tensor([0., 0., 0., .2, 0., 0.]), .2, ticks)
    torch.testing.assert_close(result, torch.tensor([.16, .24, .32, .48, .34, .29]))
    assert torch.all(result <= lead)


def test_atomic_clock_rejects_new_position_and_velocity_on_large_jump():
    cfg = json.loads((DATA / "contract.json").read_text())
    packet = np.zeros((2, 17))
    packet[:, [0, 4, 6, 7, 13, 14, 16]] = [
        [0, 1.1, -.29 + cfg["home_y"], .28, 1, 2., .7],
        [.04, 1.18, -.32 + cfg["home_y"], .28, 1, 2.1, .7]]
    legacy = timeline(packet, cfg)
    assert legacy[4, 1] == pytest.approx(-.32)
    cfg["v11"] = True
    actual = timeline(packet, cfg)
    np.testing.assert_allclose(actual[4, [1, 3, 6]], [-.29, 2., 1.1])
    packet[1, 4] = 1.16
    np.testing.assert_allclose(timeline(packet, cfg)[4, [1, 3, 6]], [-.32, 2.1, 1.16])


def test_first_visible_contact_direction_and_drive():
    theta = torch.tensor([0., .2, .5, 0., 0.], requires_grad=True)
    vec = torch.stack((theta.cos(), theta.sin(), theta*0), -1)
    cmd = torch.tensor([[2., 0., 0.]]).expand_as(vec)
    velocity = cmd.clone()
    velocity[3, 0] += 1.
    mask = torch.tensor([1., 1., 1., 1., 0.])
    value, _ = v.contact_bonus(vec, velocity, cmd, mask, torch.ones_like(mask))
    assert value[0] > value[1] > value[2] > value[4] == 0 and value[0] > value[3]
    value.sum().backward()
    assert theta.grad.isfinite().all() and theta.grad[1] < 0
    hit = torch.ones((3, 2), dtype=torch.bool)
    allowed = unplayed_steps(hit, torch.tensor([[1, 4], [1, 4], [2, 4]]), torch.tensor([0, 1]))
    assert allowed.tolist() == [[True, False], [False, False], [True, False]]


def test_angle_denominator_follows_attempts_across_log_windows():
    cache = torch.full((4,), -1.)
    cos = torch.tensor([5., 25., 40., 15.]).deg2rad().cos()
    # Third hit started at contact and will never be a complete attempt.
    hit = torch.tensor([True, True, True, False])
    early = v.completed_angles(cache, cos, hit, torch.zeros_like(hit))
    assert not early.any()
    done = torch.tensor([True, True, False, True])
    late = v.completed_angles(cache, cos, torch.zeros_like(hit), done)
    torch.testing.assert_close(late, torch.tensor([2., 30., 1., 1.]), atol=1e-4, rtol=0)


@pytest.mark.skipif(os.getenv("FT48_V11_GPU_TEST") != "1", reason="needs GPU and verified V8 input archive")
def test_mature_rollout_handoff():
    import train  # SuperMimic dependency paths
    from evaluate import from_dict
    from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask, WarpSim
    cfg = from_dict(TrainCfg, RECIPE)
    sim = WarpSim(cfg.num_envs, cfg.device, cfg.sim, seed=cfg.seed)
    t = FourStrokeTask(sim, cfg.task, seed=cfg.seed)
    assert [len(rows) for rows in t.short_ready_rows] == [19, 658]
    ids = torch.arange(t.N, device=cfg.device)
    t.reset(ids, initial=True)
    t.set_training_iteration(30000)
    assert (t.notice_mix, t.certified_mix, t.rally_mix) == (.20, .02, .25)
    t.hold.zero_()
    t.wait.fill_(-1)
    t.k.fill_(STRIKE_FRAME + 5)
    old = t.flight_serial.clone()
    state = sim.state().clone()
    t.advance()
    assert torch.equal(old, t.flight_serial)
    t.advance()
    changed = t.flight_serial != old
    assert .18 < changed.float().mean() < .32
    assert (t.flight_serial[changed] == old[changed]+1).all()
    assert (t.k[~changed] == STRIKE_FRAME+7).all()
    streaming = changed & t.causal_active
    assert streaming.any() and (changed & ~streaming).any()
    torch.testing.assert_close(t.notice[streaming], t.causal.start[t.causal_id[streaming]])
    torch.testing.assert_close(sim.state(), state)
    assert not t.ball_outcomes[changed].any()
    assert torch.isfinite(t.tape()["obs_tvel"]).all()
    print("handoffs", int(changed.sum()), "stream", int(streaming.sum()))
