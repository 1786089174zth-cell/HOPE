"""The public planner stream changes independently of the scored strike."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from supermimic_hope.core.planner_replay import PlannerReplay, packet_table


def test_revision_timing_velocity_and_freeze():
    # A 50 Hz controller consumes at most the most recent new packet per tick.
    # The last packet was published inside the frozen window.
    events = np.array([[0., 0, .1, 1, 1, 0, 0, .20],
                       [.061, 0, .2, 1, 2, 0, 0, .20],
                       [.079, 0, .3, 1, 3, 0, 0, .20],
                       [.181, 0, .4, 1, 4, 0, 0, .20]])
    ticks, tape = packet_table(events, .02, 60)
    assert ticks == 10
    np.testing.assert_allclose(tape[7, [1, 3]], [-.3, -3])
    np.testing.assert_allclose(tape[6, [1, 3]], [-.1, -1])
    np.testing.assert_equal(tape[0], tape[6])


def test_revised_deadline_is_bounded_and_used_for_freeze():
    events = np.array([[0., 0, 0, 1, 1, 0, 0, .16],
                       [.04, 0, 0, 1, 2, 0, 0, .34],
                       [.20, 0, 0, 1, 3, 0, 0, .30]])
    _, tape = packet_table(events, .02, 60)
    # Deadline moves from .16 to .22 (60 ms cap). At .20 it is too late to revise.
    assert abs(tape[13, 6] + .08) < 1e-6
    np.testing.assert_equal(tape[0], tape[13])


def test_heldout_flights_and_single_packet_control():
    root = PKG.parents[1] / 'research/return_planner/20261130-spin'
    train, held = [PlannerReplay(root, .02, 60, split, 'cpu') for split in ('train', 'heldout')]
    assert (len(train.flights), len(held.flights)) == (77, 17)
    assert set(train.flights).isdisjoint(held.flights)
    for replay in (train, held):
        assert all(len(pool) for pool in replay.sides.values())
        assert not replay.tables[0].any()
        assert torch.isfinite(replay.tables).all()
        assert replay.tables[:, :, 3:6].abs().max() > .05
        initial = replay.first_packet
        assert not initial[0].any()
        assert (initial != replay.tables[:, 0]).any()
        sample = replay.draw(torch.tensor([0, 1]), torch.tensor([.5, .5]), torch.tensor([True, False]))
        assert sample[0] in replay.sides[1] and sample[1] == 0

@pytest.mark.skipif(os.environ.get("SUPERMIMIC_GPU_AUDIT") != "1", reason="opt-in MuJoCo-Warp replay audit")
def test_same_ball_revisions_only_change_public_observation():
    from supermimic_hope.core.sim import WarpSim, SimCfg
    from supermimic_hope.core.task import FourStrokeTask, TaskCfg, STRIKE_FRAME

    sim = WarpSim(8, "cuda:0", SimCfg(), seed=17)
    task = FourStrokeTask(sim, TaskCfg(planner_replay_probability=1.0), seed=17)
    task.reset(torch.arange(sim.N, device=sim.device), initial=True)
    replay = task.planner_replay
    # Pick a recorded revision at which both position and velocity change.
    changes = replay.tables[:, 1:] - replay.tables[:, :-1]
    eligible = (changes[:, :, :3].abs().amax(2) > 1e-4) & (changes[:, :, 3:6].abs().amax(2) > 1e-4)
    trace, tick = eligible.nonzero()[0].tolist()
    task.hold.zero_()
    task.planner_trace.fill_(trace)

    def sample(ticks, first_only):
        task.cfg.planner_first_packet_only = first_only
        task.k.fill_(STRIKE_FRAME - ticks)
        task._tape = None
        return task.tape()

    early = sample(tick + 1, False)
    later = sample(tick, False)
    control = sample(tick, True)
    for name in ("tpos", "tvel", "vin", "spin"):
        torch.testing.assert_close(early[name], later[name])
    for name in ("ref", "tts", "tpos", "tvel", "vin", "spin"):
        torch.testing.assert_close(later[name], control[name])
    for name in ("obs_tpos", "obs_tvel"):
        assert not torch.equal(early[name], later[name])
    torch.testing.assert_close(control["obs_tts"] - control["tts"], replay.first_packet[trace, 6].expand_as(control["tts"]))
    torch.testing.assert_close(later["obs_tts"] - later["tts"], replay.tables[trace, tick, 6].expand_as(later["tts"]))
