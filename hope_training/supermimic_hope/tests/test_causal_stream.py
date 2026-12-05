import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic_hope.core.causal_stream import DATA, LOCK_SLOT, RADIUS_SLOT, timeline
from supermimic_hope.core.nets import Actor, CAUSAL_ARCH
from supermimic_hope.core.task import contacted_return

CFG = json.loads((DATA / "contract.json").read_text())


def event(arrival, y):
    row = np.zeros(17)
    row[[0, 4, 6, 7, 13, 14, 16]] = [arrival, 1.1, y + CFG["home_y"], 0.28, 1, 2.0, 0.7]
    return row


def test_actor_sees_cross_side_revisions_only_before_lock():
    events = np.stack(
        [event(0, -0.29), event(0.04, -0.24), event(0.08, -0.01), event(0.12, 0.01), event(0.16, -0.48)]
    )
    p = timeline(events, CFG)
    assert not p[:2, 9].any()
    assert p[2, 1] == pytest.approx(-0.29) and p[2, 8] == 0
    assert p[4, 1] == pytest.approx(-0.24) and p[4, 8] == 0
    assert p[6, 8] == 0 and p[8, 8] == -1
    assert p[12, 1] == pytest.approx(0.01)
    first = timeline(events, CFG, first_only=True)
    assert first[12, 1] == pytest.approx(-0.29)
    assert first[58, 8] == 1


def test_future_and_missing_forecasts_never_fill_an_earlier_tick():
    prefix = event(0.0, -0.29)
    a = timeline(np.stack([prefix, event(0.22, -0.55)]), CFG)
    b = timeline(np.stack([prefix, event(0.22, 0.10)]), CFG)
    np.testing.assert_array_equal(a[:13], b[:13])
    assert a[14, 1] != b[14, 1]
    assert not timeline(np.empty((0, 17)), CFG).any()


def test_lower_actor_receives_lateral_target_radius_and_hand_state():
    actor = Actor(2, (24,), architecture=CAUSAL_ARCH)
    x = torch.randn(1, 2, 110, requires_grad=True)
    normalized = x.detach().requires_grad_()
    y = actor.net(normalized, actor.active)
    assert tuple(y.shape) == (1, 31)
    lower_frame = []
    hook = actor.net.lower.register_forward_pre_hook(lambda _, args: lower_frame.append(args[0].detach()))
    actor.net(normalized, actor.active)
    hook.remove()
    frame = lower_frame[0][:, :210].reshape(1, 2, 105)
    for slot in (RADIUS_SLOT, LOCK_SLOT):
        torch.testing.assert_close(frame[..., slot], x.detach()[..., slot])
    torch.testing.assert_close(frame[..., 104], x.detach()[..., 104])


def test_contact_reward_does_not_credit_an_off_blade_ball():
    ball = torch.tensor([[0.58, -0.25, 1.0]])
    n = torch.tensor([[1.0, 0.0, 0.0]])
    zero = torch.zeros_like(n)
    rv = 2 * n
    old = (ball - 0.055 * n, rv, n)
    new = (ball, rv, n)
    hit, _, quality = contacted_return(ball, -2 * n, zero, torch.zeros(1), old, new, 0.02)
    assert hit.item() and quality.item() > 0
    missed = ball + torch.tensor([[0.0, 0.20, 0.0]])
    hit, legal, quality = contacted_return(missed, -2 * n, zero, torch.zeros(1), old, new, 0.02)
    assert not hit.item() and not legal.item() and quality.item() == 0


@pytest.mark.skipif(not os.environ.get("HOPE_CAUSAL_REPLAY_BINARY"), reason="native replay binary required")
@pytest.mark.parametrize("mode", ["first-valid", "first-valid-ft48-spin"])
def test_native_command_prefix_is_independent_of_future_exposures(mode):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/real"))
    from causal_bank import launches, camera_tracks, native

    _, _, _, p, v, w, _, _ = launches(2, 17, "train")
    tracks, _, _ = camera_tracks(p, v, w, 1.0, 18)
    for track in tracks:
        original = native(os.environ["HOPE_CAUSAL_REPLAY_BINARY"], track, mode)
        if len(original) < 4:
            continue
        k = int(round(original[1, 0] * 300)) + 1
        changed = track.copy()
        changed[k:, 1] += np.arange(len(track) - k) * 0.001
        alternate = native(os.environ["HOPE_CAUSAL_REPLAY_BINARY"], changed, mode)
        prefix = original[:, 0] < k / 300
        np.testing.assert_array_equal(original[prefix], alternate[alternate[:, 0] < k / 300])
        assert original[prefix, 13].any()
        return
    pytest.fail("No prefix with multiple forecasts")
