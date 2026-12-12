import torch

from supermimic_hope.core import mixed_six
from supermimic_hope.core.task import RIGHT_ARM


def test_only_change_waist_and_racket_arm_before_the_impact_stencil():
    clip = torch.randn((6, 140, 75), generator=torch.Generator().manual_seed(23))
    hold = clip[1, 0].clone()
    out = clip.clone()
    mixed_six.shape_forehands(out, hold)
    changed = torch.zeros_like(out, dtype=torch.bool)
    for f in (2, 4):
        for j in (2, 5, 8, *RIGHT_ARM):
            changed[f, :55, 13+j] = changed[f, :55, 44+j] = True
            if j != 2:
                assert out[f, 30, 13+j] == hold[13+j]
                assert out[f, 30, 44+j] == 0
        assert (out[f, :, 15] - clip[f, :, 15]).abs().max() <= .080001
        assert torch.equal(out[f, :27, 15], clip[f, :27, 15])
        assert not torch.equal(out[f], clip[f])
    assert torch.equal(out[~changed], clip[~changed])


def test_short_and_long_notice_preserve_original():
    lead = torch.tensor([.22, .26, .34, .36, .64, .66, .70, .74, .90])
    for i in range(6):
        actual = mixed_six.use_smooth_forehand(lead, torch.full_like(lead, i))
        assert actual.tolist() == [False, False, False, i in (2, 4), i in (2, 4),
                                   i == 4, i == 4, False, False]


def test_fast_notice_switch_has_exact_bounds_and_same_weights_for_both_forehands():
    lead = torch.tensor([.20, .34, .36, .38, .40, .42, .44, .46, .70, .9])
    expected = torch.tensor([0., 0., 1., 1., .65, .45, .25, 0., 0., 0.])
    for f in range(6):
        weight = mixed_six.shared_forehand_weight(lead, torch.full_like(lead, f))
        assert torch.equal(weight, expected if f in (2, 4) else torch.zeros_like(lead))


def test_real_shared_forehands_preserve_contact_and_other_strokes():
    import numpy as np

    source = torch.zeros(6, 140, 75)
    for f in (1, 2, 4):
        path = (mixed_six.BASE if f == 1 else mixed_six.ASSETS)/(mixed_six.NAMES[f]+".npz")
        with np.load(path) as z:
            source[f, :, 13:44] = torch.tensor(z["joint_pos"])
            source[f, :, 44:] = torch.tensor(z["joint_vel"])
    saved = source.clone()
    fast = mixed_six.shared_forehands(source, source[1, 0])
    assert torch.equal(source, saved)
    slow = saved.clone()
    mixed_six.shape_forehands(slow, source[1, 0], yaw=(-.06, -.06))
    swing = [base+j for base in (13, 44) for j in (2, 5, 8, *RIGHT_ARM)]
    untouched = [base+j for base in (13, 44) for j in (11, 12, 16, 17, 21, 23, 25, 27, 29)]
    for _, strength in mixed_six.SHARED_FOREHAND_BLENDS:
        ref = slow.lerp(fast, strength)
        assert torch.isfinite(ref).all()
        assert torch.equal(ref[[0, 1, 3, 5]], saved[[0, 1, 3, 5]])
        assert torch.equal(ref[:, 55:], saved[:, 55:])
        assert torch.equal(ref[:, :, untouched], saved[:, :, untouched])
        assert torch.equal(ref[2, :, swing], ref[4, :, swing])
        assert not torch.equal(ref[2, 41:55, swing], saved[2, 41:55, swing])
        assert not torch.equal(ref[2, 41:55, 23], ref[4, 41:55, 23])


def test_shared_recipe_reuses_v8_assets_without_shortening_fixed_notices():
    import json
    from pathlib import Path

    configs = Path(__file__).resolve().parents[1]/"configs"
    v8 = json.loads((configs/"ft48_reachable_fresh_s17.json").read_text())
    v9 = json.loads((configs/"ft48_shared_fresh_s17.json").read_text())
    assert v8["task"]["fixed_notice_weights"]
    assert v9["task"] == dict(v8["task"], shared_forehands=True, fixed_notice_weights=[],
                              shared_ik_sha256=mixed_six.sha(mixed_six.ASSETS/"shared_ik.npz"))
    assert v9["resume"] is None


def test_follow_through_lift_and_recovery_have_consistent_velocities():
    t = torch.tensor([-.10, .0, .10, .17, .4, .61, .88, 1.19, 1.56, 1.58], dtype=torch.float64)
    rest = torch.arange(10, dtype=t.dtype)*.02
    speed = torch.ones((len(t), 10), dtype=t.dtype)*.06

    def sample(time, f):
        return mixed_six.recover_forehands(time, torch.full_like(time, f), torch.full_like(time, .24),
                                            time[:, None]*speed, speed, rest)

    for f in (2, 4):
        q, v = sample(t, f)
        torch.testing.assert_close(q[:3], t[:3, None]*speed[:3])
        torch.testing.assert_close(v[:3], speed[:3])
        assert abs(q[4, 3] - (.4*.06-.24)) < 1e-7
        torch.testing.assert_close(q[-2:], rest.expand(2, -1))
        torch.testing.assert_close(v[-2:], torch.zeros_like(v[-2:]))
        h = 1e-6
        derivative = (sample(t+h, f)[0] - sample(t-h, f)[0])/(2*h)
        torch.testing.assert_close(v, derivative, atol=1e-7, rtol=1e-6)
    for f in (0, 1, 3, 5):
        q, v = sample(t, f)
        torch.testing.assert_close(q, t[:, None]*speed)
        torch.testing.assert_close(v, speed)


def test_shared_patch_only_updates_bound_training_teachers():
    import json
    import numpy as np
    import pytest
    from pathlib import Path
    from types import SimpleNamespace
    from supermimic_hope.core.verified_strokes import apply_shared_ik

    recipe = Path(__file__).resolve().parents[1]/"configs/ft48_shared_fresh_s17.json"
    cfg = SimpleNamespace(**json.loads(recipe.read_text())["task"])
    with np.load(mixed_six.ASSETS/"shared_ik.npz") as z:
        raw, family, ok = z["raw"], z["family"], z["valid"]
        previous, current, amp = z["previous"], z["params"], z["amp"]
    pairs = np.zeros((len(raw), 6), dtype=np.int32)
    pairs[np.arange(len(raw)), family] = np.arange(1, len(raw)+1)
    params = np.vstack([np.zeros((1, 17), np.float32), previous])
    lift, rejected = apply_shared_ik(cfg, raw, family, pairs, params, len(raw))
    np.testing.assert_array_equal(rejected, np.flatnonzero(~ok))
    np.testing.assert_array_equal(params[1:][ok], current[ok])
    np.testing.assert_array_equal(params[1:][~ok], previous[~ok])
    np.testing.assert_array_equal(lift[1:], amp)
    assert lift[0] == 0 and not params[0].any()
    with pytest.raises(ValueError, match="base IK"):
        apply_shared_ik(cfg, raw, family, pairs, params, len(raw))
    cfg.planner_replay_split = "heldout"
    with pytest.raises(ValueError, match="split"):
        apply_shared_ik(cfg, raw, family, pairs, params, len(raw))
