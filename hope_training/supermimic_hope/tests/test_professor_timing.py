"""V10 timing transfer and training-only supplement."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.professor_timing import design
from supermimic_hope.core.verified_strokes import apply_timing_ik


def config():
    configs = Path(__file__).resolve().parents[1]/"configs"
    return json.loads((configs/"ft48_timing_fresh_s17.json").read_text())["task"]


def sources():
    clips = []
    for i, name in enumerate(six.NAMES):
        path = (six.BASE if i in (0, 1, 3) else six.ASSETS)/(name+".npz")
        with np.load(path) as z:
            clips.append(np.c_[z["body_pos_w"][:, 0], z["body_quat_w"][:, 0],
                               z["body_lin_vel_w"][:, 0], z["body_ang_vel_w"][:, 0],
                               z["joint_pos"], z["joint_vel"]])
    return np.stack(clips)


def test_professor_clock_preserves_standing_controls_contact_and_stance():
    source = sources()
    saved = source.copy()
    cfg = config()
    assert cfg["professor_timing"] and cfg["shared_forehands"]
    assert all(cfg["complete_lead"][f] == cfg["minimum_lead"][f] == .50 for f in (2, 4))
    ref, weights = design(source, cfg["minimum_lead"], cfg["complete_lead"])
    np.testing.assert_array_equal(source, saved)
    np.testing.assert_array_equal(ref[[0, 1, 3, 5]], source[[0, 1, 3, 5]])
    np.testing.assert_array_equal(ref[[2, 4], 55:66], saved[[2, 4], 55:66])
    np.testing.assert_allclose(weights[60], [1., 0., 0., 1.])
    np.testing.assert_allclose(weights[:36], 0., atol=1e-10)
    np.testing.assert_allclose(weights[109:], 0., atol=1e-10)
    joints = [2, 5, 8, 13, 18, 22, 24, 26, 28, 30]
    for offset in (13, 44):
        idx = np.array(joints)+offset
        np.testing.assert_allclose(ref[2][:, idx], ref[4][:, idx], atol=1e-6)
    assert np.max(np.abs(ref[2, :, 23]-ref[4, :, 23])) > .10
    assert np.max(np.abs(ref[[2, 4], :, 44:])) < 16.
    assert np.isfinite(ref).all()
    np.testing.assert_allclose(np.linalg.norm(ref[[2, 4], :, 3:7], axis=-1), 1., atol=2e-6)
    for f in (2, 4):
        moving = np.max(abs(ref[f, :, 13:44]-source[0, 0, 13:44]), axis=1) > 1e-4
        assert not moving[:35].any() and moving[35:40].any() and not moving[109:].any()
    with pytest.raises(ValueError, match="Recalibrate"):
        design(source, (.38, .60))


def test_training_patch_requires_exact_parent_and_does_not_update_other_teachers():
    cfg = SimpleNamespace(**config())
    with np.load(six.ASSETS/"timing_ik.npz") as z:
        raw = np.unique(z["raw"])
        n = len(z["raw"])
        pairs = np.zeros((len(raw), 6), np.int32)
        pairs[np.searchsorted(raw, z["raw"]), z["family"]] = np.arange(1, n+1)
        params = np.vstack((np.zeros((1, 17), np.float32), z["previous"]))
        lifts = np.r_[np.zeros(1, np.float32), z["old_lift"]]
        apply_timing_ik(cfg, raw, pairs, params, lifts)
        assert not params[0].any() and lifts[0] == 0
        np.testing.assert_array_equal(params[1:], z["params"])
        np.testing.assert_array_equal(lifts[1:], z["amp"])
        with pytest.raises(ValueError, match="original IK"):
            apply_timing_ik(cfg, raw, pairs, params, lifts)
        cfg.planner_replay_split = "heldout"
        with pytest.raises(ValueError, match="split"):
            apply_timing_ik(cfg, raw, pairs, params, lifts)
