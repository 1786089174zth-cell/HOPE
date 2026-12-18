"""V13 paired controls. No CUDA or checkpoint required."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic_hope.core.ft48_region import require_all_training_pairs
from supermimic_hope.core.task import FourStrokeTask


def test_exact_pose_union_and_missing_teacher():
    # Two poses choose the same forehand for row 0, two different ones for row 1.
    table = np.array([[3, 1, 0], [3, 5, 0], [0, 0, 0]], dtype=np.int8)
    ids, families = np.array([1, 0, 1]), np.array([4, 2, 0])
    require_all_training_pairs(table, ids, families)
    with pytest.raises(ValueError, match="missing=1"):
        require_all_training_pairs(table, ids[1:], families[1:])
    with pytest.raises(ValueError, match="extra=1"):
        require_all_training_pairs(table, np.append(ids, 2), np.append(families, 0))


def test_forecast_ablation_changes_only_one_feature_no_noise_or_clock_drift():
    cfg = SimpleNamespace(noise_gyro=.01, noise_joint_pos=.01, noise_joint_vel=.01, target_noise=.01)
    task = SimpleNamespace(cfg=cfg, active=torch.ones(31), _mocap_noise=.01, _mocap_rpy_noise=.01)
    radius = torch.tensor([0., .111, .091, .063, .027])
    n = len(radius)
    s = torch.zeros((n, 75))
    s[:, 3] = 1
    t = dict(forecast_radius=radius.clone(), hand_locked=torch.tensor([0., -7., -8., 4., 3.]),
             tts=torch.ones(n), obs_tts=torch.linspace(.5, .1, n), q0=torch.ones(n,31),
             obs_tpos=torch.ones(n,3), obs_tvel=torch.ones(n,3), mocap_hold=torch.zeros(n),
             mocap_pose=s[:,:7], mocap_bias=torch.zeros(n,3), mocap_rpy=torch.zeros(n,3),
             idle=torch.zeros(n))
    def draw(mask):
        cfg.v13_mask_actor_radius = mask
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            h = torch.stack([FourStrokeTask.frame(task, s, torch.ones(n, 31), t) for _ in range(10)], dim=1)
            return h, torch.get_rng_state()
    a, rng = draw(False)
    b, other = draw(True)
    assert a.shape == b.shape == (n,10,110) and torch.equal(rng, other)
    assert torch.equal(a[:,:,76], radius[:,None].expand(-1,10))
    assert torch.equal(b[:,:,81], t["hand_locked"][:,None].expand(-1,10))
    a[:,:,76] = 0.
    assert torch.equal(a,b)
    assert torch.equal(t["forecast_radius"], radius)
