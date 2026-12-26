"""Offline V13 teacher and input isolation checks. No trainer, optimizer or rollouts."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from supermimic_hope.core import ft48_shadow as sh


def test_public_gate_and_original_notice_only():
    n = 10
    task = SimpleNamespace(
        shadow_ready=torch.ones(n, dtype=torch.bool),
        notice=torch.full((n,), .4), q_lead=torch.tensor([.4]),
        causal=SimpleNamespace(start=torch.tensor([.4])),
        causal_pose=torch.zeros(n), causal_id=torch.zeros(n, dtype=torch.long),
        causal_active=torch.arange(n) >= 3,
        shadow_fixed=torch.tensor([1, 0]), shadow_stream=torch.tensor([2, 0]),
        professor_count=1, shadow_code=torch.tensor([-1, 3, 3]),
    )
    row = torch.zeros(n, dtype=torch.long)
    family = torch.full_like(row, 3)
    public = torch.zeros(n, 13)
    public[:,8:11] = torch.tensor([-1., 1., 4.])
    task.notice[[1, 4]] = .28
    task.shadow_ready[2] = False
    task.causal_pose[5] = 2
    public[6,8] = 1
    public[7,9] = 0
    public[8,10] = 0
    family[9] = 1
    assert sh.index(task,row,family,public).tolist() == [1,0,0,2,0,0,0,0,0,0]


def test_no_shadow_bank_on_heldout_split(tmp_path):
    t = SimpleNamespace(cfg=SimpleNamespace(planner_replay_split='heldout'))
    sh.attach(t, tmp_path/'missing.npz')
    assert not hasattr(t, 'shadow_enabled')


def test_bad_asset_rejected_before_loading(tmp_path):
    cfg = SimpleNamespace(planner_replay_split='train', v13_mask_actor_radius=True,
                          v13_region_sha256='a'*64, v13_refit='professor', v13_shadow_sha256='b'*64)
    path = tmp_path/'test'
    path.write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        sh.attach(SimpleNamespace(cfg=cfg), path)


@pytest.mark.parametrize('key', ['blind', 'second', 'third'])
def test_reject_losses_or_hand_contact_in_either_batch(key):
    pair = np.full((2,2,257), 5, np.int8)
    pair[1,0] = -1
    z = dict(blind=pair.copy(), second=pair.copy(), third=pair.copy(), restore=np.array([False, True]))
    sh.validate_batches(z)
    z[key][0,1,12] = 1
    with pytest.raises(ValueError, match='regression'):
        sh.validate_batches(z)
    z[key][0,1,12] = 5
    z[key][1,1,227] = 4
    with pytest.raises(ValueError, match='regression'):
        sh.validate_batches(z)
