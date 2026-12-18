"""V13 fixed split action alternatives must not leak to stream or heldout."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic_hope.core.ft48_forehand import approved, attach, fixed_family, teacher_pair


def test_strict_win_with_guard_and_accuracy():
    codes = np.full((10, 2, 21), 5, np.int8)
    codes[:, 0, 2:4] = 4
    errors = np.zeros((10, 2, 3))
    lead = np.full(10, .405)
    codes[1, 1, 4] = 1  # lost an original legal even though total improved
    codes[2, 0, 4], codes[2, 1, 4] = 1, 4
    errors[3, 1, 0] = 1.001
    errors[4, 1, 1] = .081
    errors[5, 1, 2] = 5.01
    lead[6] = .379
    codes[7, 1, 0] = 4
    codes[8, 1] = codes[8, 0]
    errors[9, 1, 0] = np.nan
    np.testing.assert_array_equal(approved(codes, errors, lead), np.arange(10) == 0)
    with pytest.raises(ValueError):
        approved(codes[:, :, :-1], errors, lead)


def test_unchanged_stream_and_short_notice_and_fallback():
    route = torch.tensor([[2, 3, 100], [-1, -1, -1]])
    row = torch.tensor([0, 0, 0, 0, 1, 0])
    family = torch.tensor([3, 3, 3, 3, 3, 1])
    stream = torch.tensor([False, True, False, False, False, False])
    notice = torch.tensor([.405, .405, .40, .16, .405, .405])
    lead = torch.full_like(notice, .405)
    proposed = fixed_family(route, row, family, stream, notice, lead)
    assert proposed.tolist() == [2, 3, 3, 3, 3, 1]
    old = torch.arange(6, dtype=torch.int32)
    assert teacher_pair(route, row, proposed, stream, notice, lead, old).tolist() == [100,1,2,3,4,5]
    # A public forehand commitment on the very same row must retain its old teacher.
    assert teacher_pair(route, row, torch.full_like(row, 2), stream, notice, lead, old)[1] == 1


def test_split_and_checksum_gate(tmp_path):
    task = SimpleNamespace(cfg=SimpleNamespace(planner_replay_split='heldout'))
    attach(task, 'unneeded', tmp_path)
    assert not hasattr(task, 'fixed_forehands')
    task.cfg.planner_replay_split = 'train'
    (tmp_path/'fixed-train.npz').write_bytes(b'wrong file')
    with pytest.raises(ValueError, match='checksum'):
        attach(task, 'x', tmp_path)
