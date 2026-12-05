import json

import numpy as np
import pytest

from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import timeline


def test_original_ft48_rows_survive_reassignment_and_holdout():
    records = []
    for split in ("train", "heldout"):
        bank, adapter, ids, teachers, n, offset = mixed_six.load_bank(split)
        records.append(ids[:n])
        assert len(set(adapter["family"][:n])) == 6
        assert set(adapter["family"][:n][teachers[:n]]) == set(range(6))
        assert np.all(ids[n:] >= offset)
        with np.load(mixed_six.FT48) as original:
            for key in (
                "target_position_offset",
                "target_velocity",
                "incoming_velocity",
                "incoming_spin",
                "time_to_strike",
            ):
                np.testing.assert_array_equal(bank[key][:n], original[key][ids[:n]])
    train, heldout = records
    assert not np.intersect1d(train, heldout).size
    with np.load(mixed_six.FT48) as original:
        np.testing.assert_array_equal(np.union1d(train, heldout), np.flatnonzero(original["qualified"]))


@pytest.mark.parametrize("y,code", [(-0.919, 5), (-0.51, 3), (-0.33, 1), (-0.21, 2), (0.02, 6), (0.659, 4)])
def test_locked_six_stroke_is_causal_and_survives_revisions(y, code):
    cfg = json.loads((mixed_six.ASSETS / "contract.json").read_text())
    events = np.zeros((2, 17))
    events[:, [4, 7, 13, 14, 16]] = [0.38, 0.30, 1, 1.8, 0.7]
    events[:, 0] = [0, 0.08]
    events[:, 6] = np.array([y, (-0.29 if y <= -0.275 else 0.09)]) + cfg["home_y"]
    seq = timeline(events, cfg)
    assert not seq[:2, 9].any()
    assert seq[2, 10] == seq[6, 10] == code
    assert seq[6, 1] == pytest.approx(events[1, 6] - cfg["home_y"])
    assert seq[2, 8] == (1 if code in (1, 3, 5) else -1)
