"""Use the two opposite-hand packets actually confirmed at 400 ms on shot 832916."""
import json

import numpy as np
import pytest

from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.causal_stream import replay_revision_info, timeline
from supermimic_hope.core.expanded_flights import ExpandedFlights, file_sha
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE


@pytest.fixture(scope="module")
def case():
    cfg = json.loads((six.ASSETS / "contract_v2.json").read_text())
    with np.load(six.FT48) as ft, six.flight_archive("heldout") as bank:
        i = np.flatnonzero(bank["rows"] + len(ft["qualified"]) == 832916).item()
        sl = slice(*bank["offsets"][i:i + 2])
        packets = bank["packets"][sl]
    return cfg, packets, StrokeSelector(six.sha(TREE))


def replay(case, *, velocity_y=None, pair_deadline=None):
    cfg, packets, selector = case
    packets = packets[packets[:, 0] + cfg["transport_s"] + cfg["solve_s"] <= .400000001].copy()
    valid = packets[:, 13] == 1
    routes = selector.packet_routes(packets[valid], cfg)
    if velocity_y is not None:
        packets[-1, 15] = velocity_y
    if pair_deadline is not None:
        packets[-2:, 4] = pair_deadline
    frames = timeline(packets[valid], cfg, ticks=21, pose=0, early_prepare=True, routes=routes,
                      **replay_revision_info(packets, cfg))
    return frames, packets[-1]


def test_confirmed_tuple_and_legacy_mode(case, monkeypatch):
    monkeypatch.setenv("HOPE_EXPERIMENT_TWO_PACKET", "1")
    monkeypatch.delenv("HOPE_COHERENT_TWO_PACKET", raising=False)
    old, _ = replay(case)
    monkeypatch.setenv("HOPE_COHERENT_TWO_PACKET", "1")
    new, event = replay(case)
    cfg = case[0]
    np.testing.assert_array_equal(old[:20], new[:20])
    np.testing.assert_allclose(new[20, :7], [cfg["plane_x"], event[6] - cfg["home_y"],
                               event[7] + cfg["table_z"], *event[14:17], event[4]], atol=1e-6)
    np.testing.assert_array_equal(old[20, 8:], new[20, 8:])
    assert old[20, 6] == pytest.approx(.562077)
    assert new[20, 6] == pytest.approx(.707928, abs=1e-6)
    np.testing.assert_array_equal(old[20, 3:6], old[19, 3:6])
    monkeypatch.delenv("HOPE_EXPERIMENT_TWO_PACKET")
    off, _ = replay(case)
    np.testing.assert_array_equal(off[20], off[19])


@pytest.mark.parametrize("override", [{"velocity_y": 1.48}, {"pair_deadline": .428}])
def test_confirmed_tuple_fits_locked_hand_and_remaining_time(case, monkeypatch, override):
    # The wire-side range allows this speed, but the locked backhand does not.
    # The alternative deadline is still in the future but inside the final freeze window.
    monkeypatch.setenv("HOPE_EXPERIMENT_TWO_PACKET", "1")
    monkeypatch.delenv("HOPE_COHERENT_TWO_PACKET", raising=False)
    old, _ = replay(case, **override)
    assert old[20, 2] != old[19, 2]
    monkeypatch.setenv("HOPE_COHERENT_TWO_PACKET", "1")
    new, _ = replay(case, **override)
    np.testing.assert_array_equal(new[20], new[19])


@pytest.mark.parametrize("new_bank,new_receiver", [(True, False), (False, True)])
def test_expanded_tables_match_receiver(tmp_path, monkeypatch, new_bank, new_receiver):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"coherent_two_packet": new_bank}))
    monkeypatch.setenv("HOPE_EXPANDED_PLANNER_BANK", str(tmp_path))
    monkeypatch.setenv("HOPE_EXPERIMENT_TWO_PACKET", "1")
    monkeypatch.setenv("HOPE_COHERENT_TWO_PACKET", str(int(new_receiver)))
    with pytest.raises(ValueError, match="different two-packet rules"):
        ExpandedFlights(file_sha(manifest), "")
