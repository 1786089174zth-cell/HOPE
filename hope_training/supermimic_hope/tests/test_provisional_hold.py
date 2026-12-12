"""HOPE_PROVISIONAL_HOLD_PACKETS holds the actor-visible provisional stroke (column 11) only."""
import json

import numpy as np
import pytest

from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.causal_stream import hold_provisional, provisional_hold_packets, timeline

STRIKE_S = 0.9


@pytest.fixture(scope="module")
def cfg():
    return json.loads((six.ASSETS / "contract_v2.json").read_text())


def flight(cfg, lateral):
    """One valid packet per 20 ms control tick, the public strike point at ``lateral`` from HOME."""
    events = np.zeros((len(lateral), 17))
    events[:, 0] = 0.1 + 0.02 * np.arange(len(lateral))
    events[:, 4] = STRIKE_S
    events[:, 6] = np.asarray(lateral) + cfg["home_y"]
    events[:, 7] = 1.0 - cfg["table_z"]
    events[:, 13] = 1
    events[:, 14:17] = [1.5, 0.0, 0.5]
    return events


def replay(cfg, lateral, monkeypatch, hold=None):
    if hold is None:
        monkeypatch.delenv("HOPE_PROVISIONAL_HOLD_PACKETS", raising=False)
    else:
        monkeypatch.setenv("HOPE_PROVISIONAL_HOLD_PACKETS", str(hold))
    return timeline(flight(cfg, lateral), cfg, ticks=46, early_prepare=True)


# Lanes either side of the hand split (-0.275): stand forehand (code 1) and stand backhand (code 2).
FH, BH = -0.30, -0.25


def test_hold_rule():
    assert hold_provisional(-1, 3, -1, 0, 2) == (3, -1, 0)  # first packet is shown at once
    assert hold_provisional(0, 1, -1, 0, 2) == (0, 1, 1)    # a new stroke waits
    assert hold_provisional(0, 1, 1, 1, 2) == (1, -1, 0)    # and is shown on agreement
    assert hold_provisional(0, 1, 3, 1, 2) == (0, 1, 1)     # a different newcomer restarts the count
    assert hold_provisional(0, 0, 1, 1, 2) == (0, -1, 0)    # the shown stroke clears the waiting one
    assert hold_provisional(0, 1, -1, 0, 1) == (1, -1, 0)   # hold 1 is the trained behaviour


def test_unset_and_one_keep_every_packet(cfg, monkeypatch):
    lateral = [FH, BH] * 20
    base = replay(cfg, lateral, monkeypatch)
    np.testing.assert_array_equal(base, replay(cfg, lateral, monkeypatch, hold=0))
    np.testing.assert_array_equal(base, replay(cfg, lateral, monkeypatch, hold=1))
    # The trained column follows the latest packet until the hand is fixed.
    before_lock = np.flatnonzero((base[:, 9] == 1) & (base[:, 8] == 0))
    assert len(set(base[before_lock, 11])) == 2


def test_only_the_provisional_column_changes(cfg, monkeypatch):
    lateral = [FH, BH] * 20
    base = replay(cfg, lateral, monkeypatch)
    held = replay(cfg, lateral, monkeypatch, hold=2)
    np.testing.assert_array_equal(np.delete(base, 11, axis=1), np.delete(held, 11, axis=1))
    before_lock = np.flatnonzero((held[:, 9] == 1) & (held[:, 8] == 0))
    assert len(before_lock) > 3
    np.testing.assert_array_equal(held[before_lock, 11], held[before_lock[0], 11])


def test_agreeing_packets_switch(cfg, monkeypatch):
    held = replay(cfg, [FH] * 3 + [BH] * 3 + [FH] * 34, monkeypatch, hold=2)
    visible = np.flatnonzero(held[:, 9] == 1)
    first = visible[0]
    assert held[first + 3, 11] == held[first, 11]  # first backhand packet is held back
    assert held[first + 4, 11] != held[first, 11]  # the second one is shown
    assert held[first + 4, 11] % 2 == 0          # even codes are backhand strokes


def test_held_stroke_matches_the_fixed_hand(cfg, monkeypatch):
    lateral = [FH, BH] * 20
    held = replay(cfg, lateral, monkeypatch, hold=3)
    locked = np.flatnonzero(held[:, 8] != 0)
    assert len(locked)
    for row in held[locked]:
        if row[10] == 0:
            assert (1 if int(row[11]) % 2 else -1) == row[8]


@pytest.mark.parametrize("packed,receiver", [({"provisional_hold_packets": 2}, None), ({}, "3")])
def test_expanded_tables_match_hold(tmp_path, monkeypatch, packed, receiver):
    from supermimic_hope.core.expanded_flights import ExpandedFlights, file_sha
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(packed))
    monkeypatch.setenv("HOPE_EXPANDED_PLANNER_BANK", str(tmp_path))
    monkeypatch.delenv("HOPE_EXPERIMENT_TWO_PACKET", raising=False)
    if receiver is None:
        monkeypatch.delenv("HOPE_PROVISIONAL_HOLD_PACKETS", raising=False)
    else:
        monkeypatch.setenv("HOPE_PROVISIONAL_HOLD_PACKETS", receiver)
    with pytest.raises(ValueError, match="provisional-stroke hold"):
        ExpandedFlights(file_sha(manifest), "")


@pytest.mark.parametrize("raw", ["-1", "two", "1.5"])
def test_invalid_setting(monkeypatch, raw):
    monkeypatch.setenv("HOPE_PROVISIONAL_HOLD_PACKETS", raw)
    with pytest.raises(ValueError, match="non-negative integer"):
        provisional_hold_packets()
