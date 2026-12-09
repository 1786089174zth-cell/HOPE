"""Regression for frozen same-hand updates, with the original 603233 wire revisions."""
import json

import numpy as np
import pytest

from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import replay_revision_info, timeline
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE


@pytest.fixture(scope="module")
def capture():
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    with mixed_six.flight_archive("heldout") as bank:
        i = np.flatnonzero(bank["rows"] + 277632 == 603233).item()
        start, stop = bank["offsets"][i:i + 2]
        flight = bank["packets"][start:stop]
    selector = StrokeSelector(mixed_six.sha(TREE))
    return cfg, flight, selector


def public(capture, change=None):
    cfg, original, selector = capture
    flight = original.copy()
    arrival = np.ceil((flight[:, 0] + cfg["solve_s"] + cfg["transport_s"]) / .02 - 1e-8).astype(int)
    # End on the second confirming packet, tick 31 (620 ms).
    flight = flight[arrival <= 31]
    if change == "invalid_between":
        invalid = flight[-2].copy()
        invalid[0] += .001
        invalid[13] = 0
        flight = np.insert(flight, len(flight) - 1, invalid, axis=0)
    elif change == "invalid_after":
        invalid = flight[-1].copy()
        invalid[0] += .001
        invalid[13] = 0
        flight = np.vstack((flight, invalid))
    elif change == "short_lead":
        flight[-2:, 4] = .739   # only 119 ms remaining on tick 31
    elif change == "min_lead":
        flight[-2:, 4] = .740
    elif change == "separated_times":
        flight[-1, 4] += .035
    elif change == "separated_heights":
        flight[-1, 7] += .050
    elif change == "bad_speed":
        flight[-1, 14] = 100.
    elif change == "single":
        flight = flight[:-1]
    valid = flight[:, 13] == 1
    return timeline(flight[valid], cfg, ticks=32, pose=0, early_prepare=True,
                    routes=selector.packet_routes(flight[valid], cfg),
                    **replay_revision_info(flight, cfg))


@pytest.mark.parametrize("change, recovers", [
    (None, True), ("min_lead", True), ("single", False), ("invalid_between", False),
    ("invalid_after", False), ("short_lead", False), ("separated_times", False),
    ("separated_heights", False), ("bad_speed", False),
])
def test_only_confirmed_clock_moves(capture, monkeypatch, change, recovers):
    monkeypatch.setenv("HOPE_EXPERIMENT_TWO_PACKET", "1")
    seq = public(capture, change)
    assert seq[30, 6] == pytest.approx(.6383065) and seq[30, 10] == 1
    assert seq[31, 6] - seq[30, 6] == pytest.approx(.06 if recovers else 0., abs=1e-7)
    np.testing.assert_array_equal(np.delete(seq[31], 6), np.delete(seq[30], 6))


def test_a_keeps_frozen_clock(capture, monkeypatch):
    monkeypatch.delenv("HOPE_EXPERIMENT_TWO_PACKET", raising=False)
    seq = public(capture)
    np.testing.assert_array_equal(seq[31], seq[30])
