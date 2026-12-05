import json
import os
import subprocess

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
        np.testing.assert_array_equal(
            np.union1d(train, heldout), np.flatnonzero(original["qualified"])
        )


@pytest.mark.parametrize(
    "y,code", [(-0.919, 5), (-0.51, 3), (-0.33, 1), (-0.21, 2), (0.02, 6), (0.659, 4)]
)
def test_locked_six_stroke_is_causal_and_survives_revisions(y, code):
    cfg = json.loads((mixed_six.ASSETS / "contract.json").read_text())
    events = np.zeros((2, 17))
    events[:, [4, 7, 13, 14, 16]] = [0.24, 0.30, 1, 1.8, 0.7]
    events[:, 0] = [0, 0.08]
    events[:, 6] = np.array([y, (-0.29 if y <= -0.275 else 0.09)]) + cfg["home_y"]
    seq = timeline(events, cfg)
    assert not seq[:2, 9].any()
    assert seq[2, 10] == seq[6, 10] == code
    assert seq[6, 1] == pytest.approx(events[1, 6] - cfg["home_y"])
    assert seq[2, 8] == (1 if code in (1, 3, 5) else -1)


def test_borderline_hand_can_change_during_measured_preparation_window():
    cfg = json.loads((mixed_six.ASSETS / "contract.json").read_text())
    events = np.zeros((2, 17))
    events[:, [4, 7, 13, 14, 16]] = [0.40, 0.30, 1.0, 1.8, 0.7]
    events[:, 0] = [0, 0.02]
    events[:, 6] = np.array([-0.29, -0.24]) + cfg["home_y"]
    neutral, backhand = (timeline(events, cfg, pose=i) for i in (0, 2))
    assert neutral[2, 8] == 0 and neutral[3, 8] == -1
    assert backhand[2, 8] == 1 and backhand[3, 8] == 1


def test_unseen_edge_flights_and_paired_late_replay():
    with (
        mixed_six.flight_archive("train") as train,
        mixed_six.flight_archive("heldout") as test,
        mixed_six.flight_archive("heldout_late") as late,
    ):
        assert not np.intersect1d(train["rows"], test["rows"]).size
        for key in (
            "rows",
            "truth",
            "match",
            "incoming",
            "target_velocity",
            "edge_generated",
        ):
            np.testing.assert_array_equal(test[key], late[key])
        for bank, count in ((train, 384), (test, 128)):
            selected = bank["edge_generated"] & bank["match"]
            assert selected.sum() == count
            y = bank["truth"][selected, 2] + 0.4225
            assert (
                y.min() >= 0.50
                and y.max() <= 0.66
                and np.histogram(y, bins=np.linspace(0.50, 0.66, 9))[0].min() > 0
            )


@pytest.mark.skipif(
    not os.environ.get("HOPE_CAUSAL_REPLAY_BINARY"),
    reason="native replay binary required",
)
def test_stored_ft48_flights_match_native_camera_and_scoring_solvers(monkeypatch):
    monkeypatch.syspath_prepend(
        str(mixed_six.ROOT / "hope_training/supermimic_hope/tools/real")
    )
    from causal_bank import camera_tracks, launches, native, replay_command

    binary = os.environ["HOPE_CAUSAL_REPLAY_BINARY"]
    with mixed_six.flight_archive("heldout") as bank:
        truth, incoming, matched = bank["truth"], bank["incoming"], bank["match"]
        edge = bank["edge_generated"]
        selection = np.r_[
            np.flatnonzero(matched & ~edge)[::31], np.flatnonzero(matched & edge)[::8]
        ]
        scoring = np.column_stack((truth[selection, 1:], incoming[selection]))
        result = subprocess.run(
            replay_command(binary, "score-truth"),
            input=scoring.tobytes(),
            stdout=subprocess.PIPE,
            check=True,
        )
        targets = np.frombuffer(result.stdout, dtype=np.float64).reshape(-1, 4)
        assert (targets[:, 0] == 1).all()
        np.testing.assert_array_equal(
            targets[:, 1:], bank["target_velocity"][selection]
        )

        specification = json.loads(
            (
                mixed_six.ROOT
                / "research/return_planner/dual_causal/heldout/summary.json"
            ).read_text()
        )
        seed = specification["seed"]
        ids, _, _, pos, vel, spin, _, _ = launches(
            specification["candidates_per_family"], seed, "heldout"
        )
        tracks, _, _ = camera_tracks(pos, vel, spin, 1.0, seed + 1)
        offsets, packets = bank["offsets"], bank["packets"]
        for i in np.flatnonzero(
            matched[: len(ids)] & (np.diff(offsets[: len(ids) + 1]) > 4)
        )[::93]:
            assert ids[i] == bank["rows"][i]
            forecast = native(binary, tracks[i], "first-valid-ft48-spin")
            np.testing.assert_array_equal(
                forecast, packets[offsets[i] : offsets[i + 1]]
            )


def test_heldout_training_loader_delivers_every_actor_visible_flight():
    from supermimic_hope.core.causal_stream import CausalBank
    from supermimic_hope.core.task import STRIKE_FRAME

    _, _, raw, _, _, offset = mixed_six.load_bank("heldout")
    bank = CausalBank(
        "heldout", "delayed", False, raw, "cpu", 0.02, STRIKE_FRAME, mixed_offset=offset
    )
    contract = json.loads((mixed_six.ASSETS / "contract.json").read_text())
    with mixed_six.flight_archive("heldout") as archive:
        packets, offsets, truth = (
            archive["packets"],
            archive["offsets"],
            archive["truth"],
        )
        matched = np.flatnonzero(archive["match"])
        np.testing.assert_array_equal(bank.raw_rows, archive["rows"][matched] + offset)
        for j, i in enumerate(matched):
            flight = packets[offsets[i] : offsets[i + 1]]
            strike = int(np.rint(truth[i, 0] / 0.02))
            seq = timeline(flight[flight[:, 13] == 1], contract, ticks=strike + 1)
            ticks = min(strike, STRIKE_FRAME) + 1
            np.testing.assert_array_equal(
                bank.tables[j, :ticks, 8:].numpy(), seq[-ticks:, 8:][::-1]
            )
        assert (bank.first_side != 0).sum().item() == 581
