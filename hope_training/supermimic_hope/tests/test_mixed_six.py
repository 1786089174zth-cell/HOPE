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


def test_revised_hand_prepares_before_committing_to_a_same_side_style():
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    events = np.zeros((5, 17))
    events[:, [4, 7, 13, 14, 16]] = [1., .30, 1, 1.8, .7]
    events[:, 0] = [0, .02, .10, .18, .20]
    events[:, 6] = cfg["home_y"] + np.array([-.57, -.56, -.20, -.78, -.79])
    schedule = timeline(events, cfg)
    assert schedule[3, 8] == 1 and schedule[3, 10] == 0
    assert schedule[7, 1] == pytest.approx(-.56)  # later opposite hand is discarded
    assert schedule[11, 1] == pytest.approx(-.78) and schedule[11, 10] == 0
    assert schedule[12, 10] == 0  # two certain revisions, no spurious confirmations on robot ticks
    lock = np.flatnonzero(schedule[:, 10])[0]
    assert lock > 12 and schedule[lock, 10] == 5
    np.testing.assert_array_equal(schedule[:7], timeline(events[:2], cfg)[:7])


def test_revised_native_teacher_identity_and_mesh_certificate():
    with np.load(mixed_six.ASSETS / "stream_teachers_v2.npz") as saved:
        assert set(saved["family"]) == {2, 4}
        assert len(np.unique(saved["raw"])) == len(saved["raw"])
        assert min(saved["net_clearance"]) > .02 and min(saved["clearance"]) >= .01
        assert np.isfinite(saved["waist"]).all()
        assert np.all((saved["landing_xy"][:, 0] > 1.95) & (saved["landing_xy"][:, 0] < 3.32))
        ids = saved["raw"]
    bank, adapter, rows, taught, n, _ = mixed_six.load_bank("train", revised=True)
    ix = np.searchsorted(rows, ids)
    assert np.all(rows[ix] == ids) and np.all(ix >= n) and taught[ix].all()
    np.testing.assert_array_equal(adapter["family"][ix], mixed_six.styles(bank["target_position_offset"][ix, 1]))
    _, _, heldout, _, _, _ = mixed_six.load_bank("heldout", revised=True)
    assert not np.intersect1d(heldout, ids).size


@pytest.mark.skipif(os.environ.get("SUPERMIMIC_GPU_AUDIT") != "1", reason="requires a MuJoCo-Warp task")
def test_revised_sampler_and_pending_pose_use_public_packets():
    import torch
    from supermimic_hope.core.sim import SimCfg, WarpSim
    from supermimic_hope.core.task import FourStrokeTask, TaskCfg, STRIKE_FRAME

    cfg = TaskCfg(assets="assets/mixed_six_ft48", mixed_six_revised=True, causal_stream_probability=.4,
                  minimum_lead=(.5, .6, .86, .64, .86, .74), complete_lead=(.58, .72, .86, .96, .86, .74),
                  short_notice_probability=(0.,) * 6)
    sim = WarpSim(192, "cuda:0", SimCfg(), seed=17)
    task = FourStrokeTask(sim, cfg, seed=17)
    ids = torch.arange(sim.N, device=sim.device)
    task.reset(ids)
    for iteration in (0, 5000):
        task.set_training_iteration(iteration)
        task._new_question(ids)
        task.k.fill_(STRIKE_FRAME)
        task.hold.zero_()
        task._tape = None
        taught = task.tape()["stroke_reference"].bool()
        if iteration == 0:
            assert taught.all()
            assert task.family[task.causal_active].unique().numel() == 6
        else:
            assert (~taught).any() and taught.any()

    table = task.causal.pose_tables[0]
    row, tick = ((table[:, :, 8] != 0) & (table[:, :, 10] == 0)).nonzero()[0]
    task.causal_id[:] = row
    task.causal_pose.zero_()
    task.causal_active.fill_(True)
    task.k[:] = STRIKE_FRAME - tick
    task._tape = None
    before = task.tape()
    s = sim.state()
    zeros = torch.zeros_like(task.q0)
    frame = task.frame(s, zeros, before, noise=False)
    assert (before["hand_locked"] < 0).all() and not before["stroke_reference"].any()
    assert not task.reward(s, zeros, zeros, before, detail=True)[1]["terms"]["stroke_imitation"].any()
    # Replacing the private score/teacher row cannot disclose the answer during the public hand-only phase.
    task.row[:] = task.teacher_pools[1][0]
    task.family[:] = task.q_family[task.row]
    task._tape = None
    after = task.tape()
    torch.testing.assert_close(after["ref"], before["ref"])
    torch.testing.assert_close(task.frame(s, zeros, after, noise=False), frame)
