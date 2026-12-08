import json
import os
import subprocess

import numpy as np
import pytest

from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import timeline


@pytest.mark.parametrize("split", ["train", "heldout"])
def test_ik_eligibility_requires_the_complete_ordered_source_split(split):
    _, _, raw, _, _, _ = mixed_six.load_bank(split)
    mask, digest = mixed_six.ik_eligibility(split, raw)
    assert mask.any() and not mask.all()
    with pytest.raises(ValueError, match="does not match"):
        mixed_six.ik_eligibility(split, raw[::-1], digest)
    with pytest.raises(ValueError, match="differs"):
        mixed_six.ik_eligibility(split, raw, "stale audit")
    assert mixed_six.legal_return_summary(0, 0)["legal_return_rate"] is None


@pytest.mark.skipif(os.environ.get("SUPERMIMIC_GPU_AUDIT") != "1", reason="requires a MuJoCo-Warp task")
@pytest.mark.parametrize("split", ["train", "heldout"])
def test_ik_sampling_keeps_all_heldout_rows_and_filters_every_training_pool(split):
    import torch
    from supermimic_hope.core.sim import SimCfg, WarpSim
    from supermimic_hope.core.task import FourStrokeTask, TaskCfg

    cfg = TaskCfg(assets="assets/mixed_six_ft48", mixed_six_revised=True, mixed_six_early_prepare=True,
                  mixed_six_ik_sha256=mixed_six.sha(mixed_six.ASSETS / "ik_eligibility.npz"),
                  planner_replay_split=split, causal_stream_probability=.4,
                  minimum_lead=(.5, .6, .86, .64, .86, .74), complete_lead=(.58, .72, .86, .96, .86, .74),
                  short_notice_probability=(0.,) * 6)
    sim = WarpSim(128, "cuda:0", SimCfg(), seed=17)
    task = FourStrokeTask(sim, cfg, seed=17)
    valid, _ = mixed_six.ik_eligibility(split, task.raw_bank_rows)
    train = split == "train"
    allowed = valid if train else np.ones_like(valid)
    fixed = torch.cat([pool[0] for pool in task.bin_pools]).cpu().numpy()
    np.testing.assert_array_equal(np.sort(fixed), np.flatnonzero(allowed[:task.professor_count]))
    assert allowed[torch.cat(task.teacher_pools).cpu().numpy()].all()
    regular = torch.cat(task.causal.pools)
    with mixed_six.flight_archive(split) as z:
        raw = z["rows"][z["match"]] + task.mixed_offset
    expected = raw[allowed[np.searchsorted(task.raw_bank_rows, raw)]]
    np.testing.assert_array_equal(np.sort(task.causal.raw_rows[regular.cpu().numpy()]), np.sort(expected))
    if train:
        traces = torch.cat([*task.causal.revisions, *task.stream_teacher_pools])
        assert valid[task.causal.rows[traces].cpu().numpy()].all()
        ids = torch.arange(sim.N, device=sim.device)
        for iteration in (0, 5000):
            task.set_training_iteration(iteration)
            for _ in range(16):
                task._new_question(ids)
                assert valid[task.row.cpu().numpy()].all()
    else:
        np.testing.assert_array_equal(task.heldout_ik_verified.cpu().numpy(), valid)
        assert (~valid[task.causal.rows.cpu().numpy()]).any()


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
        np.testing.assert_array_equal(bank.raw_rows[bank.first_side.numpy() == 0], [864802])


def test_first_position_margin_latches_on_acceptance_for_one_flight():
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    events = np.zeros((5, 17))
    events[:, [4, 7, 13, 14, 16]] = [1.2, .30, 1, 1.8, .7]
    events[:, 0] = [0, .02, .04, .06, .34]
    upper = cfg["position_support"][1][3]
    events[:, 6] = cfg["home_y"] + upper + np.array([.051, .045, .04, .025, .03])
    events[1, 14] = 100.  # Position alone cannot override the velocity gate.
    seq = timeline(events, cfg, early_prepare=True)
    assert not seq[:4, 9].any()
    assert np.all(seq[4:, 9] == 1)
    np.testing.assert_allclose(seq[4:, 1], upper + .04)  # Also after the gap.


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


def test_provisional_stroke_follows_only_accepted_packets_until_commitment():
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    events = np.zeros((10, 17))
    events[:, [4, 7, 13, 14, 16]] = [1., .30, 1, 1.8, .7]
    events[:, 0] = [0., .02, .04, .06, .08, .10, .12, .14, .18, .94]
    events[:, 6] = cfg["home_y"] + np.array([-.29, -.26, -.08, -.07, -.31, .39, .38, .37, -.20, .48])
    seq = timeline(events, cfg, early_prepare=True)
    np.testing.assert_array_equal(seq[:, :11], timeline(events, cfg))
    assert not seq[:2, 9:].any()
    # FH to BH before the side is fixed, then left-load to step before the style is fixed.
    np.testing.assert_array_equal(seq[2:6, 11], [1, 2, 6, 6])
    np.testing.assert_array_equal(seq[2:6, 8], [0, 0, 0, -1])
    assert seq[6, 1] == pytest.approx(-.07)  # the opposite side is now rejected
    assert seq[7, 11] == 4 and seq[8, 10] == 0 and seq[9, 10] == 4
    assert seq[11, 1] == pytest.approx(-.20) and seq[11, 10] == 4
    assert seq[-1, 1] == pytest.approx(-.20)  # final 40 ms freeze
    for i in range(1, len(events)):
        tick = int(np.ceil((events[i, 0] + cfg["transport_s"] + cfg["solve_s"]) / .02 - 1e-8))
        np.testing.assert_array_equal(timeline(events[:i], cfg, early_prepare=True)[:tick], seq[:tick])
    late = events[:1].copy()
    late[:, 4] = .16
    assert timeline(late, cfg, early_prepare=True)[2, 10] == 1
    assert not timeline(events[:0], cfg, early_prepare=True)[:, 9:].any()


def test_high_forehand_teachers_match_training_rows_and_leave_evaluation_independent():
    from supermimic_hope.core.causal_stream import contract_sha256
    assets = mixed_six.ASSETS
    assert contract_sha256(assets, True, True) != contract_sha256(assets, True)
    bank, _, rows, supervised, count, _ = mixed_six.load_bank("train", True, True)
    _, _, test_rows, _, _, _ = mixed_six.load_bank("heldout", True, True)
    with np.load(assets / "high_forehand_teachers_v3.npz") as z:
        ix = np.searchsorted(rows, z["raw"])
        assert not np.intersect1d(test_rows, z["raw"]).size
        assert (z["family"] == 0).all() and (z["mesh_legal"] & z["swept_legal"]).all()
        assert np.array_equal(rows[ix], z["raw"]) and supervised[ix].all()
    for y, vy in ((-.330, .286), (-.295, .255)):
        position = bank["target_position_offset"][ix]
        nearby = (abs(position[:, 1] - y) <= .05) & (abs(position[:, 2] - 1.056) <= .05)
        nearby &= np.linalg.norm(bank["target_velocity"][ix] - [2.104, vy, .929], axis=1) <= .4
        assert (nearby & (ix < count)).any() and (nearby & (ix >= count)).any()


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


@pytest.mark.skipif(os.environ.get("SUPERMIMIC_GPU_AUDIT") != "1", reason="requires a MuJoCo-Warp task")
def test_first_packet_reference_and_physical_rewards_use_only_the_public_command():
    import torch
    from supermimic_hope.core.sim import SimCfg, WarpSim
    from supermimic_hope.core.task import FourStrokeTask, TaskCfg, STRIKE_FRAME

    cfg = TaskCfg(assets="assets/mixed_six_ft48", mixed_six_revised=True, mixed_six_early_prepare=True,
                  causal_stream_probability=.4, minimum_lead=(.5, .6, .86, .64, .86, .74),
                  complete_lead=(.58, .72, .86, .96, .86, .74), short_notice_probability=(0.,) * 6)
    sim = WarpSim(12, "cuda:0", SimCfg(), seed=17)
    task = FourStrokeTask(sim, cfg, seed=17)
    task.reset(torch.arange(sim.N, device=sim.device))
    table = task.causal.pose_tables[0]
    trace, tick = ((table[..., 8] == 0) & (table[..., 11] == 1)).nonzero()[0]
    task.causal_id[:] = trace
    task.causal_pose.zero_()
    task.causal_active.fill_(True)
    task.hold.zero_()
    task.k.zero_()  # Live simulation, before the first public packet.
    task._tape = None
    waiting = task.tape()
    assert waiting["idle"].all() and not waiting["in_hold"].any()
    assert not waiting["stroke_reference"].any()
    ready = waiting["ref"]
    torch.testing.assert_close(ready, task.hold_ref.expand_as(ready))
    lowered = ready.clone()
    lowered[:, 13 + task.arm] = task.default_q[task.arm]
    zero = torch.zeros_like(task.q0)
    ready_terms = task.reward(ready, zero, zero, waiting, detail=True)[1]["terms"]
    lowered_terms = task.reward(lowered, zero, zero, waiting, detail=True)[1]["terms"]
    assert (ready_terms["body_pos"] > lowered_terms["body_pos"]).all()
    assert not ready_terms["stroke_imitation"].any() and not lowered_terms["stroke_imitation"].any()

    task.k[:] = STRIKE_FRAME - tick
    task._tape = None
    before = task.tape()
    s = sim.state().clone()
    a = torch.zeros_like(task.q0)
    actor_frame = task.frame(s, a, before, noise=False)
    assert (actor_frame[:, 81] == -1).all() and before["side_preparing"].all()
    assert not before["stroke_reference"].any()
    frame = (STRIKE_FRAME - torch.round(before["obs_tts"] / task.dt)).long().clamp(0, 139)
    torch.testing.assert_close(before["ref"], task.side_ready[0, frame])
    task.row[:] = task.teacher_pools[1][0]  # private answer now says backhand
    task.family[:] = task.q_family[task.row]
    task._tape = None
    tape = task.tape().copy()
    torch.testing.assert_close(task.frame(s, a, tape, noise=False), actor_frame)
    torch.testing.assert_close(tape["ref"], before["ref"])
    assert (tape["public_face_sign"] == 1).all() and (tape["sign"] == -1).all()

    s[:, 7:13] = 0
    s[:, 44:] = 0
    position, _, normal = task.racket(task.kin(s), tape["public_face_sign"])
    tape.update(obs_tpos=position, obs_tvel=2 * normal, obs_tts=torch.zeros_like(task.notice))
    assert not tape["direct"].any()
    def terms(state):
        return task.reward(state, a, a, tape, detail=True)[1]["terms"]

    still = terms(s)
    torch.testing.assert_close(still["direct_face"], torch.ones_like(task.notice), atol=2e-5, rtol=0)
    assert not still["direct_arm"].any() and not still["direct_action"].any()
    assert not still["stroke_imitation"].any()
    backwards = s.clone()
    backwards[:, 7:10] = -2 * normal
    backwards.requires_grad_()
    reverse = terms(backwards)["direct_drive"]
    grad = torch.autograd.grad(reverse.sum(), backwards)[0][:, 7:10]
    assert ((grad * normal).sum(-1) > 0).all()
    forward = s.clone()
    forward[:, 7:10] = 2 * normal
    assert (reverse < still["direct_drive"]).all() and (still["direct_drive"] < terms(forward)["direct_drive"]).all()
    tape["obs_tvel"] = -tape["obs_tvel"]
    assert (terms(s)["direct_face"] < 1e-5).all()
    tape["obs_tvel"] = 2 * normal
    for key, value in (("goal_visible", 0.), ("in_hold", 1.), ("obs_tts", .5)):
        saved = tape[key]
        tape[key] = torch.full_like(saved, value)
        scores = terms(s)
        assert not scores["direct_face"].any() and not scores["direct_drive"].any()
        tape[key] = saved
