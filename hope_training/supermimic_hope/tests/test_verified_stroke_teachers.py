"""Regression cases from the archived offline IK audit and the 47,598 actor replay."""
import json
import os

import numpy as np
import pytest

from supermimic_hope.core import mixed_six, verified_strokes
from supermimic_hope.core.causal_stream import timeline


def test_selector_uses_only_visible_commands_and_keeps_staged_lock():
    selector = verified_strokes.StrokeSelector(mixed_six.sha(verified_strokes.TREE))
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    rows = [223363, 247203]
    with np.load(mixed_six.FT48) as bank:
        pos, vel = bank["target_position_offset"][rows], bank["target_velocity"][rows]
    expected = selector.predict(np.column_stack((pos[:, 1:], vel)))
    np.testing.assert_array_equal(expected, [0, 1])
    events = np.zeros((3, 17))
    events[:, 0], events[:, 4], events[:, 13] = [0., .04, .10], .45, 1
    for i in (0, 1):
        events[:, 6:8] = pos[i, 1:] + [cfg["home_y"], -cfg["table_z"]]
        events[:, 14:17] = vel[i]
        routes = selector.packet_routes(events, cfg)
        seq = timeline(events, cfg, immediate=True, early_prepare=True, routes=routes)
        visible = seq[:, 9] > 0
        assert visible.any() and not visible[0]
        np.testing.assert_array_equal(seq[visible, 10], expected[i] + 1)
        # Revise the second packet to the other hand after lock.
        routes[1:] = 1 if expected[i] % 2 == 0 else 0
        revised = timeline(events, cfg, immediate=True, early_prepare=True, routes=routes)
        np.testing.assert_array_equal(revised[:, 10], seq[:, 10])


@pytest.mark.skipif(os.environ.get("SUPERMIMIC_GPU_AUDIT") != "1", reason="needs the MuJoCo-Warp training environment")
def test_training_tape_uses_matching_waist_arm_teacher_and_imitation_reward():
    import torch
    from supermimic_hope.core.sim import SimCfg, WarpSim
    from supermimic_hope.core.task import FourStrokeTask, TaskCfg, STRIKE_FRAME

    cfg = TaskCfg(assets="assets/mixed_six_ft48", mixed_six_revised=True, mixed_six_early_prepare=True,
                  mixed_six_ik_sha256=mixed_six.sha(mixed_six.ASSETS / "ik_eligibility.npz"),
                  verified_selector_sha256=mixed_six.sha(verified_strokes.TREE), causal_stream_probability=.4,
                  minimum_lead=(.5, .6, .86, .64, .86, .74), complete_lead=(.58, .72, .86, .96, .86, .74),
                  short_notice_probability=(0.,) * 6, ft48_angle_and_action=True)
    task = FourStrokeTask(WarpSim(2, "cuda:0", SimCfg(), seed=17), cfg, seed=17)
    ids = torch.arange(2, device=task.device)
    task.reset(ids)
    raw = [223363, 247203]
    rows = np.searchsorted(task.raw_bank_rows, raw)
    np.testing.assert_array_equal(task.raw_bank_rows[rows], raw)
    task.row[:] = torch.as_tensor(rows, device=ids.device)
    task.family[:] = task.q_family[task.row]
    families = task.family.cpu().tolist()
    assert families == [0, 1]
    for row, f in zip(rows, families):
        assert (task.bin_pools[f][0] == int(row)).any() and (task.teacher_pools[f] == int(row)).any()

    task.causal_active.zero_()
    task.hold.zero_()
    task.entry.fill_(-1)
    task.k.fill_(STRIKE_FRAME)
    task._tape = None
    tape = task.tape()
    assert tape["hand_locked"].tolist() == [f + 1 for f in families]
    assert tape["stroke_reference"].tolist() == [1., 1.]
    with np.load(verified_strokes.teacher_file("train")) as source:
        for i, (row, f) in enumerate(zip(raw, families)):
            match = np.flatnonzero((source["raw"] == row) & (source["family"] == f)).item()
            for joints, key, offset in ((task.arm, "delta_q", 13), (task.arm, "delta_dq", 44),
                                       (task.waist_joints, "waist", 13)):
                actual = (tape["ref"][i] - task.clip[f, STRIKE_FRAME])[joints + offset].cpu().numpy()
                np.testing.assert_allclose(actual, source[key][match], atol=2e-5)

    a = torch.zeros(2, 31, device=ids.device)
    _, info = task.reward(tape["ref"], a, a, tape, detail=True)
    reward = info["terms"]["stroke_imitation"]
    torch.testing.assert_close(reward, torch.full_like(reward, cfg.stroke_imitation))
    assert tape["fixed_ft48"].tolist() == [1., 1.]
    import mujoco
    from supermimic_hope import a3
    model = task.sim.model
    data = mujoco.MjData(model)
    ix = a3.indices(model)
    cols = task.stroke_joints.cpu().numpy()
    ref = tape["ref"]
    reference_load = []
    for state in ref.cpu().numpy():
        data.qpos[:7] = state[:7]
        data.qpos[ix["qpos"]] = state[13:44]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        reference_load.append(data.qfrc_bias[ix["dof"]][cols].copy())
    torque = task.stroke_load(*task.reference_bodies(ref)[:2])
    torch.testing.assert_close(torque, torch.tensor(np.array(reference_load), device=ids.device,
                                                    dtype=ref.dtype), atol=1e-4, rtol=2e-5)
    command = ref[:, 13 + cols] + task.action_lead * ref[:, 44 + cols] + torque / task.policy_kp[cols]
    aligned = a.clone()
    aligned[:, cols] = (command - task.default_q[cols]) / task.scale[cols]
    off_rate = ref.clone()
    off_rate[:, 44 + task.arm] += 4
    _, aligned_info = task.reward(off_rate, aligned, a, tape, detail=True)
    torch.testing.assert_close(aligned_info["terms"]["direct_action"], torch.ones_like(reward))
    torch.testing.assert_close(aligned_info["terms"]["stroke_imitation"], reward)
    assert (info["terms"]["direct_action"] < aligned_info["terms"]["direct_action"]).all()
    for key, value in (("stroke_reference", 0.), ("fixed_ft48", 0.), ("hand_locked", -1.),
                       ("in_hold", 1.), ("tts", .52)):
        masked = dict(tape, **{key: torch.full_like(tape[key], value)})
        _, diag = task.reward(off_rate, aligned, a, masked, detail=True)
        assert not diag["terms"]["direct_action"].any()
        if key == "fixed_ft48":
            torch.testing.assert_close(diag["terms"]["stroke_imitation"], reward * (.65 + .35 / 5))
    assert "stroke_waist_imitation" not in info["terms"]
    from supermimic_hope.core.nets import DualBodyMLP
    net = DualBodyMLP(10, (8,))
    groups = (net.upper_joints.to(ids.device), net.lower_joints.to(ids.device))
    assert torch.isin(task.waist_joints, groups[1]).all()
    ready = dict(tape, tts=torch.full_like(tape["tts"], .06))
    before = task.reward(tape["ref"], a, a, ready, body_joints=groups)
    cfg.stroke_waist_imitation = 1.
    after = task.reward(tape["ref"], a, a, ready, body_joints=groups)
    for old, new, increment in zip(before, after, (task.dt, 0., task.dt)):
        torch.testing.assert_close(new, old + increment)
    for joint in task.waist_joints:
        perturbed = tape["ref"].clone()
        perturbed[:, 13 + joint] += .2
        _, diag = task.reward(perturbed, a, a, ready, detail=True)
        torch.testing.assert_close(diag["terms"]["stroke_waist_imitation"], torch.full_like(reward, .75))
        torch.testing.assert_close(diag["terms"]["stroke_imitation"], reward)
    for key, value in (("hand_locked", -1.), ("stroke_reference", 0.), ("prior_contact", 1.),
                       ("in_hold", 1.), ("tts", -.02), ("tts", .52)):
        masked = dict(ready, **{key: torch.full_like(ready[key], value)})
        _, diag = task.reward(tape["ref"], a, a, masked, detail=True)
        assert not diag["terms"]["stroke_waist_imitation"].any()
    print("raw, family, actor code, imitation reward", list(zip(raw, families, tape["hand_locked"].tolist(), reward.tolist())))

    # Real streamed flights can lock a different stroke from the perfect fixed command.
    # Exercise both a second certified teacher and a committed stroke without a teacher.
    bank = task.causal
    codes = bank.pose_tables[0, :, 0, 10].long()
    actual = (codes - 1).clamp_min(0)
    changed = (codes > 0) & (actual != task.q_family[bank.rows])
    matched = task.teacher_pairs[bank.rows, actual] != 0
    samples = torch.stack([torch.where(changed & mask)[0][0] for mask in (matched, ~matched)])
    task.row[:] = bank.rows[samples]
    task.family[:] = task.q_family[task.row]
    task.causal_id[:] = samples
    task.causal_pose.zero_()
    task.causal_active.fill_(True)
    task._tape = None
    stream = task.tape()
    assert stream["fixed_ft48"].tolist() == [0., 0.]
    assert stream["hand_locked"].tolist() == codes[samples].tolist()
    assert stream["family"].tolist() == actual[samples].tolist()
    assert stream["stroke_reference"].tolist() == [1., 0.]
    arm_q = task.arm + 13
    with np.load(verified_strokes.teacher_file("train")) as source:
        row = int(bank.raw_rows[samples[0].item()])
        f = int(actual[samples[0]].item())
        match = np.flatnonzero((source["raw"] == row) & (source["family"] == f)).item()
        delta = stream["ref"][0, arm_q] - task.clip[f, STRIKE_FRAME, arm_q]
        np.testing.assert_allclose(delta.cpu().numpy(), source["delta_q"][match], atol=2e-5)
    _, info = task.reward(stream["ref"], a, a, stream, detail=True)
    assert info["terms"]["stroke_imitation"].tolist() == [cfg.stroke_imitation, 0.]
    print("stream raw, nominal, locked, teacher gate", list(zip(bank.raw_rows[samples.cpu().numpy()],
          task.family.tolist(), actual[samples].tolist(), stream["stroke_reference"].tolist())))
