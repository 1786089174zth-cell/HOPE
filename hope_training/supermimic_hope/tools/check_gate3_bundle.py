"""Check a bundle of ``build_bundle.py`` against its checkpoint (needs onnxruntime, no Isaac).

    python tools/check_gate3_bundle.py <bundle dir> [<checkpoint.pt>]

Verifies the deploy.yaml/ONNX hash binding, the input/output layout, and that the ONNX
``actions`` equal the checkpoint's actor (averaged unless the bundle says raw) on random input.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402,F401 -- adds the pinned dependency directory (onnxruntime) to sys.path


def main(argv=None):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import yaml

    from supermimic_hope.core.nets import OBS, Actor, SINGLE_CAUSAL_ARCH

    argv = sys.argv[1:] if argv is None else argv
    bundle = Path(argv[0])
    onnx_path, deploy = bundle / "exported/policy.onnx", yaml.safe_load((bundle / "params/deploy.yaml").read_text())
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    if deploy["provenance"]["policy_sha256"] != sha:
        raise SystemExit("deploy.yaml policy_sha256 does not match exported/policy.onnx")
    model = onnx.load(str(onnx_path))
    meta = {p.key: p.value for p in model.metadata_props}
    frames = int(meta["obs_frame_history"])
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape
    if shape != [1, OBS * frames] or deploy["contracts"]["actor_observation"]["total_dim"] != OBS * frames:
        raise SystemExit(f"observation layout mismatch: onnx {shape}, frames {frames}")
    checkpoint = Path(argv[1]) if len(argv) > 1 else Path(deploy["provenance"]["checkpoint"])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != deploy["provenance"]["checkpoint_sha256"]:
        raise SystemExit("checkpoint does not match deploy.yaml checkpoint_sha256")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    active = torch.ones(31)
    active[[11, 16]] = 0.0
    architecture = payload["config"].get("actor_architecture", "single")
    task = payload["config"]["task"]
    export_architecture = architecture
    if task["assets"] == "assets/mixed_six_ft48":
        export_architecture = "dual_body_mlp_causal_six_v2" if task.get("mixed_six_revised") else "dual_body_mlp_causal_six_v1"
        if task.get("mixed_six_early_prepare"):
            export_architecture = "dual_body_mlp_causal_six_v3"
        if task.get("verified_selector_sha256"):
            from supermimic_hope.core.verified_strokes import StrokeSelector
            export_architecture = "dual_body_mlp_causal_six_v4"
            selector = StrokeSelector(task["verified_selector_sha256"], task.get("verified_backhand_zone", ()))
            if meta.get("verified_stroke_nodes") != selector.metadata_nodes():
                raise SystemExit("Bundle stroke selector differs from checkpoint")
            if selector.adaptive:
                export_architecture = ("dual_body_mlp_causal_six_v8" if selector.reachable else "dual_body_mlp_causal_six_v7" if task.get("smooth_forehands")
                                       else "dual_body_mlp_causal_six_v6")
            elif selector.zone:
                export_architecture = "dual_body_mlp_causal_six_v5"
            if meta.get("verified_stroke_backhand_zone", "") != selector.metadata_zone():
                raise SystemExit("Bundle forced-backhand zone differs from checkpoint")
    if task.get("v11_packets"):
        import json
        from supermimic_hope.core.ft48_v11 import receiver, LOW
        from supermimic_hope.core.causal_stream import contract_file
        from supermimic_hope.core import mixed_six
        export_architecture = "dual_body_mlp_causal_six_v11"
        planner = json.loads((onnx_path.parents[1] / "planner/mixed_six.json").read_text())
        if task.get("v12_bank"):
            export_architecture = "dual_body_mlp_causal_six_v12"
            from supergate.hand_contract import contract as hand_contract
            hand_contract(bundle, "aligned")
            from supermimic_hope.core.ft48_v13 import supervision_metadata
            expected=supervision_metadata(task)
            if any(meta.get(key)!=expected.get(key) for key in (
                    "ft48_v13_teacher_mode","ft48_v13_teacher_sha256","ft48_v13_grip","ft48_v13_tracking","ft48_v13_center")):
                raise SystemExit("V13 supervision differs from checkpoint")
            if task.get("v13_region_sha256"):
                from supermimic_hope.core.ft48_region import ARCH, SINGLE_ARCH, metadata
                export_architecture = SINGLE_ARCH if architecture == SINGLE_CAUSAL_ARCH else ARCH
                mode = "masked" if task.get("v13_mask_actor_radius", False) else "raw"
                if meta.get("ft48_v13_actor_radius", "raw") != mode:
                    raise SystemExit("V13 radius protocol differs from checkpoint")
                if any(meta.get(k) != v for k, v in metadata(task).items()):
                    raise SystemExit("Regional hand selection differs from checkpoint")
            elif task.get("v13_index"):
                from supermimic_hope.core.ft48_v13 import metadata
                export_architecture = "dual_body_mlp_causal_six_v13"
                if any(meta.get(k)!=v for k,v in metadata(task["v13_index"],task["v12_bank"]).items()):
                    raise SystemExit("V13 router differs from the candidate index")
            from supermimic_hope.core import ft48_b
            if meta.get("ft48_v13_b","") != ft48_b.metadata(task).get("ft48_v13_b",""):
                raise SystemExit("Wrong HOME routing generation")
            if task.get("v13_b_sha256"):
                from supermimic_hope.core import ft48_b_profiles
                ft48_b_profiles.check(Path(bundle)/"planner", planner)
            profile = planner["hope_planner"]["ros__parameters"]
            if (meta.get("ft48_v12_bank") != task["v12_bank"]
                    or meta.get("ft48_v12_home") != task["v12_home"]
                    or meta.get("ft48_actor_phase_ms") != str(task["v12_actor_phase_ms"])
                    or profile.get("ft48_v12") is not True or profile.get("target_land_y") != -.7625
                    or profile.get("batch_estimator_min_samples") != 20
                    or profile.get("batch_estimator_min_span_s") != .072):
                raise SystemExit("V12 planner, HOME or Actor clock mismatch")
        if (planner["hope_planner"]["ros__parameters"].get("ft48_v11") is not True
                or meta.get("hitter_pingpong_rally_post_strike_s") != "0.1200"
                or meta.get("hitter_pingpong_recovery_reference_contract") != "old_ball_tail_until_arrival_v1"):
            raise SystemExit("V11 planner or recovery profile mismatch")
        contract = receiver(json.loads(contract_file(mixed_six.ASSETS, True).read_text()))
        if meta.get("ft48_v11_low_cells") != ",".join(map(str, LOW)):
            raise SystemExit("V11 low-zone selector mismatch")
        for key in ("style_lock_lead_s", "pose_lock_lead_s", "style_switch_lead_s"):
            if meta.get("causal_" + key) != ",".join(map(str, np.ravel(contract[key]))):
                raise SystemExit(f"V11 clock mismatch: {key}")
    if meta.get("supermimic_actor_architecture", "single") != export_architecture:
        raise SystemExit("Bundle actor architecture differs from checkpoint")
    stream = payload["config"]["task"].get("planner_replay_probability", 0) > 0
    stream = stream or payload["config"]["task"].get("causal_stream_probability", 0) > 0
    if (meta.get("supermimic_planner_stream", "0") == "1") != stream:
        raise SystemExit("Bundle planner streaming mode differs from checkpoint")
    actor = Actor(frames, tuple(payload["config"]["actor_hidden"]), active, architecture=architecture)
    actor.load_state_dict(payload["actor" if meta["supermimic_actor_weights"] == "raw_iterate" else "actor_ema"])
    actor.eval()
    x = np.random.default_rng(1).normal(size=(8, 1, OBS * frames)).astype(np.float32)
    error = 0.0
    for row in x:
        got = session.run(["actions"], {"obs": row, "time_step": np.zeros((1, 1), np.float32)})[0]
        if task.get("v13_mask_actor_radius", False):
            row = row.copy()
            row[:, 76::OBS] = 0.
            clean = session.run(["actions"], {"obs": row, "time_step": np.zeros((1, 1), np.float32)})[0]
            if not np.array_equal(got, clean):
                raise SystemExit("V13 ONNX leaked forecast radius to Actor")
        delta = np.abs(got - actor.flat_forward(torch.from_numpy(row)).detach().numpy())
        if not np.isfinite(delta).all():
            raise SystemExit("Nonfinite ONNX / PyTorch actions")
        error = max(error, float(delta.max()))
    if error > 1e-4:
        raise SystemExit(f"ONNX actions differ from the actor by {error}")
    outputs = {o.name: o.shape for o in session.get_outputs()}
    print(f"[bundle] OK frames={frames} weights={meta['supermimic_actor_weights']} iteration="
          f"{meta['supermimic_training_iteration']} clips={meta.get('clip_seg_lengths')} "
          f"max |onnx - torch| = {error:.2e}")
    print(f"[bundle] outputs {outputs}")
    for key in ("hitter_pure_training_recipe", "hitter_pure_runtime_contract", "hitter_pure_target_sample_contract",
                "hitter_pure_station_contract", "clip_strike_phases", "hitter_pure_pos_range_per_clip",
                "hitter_pure_vel_range_per_clip", "hitter_pure_base_target_range", "hitter_pure_hold_pose_contract"):
        print(f"[bundle] {key} = {meta.get(key)}")


if __name__ == "__main__":
    main()
