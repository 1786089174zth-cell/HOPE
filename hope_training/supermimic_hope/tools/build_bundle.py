"""Build a deployment bundle (exported/policy.onnx + params/deploy.yaml) of a ``train.py`` checkpoint, without Isaac.

    python tools/build_bundle.py <model_N.pt> <new dir> [template=<policy dir>] [weights=ema|raw]

The result is the two-file policy directory that ``run_gate3.sh --policy-dir`` and the package builder take.

The Runner needs more than the network: joint tables, limits, the hitter_pure contract, the strike box, the
forehand | backhand split and the reference clips. All of it belongs to the task, not to a checkpoint, so it is
taken from the released ft48_137000 template for a single actor or the archived 35,866 template for a dual actor. Only the actor's weights, its observation
normalizer and the entries that name the checkpoint are replaced. Built from ft48's own checkpoint
(model_137000.pt, sha256 1a4d6329...) the result is the released policy.onnx, byte for byte.

That only holds while the checkpoint was trained for the template's contract, so the tool stops when the history
length, the network shape, the motion assets or the forehand | backhand split (``task.side_bounds[1]``) differ.
The strike plane and lateral reach are supplied by the selected template and are
NOT checked: a policy trained for another geometry needs another template.

``actor_probe.npz`` (a random input and the actor's answer) is written next to the two files, and the tool ends
with ``check_gate3_bundle.py``, which compares the ONNX with the checkpoint on random inputs.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
sys.path.insert(0, str(PKG))
import train  # noqa: E402,F401 -- adds the pinned dependency directory (onnxruntime) to sys.path

TEMPLATE = REPO / "a3_deploy/a3_deploy_example/models/foxglove_policies/model137000/ft48_137000/policy"
DUAL_TEMPLATE = REPO / "docs/worklog/evidence/supermimic-4090-a050-s17-35866/gate3"
PASSIVE = (11, 16)  # head yaw, head pitch: the action is zero


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_contract(meta: dict, config: dict, assets_root: Path) -> None:
    """Stop when the checkpoint was trained for another contract than the template's."""
    task = config["task"]
    if int(config["frames"]) != int(meta["obs_frame_history"]):
        raise SystemExit(f"history length: checkpoint {config['frames']}, template {meta['obs_frame_history']}")
    split = float(task["side_bounds"][1])
    if abs(split - float(meta["hitter_pure_swing_side_split_y"])) > 1e-9:
        raise SystemExit(f"forehand | backhand split: checkpoint {split}, template "
                         f"{meta['hitter_pure_swing_side_split_y']}")
    manifest = assets_root / task["assets"] / "manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"motion manifest of the checkpoint is missing: {manifest}")
    if task["assets"] == "assets/mixed_six_ft48":
        import json
        if task.get("motion_manifest_sha256") != sha256(manifest):
            raise SystemExit("Six-stroke checkpoint and motion manifest differ")
        # The template provides the two unchanged neutral FH/BH anchors.
        if json.loads(manifest.read_text())["reference_manifest_sha256"] == meta["hitter_pure_motion_manifest_sha256"]:
            return
    if sha256(manifest) != meta["hitter_pure_motion_manifest_sha256"]:
        raise SystemExit(f"motion assets: {manifest} is not the template's motion set")


def replace_actor(model, state: dict) -> None:
    """Write the actor's tensors over the template graph's, requiring the same names and shapes."""
    import numpy as np
    from onnx import numpy_helper

    values = {f"actor.{k}": v.detach().cpu().numpy() for k, v in state.items()}
    # RunningNorm divides by (std + eps); the exporter folded that sum into one constant, the second input of the
    # Div fed by (x - actor.norm.mean).
    sub = [n for n in model.graph.node if n.op_type == "Sub" and "actor.norm.mean" in n.input]
    div = [n for n in model.graph.node if n.op_type == "Div" and sub and n.input[0] == sub[0].output[0]]
    if len(sub) != 1 or len(div) != 1:
        raise SystemExit("template graph: observation normalizer not found")
    from supermimic_hope.core.dynamics import RunningNorm

    values[div[0].input[1]] = (state["norm.std"].detach().cpu() + RunningNorm(1).eps).numpy()
    slots = {t.name: t for t in model.graph.initializer}
    expected = {name for name in slots if name.startswith("actor.")} | {div[0].input[1]}
    given = {name for name in values if name.startswith("actor.net.") or name in expected}
    if given != expected:
        raise SystemExit(f"network layout differs from the template: {sorted(given ^ expected)}")
    for name in sorted(expected):
        old, new = numpy_helper.to_array(slots[name]), values[name]
        if old.shape != new.shape or old.dtype != new.dtype:
            raise SystemExit(f"{name}: checkpoint {new.shape} {new.dtype}, template {old.shape} {old.dtype}")
        slots[name].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(new), name))


def single_region_graph(model, state):
    """Keep the reviewed FT48 geometry, clock and reference outputs. Replace both motor branches."""
    import numpy as np
    from onnx import helper, numpy_helper

    graph = model.graph
    nodes = list(graph.node)
    start = next(i for i, n in enumerate(nodes) if n.name == "/norm/Div")
    stop = next(i for i, n in enumerate(nodes) if n.name == "/Cast_1")
    if start >= stop or not all(n.name.startswith("/net/") for n in nodes[start+1:stop]):
        raise ValueError("Unexpected FT48 motor graph")
    # The pinned template already implements this MLP's 4x(LayerNorm, exact GELU)
    # and 5 affine operators. Keep only the operators, never its parameter values.
    trunk = [n for n in nodes if n.name == "/net/Flatten" or n.name.startswith("/net/upper/")]
    if ([n.op_type for n in trunk].count("Gemm") != 5 or trunk[0].op_type != "Flatten"
            or trunk[-1].op_type != "Gemm" or state["net.0.weight"].shape[1] != 1100
            or state["net.12.weight"].shape[0] != 31):
        raise ValueError("Expected a 1100 -> 31 full-body actor")
    trunk[0].input[0] = nodes[start].output[0]
    for n in trunk:
        n.name = n.name.replace("/net/upper/upper.", "/net/body.")
        for names in (n.input, n.output):
            for i, name in enumerate(names):
                names[i] = name.replace("actor.net.upper.", "actor.net.").replace("/net/upper/upper.", "/net/body.")
    nodes[stop].input[0] = trunk[-1].output[0]
    del graph.node[:]
    graph.node.extend(nodes[:start+1] + trunk + nodes[stop:])
    used = {name for n in graph.node for name in n.input}
    keep = [w for w in graph.initializer if w.name in used and not w.name.startswith("actor.net.")]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    for name, v in state.items():
        if name.startswith("net."):
            key = "actor." + name
            if key not in used:
                raise ValueError("Unused full-body parameter " + key)
            graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(v.detach().cpu().numpy()), key))


def extend_lower_goal(model, state):
    """Append normalized lateral goal to each lower-body frame in the 35,866 ONNX graph."""
    import numpy as np
    from onnx import helper, numpy_helper

    graph = model.graph
    concat = next(n for n in graph.node if n.name == "/net/Concat_1")
    source = next(n for n in graph.node if n.name == "/norm/Div").output[0]
    index = "causal_target_y_index"
    graph.initializer.append(numpy_helper.from_array(np.array([104], dtype=np.int64), index))
    position = list(graph.node).index(concat)
    concat.input.append("causal_target_y")
    graph.node.insert(position, helper.make_node("Gather", [source,index], ["causal_target_y"], axis=-1))
    name = "actor.net.lower.0.weight"
    weight = next(w for w in graph.initializer if w.name == name)
    new = state["net.lower.0.weight"].cpu().numpy()
    if list(weight.dims) != [new.shape[0],new.shape[1]-10]:
        raise ValueError("Unexpected 35,866 lower actor input layout")
    weight.CopyFrom(numpy_helper.from_array(new,name))


def mask_forecast_history(model, frames, obs_dim):
    """Remove only the radius before normalization, even with a non-V13 input feeder."""
    import numpy as np
    from onnx import helper, numpy_helper
    if obs_dim != 110:
        raise ValueError("V13 requires 110-D frames")
    graph = model.graph
    consumers = [node for node in graph.node if "obs" in node.input]
    if not consumers:
        raise ValueError("Template is missing the history input")
    mask = np.zeros((1, frames * obs_dim), dtype=bool)
    mask[:, 76::obs_dim] = True
    graph.initializer.extend([numpy_helper.from_array(mask, "v13_radius_slots"),
                              numpy_helper.from_array(np.array(0., dtype=np.float32), "v13_zero")])
    for node in consumers:
        for i, name in enumerate(node.input):
            if name == "obs":
                node.input[i] = "v13_motor_obs"
    graph.node.insert(0, helper.make_node("Where", ["v13_radius_slots", "v13_zero", "obs"],
                                         ["v13_motor_obs"], name="V13MaskActorRadius"))


def build(checkpoint: Path, output: Path, template: Path | None = None, weights: str = "ema") -> Path:
    import numpy as np
    import onnx
    import torch
    import yaml

    from supermimic_hope.core.nets import OBS, Actor, CAUSAL_ARCH, CAUSAL_ARCHS, DUAL_ARCHS, SINGLE_CAUSAL_ARCH

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != "supermimic_hope_core_v1":
        raise SystemExit(f"{checkpoint} is not a SuperMimic core checkpoint")
    config = payload["config"]
    architecture = config.get("actor_architecture", "single")
    single_region = architecture == SINGLE_CAUSAL_ARCH
    if single_region:
        task = config["task"]
        if not (task.get("v14_sha256") and task.get("v13_region_sha256") and task.get("v13_b_sha256")
                and task.get("v13_mask_actor_radius") is True and task.get("causal_stream_probability")
                and config["learn"].get("body_reward_alpha") == 1.0):
            raise ValueError("Incompatible V14 single MLP contract")
        if weights == "ema" and "actor_ema" not in payload:
            raise ValueError("Missing requested EMA weights")
    if template is None:
        # The old single template has a different split (-.34 vs -.275) and motion contract.
        template = DUAL_TEMPLATE if single_region or architecture in DUAL_ARCHS else TEMPLATE
    source, deploy_path = template / "exported/policy.onnx", template / "params/deploy.yaml"
    if template == DUAL_TEMPLATE:
        source, deploy_path = template / "policy.onnx", template / "deploy.yaml"
    deploy = yaml.safe_load(deploy_path.read_text())
    if deploy["provenance"]["policy_sha256"] != sha256(source):
        raise SystemExit(f"template {template}: deploy.yaml does not belong to its policy.onnx")
    model = onnx.load(str(source))
    meta = {p.key: p.value for p in model.metadata_props}
    causal = architecture in CAUSAL_ARCHS
    if meta.get("supermimic_actor_architecture", "single") != ("dual_body_mlp_v1" if causal else architecture):
        raise SystemExit("template and checkpoint actor architectures differ")
    check_contract(meta, config, REPO / "hope_training/whole_body_tracking")

    key = "actor_ema" if weights == "ema" and "actor_ema" in payload else "actor"
    active = torch.ones(31)
    active[list(PASSIVE)] = 0.0
    actor = Actor(int(config["frames"]), tuple(config["actor_hidden"]), active, architecture=architecture)
    actor.load_state_dict(payload[key])
    actor.eval()
    if single_region:
        if not torch.equal(actor.active, active):
            raise ValueError("Invalid passive joint mask")
        single_region_graph(model, actor.state_dict())
    elif architecture == CAUSAL_ARCH:
        extend_lower_goal(model, actor.state_dict())
    replace_actor(model, actor.state_dict())
    masked = config["task"].get("v13_mask_actor_radius", False)
    if type(masked) is not bool or (masked and not (causal and config["task"].get("v13_region_sha256"))):
        raise ValueError("Invalid V13 forecast configuration")
    if masked:
        mask_forecast_history(model, int(config["frames"]), OBS)

    checkpoint_sha, averaged = sha256(checkpoint), "polyak_average" if key == "actor_ema" else "raw_iterate"
    changes = {
        "run_path": checkpoint.parent.name, "hitter_pure_checkpoint_sha256": checkpoint_sha,
        "supermimic_training_backend": str(payload["format"]),
        "supermimic_training_iteration": str(payload["iteration"]), "supermimic_actor_weights": averaged,
    }
    for entry in model.metadata_props:
        if entry.key in changes:
            entry.value = changes.pop(entry.key)
    if changes:
        raise SystemExit(f"template metadata lacks {sorted(changes)}")

    stream = config["task"].get("planner_replay_probability", 0) > 0
    stream = stream or causal
    if stream and architecture not in DUAL_ARCHS and not single_region:
        raise SystemExit("Unsupported FT48 replay actor")
    if stream or "supermimic_planner_stream" in meta:
        updated = {p.key: p.value for p in model.metadata_props}
        updated["supermimic_planner_stream"] = "1" if stream else "0"
        if causal:
            import json
            from supermimic_hope.core.causal_stream import DATA, contract_file, contract_sha256
            from supermimic_hope.core import mixed_six
            mixed = config["task"]["assets"] == "assets/mixed_six_ft48"
            directory = mixed_six.ASSETS if mixed else DATA
            revised = config["task"].get("mixed_six_revised", False)
            early_prepare = config["task"].get("mixed_six_early_prepare", False)
            if config["task"].get("causal_contract_sha256") != contract_sha256(directory, revised, early_prepare):
                raise ValueError("Causal bundle calibration differs from training")
            contract = json.loads(contract_file(directory, revised).read_text())
            if config["task"].get("v11_packets"):
                from supermimic_hope.core.ft48_v11 import receiver, LOW
                receiver(contract)
                updated["ft48_v11_low_cells"] = ",".join(map(str, LOW))
                # Complete the old physical outcome at +120 ms. Keep the natural
                # recovery tail until a fresh flight can take over next tick.
                updated["hitter_pingpong_rally_post_strike_s"] = "0.1200"
            updated["supermimic_actor_architecture"] = architecture
            if mixed:
                updated["supermimic_actor_architecture"] = "dual_body_mlp_causal_six_v1"
                if revised:
                    updated["supermimic_actor_architecture"] = (
                        "dual_body_mlp_causal_six_v3" if early_prepare else "dual_body_mlp_causal_six_v2")
                    updated["causal_style_clear_packets"] = str(contract["style_clear_packets"])
                    updated["causal_style_switch_lead_s"] = ",".join(map(str, np.ravel(contract["style_switch_lead_s"])))
                selector_digest = config["task"].get("verified_selector_sha256")
                if selector_digest:
                    from supermimic_hope.core.verified_strokes import StrokeSelector
                    updated["supermimic_actor_architecture"] = "dual_body_mlp_causal_six_v4"
                    selector = StrokeSelector(selector_digest, config["task"].get("verified_backhand_zone", ()))
                    updated["verified_stroke_nodes"] = selector.metadata_nodes()
                    if selector.adaptive:
                        updated["supermimic_actor_architecture"] = (
                            "dual_body_mlp_causal_six_v8" if selector.reachable else "dual_body_mlp_causal_six_v7" if config["task"].get("smooth_forehands")
                            else "dual_body_mlp_causal_six_v6")
                    elif selector.zone:
                        # A new name: Runners that predate the zone reject the model instead of using the plain tree.
                        updated["supermimic_actor_architecture"] = "dual_body_mlp_causal_six_v5"
                        updated["verified_stroke_backhand_zone"] = selector.metadata_zone()
                if config["task"].get("v11_packets"):
                    updated["supermimic_actor_architecture"] = "dual_body_mlp_causal_six_v11"
                    task = config["task"]
                    if task.get("v12_bank"):
                        updated.update(supermimic_actor_architecture="dual_body_mlp_causal_six_v12",
                                       ft48_v12_home=task["v12_home"],ft48_v12_bank=task["v12_bank"],
                                       ft48_actor_phase_ms=str(task["v12_actor_phase_ms"]))
                        from supermimic_hope.core.ft48_v13 import supervision_metadata
                        for name in ("ft48_v13_teacher_mode","ft48_v13_teacher_sha256","ft48_v13_grip","ft48_v13_tracking","ft48_v13_center"):
                            updated.pop(name,None)
                        updated.update(supervision_metadata(task))
                        for key in ("ft48_v13_region", "ft48_v13_samples", "ft48_v13_risk", "ft48_v13_cells",
                                    "ft48_v13_index", "ft48_v13_route", "ft48_v13_leads_ms"):
                            updated.pop(key, None)
                        for k in list(updated):
                            if k.startswith('ft48_v13_right_') or k == 'ft48_v13_b':
                                del updated[k]
                        updated.pop("ft48_v13_actor_radius", None)
                        if task.get("v13_region_sha256"):
                            updated["ft48_v13_actor_radius"] = "masked" if masked else "raw"
                            from supermimic_hope.core.ft48_region import ARCH, SINGLE_ARCH, metadata
                            updated.update(metadata(task))
                            updated["supermimic_actor_architecture"] = SINGLE_ARCH if single_region else ARCH
                        elif task.get("v13_index"):
                            from supermimic_hope.core.ft48_v13 import metadata
                            updated.update(metadata(task["v13_index"],task["v12_bank"]))
                            updated["supermimic_actor_architecture"]="dual_body_mlp_causal_six_v13"
                updated["hitter_pure_target_sample_contract"] = "six_stroke_ft48_ball_clock_v1"
                updated["supermimic_stroke_reference_sha256"] = config["task"]["motion_manifest_sha256"]
                updated["supermimic_question_bank_sha256"] = mixed_six.FT48_SHA
                for k in ("style_cuts", "style_lanes", "style_lock_lead_s", "style_names"):
                    updated["causal_" + k] = ",".join(map(str, contract[k]))
                if "pose_lock_lead_s" in contract:
                    for k in ("pose_joints", "pose_anchors", "pose_lock_lead_s"):
                        updated["causal_"+k] = ",".join(map(str, np.asarray(contract[k]).ravel()))
                def boxes(key):
                    return ";".join(",".join(map(str, box)) for box in contract[key])
                updated["hitter_pure_position_support_contract"] = "qualified_stroke_pool_envelope_v1"
                updated["hitter_pure_pos_support_per_clip"] = boxes("position_support")
                updated["hitter_pure_vel_range_per_clip"] = boxes("velocity_support")
            for k in ("radius_m", "lead_upper_s", "lock_lead_s", "boundary_lock_lead_s"):
                updated["causal_"+k] = ",".join(map(str,contract[k]))
            updated["causal_boundary_width_m"] = str(contract["boundary_width_m"])
            updated["causal_clear_packets"] = str(contract["clear_packets"])
            updated["causal_hand_bounds"] = ",".join(str(contract[k]) for k in ("step_fh_y","split_y","step_bh_y"))
        onnx.helper.set_model_props(model, updated)
        onnx.checker.check_model(model)
    output.mkdir(parents=True, exist_ok=False)
    (output / "exported").mkdir()
    (output / "params").mkdir()
    target = output / "exported/policy.onnx"
    onnx.save(model, str(target))
    deploy["provenance"].update(
        policy_sha256=sha256(target), checkpoint_sha256=checkpoint_sha, checkpoint=str(checkpoint),
        export_source="supermimic_hope/tools/build_bundle.py", training_backend=str(payload["format"]),
        actor_weights=averaged)
    if causal and mixed:
        # Use the same fixed-HOME contract consumed by Gate3 and the field Planner.
        sys.path.insert(0, str(REPO / "a3_deploy/a3_deploy_example/scripts"))
        from pp_fixed_home_profile import planner_profile
        inspection = dict(station_contract="fixed_session_anchor_v1", policy_abi="ball_clock_110_v1",
                          mixed_six_strokes=True, position_support=contract["position_support"],
                          velocity_support=contract["velocity_support"])
        profile, _ = planner_profile(inspection)
        official_path = TEMPLATE.parent / "planner/model137000.json"
        official = json.loads(official_path.read_text())
        params = official["hope_planner"]["ros__parameters"]
        params.update(profile["hope_planner"]["ros__parameters"])
        if config["task"].get("v11_packets"):
            params["ft48_v11"] = True
        if config["task"].get("v12_bank"):
            # Same estimator window and sample count as the generated 250 Hz bank.
            params.update(ft48_v12=True, batch_estimator_min_span_s=.072,
                          batch_estimator_min_samples=20,target_land_y=-.7625)
        params.update(ball_y_filter_enabled=False, ball_y_filter_state_file="",
                      hit_speed_scale_state_file="", flight_time_state_file="")
        (output / "planner").mkdir()
        (output / "planner/mixed_six.json").write_text(json.dumps(official, indent=2) + "\n")
        if config["task"].get("v13_b_sha256"):
            from supermimic_hope.core import ft48_b_profiles
            ft48_b_profiles.write(output / "planner", official)
    (output / "params/deploy.yaml").write_text(yaml.safe_dump(deploy, sort_keys=False))
    x = np.random.default_rng(0).normal(size=(1, OBS * int(config["frames"]))).astype(np.float32)
    if masked:
        x[:, 76::OBS] = 0.
    np.savez(output / "actor_probe.npz", obs=x, actions=actor.flat_forward(torch.from_numpy(x)).detach().numpy())
    return target


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    paths = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    if len(paths) != 2 or set(opts) - {"template", "weights"} or opts.get("weights", "ema") not in ("ema", "raw"):
        raise SystemExit(__doc__)
    checkpoint, output = Path(paths[0]).resolve(), Path(paths[1]).resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    template = Path(opts["template"]).resolve() if "template" in opts else None
    target = build(checkpoint, output, template, opts.get("weights", "ema"))
    print(f"[bundle] wrote {output} (policy.onnx sha256 {sha256(target)})")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check_gate3_bundle

    check_gate3_bundle.main([str(output), str(checkpoint)])


if __name__ == "__main__":
    main()
