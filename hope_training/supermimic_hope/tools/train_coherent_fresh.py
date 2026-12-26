"""Start the fixed seed-17 coherent-receiver run from fresh networks in a new directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import train  # establishes the same dependency paths as train.py
from evaluate import from_dict
from supermimic_hope.core.expanded_flights import ExpandedFlights, file_sha
from supermimic_hope.core.trainer import TrainCfg, Trainer
from supermimic_hope.core.verified_strokes import StrokeSelector, teacher_file
from supermimic_hope.core.mixed_six import ASSETS

RECIPE = PKG / 'configs/ft48_coherent_fresh_s17.json'


def source_commit():
    kit = PKG.parents[1] / "FT48_KIT.json"
    if kit.is_file():
        return json.loads(kit.read_text())["commit"]
    return subprocess.check_output(["git", "-C", str(PKG), "rev-parse", "HEAD"], text=True).strip()


def wandb_scalars(row):
    # Use physical attempts from the same logging interval, including misses.
    metrics = {k:v for k,v in row.items() if isinstance(v,(int,float))}
    fixed = ("ft48_interior","ft48_edge")
    for label, keys in (("ft48",fixed), ("stream",("native_stream",)),
                        ("combined",fixed+("native_stream",))):
        attempts = sum(row.get(k+"/attempts",0) for k in keys)
        if attempts:
            metrics["physical/"+label+"_legal_rate"] = sum(
                row[k+"/legal_returns"] for k in keys)/attempts
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', type=Path)
    parser.add_argument('output', type=Path, help='A new, unique run directory')
    parser.add_argument('--check-only', action='store_true', help='Verify inputs without starting training')
    parser.add_argument('--recipe', type=Path, default=RECIPE, help='Fresh recipe JSON (default: the coherent s17 run)')
    parser.add_argument("--smoke", action="store_true", help="Exercise updates and graph replay in eight iterations")
    parser.add_argument("--large", action="store_true", help="V8 and later. Use 6144 environments and the original batches")
    parser.add_argument("--home",choices=("mixed","center","offset"),default="mixed")
    parser.add_argument("--wandb",action="store_true")
    parser.add_argument("--ablation",choices=("full","tracking","bank"),default="full")
    parser.add_argument("--pilot",type=int,choices=(300,10000,20000))
    parser.add_argument("--v13-screened-six", action="store_true", help="Opt in to the masked six-motion candidate")
    parser.add_argument("--v13-right-step", action="store_true")
    parser.add_argument("--v13-b", action="store_true")
    parser.add_argument("--v14", action="store_true", help="Use V14 high backhand and causal stream inputs")
    parser.add_argument("--v13-d", action="store_true")
    parser.add_argument("--v13-c", choices=("preparation","rally"))

    parser.add_argument("--v13-actor-radius", choices=("raw", "masked"),
                        help="Use the V13 teachers and compare raw vs masked forecast radius at the Actor")
    args = parser.parse_args(argv)
    if args.v14 and not args.v13_d:
        parser.error("V14 requires --v13-d")
    if args.v13_d and (args.v13_c != "rally" or args.home != "mixed" or args.ablation != "full"):
        parser.error("D requires C rally, mixed HOME and the complete curriculum")
    if args.v13_c and not args.v13_b:
        parser.error("C requires B routing")
    if args.v13_b and not args.v13_right_step:
        parser.error("B requires the reviewed seven-motion receiver")
    if args.v13_right_step and not args.v13_screened_six:
        parser.error("The right-side experiment requires the masked six-motion parent")
    if args.pilot == 300 and (not args.v13_right_step or args.smoke):
        parser.error("The 300-iteration timing check is reserved for the reviewed V13 recipe")
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Run directory already exists: {output}')
    bank = args.bank.resolve()
    recipe = args.recipe.resolve()
    base = (PKG / "configs/ft48_v12_fresh_s17.json").resolve()
    p0_speed = recipe == (PKG / "configs/ft48_v14_p0_velocity_fresh_s17.json").resolve()
    calibrated = recipe == (PKG / "configs/ft48_v14_p0_guard.json").resolve()
    guarded = calibrated or recipe == (PKG / "configs/ft48_v14_p0_legal.json").resolve()
    use166 = guarded or recipe == (PKG / "configs/ft48_v14_p0_ft166_window.json").resolve()
    use9 = recipe == (PKG / "configs/ft48_v14_p0_right_bh.json").resolve()
    p0 = use9 or use166 or p0_speed or recipe == (PKG / "configs/ft48_v14_p0_fresh_s17.json").resolve()
    window = p0 or recipe == (PKG / "configs/ft48_v14_single_landing_fresh_s17.json").resolve()
    single = window or recipe == (PKG / "configs/ft48_v14_single_fresh_s17.json").resolve()
    data = json.loads(recipe.read_text())
    if single:
        from supermimic_hope.core.nets import SINGLE_CAUSAL_ARCH
        expected = json.loads(base.read_text())
        expected["actor_architecture"] = SINGLE_CAUSAL_ARCH
        expected["learn"]["body_reward_alpha"] = 1.0
        if window:
            expected["task"]["professor_window_landing"] = True
        if p0:
            from supermimic_hope.core import ft48_teacher_p0
            expected["task"].update(teacher_p0_sha256=ft48_teacher_p0.DIGEST, p0_fixed_velocity=p0_speed)
        if use166:
            expected["task"]["ft166_virtual_landing"] = True
        if guarded:
            expected["task"].update(legal_virtual_returns=True, calibrate_streaming_planner=calibrated)
        if use9:
            from supermimic_hope.core import ft48_step_bh
            expected["task"].update(right_bh_trial=ft48_step_bh.SHA, step_reach=2., step_reach_std=.15)
        if data != expected or not args.v14 or args.v13_actor_radius != "masked":
            parser.error("Single MLP requires the reviewed V14 B settings")
    cfg = from_dict(TrainCfg, data)
    if bool(cfg.task.right_bh_trial) != use9 or bool(cfg.task.step_reach) != use9:
        parser.error("Use the matching right backhand pilot recipe")
    if cfg.task.legal_virtual_returns != guarded or cfg.task.calibrate_streaming_planner != calibrated:
        parser.error("Use the matching guard and planner recipe")
    if bool(cfg.task.ft166_virtual_landing) != use166:
        parser.error("Use the matching virtual landing recipe")
    if cfg.task.professor_window_landing is not window:
        parser.error("Use the matching single-MLP landing recipe")
    if args.v13_screened_six and args.v13_actor_radius != "masked":
        parser.error("--v13-screened-six requires --v13-actor-radius masked")
    if args.v13_actor_radius:
        if ((recipe != base and not single)
                or not args.large or args.home != "mixed" or args.ablation != "full"):
            parser.error("V13 requires the V12 baseline, --large, mixed HOME and full training settings")
        overlay = PKG / "configs/ft48_v13_teachers.json"
        fields = json.loads(overlay.read_text())["task"]
        if (set(fields) != {"v13_index", "v13_region_sha256", "v13_refit", "v13_refit_sha256"}
                or fields["v13_refit"] != "professor"):
            raise ValueError("Unexpected V13 overlay")
        for key, value in fields.items():
            setattr(cfg.task, key, value)
        cfg.task.v13_mask_actor_radius = args.v13_actor_radius == "masked"
        from supermimic_hope.core.ft48_region import verify_assets
        verify_assets(cfg.task)
        if args.v13_screened_six:
            from supermimic_hope.core.ft48_shadow import check_candidate
            overlay = PKG / "configs/ft48_v13_six_candidate.json"
            selected = json.loads(overlay.read_text())["task"]
            expected = dict(fields, v13_mask_actor_radius=True, v13_shadow_sha256=selected["v13_shadow_sha256"])
            if selected != expected:
                raise ValueError("Unexpected six-motion candidate override")
            cfg.task.v13_shadow_sha256 = selected["v13_shadow_sha256"]
            count = check_candidate(cfg.task)
            fields.update(v13_shadow_sha256=cfg.task.v13_shadow_sha256, v13_teacher_count=count)
            if args.v13_right_step:
                from supermimic_hope.core.ft48_right import read
                overlay = PKG / "configs/ft48_v13_right_candidate.json"
                add = json.loads(overlay.read_text())["task"]
                if add != dict(selected, v13_right_sha256=add["v13_right_sha256"]):
                    raise ValueError("Unexpected right step settings")
                cfg.task.v13_right_sha256 = add["v13_right_sha256"]
                catalog = read(cfg.task)
                fields.update(v13_right_sha256=cfg.task.v13_right_sha256,
                              v13_right_steps=int((catalog["code"]==8).sum()),
                              v13_six_updates=len(catalog["tr"]))
                if args.v13_b:
                    from supermimic_hope.core import ft48_b
                    overlay = PKG / "configs/ft48_v13_b_candidate.json"
                    chosen = json.loads(overlay.read_text())["task"]
                    if chosen != dict(add, v13_b_sha256=ft48_b.DIGEST):
                        raise ValueError("Unexpected B overrides")
                    cfg.task.v13_b_sha256 = ft48_b.DIGEST
                    manifest = ft48_b.verify(cfg.task)
                    from supermimic_hope.core import ft48_b_profiles
                    ft48_b_profiles.profiles()
                    fields.update(v13_b_native="field49_deadline",v13_b_stream="first_valid_20ms")
                    fields.update(v13_b_sha256=ft48_b.DIGEST, v13_b_route=ft48_b.route_name(vars(cfg.task)),
                                  v13_b_certified=manifest["n"])
                    if args.v13_c:
                        from supermimic_hope.core import ft48_c
                        recovery = args.v13_c == "rally"
                        name = "ft48_v13_c_rally_candidate.json" if recovery else "ft48_v13_c_candidate.json"
                        overlay = PKG / "configs" / name
                        chosen_c = json.loads(overlay.read_text())["task"]
                        if chosen_c != dict(chosen, v13_c_sha256=ft48_c.DIGEST, v13_c_recovery=recovery):
                            raise ValueError("Unexpected C overrides")
                        cfg.task.v13_c_sha256 = ft48_c.DIGEST
                        cfg.task.v13_c_recovery = recovery
                        cm = ft48_c.verify(cfg.task)
                        fields.update(v13_c_sha256=ft48_c.DIGEST,v13_c_recovery=recovery,
                                      v13_c_swing_storage="cuda_mapped_host_fp32",
                                      v13_c_short=cm["n_short"],v13_c_long=cm["n_long"])
    if args.large:
        if not cfg.task.reachable:
            parser.error("--large is only defined for the reachable recipe")
        cfg.num_envs, cfg.learn.batch, cfg.learn.wm_batch = 6144, 1024, 2048
    if cfg.task.v12_bank:
        cfg.task.v12_home = args.home
        cfg.task.v12_tracking = args.ablation != "bank"
        cfg.task.v12_rally = args.ablation == "full"
        if args.pilot:
            cfg.max_iterations = args.pilot
        if args.smoke and not args.large:
            cfg.num_envs = 512
            cfg.learn.batch, cfg.learn.wm_batch = 256, 512
    if args.v13_d:
        from supermimic_hope.core import ft48_d
        overlay = PKG / "configs/ft48_v13_d_candidate.json"
        proposed = json.loads(overlay.read_text())["task"]
        if proposed != dict(chosen_c, v13_d_sha256=ft48_d.DIGEST):
            raise ValueError("Unexpected D overrides")
        cfg.task.v13_d_sha256 = ft48_d.DIGEST
        if args.v14:
            from supermimic_hope.core import ft48_v14
            overlay_v14 = PKG / "configs/ft48_v14_candidate.json"
            if json.loads(overlay_v14.read_text())["task"] != dict(proposed, v14_sha256=ft48_v14.DIGEST):
                raise ValueError("Unexpected V14 override")
            cfg.task.v14_sha256 = ft48_v14.DIGEST
            manifest = ft48_v14.verify(cfg.task)
            fields.update(v14_sha256=ft48_v14.DIGEST,v14_overlay_sha256=file_sha(overlay_v14),v14_high=manifest["clips"],
                          v14_stream_sha256=manifest["files"]["stream/manifest.json"])
        if p0:
            proof = ft48_teacher_p0.verify(cfg.task)
            fields.update(teacher_p0_sha256=ft48_teacher_p0.DIGEST, p0_fixed_velocity=p0_speed,
                          p0_teachers=proof['n'], p0_fixed_coverage=proof['fixed_coverage'])
        dm = ft48_d.verify(cfg.task)
        fields.update(v13_d_sha256=ft48_d.DIGEST,v13_d_stream_add=dm["new"],
                      v13_d_late=dm["late"],v13_d_conditional_cap=4.,
                      v13_d_natural_fraction=ft48_d.NATURAL)
    if args.v13_right_step:
        from supermimic_hope.core.ft48_right import PUBLIC_SHA, public_rules
        public_rules(vars(cfg.task))
        cfg.keep_iterations = tuple(sorted({10000,100000,*cfg.keep_iterations}))
        if (cfg.num_envs, cfg.learn.batch, cfg.learn.wm_batch, cfg.max_iterations, cfg.buffer_steps,
            cfg.wm_only_iterations, cfg.seed, cfg.resume, cfg.capture, cfg.log_interval,
            cfg.save_interval, cfg.keep_periodic, cfg.task.waist_overspeed, cfg.keep_iterations) != (
                6144,1024,2048,args.pilot or 100000,640,200,17,None,True,25,500,3,0.,
                (10000,25000,50000,52500,75000,79000,90000,100000)):
            raise ValueError("Incorrect reviewed run parameters")
        if p0:
            # Retain both actor versions and their normalizers across the historical downturn.
            cfg.keep_iterations = tuple(sorted(set(cfg.keep_iterations) | {20000,30000,40000,41500,60000,70000,82000,95000}))
        fields.update(v13_right_public_sha256=PUBLIC_SHA, keep_periodic=cfg.keep_periodic,
                      source_version=os.environ.get("FT48_SOURCE_VERSION"))
    if args.smoke:
        cfg.max_iterations, cfg.wm_only_iterations, cfg.log_interval, cfg.save_first = 8, 1, 1, False
    cfg.run_name, cfg.out = output.name, str(output)
    os.environ.update(HOPE_EXPERIMENT_TWO_PACKET='1', HOPE_COHERENT_TWO_PACKET='1',
                      HOPE_EXPANDED_PLANNER_BANK=str(bank))
    if cfg.resume is not None or cfg.task.planner_replay_split != 'train':
        raise ValueError('Expected a fresh six-stroke training recipe')
    if file_sha(bank / 'manifest.json') != cfg.task.expanded_planner_sha256:
        raise ValueError('Point the launcher at the seed-17 bank that ships with this recipe')
    # Training itself validates every array via the task constructor. Preflight uses the same loader.
    if args.check_only:
        ExpandedFlights(cfg.task.expanded_planner_sha256, cfg.task.verified_selector_sha256,
                        cfg.task.verified_backhand_zone, cfg.task.smooth_forehands, cfg.task.reachable,
                        cfg.task.v11_packets)
    if cfg.task.v11_packets and file_sha(ASSETS / 'v11_targets.npz') != cfg.task.v11_targets:
        raise ValueError("V11 training target checksum mismatch")
    if cfg.task.v11_packets:
        from supermimic_hope.core import mixed_six
        # A sparse checkout may contain the expansion but omit the original
        # flights. Catch this before allocating any GPU buffers.
        if file_sha(mixed_six.FT48) != mixed_six.FT48_SHA:
            raise ValueError("V11 FT48 source checksum mismatch")
        if args.check_only:
            for name in json.loads((ASSETS / "contract.json").read_text())["flight_sha256"]:
                with mixed_six.flight_archive(name):
                    pass
    if cfg.task.verified_selector_sha256:
        selector = StrokeSelector(cfg.task.verified_selector_sha256, cfg.task.verified_backhand_zone)
        if selector.reachable != cfg.task.reachable or (selector.reachable and (
                not cfg.task.smooth_forehands or not cfg.task.refined_ik_sha256
                or file_sha(ASSETS / 'reachable_short.npz') != cfg.task.short_ready_sha256
                or file_sha(ASSETS / 'reachable_ik.npz') != cfg.task.refined_ik_sha256)):
            raise ValueError('v8 receiver or IK checksum mismatch')
        if cfg.task.professor_timing and file_sha(ASSETS / 'timing_ik.npz') != cfg.task.timing_ik_sha256:
            raise ValueError('V10 IK checksum mismatch')
        if cfg.task.shared_forehands and file_sha(ASSETS / 'shared_ik.npz') != cfg.task.shared_ik_sha256:
            raise ValueError('V9 IK checksum mismatch')
        if cfg.task.adaptive_teacher_sha256 and (
                not selector.adaptive or file_sha(ASSETS / 'adaptive_teachers.npz') != cfg.task.adaptive_teacher_sha256):
            raise ValueError('Adaptive teacher checksum or selector mismatch')
    if cfg.task.v12_bank and args.check_only:
        from supermimic_hope.core.ft48_v12 import Flights
        for split in ("train","heldout"):
            verified=Flights(cfg.task.v12_bank,split,args.home)
            print("V12",split,len(verified.data["row"]),"checked")
            del verified
        teacher_file("heldout")
    teacher = teacher_file("train")
    receipt = dict(start_iteration=0, resume=cfg.resume, seed=cfg.seed, environments=cfg.num_envs,
                   max_iterations=cfg.max_iterations, run_id=cfg.run_name,
                   git_commit=source_commit(), smoke=args.smoke, large=args.large,
                   policy_batch=cfg.learn.batch, wm_batch=cfg.learn.wm_batch,
                   recipe=str(recipe), recipe_sha256=file_sha(recipe),
                   short_ready_sha256=cfg.task.short_ready_sha256,
                   reachable=cfg.task.reachable, refined_ik_sha256=cfg.task.refined_ik_sha256,
                   professor_timing=cfg.task.professor_timing, timing_ik_sha256=cfg.task.timing_ik_sha256,
                   shared_forehands=cfg.task.shared_forehands, shared_ik_sha256=cfg.task.shared_ik_sha256,
                   smooth_forehands=cfg.task.smooth_forehands,
                   selector_sha256=cfg.task.verified_selector_sha256,
                   adaptive_teacher_sha256=cfg.task.adaptive_teacher_sha256,
                   backhand_zone=list(cfg.task.verified_backhand_zone),
                   manifest_sha256=cfg.task.expanded_planner_sha256,
                   training_teacher=str(teacher), waist=cfg.task.stroke_waist_imitation,
                   ft48_angle_and_action=cfg.task.ft48_angle_and_action,
                   receiver={k:os.environ[k] for k in ('HOPE_EXPERIMENT_TWO_PACKET','HOPE_COHERENT_TWO_PACKET')})
    if cfg.task.v11_packets:
        receipt.update(v11_packets=cfg.task.v11_packets, v11_targets=cfg.task.v11_targets,
                       contact_face_weight=cfg.task.contact_face_weight, recovery_weight=cfg.task.recovery_weight,
                       waist_overspeed=cfg.task.waist_overspeed)
    if cfg.task.v12_bank:
        receipt.update(v12_bank=cfg.task.v12_bank, home=args.home, ablation=args.ablation,
                       tracking=cfg.task.v12_tracking, contact=cfg.task.v12_contact,
                       phase_ms=cfg.task.v12_actor_phase_ms, rally=cfg.task.v12_rally,
                       keep_iterations=cfg.keep_iterations, teacher_sha256=file_sha(teacher))
    if args.v13_actor_radius:
        receipt.update(**fields, v13_overlay_sha256=file_sha(overlay),
                       v13_mask_actor_radius=cfg.task.v13_mask_actor_radius,
                       wm_only_iterations=cfg.wm_only_iterations, buffer_steps=cfg.buffer_steps,
                       capture=cfg.capture, save_interval=cfg.save_interval, log_interval=cfg.log_interval)
    if single:
        receipt.update(actor_architecture=cfg.actor_architecture, body_reward_alpha=cfg.learn.body_reward_alpha)
    if window:
        receipt.update(professor_window_landing=True, landing_window_s=cfg.task.strike_window_s,
                       landing_window_weight=cfg.task.landing, landing_window_std=cfg.task.landing_std,
                       landing_window_fine_std=cfg.task.landing_fine_std, landing_window_share=cfg.task.strike_fine_share)
    if use166:
        receipt.update(virtual_landing_profile="FT166", landing_window_weight=4., landing_window_fine_std=.07,
                       physical_landing_weight=cfg.task.landing, landing_window_trust=False)
    if guarded:
        receipt.update(legal_virtual_returns=True, calibrate_streaming_planner=calibrated,
                       planner_packet_profile="public_velocity_v1" if calibrated else "original")
    if use9:
        ft48_step_bh.verify(cfg.task)
        receipt.update(bh9_sha=cfg.task.right_bh_trial, bh9_step_reach=cfg.task.step_reach,
                       bh9_step_reach_std=cfg.task.step_reach_std, bh9_public_code=2)
    if args.check_only:
        print(json.dumps(dict(preflight=True, **receipt), indent=2), flush=True)
        return
    output.mkdir(parents=True, exist_ok=False)
    trainer = Trainer(cfg)
    if trainer.iteration != 0 or trainer.steps != 0 or trainer.resumed_at != 0:
        raise RuntimeError('Expected a newly initialized trainer at iteration zero')
    (output / 'fresh_start.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=os.getenv("WANDB_PROJECT","hope_supermimic"),
                         entity=os.getenv("WANDB_ENTITY","BerkeleyPingPong"),
                         name=output.name, config=receipt, dir=str(output), save_code=False)
        run.define_metric("iteration")
        run.define_metric("*", step_metric="iteration")
        if args.v13_right_step:
            from v13_telemetry import scalars
            (output/"wandb-run.json").write_text(json.dumps(dict(id=run.id,url=run.url,entity=run.entity,
                       project=run.project, name=run.name),indent=2))
            trainer.metric_sink = lambda row: run.log(scalars(row,cfg.max_iterations),step=row["iteration"])
        else:
            trainer.metric_sink = lambda row: run.log(wandb_scalars(row),step=row["iteration"])
    try:
        trainer.train()
    finally:
        if run is not None:
            run.finish(exit_code=int(sys.exc_info()[0] is not None))
    if args.smoke:
        import torch
        rows = [json.loads(line) for line in (output/"metrics.jsonl").read_text().splitlines()]
        last = rows[-1]
        if cfg.task.v12_bank:
            import math
            for row in rows:
                if any(not math.isfinite(row.get(k) or 0.) or row.get(k) is None
                       for k in ("wm/loss",) + (("policy/grad_norm","policy/value_loss") if row["iteration"] else ())):
                    raise RuntimeError("Missing or nonfinite training metrics")
                if sum(row["v12/"+g+"_attempts"] for g in ("low","mid_fast","high_fast","ordinary")) != row["native_stream/attempts"]:
                    raise RuntimeError("Inconsistent Streaming attempt denominators")
            checkpoint = torch.load(output/"model_8.pt",map_location="cpu",weights_only=False)
            if checkpoint["iteration"]!=8 or "actor_ema" not in checkpoint:
                raise RuntimeError("V12 checkpoint readback failed")
        if (trainer.iteration != 8 or not (output/"model_8.pt").is_file()
                or any(last.get(k) is None for k in ("policy/grad_norm", "policy/value_loss", "wm/loss"))
                or (cfg.capture and not (last["policy_cuda_graph"] and last["wm_cuda_graph"]))
                or not all(torch.isfinite(p).all() for p in trainer.actor.parameters())):
            raise RuntimeError("Failed update, save or graph replay check")
        print("PASS: fresh actor and critic update, dynamics, graph replay and checkpoint")


if __name__ == '__main__':
    main()
