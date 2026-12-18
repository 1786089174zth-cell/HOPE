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
    parser.add_argument("--pilot",type=int,choices=(10000,20000))
    parser.add_argument("--v13-actor-radius", choices=("raw", "masked"),
                        help="Use the V13 teachers and compare raw vs masked forecast radius at the Actor")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Run directory already exists: {output}')
    bank = args.bank.resolve()
    recipe = args.recipe.resolve()
    cfg = from_dict(TrainCfg, json.loads(recipe.read_text()))
    if args.v13_actor_radius:
        if (recipe != (PKG / "configs/ft48_v12_fresh_s17.json").resolve()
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
                       capture=cfg.capture, save_interval=cfg.save_interval)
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
