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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', type=Path)
    parser.add_argument('output', type=Path, help='A new, unique run directory')
    parser.add_argument('--check-only', action='store_true', help='Verify inputs without starting training')
    parser.add_argument('--recipe', type=Path, default=RECIPE, help='Fresh recipe JSON (default: the coherent s17 run)')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Run directory already exists: {output}')
    bank = args.bank.resolve()
    recipe = args.recipe.resolve()
    cfg = from_dict(TrainCfg, json.loads(recipe.read_text()))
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
                        cfg.task.verified_backhand_zone, cfg.task.smooth_forehands)
    if cfg.task.verified_selector_sha256:
        selector = StrokeSelector(cfg.task.verified_selector_sha256, cfg.task.verified_backhand_zone)
        if cfg.task.adaptive_teacher_sha256 and (
                not selector.adaptive or file_sha(ASSETS / 'adaptive_teachers.npz') != cfg.task.adaptive_teacher_sha256):
            raise ValueError('Adaptive teacher checksum or selector mismatch')
    teacher = teacher_file('train')
    receipt = dict(start_iteration=0, resume=cfg.resume, seed=cfg.seed, environments=cfg.num_envs,
                   max_iterations=cfg.max_iterations, run_id=cfg.run_name,
                   git_commit=subprocess.check_output(['git','-C',str(PKG),'rev-parse','HEAD'], text=True).strip(),
                   recipe=str(recipe), recipe_sha256=file_sha(recipe),
                   smooth_forehands=cfg.task.smooth_forehands,
                   selector_sha256=cfg.task.verified_selector_sha256,
                   adaptive_teacher_sha256=cfg.task.adaptive_teacher_sha256,
                   backhand_zone=list(cfg.task.verified_backhand_zone),
                   manifest_sha256=cfg.task.expanded_planner_sha256,
                   training_teacher=str(teacher), waist=cfg.task.stroke_waist_imitation,
                   ft48_angle_and_action=cfg.task.ft48_angle_and_action,
                   receiver={k:os.environ[k] for k in ('HOPE_EXPERIMENT_TWO_PACKET','HOPE_COHERENT_TWO_PACKET')})
    if args.check_only:
        print(json.dumps(dict(preflight=True, **receipt), indent=2), flush=True)
        return
    output.mkdir(parents=True, exist_ok=False)
    trainer = Trainer(cfg)
    if trainer.iteration != 0 or trainer.steps != 0 or trainer.resumed_at != 0:
        raise RuntimeError('Expected a newly initialized trainer at iteration zero')
    (output / 'fresh_start.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)
    trainer.train()


if __name__ == '__main__':
    main()
