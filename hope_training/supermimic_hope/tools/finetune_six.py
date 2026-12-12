"""Fine-tune a six-stroke checkpoint with a few recipe changes, keeping everything else from its own config.

    python tools/finetune_six.py <model_100000.pt> <bank dir> <new run dir> [--recipe configs/ft48_finetune_s17.json] [--check-only]

The run resumes the checkpoint in full (actor, EMA, critic, dynamics model, optimizers, task state) and
continues its iteration count. Only keys in ``SIX_STROKE_KEYS`` may change: the six-stroke question draw
(``FourStrokeTask._new_mixed_question``) ignores short notice, target jitter, high/low/edge balls, the
extra bank and the target bias, so setting those would silently do nothing.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
DEFAULT_RECIPE = PKG / "configs/ft48_finetune_s17.json"

# Read by the six-stroke training path (trainer, mixed question draw, reward).
SIX_STROKE_KEYS = {
    "ema_decay", "wm_refit_iterations", "learn.lr",
    "task.causal_stream_probability", "task.causal_revision_share", "task.mixed_six_family_weights",
    "task.racket_normal", "task.racket_normal_std", "task.racket_normal_fine_std", "task.strike_fine_share",
    "task.racket_position", "task.racket_position_std", "task.racket_position_fine_std",
    "task.racket_velocity", "task.racket_velocity_std", "task.racket_velocity_fine_std",
    "task.racket_blade", "task.racket_blade_std", "task.direct_face",
    "task.landing", "task.landing_std", "task.landing_fine_std",
    "task.return_velocity", "task.causal_return_weight",
    "task.feet_slip", "task.feet_slip_std",
}
RECEIVER = ("HOPE_EXPERIMENT_TWO_PACKET", "HOPE_COHERENT_TWO_PACKET", "HOPE_PROVISIONAL_HOLD_PACKETS")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(payload, recipe, apply_overrides, train_cfg, from_dict):
    cfg = from_dict(train_cfg, payload["config"])
    unknown = sorted(set(recipe["overrides"]) - SIX_STROKE_KEYS)
    if unknown:
        raise ValueError(f"Not read by the six-stroke task (or not allowed in a fine-tune): {unknown}")
    before = {k: _get(cfg, k) for k in recipe["overrides"]}
    apply_overrides(cfg, [f"{k}={json.dumps(v)}" for k, v in recipe["overrides"].items()])
    changes = {k: dict(before=before[k], after=_get(cfg, k)) for k in recipe["overrides"]}
    return cfg, changes


def _get(cfg, key):
    node = cfg
    for part in key.split("."):
        node = getattr(node, part)
    return list(node) if isinstance(node, tuple) else node


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bank", type=Path, help="Expanded planner bank the checkpoint was trained on")
    parser.add_argument("output", type=Path, help="A new, unique run directory")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--check-only", action="store_true", help="Verify inputs and print the receipt; no training")
    args = parser.parse_args()
    output, bank, checkpoint = args.output.resolve(), args.bank.resolve(), args.checkpoint.resolve()
    if output.exists():
        parser.error(f"Run directory already exists: {output}")
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))

    import torch
    import train  # dependency paths and the key=value parser used by every launch
    from evaluate import from_dict
    from supermimic_hope.core.trainer import TrainCfg

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    missing = [k for k in ("actor", "actor_ema", "critic", "dynamics", "opt_pi", "opt_v", "opt_wm", "task_state")
               if k not in payload]
    if payload.get("format") != "supermimic_hope_core_v1" or missing:
        raise ValueError(f"Not a full training checkpoint (missing {missing})")
    start = int(payload["iteration"])
    if payload["config"]["run_name"] != recipe["source_run"] or start != recipe["source_iteration"]:
        raise ValueError(f"Recipe expects {recipe['source_run']} @ {recipe['source_iteration']}, "
                         f"checkpoint is {payload['config']['run_name']} @ {start}")
    cfg, changes = build(payload, recipe, train.apply_overrides, TrainCfg, from_dict)
    cfg.resume, cfg.run_name, cfg.out = str(checkpoint), output.name, str(output)
    cfg.max_iterations = start + int(recipe["iterations"])
    manifest = bank / "manifest.json"
    if sha(manifest) != cfg.task.expanded_planner_sha256:
        raise ValueError(f"{manifest} is not the bank this checkpoint was trained on "
                         f"({cfg.task.expanded_planner_sha256})")
    receiver = {k: str(recipe["receiver"].get(k, "0")) for k in RECEIVER}
    os.environ.update(receiver, HOPE_EXPANDED_PLANNER_BANK=str(bank))
    receipt = dict(
        source=dict(checkpoint=str(checkpoint), sha256=sha(checkpoint), run=payload["config"]["run_name"], iteration=start),
        run_id=cfg.run_name, out=cfg.out, seed=cfg.seed, environments=cfg.num_envs, max_iterations=cfg.max_iterations,
        recipe=str(args.recipe.resolve()), recipe_sha256=sha(args.recipe), changes=changes, receiver=receiver,
        bank_manifest_sha256=cfg.task.expanded_planner_sha256,
        git_commit=subprocess.run(["git", "-C", str(PKG), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    )
    print(json.dumps(receipt, indent=2), flush=True)
    if args.check_only:
        return
    from supermimic_hope.core.trainer import Trainer
    output.mkdir(parents=True, exist_ok=False)
    (output / "finetune_start.json").write_text(json.dumps(receipt, indent=2) + "\n")  # trainer writes config.json
    trainer = Trainer(cfg)
    trainer.load(cfg.resume)
    if trainer.iteration != start:
        raise RuntimeError(f"Resumed at {trainer.iteration}, expected {start}")
    trainer.train()


if __name__ == "__main__":
    main()
