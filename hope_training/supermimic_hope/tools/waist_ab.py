"""Paired short fine-tune from an EMA. Use a fresh output directory for each arm."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import from_dict
import torch
from supermimic_hope.core.trainer import TrainCfg, Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=("A", "B"))
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--ft48-angle-and-action", action="store_true",
                        help="Enable angle-only arm imitation and direct_action on verified fixed FT48 strokes")
    parser.add_argument("--laptop-pilot", action="store_true",
                        help="Use the public bank and a reduced local training budget")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 500 or os.environ.get("HOPE_EXPERIMENT_TWO_PACKET") != "1":
        parser.error("Use 1 to 500 iterations and set HOPE_EXPERIMENT_TWO_PACKET=1")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new or empty output directory")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    cfg = from_dict(TrainCfg, state["config"])
    cfg.max_iterations = state["iteration"] + args.iterations
    cfg.run_name, cfg.out = args.output.name, str(args.output)
    cfg.task.stroke_waist_imitation = float(args.arm == "B")
    cfg.task.ft48_angle_and_action = args.ft48_angle_and_action
    if args.laptop_pilot:
        public_hash = "dc3f78071382092513bbcb1b47b38c5b17d5e0e977b1f09b85b5e6ef39d7ac51"
        manifest = Path(os.environ["HOPE_EXPANDED_PLANNER_BANK"]) / "manifest.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != public_hash:
            parser.error("The laptop pilot requires the published 5 cm training bank")
        cfg.task.expanded_planner_sha256 = public_hash
        cfg.device, cfg.num_envs, cfg.buffer_steps = "cuda:0", 128, 128
        cfg.learn.wm_batches, cfg.learn.wm_batch, cfg.learn.batch = 2, 128, 128
        cfg.capture = False
    cfg.log_interval = min(10, args.iterations)
    trainer = Trainer(cfg)
    trainer.load(args.checkpoint)
    trainer.actor.load_state_dict(state["actor_ema"], strict=True)
    trainer.train()


if __name__ == "__main__":
    main()
