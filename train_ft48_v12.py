"""FT48 V12 launcher. --launch prepares, checks and smoke-tests the full-size run."""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import train_ft48_v8


def launch(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--home", choices=("mixed", "center", "offset"), default="mixed")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Stop after the 6144 smoke test")
    args = parser.parse_args(argv)
    run = (
        args.output
        or Path(__file__).resolve().parent
        / "runs"
        / datetime.now().strftime("FT48-V12-6144-Fresh-100K-S17-%Y%m%d-%H%M%S")
    ).resolve()
    smoke = run.with_name(run.name + "-smoke")
    if run.exists() or smoke.exists():
        parser.error("Run or smoke directory already exists. Specify a fresh output directory.")
    base = [sys.executable, "-u", str(Path(__file__).resolve()), "--large", "--home", args.home]
    if args.inputs:
        base.extend(["--inputs", str(args.inputs.resolve())])
    if args.wandb:
        import wandb  # fail before starting any compute if telemetry is missing

        if not wandb.__version__:
            parser.error("Install the wandb SDK")
    for flag in ("--prepare", "--check-only"):
        subprocess.run([*base, flag], check=True)
    # Separate processes release graphs, CUDA buffers and RNG state before the fresh run.
    logger = ["--wandb"] if args.wandb else []
    subprocess.run([*base, "--smoke", "--output", str(smoke), *logger], check=True)
    if not args.verify_only:
        subprocess.run([*base, "--output", str(run), *logger], check=True)


if __name__ == "__main__":
    if "--launch" in sys.argv or "--verify-only" in sys.argv:
        launch(sys.argv[1:])
    else:
        sys.argv.append("--v12")
        if not any(k in sys.argv for k in ("--smoke", "--prepare", "--large")):
            sys.argv.append("--large")
        train_ft48_v8.main()
