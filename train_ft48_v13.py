"""Explicit paired V13 checks. This entry point cannot start a long run."""
import argparse
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--actor-radius", choices=("raw", "masked"), required=True)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    p.add_argument("--screened-six", action="store_true", help="Explicitly select the reviewed, six-motion lab catalogue")
    p.add_argument("--right-step", action="store_true", help="Add the opt-in right-step and reviewed-command overlay")
    a = p.parse_args()
    if a.right_step and not a.screened_six:
        p.error("--right-step requires --screened-six")
    if a.screened_six and a.actor_radius != "masked":
        p.error("--screened-six requires --actor-radius masked")
    pkg = Path(__file__).resolve().parent / "hope_training/supermimic_hope"
    data = a.inputs.resolve()
    if not (data/"bank/manifest.json").is_file() or not (data/"teachers/E10--train_verified.npz").is_file():
        p.error("Use the complete seed-17 bank and teachers input directory")
    os.environ["HOPE_VERIFIED_TEACHER_CACHE"] = str(data / "teachers")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    sys.path.insert(0, str(pkg / "tools"))
    import train_coherent_fresh
    train_coherent_fresh.main([str(data/"bank"), str(a.output.resolve()), "--large",
                               "--recipe", str(pkg / "configs/ft48_v12_fresh_s17.json"),
                               "--v13-actor-radius", a.actor_radius,
                               *(["--v13-screened-six"] if a.screened_six else []),
                               *(["--v13-right-step","--v13-b","--v13-c","rally"] if a.right_step else []),
                               "--smoke" if a.smoke else "--check-only"])


if __name__ == "__main__":
    main()
