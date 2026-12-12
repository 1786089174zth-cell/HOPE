"""Start the FT48 v8 kit from any directory, with no dependence on Git or the training host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "hope_training/supermimic_hope"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT/"ft48-v8-inputs")
    parser.add_argument("--output", type=Path, help="Fresh output directory. Defaults to runs/<timestamp>")
    parser.add_argument("--large", action="store_true", help="6144 environments, requires more GPU memory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="8 iterations including actor and critic updates")
    args = parser.parse_args()
    data = args.inputs.resolve()
    kit = ROOT/"FT48_KIT.json"
    if kit.is_file():
        print("Checking training kit...", flush=True)
        for name, digest in json.loads(kit.read_text())["files"].items():
            path = ROOT/name
            if not path.is_file():
                parser.error(f"Missing file: {name}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    parser.error(f"Corrupt file: {name}")
    if not (data/"bank/manifest.json").is_file() or not (data/"teachers/E10--train_verified.npz").is_file():
        parser.error("Extract the complete training kit or pass --inputs with the bank and teachers directories")
    os.environ["HOPE_VERIFIED_TEACHER_CACHE"] = str(data/"teachers")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    sys.path.insert(0, str(PKG/"tools"))
    import train_coherent_fresh
    name = "ft48-v8-" + ("smoke-" if args.smoke else "") + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or ROOT/"runs"/name).resolve()
    options = [str(data/"bank"), str(output), "--recipe", str(PKG/"configs/ft48_reachable_fresh_s17.json")]
    if args.check_only:
        options.append("--check-only")
    if args.smoke:
        options.append("--smoke")
    if args.large:
        options.append("--large")
    print(f"Output {output}", flush=True)
    train_coherent_fresh.main(options)


if __name__ == "__main__":
    main()
