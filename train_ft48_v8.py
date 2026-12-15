"""Start FT48 from GitHub or the training kit. V8 is the default. Use --v11 for V11."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "hope_training/supermimic_hope"

ASSETS = "hope_training/whole_body_tracking/assets"
ARCHIVE = ROOT/ASSETS/"mixed_six_ft48/ft48_v8_inputs_s17.zip"
ARCHIVE_SHA256 = "aa09c11d5b714c6bd092490768ad7b04de7bc98dc17829d8747f163caf738652"


def prepare_checkout():
    """Populate only a new root-only sparse clone. Preserve existing sparse selections."""
    if (ROOT/"FT48_KIT.json").is_file():
        return
    git = ["git", "-C", str(ROOT)]
    if not (PKG/"tools/train_coherent_fresh.py").is_file():
        sparse = subprocess.run(git+["config", "--bool", "core.sparseCheckout"],
                                capture_output=True, text=True).stdout.strip()
        if sparse != "true" or subprocess.check_output(git+["sparse-checkout", "list"]).strip():
            raise SystemExit("Missing training code. Use a fresh --sparse clone or a complete checkout.")
        # Do not pull unrelated LFS checkpoints or older banks.
        pkg = "hope_training/supermimic_hope"
        six = ASSETS+"/mixed_six_ft48"
        base = ASSETS+"/wide_stroke_v26_urdf2_plane058_20261110"
        paths = [
            "/*", "!/*/", "/hope_training/whole_body_tracking/.gitattributes",
            "/a3_deploy/A3_MuJoCo_Sim/aimrt_mujoco_sim/src/models/bin/cfg/model/a3_pingpong/",
            f"/{pkg}/supermimic_hope/", f"/{pkg}/tools/train_coherent_fresh.py",
            f"/{pkg}/train.py", f"/{pkg}/evaluate.py", f"/{pkg}/licenses/",
            f"/{pkg}/assets/general_questions_v1_g1234_urdf2_home058_split034.npz",
            f"/{pkg}/configs/ft48_reachable_fresh_s17.json", f"/{pkg}/configs/ft48_v8_requirements.txt",
            f"/{pkg}/docs/ft48_v8.md", f"/{six}/*.npz", f"/{six}/*.json",
            f"/{pkg}/configs/ft48_shared_fresh_s17.json", f"/{pkg}/configs/ft48_timing_fresh_s17.json", f"/{six}/flights/",
            f"/{pkg}/configs/ft48_v11_fresh_s17.json", f"/{pkg}/docs/ft48_v11.md",
            f"/{pkg}/configs/ft48_v12_fresh_s17.json", f"/{pkg}/docs/ft48_v12.md",
            "/"+ARCHIVE.relative_to(ROOT).as_posix(),
            f"/{base}/stand_forehand.npz", f"/{base}/stand_backhand.npz", f"/{base}/step_backhand.npz",
        ]
        print("Fetching FT48 training files...", flush=True)
        subprocess.run(git+["sparse-checkout", "set", "--no-cone", "--stdin"],
                       input="\n".join(paths)+"\n", text=True, check=True)
    if ARCHIVE.is_file() and ARCHIVE.stat().st_size < 1024:
        subprocess.run(git+["lfs", "pull", "--include="+ARCHIVE.relative_to(ROOT).as_posix(),
                            "--exclude="], check=True)


def unpack_inputs(data):
    """Publish a checked bank atomically. Never replace a user's input directory."""
    if data.exists():
        return
    if not ARCHIVE.is_file():
        raise SystemExit("Missing FT48 archive. Run python train_ft48_v8.py --prepare in a fresh sparse clone.")
    if ARCHIVE.stat().st_size < 1024:
        raise SystemExit("Git LFS pointer found. Install Git LFS and rerun python train_ft48_v8.py --prepare.")
    print("Checking and unpacking FT48 data...", flush=True)
    with ARCHIVE.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise SystemExit("FT48 archive checksum mismatch. Check the Git LFS download.")
        with zipfile.ZipFile(stream) as archive, tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            target = Path(tmp)/"inputs"
            archive.extractall(target)
            target.rename(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT/"ft48-v8-inputs")
    parser.add_argument("--output", type=Path, help="Fresh output directory. Defaults to runs/<timestamp>")
    parser.add_argument("--large", action="store_true", help="6144 environments, requires more GPU memory")
    recipe_group = parser.add_mutually_exclusive_group()
    recipe_group.add_argument("--v12", action="store_true")
    parser.add_argument("--home", choices=("mixed","center","offset"),default="mixed")
    parser.add_argument("--wandb", action="store_true",help="Log scalar metrics to the existing W&B project")
    parser.add_argument("--ablation",choices=("bank","tracking","full"),default="full")
    parser.add_argument("--pilot",type=int,choices=(10000,20000))
    recipe_group.add_argument("--v11", action="store_true",
                              help="V10 motion and IK, V11 packet replay, contact and rally training")
    recipe_group.add_argument("--professor-timing", action="store_true",
                              help="Experimental V10 forehands using the standing stroke clock")
    recipe_group.add_argument("--shared-forehands", action="store_true",
                              help="Experimental v9 forehands and uncapped fixed notices, reuses v8 inputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Fetch and unpack v8 data in a new sparse clone")
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="8 iterations including actor and critic updates")
    args = parser.parse_args()
    if not args.v12 and (args.home!="mixed" or args.wandb or args.pilot or args.ablation!="full"):
        parser.error("Use the V12 launcher for V12 options")
    if args.v12 and args.ablation!="full" and not (args.pilot or args.smoke or args.check_only):
        parser.error("Ablations require --pilot, --check-only or --smoke")
    data = args.inputs.resolve()
    if args.prepare:
        prepare_checkout()
    if data == ROOT/"ft48-v8-inputs":
        unpack_inputs(data)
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
        parser.error("Incomplete inputs. Use --inputs with the bank and teachers directories")
    if args.prepare:
        print(f"Ready: {data}")
        return
    os.environ["HOPE_VERIFIED_TEACHER_CACHE"] = str(data/"teachers")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    sys.path.insert(0, str(PKG/"tools"))
    import train_coherent_fresh
    prefix = "ft48-v9-" if args.shared_forehands else "ft48-v8-"
    recipe = "ft48_shared_fresh_s17.json" if args.shared_forehands else "ft48_reachable_fresh_s17.json"
    if args.professor_timing:
        prefix, recipe = "ft48-v10-", "ft48_timing_fresh_s17.json"
    if args.v11:
        prefix, recipe = "ft48-v11-", "ft48_v11_fresh_s17.json"
    if args.v12:
        prefix, recipe = "ft48-v12-", "ft48_v12_fresh_s17.json"
    name = prefix + ("smoke-" if args.smoke else "") + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or ROOT/"runs"/name).resolve()
    options = [str(data/"bank"), str(output), "--recipe", str(PKG/"configs"/recipe)]
    if args.v12:
        options += ["--home",args.home,"--ablation",args.ablation]
        if args.pilot:
            options += ["--pilot",str(args.pilot)]
        if args.wandb:
            options.append("--wandb")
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
