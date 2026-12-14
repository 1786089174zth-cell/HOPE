"""Build a portable training kit from the current checkout and verified external inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT/"hope_training/supermimic_hope"
ASSETS = ROOT/"hope_training/whole_body_tracking/assets"
XML = ROOT/"a3_deploy/A3_MuJoCo_Sim/aimrt_mujoco_sim/src/models/bin/cfg/model/a3_pingpong"


def files(bank, teachers):
    six = ASSETS/"mixed_six_ft48"
    base = ASSETS/"wide_stroke_v26_urdf2_plane058_20261110"
    source = [ROOT/"train_ft48_v8.py", ROOT/"LICENSE", PKG/"train.py", PKG/"evaluate.py",
              PKG/"tools/train_coherent_fresh.py", PKG/"configs/ft48_reachable_fresh_s17.json",
              PKG/"configs/ft48_shared_fresh_s17.json", PKG/"configs/ft48_timing_fresh_s17.json",
              PKG/"configs/ft48_v11_fresh_s17.json",
              PKG/"assets/general_questions_v1_g1234_urdf2_home058_split034.npz",
              *[base/(name+".npz") for name in ("stand_forehand", "stand_backhand", "step_backhand")],
              *six.glob("*.npz"), *six.glob("*.json"), *six.glob("flights/*/packets.npz"),
              PKG/"supermimic_hope/__init__.py", PKG/"supermimic_hope/a3.py",
              *(PKG/"supermimic_hope/core").glob("*.py"), *(PKG/"licenses").rglob("*"), *XML.rglob("*")]
    for path in sorted(source):
        if path.is_file():
            yield path.relative_to(ROOT).as_posix(), path
    yield "README.md", PKG/"docs/ft48_v8.md"
    yield "requirements.txt", PKG/"configs/ft48_v8_requirements.txt"
    for name in ["manifest.json"] + [key+".npy" for key in json.loads((bank/"manifest.json").read_text())["sha256"]]:
        yield "ft48-v8-inputs/bank/"+name, bank/name
    for name in ("E10--train_verified.npz", "E10--heldout_verified.npz"):
        yield "ft48-v8-inputs/teachers/"+name, teachers/name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("teachers", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta = dict(commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                               text=True).strip(), files={})
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for name, path in files(args.bank, args.teachers):
            with path.open("rb") as stream:
                meta["files"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
            z.write(path, name)
        z.writestr("FT48_KIT.json", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
