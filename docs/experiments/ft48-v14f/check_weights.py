"""Read the two published V14-F checkpoints by hash. CPU-only, no training or network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
E = HERE / "evidence"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, spec, load_actor):
    require(path.stat().st_size == spec["bytes"], f"{path.name}: wrong size or partial download")
    require(sha256(path) == spec["sha256"], f"{path.name}: SHA-256 mismatch")
    print(path.name, "SHA-256 OK", spec["sha256"])
    if not load_actor:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(REPO / "hope_training/supermimic_hope"))
    import torch
    from supermimic_hope import a3
    from supermimic_hope.core.nets import ACT, OBS, Actor

    torch.set_num_threads(1)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(payload["format"] == "supermimic_hope_core_v1", "Bad checkpoint format")
    require(payload["iteration"] == spec["iteration"], "Unexpected iteration")
    require({"actor", "actor_ema", "critic", "dynamics", "opt_pi", "opt_v",
             "opt_wm", "task_state"} <= payload.keys(), "Missing training state")
    # The published run configuration uses a relative output path.
    cfg = json.loads(json.dumps(payload["config"]))
    cfg["out"] = "runs/" + Path(cfg["out"]).name
    require(cfg == read_json(E / "effective_config.json"), "Unexpected run configuration")
    print("Iteration", payload["iteration"], "env_steps", payload["env_steps"], cfg["actor_architecture"])
    with torch.inference_mode():
        model = Actor(cfg["frames"], tuple(cfg["actor_hidden"]),
                      architecture=cfg["actor_architecture"]).eval()
        test = torch.zeros((2, cfg["frames"], OBS))
        test[1, :, 109] = torch.linspace(0.36, 0.18, cfg["frames"])
        for field in ("actor_ema", "actor"):
            params = payload[field]
            require(all(torch.isfinite(x).all() for x in params.values()), field + " nonfinite weights")
            model.load_state_dict(params, strict=True)
            result = model(test)
            require(result.shape == (2, ACT) and torch.isfinite(result).all(), "Bad actor output")
            require(model.active.sum().item() == 29 and not result[:, list(a3.PASSIVE)].any(),
                    "Unexpected passive joint output")
            print(field, "strict load and CPU forward OK", tuple(result.shape))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("path", type=Path, help="directory with both files or one model_N.pt")
    arg.add_argument("--load", action="store_true", help="also check configuration and run both actors")
    args = arg.parse_args()
    manifest = read_json(E / "checkpoints.json")
    require(sha256(REPO / "FT48_KIT.json") == manifest["source_version"], "Different training kit")
    specs = {e["filename"]: e for e in manifest["checkpoints"]}
    if args.path.is_dir():
        for name, spec in specs.items():
            verify(args.path / name, spec, args.load)
    else:
        require(args.path.name in specs, "Keep the published filename model_60000.pt or model_65000.pt")
        verify(args.path, specs[args.path.name], args.load)


if __name__ == "__main__":
    main()
