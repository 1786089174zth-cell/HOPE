"""A/B of HOPE_PROVISIONAL_HOLD_PACKETS on the frozen 58,500 EMA (852 held-out continuous flights).

    D:/APP/miniconda/envs/isaaclab/python.exe run_hold.py

Each arm runs the unchanged run_58500.py (copied from coherent-target-65205-1796852533581) through the
low-priority Windows wrapper, against the fix/provisional-stroke-hysteresis worktree, with the receiver
settings of the 58500-base arm (HOPE_EXPERIMENT_TWO_PACKET=1, coherent off). Only the hold differs.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parent
repo = Path("C:/Users/ROG/Desktop/UCB/Capstone/HOPE-provisional-hysteresis")
pkg = repo / "hope_training/supermimic_hope"
checkpoint = Path("D:/CapstoneTraining/validation-runs/supergate-professor-planner-58500/model_58500.pt")
old = root.parent / "same-hand-65205-physical"
deps = "D:/CapstoneTraining/supermimic_fork_deps_py311_20261123"
base_env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                HOPE_EXPERIMENT_TWO_PACKET="1", HOPE_SUPERMIMIC_DEPS=deps,
                HOPE_VERIFIED_TEACHER_CACHE=str(root.parent / "verified-waist-ab-25000" / "teachers"),
                PYTHONPATH=deps + os.pathsep + str(old / "py311"))
base_env.pop("HOPE_COHERENT_TWO_PACKET", None)
base_env.pop("CUDA_VISIBLE_DEVICES", None)
holds = [int(h) for h in sys.argv[1:]] or [0, 2, 3]


def arm(hold):
    env = dict(base_env, HOPE_PROVISIONAL_HOLD_PACKETS=str(hold))
    with (root / f"hold{hold}.log").open("w") as log:
        subprocess.run([sys.executable, str(old / "windows_eval.py"), str(root / "run_58500.py"), str(repo),
                        str(checkpoint), str(root / f"hold{hold}")],
                       cwd=pkg, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


with ThreadPoolExecutor(len(holds)) as pool:
    for future in [pool.submit(arm, h) for h in holds]:
        future.result()
print("done", holds)
