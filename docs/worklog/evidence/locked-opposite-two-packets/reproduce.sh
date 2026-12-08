#!/usr/bin/env bash
# Run from this machine. Use a fresh output path to preserve the recorded experiment.
set -euo pipefail
e=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$e" rev-parse --show-toplevel)
workspace=$(dirname "$(dirname "$repo")")
output=${1:?supply a new experiment directory under the workspace}
base="$workspace/first-packet-margin-f8z78x/HOPE"
ck="$workspace/supermimic-runs/hope-six-expanded-s17-100k-2NCIIb/final_65205.pt"
bundle="$workspace/first-packet-margin-f8z78x/bundle"
py="$workspace/.supermimic-venv/bin/python"
test "$(git -C "$base" rev-parse HEAD)" = cb038dc17063e460c08462eef99dd14dbbe687ba
test -z "$(git -C "$base" status --porcelain --untracked-files=no)"
mkdir "$output"
output=$(realpath "$output")
test "$(dirname "$output")" = "$workspace"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$workspace/planner-first-sighting-oM79As/scipy-dep:$repo/hope_training/supermimic_hope:$repo/hope_training/supermimic_hope/tools/real"
cpu=(nice -n 15 ionice -c 3 "$py")
HOPE_EXPERIMENT_TWO_PACKET=0 "${cpu[@]}" "$e/run_ema.py" "$base" "$ck" "$output/A"
cmp "$output/A/by_question.csv" "$workspace/first-packet-margin-f8z78x/B/by_question.csv"
export HOPE_EXPERIMENT_TWO_PACKET=1
"${cpu[@]}" "$e/run_ema.py" "$repo" "$ck" "$output/B"
"${cpu[@]}" "$e/analyze.py" "$output"
"${cpu[@]}" "$e/actor_inputs.py" "$output"
"${cpu[@]}" "$e/outcomes.py" "$output"
inc="$repo/a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include"
ort="$workspace/gate3-100-work/native/a3_deploy/a3_deploy_example/thirdparty/onnxruntime/onnxruntime-linux-x64-1.19.2"
nice -n 15 g++ -std=c++20 -O0 -g0 -I"$inc" -I/usr/include/eigen3 -I"$ort/include" "$e/receiver_probe.cpp" -o "$output/probe" -L"$ort/lib" -Wl,-rpath,"$ort/lib" -Wl,--wrap=clock_gettime -lonnxruntime -lyaml-cpp -pthread
"${cpu[@]}" "$e/native_parity.py" "$output" "$output/probe" "$bundle"
"${cpu[@]}" "$e/boundary_checks.py" "$output" "$output/probe" "$bundle"
for question in 832916 592009; do
    "${cpu[@]}" "$e/slow_motion.py" "$output" "$question"
done
