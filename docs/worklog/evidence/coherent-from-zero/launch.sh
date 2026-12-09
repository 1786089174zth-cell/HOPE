#!/usr/bin/env bash
# Run in the same Linux Python/CUDA environment as the previous SuperMimic run.
set -euo pipefail
if [[ $# -ne 3 || ( "$1" != "--check-only" && "$1" != "--start" ) ]]; then
  echo 'Usage: bash launch.sh --check-only|--start /path/to/HOPE /path/to/run-parent' >&2
  exit 2
fi
mode=$1
kit=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$2" && pwd -P)
mkdir -p "$3"
parent=$(cd "$3" && pwd -P)
base=a7556988532490648fc843b902ef4287fa0407a5
revision=$(tr -d '\r\n' < "$kit/REVISION")
ref=refs/heads/experiment/ft48-coherent-from-zero
if ! git -C "$repo" cat-file -e "$base^{commit}" 2>/dev/null; then
  git -C "$repo" fetch --no-tags https://github.com/1786089174zth-cell/HOPE.git refs/heads/experiment/ft48-verified-direct-action
fi
git -C "$repo" bundle verify "$kit/receiver.bundle"
read -r bundled bundled_ref < <(git bundle list-heads "$kit/receiver.bundle" "$ref")
[[ "$bundled" == "$revision" && "$bundled_ref" == "$ref" ]]
git -C "$repo" fetch --no-tags "$kit/receiver.bundle" "$ref"
git -C "$repo" merge-base --is-ancestor "$base" "$revision"
work="$parent/.hope-sources/ft48-coherent-$revision"
if [[ ! -d "$work" ]]; then
  mkdir -p "$(dirname "$work")"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" worktree add --detach --no-checkout "$work" "$revision"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$work" sparse-checkout set --cone \
    a3_deploy/A3_MuJoCo_Sim/aimrt_mujoco_sim/src/models/bin/cfg/model/a3_pingpong \
    hope_training/supermimic_hope hope_training/whole_body_tracking/assets/mixed_six_ft48 \
    hope_training/whole_body_tracking/assets/wide_stroke_v26_urdf2_plane058_20261110 research/return_planner/dual_causal
  GIT_LFS_SKIP_SMUDGE=1 git -C "$work" restore --source HEAD --staged --worktree -- .
fi
[[ "$(git -C "$work" rev-parse HEAD)" == "$revision" ]]
git -C "$work" diff --quiet HEAD --
physical=hope_training/whole_body_tracking/assets/wide_stroke_v26_urdf2_plane058_20261110/physical_tuple_bank.npz
git -C "$work" lfs checkout "$physical"
if [[ $(wc -c < "$work/$physical") -lt 200 ]]; then
  git -C "$work" lfs pull --include="$physical" --exclude=""
fi
export HOPE_EXPERIMENT_TWO_PACKET=1 HOPE_COHERENT_TWO_PACKET=1
export HOPE_EXPANDED_PLANNER_BANK="$kit/bank" HOPE_VERIFIED_TEACHER_CACHE="$kit/teachers"
mkdir -p "$parent/.launches"
ticket=$(mktemp -d "$parent/.launches/hope-ft48-coherent-s17-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
run="$parent/$(basename "$ticket")"
printf '%s\n' "$run" | tee "$ticket/output_path"
printf '%s\n' "$work" > "$ticket/source_path"
py=${SUPERMIMIC_PYTHON:-python}
cd "$work/hope_training/supermimic_hope"
entry=tools/train_coherent_fresh.py
"$py" -u "$entry" "$kit/bank" "$run" --check-only | tee "$ticket/preflight.log"
if [[ "$mode" == "--start" ]]; then
  echo "Training output: $run"
  "$py" -u "$entry" "$kit/bank" "$run" 2>&1 | tee "$ticket/train.log"
fi
