#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arg in "$@"; do
  case "$arg" in
    resume=*|actor_architecture=*|frames=*|task.assets=*|task.planner_replay_split=*|task.mixed_six_ik_sha256=*|task.verified_selector_sha256=*)
      echo "The six-stroke recipe uses fresh weights and the training split: $arg" >&2
      exit 2 ;;
  esac
done
source ../../docs/worklog/evidence/supermimic-4090-a050-s17-35866/code/recipe.sh
read -r ik_sha256 _ < <(sha256sum ../whole_body_tracking/assets/mixed_six_ft48/ik_eligibility.npz)
read -r selector_sha256 _ < <(sha256sum ../whole_body_tracking/assets/mixed_six_ft48/verified_stroke_tree.npz)
exec "${SUPERMIMIC_PYTHON:-python3}" -u train.py "${supermimic_args[@]}" \
  run_name=mixed_six_ft48_s17 max_iterations=100000 capture=true save_first=true actor_architecture=dual_body_mlp_causal_v2 \
  task.assets=assets/mixed_six_ft48 task.mixed_six_revised=true task.mixed_six_early_prepare=true task.mixed_six_ik_sha256="$ik_sha256" \
  task.verified_selector_sha256="$selector_sha256" task.causal_stream_probability=0.4 task.planner_replay_split=train \
  'task.minimum_lead=[0.5,0.6,0.86,0.64,0.86,0.74]' 'task.complete_lead=[0.58,0.72,0.86,0.96,0.86,0.74]' \
  'task.short_notice_probability=[0,0,0,0,0,0]' task.target_jitter_pos=0 task.target_jitter_vel=0 \
  task.edge_probability=0 task.plane_shift=0 task.low_probability=0 task.low_on_plane=0 \
  task.target_bias=0 "$@"
