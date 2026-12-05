#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arg in "$@"; do
  case "$arg" in
    resume=*|actor_architecture=*|frames=*|task.planner_replay_split=*|task.planner_first_packet_only=*|task.causal_lock_mode=*)
      echo "Fresh causal training fixes actor, initialization and training split: $arg" >&2
      exit 2 ;;
  esac
done
source ../../docs/worklog/evidence/supermimic-4090-a050-s17-35866/code/recipe.sh
exec "${SUPERMIMIC_PYTHON:-python3}" -u train.py "${supermimic_args[@]}" \
  actor_architecture=dual_body_mlp_causal_v2 run_name=dual_causal_s17 max_iterations=35866 \
  task.causal_stream_probability=0.75 task.planner_replay_split=train "$@"
