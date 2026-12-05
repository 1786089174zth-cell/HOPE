#!/usr/bin/env bash
# New four-stroke policies start from two randomly initialized actors.
set -euo pipefail
cd "$(dirname "$0")"
for arg in "$@"; do
  case "$arg" in
    resume=*|actor_architecture=*|frames=*|task.planner_replay_split=*|task.planner_first_packet_only=*)
      echo "The fresh dual-stream recipe fixes initialization, architecture and training split: $arg" >&2
      exit 2 ;;
  esac
done
source ../../docs/worklog/evidence/supermimic-4090-a050-s17-35866/code/recipe.sh
exec "${SUPERMIMIC_PYTHON:-python3}" -u train.py "${supermimic_args[@]}" \
  run_name=dual_stream_s17 max_iterations=35866 \
  task.planner_replay_probability=0.75 task.planner_replay_split=train "$@"
