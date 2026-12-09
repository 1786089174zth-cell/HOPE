set -euo pipefail
OUT="$1"
BASE=/mnt/d/CapstoneTraining/validation-runs/supergate-65205-main-20261208
T=$(dirname "$(dirname "$(tail -1 /mnt/d/CapstoneTraining/validation-runs/supergate-professor-gap-65205/geometry-build.log)")")
SG="$T/bench/a3_deploy/a3_deploy_example/scripts/supergate"
PY="$HOME/.cache/hope-gru-19000-eval/bin/python"
D="$HOME/.cache/hope-clock-65205/deps/usr"
ENGINE="$HOME/.cache/hope-sg-65205-20261208/engine401"
ORT="$HOME/workspace/HOPE/a3_deploy/a3_deploy_example/thirdparty/onnxruntime/onnxruntime-linux-x64-1.19.2"
export PYTHONPATH="$ENGINE" LD_LIBRARY_PATH="$D/lib/x86_64-linux-gnu:$ORT/lib:$ENGINE/mujoco"
export CPLUS_INCLUDE_PATH="$D/include" LIBRARY_PATH="$D/lib/x86_64-linux-gnu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HOPE_EXPERIMENT_TWO_PACKET=1
export SUPERGATE_HOME_X=-0.58 SUPERGATE_LEFT_HAND=0.847,0.1128 SUPERGATE_FH_BAND=-0.92,-0.34 SUPERGATE_BH_BAND=-0.34,0.64
XML="$BASE/official/a3_deploy/A3_MuJoCo_Sim/aimrt_mujoco_sim/src/models/bin/cfg/model/a3_pingpong/a3_pingpong.xml"
"$PY" "$SG/run.py" --library "$T/build/native_batch.so" --model-xml "$XML" --ready-state "$BASE/ready401.npz" --policy "student=$OUT/bundle" --dataset "$SG/data/main" --output "$OUT/native" --threads 6 >"$OUT/geometry.log" 2>&1

