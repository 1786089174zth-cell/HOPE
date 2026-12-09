set -euo pipefail
RUN="$1"
BASE=/mnt/d/CapstoneTraining/validation-runs/supergate-65205-main-20261208
SG_BENCH="$HOME/.cache/sg-stream-65205-20261208/bench/a3_deploy/a3_deploy_example/scripts/supergate"
SG_LIBRARY="$HOME/.cache/sg-stream-65205-20261208/build/native_batch.so"
ENGINE="$HOME/.cache/hope-sg-65205-20261208/engine401"
PY="$HOME/.cache/hope-gru-19000-eval/bin/python"
ORT="$HOME/workspace/HOPE/a3_deploy/a3_deploy_example/thirdparty/onnxruntime/onnxruntime-linux-x64-1.19.2"
export LD_LIBRARY_PATH="$HOME/.cache/hope-clock-65205/deps/usr/lib/x86_64-linux-gnu:$ORT/lib:$ENGINE/mujoco"
export PYTHONPATH="$ENGINE" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOPE_EXPERIMENT_TWO_PACKET=1 SUPERGATE_HOME_X=-0.58 SUPERGATE_LEFT_HAND=0.847,0.1128 SUPERGATE_FH_BAND=-0.92,-0.275 SUPERGATE_BH_BAND=-0.275,0.661
XML="$BASE/official/a3_deploy/A3_MuJoCo_Sim/aimrt_mujoco_sim/src/models/bin/cfg/model/a3_pingpong/a3_pingpong.xml"
"$PY" -u "$SG_BENCH/run.py" --library "$SG_LIBRARY" --model-xml "$XML" --ready-state "$BASE/ready401.npz" --policy "student=$RUN/bundle" --dataset "$SG_BENCH/data/main" --output "$RUN/stream" --threads 6 >"$RUN/stream.log" 2>&1
