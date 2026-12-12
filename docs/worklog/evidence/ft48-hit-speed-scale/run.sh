set -euo pipefail
# SuperGate native, frozen 58,500 bundle, field hit-speed scale 1.0 / 0.9 / 0.8. Everything else as
# supergate-professor-planner-58500/score.sh; the library is that run's patched bench plus tools/supergate/hit_scale.py.
OUT=/mnt/d/CapstoneTraining/validation-runs/hit-scale-58500-20261211
BASE=/mnt/d/CapstoneTraining/validation-runs/supergate-65205-main-20261208
OLD=$(dirname "$(dirname "$(tail -1 /mnt/d/CapstoneTraining/validation-runs/supergate-professor-gap-65205/geometry-build.log)")")
REPO=/mnt/c/Users/ROG/Desktop/UCB/Capstone/HOPE-provisional-hysteresis
T=$(mktemp -d "$HOME/.cache/sg-hitscale-XXXXXX")
cp -r "$OLD/bench" "$T/bench"
SG="$T/bench/a3_deploy/a3_deploy_example/scripts/supergate"
PY="$HOME/.cache/hope-gru-19000-eval/bin/python"
D="$HOME/.cache/hope-clock-65205/deps/usr"
ENGINE="$HOME/.cache/hope-sg-65205-20261208/engine401"
ORT="$HOME/workspace/HOPE/a3_deploy/a3_deploy_example/thirdparty/onnxruntime/onnxruntime-linux-x64-1.19.2"
export PYTHONPATH="$ENGINE" LD_LIBRARY_PATH="$D/lib/x86_64-linux-gnu:$ORT/lib:$ENGINE/mujoco"
export CPLUS_INCLUDE_PATH="$D/include" LIBRARY_PATH="$D/lib/x86_64-linux-gnu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HOPE_EXPERIMENT_TWO_PACKET=1
export SUPERGATE_HOME_X=-0.58 SUPERGATE_LEFT_HAND=0.847,0.1128 SUPERGATE_FH_BAND=-0.92,-0.34 SUPERGATE_BH_BAND=-0.34,0.64
python3 "$REPO/hope_training/supermimic_hope/tools/supergate/hit_scale.py" "$SG/native/native_batch.cpp"
grep -c "cmd.velocity\*=sg_hit_scale" "$SG/native/native_batch.cpp" > "$OUT/patch-check.txt"
"$PY" "$SG/build.py" --output "$T/build" --eigen-include "$D/include/eigen3" --ort-root "$ORT" >"$OUT/build.log" 2>&1
sha256sum "$T/build/native_batch.so" "$SG/native/native_batch.cpp" > "$OUT/library.sha256"
XML="$BASE/official/a3_deploy/A3_MuJoCo_Sim/aimrt_mujoco_sim/src/models/bin/cfg/model/a3_pingpong/a3_pingpong.xml"
BUNDLE=/mnt/d/CapstoneTraining/validation-runs/supergate-professor-planner-58500/bundle
for s in 1.0 0.9 0.8; do
  SUPERGATE_HIT_SPEED_SCALE=$s "$PY" "$SG/run.py" --library "$T/build/native_batch.so" --model-xml "$XML" \
    --ready-state "$BASE/ready401.npz" --policy "student=$BUNDLE" --dataset "$SG/data/main" \
    --output "$OUT/scale-$s" --threads 6 >"$OUT/scale-$s.log" 2>&1 &
done
wait
echo done
