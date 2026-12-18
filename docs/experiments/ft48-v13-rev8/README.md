# HOPE FT48 V13 rev8 · 离线验证版

**本分支仅供仿真和接口验证。请勿接入真机。** 当前没有 V13 正式长训权重。随附两份 8 轮短测 EMA 的回放均出现跌倒标记，尚未学会稳定站立和接球。

基于 [V12 560666b](https://github.com/1786089174zth-cell/HOPE/commit/560666bb5afe5bbc0469e6e17cfde7f9cf5f0c38)，包含截至 2026-12-18 的 V13 实验改动。保留六动作、原采样池和 V12 奖励。

## 改动

* 统一 HOME 右侧 27.5 cm 的接收接口。对交界区候选使用当前可见的目标位置、速度、起姿、准备时间和风险检查。决策不按测试题号查表。
* 引入教授参考、局部初值重求和整段动作检查。对应的三个增量目录为 `hope_training/whole_body_tracking/assets/mixed_six_ft48/` 下的 `v13_candidates`、`v13_professor`、`v13_region`。训练侧装入 68,652 条教授参考。可用性还取决于当前指令及交接条件。
* 引入 raw 和 masked 两种输入对照。masked 仅对 Actor 的历史输入屏蔽预测半径通道，接收器和动作选择仍使用真实半径。两组不互换输入模式。
* 参考 [上游 Planner #138](https://github.com/hitchOpen/HOPE/pull/138) 同步低球判定、回合识别、遮挡恢复与同侧指令修订。保留双路接收检查和独立的 [V13 配置](../../../hope_ws/src/hope_planner_cpp/config/ft48_v13/model21800_flight_packetizer.yaml)。训练库保留原有预测与 IK 配对。换用新预测前仍需逐条复核教师。
* 新增分高度配对分析。保留正式 SuperGate 规则。当前结果不足以证明 125–140 cm 区域已经解决。

## 两份仿真样例

[raw](smoke-only/raw) 和 [masked](smoke-only/masked) 各自包含 `exported/policy.onnx` 与 `params/deploy.yaml`。权重来自 rev7 的同配置独立短测，rev8 沿用这两份导出做接口验证。两组均从零开始，seed 17，6,144 环境，mixed HOME，预热 1 轮，共 8 轮。每组在 6 个分片首球上 6/6 标记跌倒，0/6 触拍。没有正式 V13 SuperGate 分数。

ONNX 使用 Git LFS。YAML 只将导出机上的 checkpoint 绝对路径缩写成文件名，保留来源 SHA-256。此处只提供推理权重，不含优化器或续训存档。请勿把它们复制到机器人部署目录。

在本分支仓库根目录，确保下列目录与代码文件都已检出。若使用稀疏检出，需先补全原 V12 依赖和 V13 的新增文件。

```bash
git lfs pull --include="docs/experiments/ft48-v13-rev8/smoke-only/*/exported/policy.onnx"
sha256sum -c docs/experiments/ft48-v13-rev8/SHA256SUMS
```

## 预检和短测

使用 [V12 环境](../../../hope_training/supermimic_hope/docs/ft48_v12.md) 及已完整校验的 seed 17 输入目录。INPUTS 下必须有 bank 和 teachers，OUT 指向新的实验父目录。V13 入口仅开放预检和短测。V12 的启动命令仍对应 V12。

```bash
set -eu
: "${INPUTS:?set INPUTS to the verified input directory}"
: "${OUT:?set OUT to a new experiment directory}"
for mode in raw masked; do
  python -u train_ft48_v13.py --actor-radius "$mode" --inputs "$INPUTS" --output "$OUT/$mode" --check-only
  python -u train_ft48_v13.py --actor-radius "$mode" --inputs "$INPUTS" --output "$OUT/$mode" --smoke
done
```

rev8 本地验证通过 337 项 ROS 测试和 28 项 FT48 测试，包含 6,144 环境 GPU 检查。短测只验证执行流程。跨版本结果应在同一协议下另行测量合法回台、扭矩需求和跌倒率。
