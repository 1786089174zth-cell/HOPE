# FT48 V14-F 接手指南

**先记住这条球路。** Planner 根据球的观测，算出机器人应在什么时刻、什么位置、以什么速度挥拍。接收器根据预测锁定手别与动作。离线 IK 教师给训练提供参考姿态，实际执行由单个全身策略根据最新目标和身体反馈控制。评测按球第一次真实触拍后的物理结果统计。四个环节可以分开查。

**[下载 60k、65k 原始 checkpoint 和配套源码](CHECKPOINTS.md)** · [逐轮文件校验清单](evidence/checkpoints.json)

## 这份记录对应哪次结果

2026-12-26，运行 `FT48-V14-FT166-legal-6144-Fresh-100K-S17`，W&B `5bj1ergz`。从第 0 轮开始，计划 100,000 轮。下表固定使用 **第 65,000 轮的同一个 EMA 导出模型**。100K 是训练计划。分数为每 100 次发球的合法回球数，漏击和没有计划的球也计入分母。

| 数据 | 协议 | 触拍 | 合法 | 漏击 | 触拍后失分 | 分数 |
|---|---|---:|---:|---:|---:|---:|
| SuperGate 3 v1 main | Streaming | 1,197/1,200 | 1,095/1,200 | 3 | 102 | **91.25** |
| 同一原卷 | Native 对齐版 | 1,196/1,200 | 992/1,200 | 4 | 204 | 82.67 |
| 新种子 8928601467608 | Streaming | 1,199/1,200 | 1,107/1,200 | 1 | 92 | **92.25** |
| 同一盲测卷 | Native 对齐版 | 1,197/1,200 | 1,006/1,200 | 3 | 191 | 83.83 |

每行 6 组，每组连续 200 球。MuJoCo 离线核心仿真，保留组内身体和策略历史。尚未据此验证真机。四组都有 1,200/1,200 有效计划，均无摔倒指示。数字可查 [24 组计数](evidence/shards.csv) 和 [权重、协议及评测清单指纹](evidence/frozen.json)。结果支持这一整套方法在本评测条件下有效。拆分单项贡献需要另做消融。

## 先读这一张图

```mermaid
flowchart TD
  A[截至当前的球观测] --> P[Planner 估计来球和回球目标]
  P --> R[接收器检查支持范围并锁手和动作]
  R --> O[公开目标位置 速度 剩余时间 动作码]
  O --> N[单 MLP 全身控制器]
  S[机器人姿态和最近动作] --> N
  N --> Q[29 个主动关节的 PD 目标]
  Q --> M[物理仿真]
  M --> S
  M --> G[独立物理计分]
  R -.离线重放同一锁定过程.-> K[在可用时间内求 IK 和筛选]
  T[仅训练集的真实来球状态] --> K
  K --> W[训练奖励和教师监督]
  M --> W
  W -.训练时更新参数.-> N
```

**推理时没有从教师库到 Actor 的输入。** 同一个动作编号可以对应许多击球姿态。策略收到编号和连续目标，逐帧给关节下指令。接收器不会在线穷举七种 IK，也不会用题号选回球。

## 按问题找代码

| 问题 | 先读 | 实际入口或函数 |
|---|---|---|
| 一颗球到底选哪个动作，交界会不会来回切换 | [Planner 和动作分区](PLANNER.md) | [Plane、public_locks、routes](../../../hope_training/supermimic_hope/supermimic_hope/core/ft48_b.py) 与 [MotorB](../../../a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong/pp_motor_b.hpp) |
| 已看到球却不动，或突然晚挥 | [公开时钟与锁定](PLANNER.md) | [pp_policy.hpp](../../../a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong/pp_policy.hpp) 搜 `causal_locked_`、`accepted_actor_tts`、`obs[81]` |
| 如何给一条新球求 IK，能否换另一侧 | [IK 求解与筛选](IK.md) | [direct_ik](../../../hope_training/supermimic_hope/tools/real/six_ik_native.cpp)、[站立动态修正](ik/dynamic.md)、[迈步骨盆和双腿](ik/steps.md) |
| 教师存在却没有模仿，固定题分母偏低 | [教师与抽样](IK.md) | [resolve、attach、apply](../../../hope_training/supermimic_hope/supermimic_hope/core/ft48_teacher_p0.py) |
| 为什么触球仍下网，为什么没迈步 | [训练和误差诊断](TRAINING.md) | [reward、professor_window_landing](../../../hope_training/supermimic_hope/supermimic_hope/core/task.py)、[tracking_terms](../../../hope_training/supermimic_hope/supermimic_hope/core/tracking.py) |
| 要复查分数、跑一个 IK 或检测接口 | [复核方法](REPRODUCE.md) | [只读核验](verify.py) · [合成来球 IK](ik_example.py) · [跨语言回归检查](check_contract.py) |

## 如何识别真正生效的版本

- 训练包以 `560666b` 为基线叠加本地源码。启动记录中的 `+local-791947835aa67c` 是本地标识。GitHub 交接分支从 `806257ea43836c8aac9822a538f43f353ffe9a50` 继承历史，并对齐 F 组内容。用 [FT48_KIT.json](../../../FT48_KIT.json) 校验实际字节。
- F 组入口是 [train_ft48_v14_legal.py](../../../train_ft48_v14_legal.py)。核对 [启动记录](evidence/fresh_start.json) 和 [实际配置](evidence/effective_config.json)。`--large` 的 6,144 个环境会覆盖配方文件里的初始值。
- 动作是 **1、2、3、4、5、6、8**。7 号左跨 S3、9 号向右迈步反手、E 组实时包校正、固定题额外速度模仿均未启用。脚部模仿仍在。不要据此归因给未启用的功能。
- 这里保存算法和核查证据。两份 checkpoint 在 [Release](CHECKPOINTS.md) 中。大型私有教师和两套测试题另行保留。第一次接手可在仓库根目录运行下面的只读命令。

```bash
python3 -B docs/experiments/ft48-v14f/verify.py
```
