# HOPE · FT48 V14-F

**[从这里开始读中文交接文档](../docs/experiments/ft48-v14f/README.md)**

这条分支固定记录从零长训第 65,000 轮的 EMA。SuperGate 3 v1 原卷 Streaming 合法回球 **1,095/1,200（91.25）**，Native 对齐版 **992/1,200（82.67）**。同权重新种子盲测 Streaming **1,107/1,200（92.25）**。以上均为离线仿真。

| 想知道什么 | 从哪里开始 |
|---|---|
| 同一颗球怎样定手别、锁动作、决定是否迈步 | [Planner、分区及控制接口](../docs/experiments/ft48-v14f/PLANNER.md) |
| 怎样结合动作示范、剩余时间和碰撞解 IK | [教师求解与准入](../docs/experiments/ft48-v14f/IK.md) |
| 为什么可以移重心又不迈步，哪些奖励在用 | [训练与评测](../docs/experiments/ft48-v14f/TRAINING.md) |
| 想检查实现和数字 | [复核步骤与文件清单](../docs/experiments/ft48-v14f/REPRODUCE.md) |

保留了训练和接收器的源码、两套评测 Planner、实际参数、证据和 CPU 示例。[下载 60k、65k 原始 checkpoint 和配套代码](../docs/experiments/ft48-v14f/CHECKPOINTS.md)。大型教师库与评测题另行保留。[原项目说明](../README.md) · [AI 阅读入口](../AGENTS.md)
