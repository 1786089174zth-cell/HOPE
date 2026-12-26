# HOPE FT48 V14-F 阅读入口

本分支记录离线 SuperGate 3 v1 Streaming 91.25 的 65k EMA。先读 [中文交接总览](docs/experiments/ft48-v14f/README.md)，其中有从实际问题到函数的索引。仓库根目录的 README 和历代说明保留原貌。

- [60k 和 65k 原始 checkpoint](docs/experiments/ft48-v14f/CHECKPOINTS.md) 随对应 GitHub Release 提供。使用 `check_weights.py` 核对哈希和 CPU 推理。原卷及盲测汇总以 65k EMA 为准。
- 训练入口为 [train_ft48_v14_legal.py](train_ft48_v14_legal.py)。用 [生效配置](docs/experiments/ft48-v14f/evidence/effective_config.json) 对照 [启动记录](docs/experiments/ft48-v14f/evidence/fresh_start.json)。不要用旧示例的默认值推断本次参数。
- [Planner 章节](docs/experiments/ft48-v14f/PLANNER.md) 区分训练回放、导出包和本次评测程序。在线只使用截至当前已收到的预测和机器人反馈。题号、未来球、教师、测试集标签仅可用于离线核对。
- [IK 章节](docs/experiments/ft48-v14f/IK.md) 说明示范选择顺序、时钟、步态与手臂求解。动作码来自公开接收器，策略输出关节命令。观察动作是否执行时要量足部位移。
- 在完整源码检出目录，可先执行 `python3 -B docs/experiments/ft48-v14f/verify.py`。它只读核对源码和计数。完整重训另需 [外部资产](docs/experiments/ft48-v14f/REPRODUCE.md)，文档中的检查均不会启动训练。
