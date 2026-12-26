# 从第一次看见球到发出关节命令

[总览](README.md) · [IK](IK.md) · [训练](TRAINING.md) · [验证](REPRODUCE.md)

先区分四个决定。Planner 估计截击时间、位置和球拍速度。接收器检查指令是否在支持域内，再锁手别和动作。训练时按这个动作匹配示范。部署时全身策略决定实际怎么动。更早看到球可以提供准备信息，大幅挥拍仍依赖锁定时剩下的时间、身体状态和持续修订的目标。

## 先确定自己正在读哪套程序

| 场景 | 实际来源 | 要保留的差别 |
|---|---|---|
| 训练 FT48 | [动作路由](../../../hope_training/supermimic_hope/supermimic_hope/core/ft48_b.py) 的 `routes` | 固定题使用该行通知和目标。它的训练成功率不能直接换算成 Native 比赛分 |
| 训练 Streaming | [causal_stream.py](../../../hope_training/supermimic_hope/supermimic_hope/core/causal_stream.py)、`public_locks` | 按到达顺序重放可见的预测。不能直接把最后一包目标放到第一包 |
| 模型导出 | [ft48_b_profiles.py](../../../hope_training/supermimic_hope/supermimic_hope/core/ft48_b_profiles.py) | Native 估计器至少 24 样本和 80 ms，Streaming 为 20 样本和 72 ms。另看 packetizer 的条件 |
| 91.25 的评测 | [Streaming 启动参数和消息流](planner/stream/native_batch.cpp)、[求解器](planner/stream/planner/src/racket_target_planner.cpp) | 使用 student Planner 的 `first_valid`，支持持续修订。`native_batch.cpp` 这个文件名两种协议都有 |
| 82.67 的评测 | [Native 对齐版](planner/native/native_batch.cpp)、[求解器](planner/native/planner/src/racket_target_planner.cpp) | 钉住的 Supergate v2 离线 Planner，单次提交。保留接口支持域对齐 |

两次评测使用同一份 [hardware](planner/config/model21800_hardware.yaml) 和 [packetizer](planner/config/model21800_flight_packetizer.yaml)，基础估计门槛为 24 样本和 80 ms。各自的 C++ 启动代码还有覆盖项。目录 `planner/stream` 的 Planner 来自 `a7556988532490648fc843b902ef4287fa0407a5`，`planner/native` 来自评测器固定依赖。保留编译所用源码及其原有声明，参见 [文件与动态库指纹](evidence/planner_sources.json)。切换到根目录里其他同名源码、只看导出时的默认值，均可能改变协议。

## 一次预测怎么产生

1. 把当前已收到的观测按时间顺序组包。 [来球管理](planner/stream/planner/src/incoming_trajectory.cpp) 管理球次、运动方向、有效观测窗与提交。[批量估计](planner/stream/planner/src/batch_physics_estimator.cpp) 和 [旋转估计](planner/stream/planner/src/spin_estimator.cpp) 给出状态。预测器按飞行与弹跳模型推进到预期截击位置。评测代码有 `commit_gate_x=2.2`、`x_hit=.07`，这两个量属于球台坐标。
2. 对预测来球反算球拍指令。标称落点为球台系 `(2.055, −0.7625) m`，标称回球飞行时间 0.50 s。检查 [物理参数](planner/config/return_physics.yaml)、[回球求解](planner/stream/planner/src/racket_target_planner.cpp) 和 [旋转补偿](planner/stream/planner/include/hope_planner_cpp/return_spin/solution.hpp)。用相对法向速度、旋转和飞行模型计算出球及落点，通过有限差分估计落点与到达时间相对指令的变化，限制迭代步长并回溯。必要时试 0.40、0.60、0.35、0.70、0.30 s 等其他飞行时长。要同时看求解收敛、过网余量和目标是否在可用域内。找不到更好的过网解时仍可能返回已求出的解。
3. **预期击球时间随球变化。** Native 的自适应提交预算由 350 ms 策略准备、30 ms 运输、5 ms 计算和 20 ms 控制周期组成。405 ms 是一次决定何时提交的预算。漏包、首次有效时刻、弹跳和实际预测会影响收到指令时剩余的时间。Streaming 在首次有效后可约每 20 ms 再发一包。
4. 同一球可更新目标位置、速度与击球时钟。核对 [接收器](../../../a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong/pp_policy.hpp) 的 `dual_planner_stream`、`freeze_tts` 和 [导出元数据](evidence/onnx_fields.json)。本次 `supermimic_planner_stream=1` 令构造函数将冻结门槛设到 **40 ms**。成员初值 300 ms 在这里会被覆盖。锁动作以后，目标仍可变。
5. `target_velocity` 是期望球拍速度。当前接口用它的单位方向表示目标法向。物理碰撞还取决于实际触点的速度 `v中心 + ω × (p触点 − p中心)`、来球、旋转、法向和摩擦。把拍速方向用作法向是本实现的一项建模约定。若想把两者分开优化，需同时改求解、消息、观测、奖励、教师和导出验证。

## 公开指令与分区

**坐标**　以 HOME 为水平原点，X 指向对手，Y 指向机器人左侧，Z 为离地高度，线上单位为米。下表按球员视角取 `r = −100 y`，`h = 100 z`，单位厘米。本次评测 HOME 在球台系 `(−0.58, −0.7625) m`。检查 `SUPERGATE_HOME_X`、`SUPERGATE_LEFT_HAND` 和相应协议的侧别范围。不能用正在移动的骨盆当 HOME 重算分区。

**先验收传输，再做动作选择。** Planner 的侧别首先用于支持域校验。该次 Streaming 的正手 Y 范围为 [−0.92, −0.275] m，反手为 [−0.275, 0.661] m。Native 对齐版正手相同，反手下限约 −0.275 m，上限 0.64 m。仅一侧支持时优先该侧，重合处按实现裁决。历史 Native 右 34 cm 与接收器右 27.5 cm 的边界错位会让包在进入动作选择前就被拒绝。现场若看见 `causal_target_outside_support`，先对齐坐标、支持域和侧别，不能绕过验收。

**基础动作表**　当 `teacher_p0_sha256` 匹配 F 组表时，使用 `home-47-35-30-lowdrive-v2`。核对 Python [Plane](../../../hope_training/supermimic_hope/supermimic_hope/core/ft48_b.py) 与 C++ [MotorB](../../../a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong/pp_motor_b.hpp)。

| 横向 r | 高度 h | 动作 |
|---|---|---|
| r < −25 | 全部 | 4 左跨反手 |
| −25 ≤ r < 10 | 全部 | 6 左蓄力反手 |
| 10 ≤ r < 65 | h < 95 | r < 52 用 2 普通反手，右侧用 1 普通正手 |
| 同上 | 95 ≤ h < 125 | r < 47 用 2，右侧用 1 |
| 同上 | 125 ≤ h < 135 | r < 35 用 2，右侧用 3 视频正手 |
| 同上 | 135 ≤ h < 140 | r < 30 用 2，右侧用 3 |
| 同上 | h ≥ 140 | 3 视频正手 |
| r ≥ 65 | 全部 | 5 右蓄力正手，严格满足下述条件时可用 8 右迈正手 |

边界计算先把米制输入转成 `float32` 再升精度。浮点数恰在十进制分界附近时要看原始包，不能根据界面四舍五入的厘米数判错。

- **右低球例外。** 第一个有效锁手包的基础动作是 2，且 47 ≤ r < 52、85 ≤ h < 95、指令拍速 vx ≥ 1.9 m/s、vz ≤ 0、剩余时间 ≥ 0.30 s 时改用 1。字段须为有限值。例子为右 50、高 88、vx=2.1、vz=−0.1，余 340 ms 时选 1，余 120 ms 时保留 2。后续修订不重开这次判断。
- **先锁手，再锁动作。** 综合置信半径、剩余时间、姿态、连续清晰包数和截止时刻。已锁手而动作未定时正手为 −7，反手为 −8。锁动作时，同手采用更新的提议，跨手保留首次锁手提议。锁后保持到换球。0 表示未给出确定动作。详见 `causal_*` 元数据。训练重放表以剩余 tick 编号，按从大到小读取。
- **8 号的触发。** 查 [HandRouter::reviewed_motor](../../../a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong/pp_hand_router.hpp) 和 [训练规则](../../../hope_training/supermimic_hope/supermimic_hope/core/ft48_right.py)。标准站姿、已恢复、正手、提交 5 且接收器动作码为 5、余时至少约 360 ms，才可能升级。通常右侧至少 80 cm，扩展表最低 78 cm。还要匹配公开八维区间 `(x,y,z,vx,vy,vz,lead,radius)`，排除否决区。固定题查表时半径列为 0。每次新球还检查与上次预计击球相距是否达到 0.60 s。尚未恢复或不在标准姿态时，查原接收器分支。
- **动作码的意义。** 当前网络使用 1、2、3、4、5、6、8。8 是正手，不能通用奇偶判断。没有在线枚举备选动作，也没有让策略从多个教师里自由投票。

## 看见了却没挥拍时怎么查

依次保留每球的 flight ID、测量时刻、预测到达时刻、预计击球时刻、拒绝原因、手别锁、动作锁、末次接受包、实际起挥和真实首碰。观察频率 250 Hz，策略频率 50 Hz，两种时钟要分别记录。

| 观测点 | 复核内容 |
|---|---|
| `pp_policy.hpp` 内 `causal_locked_` 和 `causal_style_code_` | 未通过支持域、未锁手、只锁手、锁完具体动作分别统计。确认没有沿用上一球状态 |
| `obs[76]` | F 把 Actor 直接看到的置信半径屏蔽成 0。接收器仍用真实半径做公开判断 |
| `obs[81]` | Actor 可见等待码和最终动作码。检查 `MotorB` 覆盖后的最终值，勿只记原始 Planner 侧别 |
| `obs[101:103]`、`obs[103:106]`、`obs[106:109]`、`obs[109]` | 依次复核站位、相对测量骨盆的目标位置、速度指令、`accepted_actor_tts`。按 Python 半开区间标注 |
| 真实姿态与球路 | 目标正确仍漏球时，量腰臂跟踪、脚位、拍心误差、手或拍柄首碰。触拍后失分按 [诊断步骤](TRAINING.md) 排查 |

变更任一边界时同步修改训练和接收端，重放锁手早于锁动作的轨迹，重建受影响教师索引和哈希，最后运行 [跨语言检查](check_contract.py)。测试题号永远不能参与选动作。
