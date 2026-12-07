# SuperMimic for HOPE · 1.0

**Version 1.0 · Policy ft48_137000 · Author: dongc1**

SuperMimic trains the A3 robot's four-stroke table-tennis policy on MuJoCo-Warp and PyTorch, without Isaac. It is based
on SuperMimic ([arXiv 2610.28480](https://arxiv.org/abs/2610.28480)); see [licenses](licenses/).

SuperMimic 使用 MuJoCo-Warp 和 PyTorch 训练 A3 机器人的四种乒乓球击球动作，不需要 Isaac。

**The results are from simulation. On the real robot, you need to tune the Planner.**
**这些成绩来自仿真；在真机上使用时，需要调整 Planner 参数。**

| | English | 中文 |
| --- | --- | --- |
| Use, train, test / 使用、训练、测试 | [User guide](docs/SUPERMIMIC_V1.0_EN.md) | [使用指南](docs/SUPERMIMIC_V1.0_ZH.md) |

- **Deployment files / 部署文件:** [`model137000/ft48_137000`](../../a3_deploy/a3_deploy_example/models/foxglove_policies/model137000/ft48_137000)
- **Training / 训练:** [`train_ft48.sh`](train_ft48.sh), [`configs/ft48_137000.json`](configs/ft48_137000.json)
- **Robot position / 机器人站位:** 0.58 m behind the table edge / 球台边缘后方 0.58 m

### Upper/lower SuperMimic actor

Select `actor_architecture=dual_body_mlp_v1` in `train.py` for a fresh dual-body run.
The default `single` selects the original actor, including for older checkpoints.
For dual training resumes, pass the same architecture, frame count and hidden widths.
Evaluation and export read the architecture from the checkpoint.

Both branches use the configured SuperMimic actor widths and the same normalized
history (10 frames by default). Each frame gives both branches body feedback and
time to strike. Upper reads the racket target position and velocity, and Lower
reads the station target. Upper produces 14 arm commands and two zero head slots.
Lower reads that 16-value command before exploration noise, in the same 20 ms
tick, and produces 15 waist and leg commands. The router restores the original
A3 motor order. The imagined rollout updates both branches through one full-body
dynamics model, one critic and the existing four-stroke reward.

Use `learn.body_reward_alpha=0.5` to give each branch half weight on the
other branch's local rewards along the imagined trajectory. The default
`1.0` optimizes the original team return. Upper owns face alignment and
resting left-arm tracking. Lower owns station, footwork, heading, stance
and waist-rest/direct-waist tracking. Each gets its own motors' share of
the action-rate, hold-rate, second-difference and soft joint-limit terms.
Both receive racket position and velocity, predicted returns and landing,
global posture/imitation, table clearance and the mixed waist/arm targets.
Optional whole-body torque/range guards also stay shared. The value function
always fits the original team rewards and supplies the same terminal value
to both actor objectives. Branch gradients are routed before one joint clip
and optimizer step. The two logged branch gradient norms are pre-clipping.

### 四动作双 MLP 从零训练与连续 Planner

在本目录运行 `bash train_dual_stream.sh`。它沿用第 35,866 次迭代实验的四动作题库、奖励和训练参数，默认训练 35,866 次。两套策略网络和动力学模型均随机初始化。设置 `SUPERMIMIC_PYTHON` 可指定装有 MuJoCo-Warp 和 PyTorch 的解释器。

每个新球有 75% 的概率抽取同侧 FT48 记录。训练器用发布提前量重建发布时间，按 20 ms 控制周期更新目标位置、期望拍速和预计击球时间。记录未提供逐包接收延迟。修正会跨正反手边界时，该球使用原题。记录的末次采用指令用于对齐题库目标，物理得分仍按题库计算。77 条训练记录与 17 条评估记录按飞行划分。

同一 checkpoint 可以按相同 seed 和题库分别评估两种接收方式。下列命令中的 `CHECKPOINT` 指向本次新训练保存的文件。

```bash
python evaluate.py "$CHECKPOINT" seed=17 first_packet_only=0
python evaluate.py "$CHECKPOINT" seed=17 first_packet_only=1
python tools/build_bundle.py "$CHECKPOINT" /tmp/hope-dual-policy
```

在仓库根目录运行 `bash run_gate3.sh --policy-dir /tmp/hope-dual-policy --check` 可核对原生 Runner 和发球配置。去掉 `--check` 运行仿真，增加 `--first-packet-only` 可执行单包对照。用于 OptiTrack 或 Avatar Pro 的 ROS bridge 支持 `HOPE_PACKETIZER_PROFILE=dual_mlp_stream`。该发包配置的首包调度目标为 0.35 s，之后每 20 ms 有一次修正机会，接收端在预计击球前最后 40 ms 冻结。

### What it does

The landing-window work below is separate and is not part of the 1.0 policy.
下面的 landing-window 是独立的工作，不属于 1.0 策略。

---

# Landing-window teacher and training objective

The teacher fits a four-stroke arm trajectory against the sensitivity of the return landing point to incoming timing errors. The training entry point reuses the same objective. The evaluated robot policy is the frozen FT89 export.

Start with [the cost and its inputs](docs/landing_window_ik.md), [timing validation](docs/landing_window_validation.md) and [the frozen FT89 comparison](docs/fixed_ft89_recovery.md). The teacher samples and mesh calibration are in `assets/landing_window/`. Run `python -m pytest tests/test_window_ik.py` here with compatible NumPy, PyTorch, SciPy and pytest installations plus the dependencies in `requirements.txt`.

For the full recorded-clip and direct-bank evaluations, supply the data listed in [replay_inputs.json](replay_inputs.json). The paths are relative to the root of the original dongc1/nohope checkout at commit `134ff16b86b33cd9db2ab482b5c8e61a35a1ce4a`. Fetch the Git LFS contents in that checkout. Pass the four-stroke asset folder to `--assets` and the steady1 question bank to the direct-window scripts. The manifest gives the unpacked content sizes and SHA-256 values. The validation documents give the evaluation commands.

### 四动作双 MLP 的因果来球训练

在本目录运行 `./train_causal_stream.sh` 会用随机初始化的上下身 MLP 启动训练。动作示范、原发球题库和上下身奖励权重沿用 35,866 的配方。默认 75% 的题目采用原题库发球初态和原生 C++ Planner 的逐帧指令，25% 保留原题库的单目标动作练习。训练按动作类别抽样，在有真实跨侧更新的类别中，15% 的回放抽样专门抽取这类球。评估按留出的发球逐一计数。

首包取通过 FT48 来球识别和物理拟合后的第一份有效指令。每颗球保留相同的 flight ID，Planner 可约每 20 ms 修正目标，Runner 在锁手前可改侧，在锁手后保留同侧修正，最后 40 ms 冻结。机器人根据已收到的预计击球时刻查询训练集标定的横向误差半径。两次连续新包的误差区间均落在同侧即可锁手，时间不足时按当前可见目标所在的动作区域锁手。四类动作的时限来自冻结 35,866 的站立起始改判实验，分界附近 8 cm 另做标定。该时限是群体估计。实机延迟、相机误差和连续移动姿态下的准备时间需要另行测量。

训练和部署共用 110 维、10 帧的输入尺寸。新模型通过 `dual_body_mlp_causal_v2` 声明两项输入，前次被动头部命令原有的两个零位分别传入误差半径和锁手标记。下身 MLP 额外读取击球点的横向坐标。在准备阶段，训练保留平衡和动作平滑奖励；手型未确定时，挥拍示范和手型相关击球奖励均不生效。球拍触球、过网和落点从真实来球状态另算。训练日志的 `planner/mean_first_lead_s` 和 `planner/mean_lock_lead_s` 按完成击球时钟的轨迹分别统计。

**复现与评估**

- `tools/real/causal_bank.py` 从发球初态生成 300 Hz 模拟观测。原生预测器的输入只有时戳和 XYZ。重建过平面的位置和原题的横向、高度合成误差须在 3 cm 内。重建不符的行单独记录，有效重建但未收到指令的球保留在分母。训练、留出按物理母题 ID 拆分。
- `tools/real/motor_notice.py` 测量旧 EMA 从站立等待或已有反侧目标时的动作准备时间。`tools/real/score_schedule.py` 校核标定参数并输出锁手统计。`tools/real/paired_stream.py CHECKPOINT --out results.csv` 用相同起始姿态、来球和机器人参数进行四组对照，用 MuJoCo 球拍网格检查触球，再算过网和首次落点。它重放击球附近 ±75 ms，使用来球在击球点的局部二阶飞行近似。`late_swing_proxy` 表示锁对手且未触球、球拍距真实击球点最近时已晚过 20 ms 并进入 8.5 cm 范围，仅用于诊断。
- `tools/build_bundle.py CHECKPOINT OUTPUT_DIR` 导出带标定数据的 EMA 和部署配置。`run_gate3.sh` 可选 `--causal-mode delayed|immediate|late` 和 `--first-packet-only`。实机桥接配置名为 `dual_causal_stream`。

[原题库提前量统计](../../research/return_planner/dual_causal/heldout/lead.csv) · [锁手统计](../../research/return_planner/dual_causal/lock_comparison.csv) · [35,866 逐球配对结果](../../research/return_planner/dual_causal/paired_35866.csv) · [校准参数](../../research/return_planner/dual_causal/contract.json)

在相同的 724 个留出发球和初始站姿上，冻结 35,866 的 EMA 得到以下结果。每行分母均包含未收到可用指令的来球。

| 指令方式 | 球拍网格触球 | 过网且落在对方台内 |
|---|---:|---:|
| FT48 晚首包，持续更新 | 198 | 1 |
| 早首包，立即锁手，持续更新 | 335 | 153 |
| 早首包，延后锁手，持续更新 | 336 | 153 |
| 早首包，延后锁手，只保留首包 | 243 | 69 |

早发两组共用的首包在 16 球上判错手。允许延后锁手纠正了其中 2 球，同时把另外 2 球从正确侧改到了错误侧。新策略独立完成了两轮随机初始化训练和 ONNX 导出。两轮模型在完整 Gate3 仿真中于首个发球前失稳，该次记录为 0 次发球、1 次跌倒。

### 六动作双 MLP 与教授 FT48 原库

运行 `./train_mixed_six.sh` 默认从零训练 100,000 轮。原地正手、原地反手和跨步反手沿用 HOPE 参考。视频正手、右移重心正手（平滑版）、左移重心反手取自 nohope 的 `e5e55fa`。v3 Runner 收到首个有效包就把预选动作交给双 MLP，随后按置信度和姿态对应的准备期限先锁正反手，再锁具体动作。锁手前可以改侧，锁手后仍可调整同侧预选动作。锁动作后继续接收同侧击球点、拍速和时刻修正，最后 40 ms 冻结。

训练和部署共用观测槽 81。设下表的动作编号为 `k`，无目标时该槽为 0，两侧都可调整时为 `−k`，已经锁手但同侧动作仍可调时为 `−(6+k)`，最终锁定时为 `k`。预选阶段仅用该候选动作的腰和持拍臂做部分引拍，以公开倒计时取帧，最晚取击球前 0.30 秒的姿态。足部和基座保持准备姿态。v1、v2 导出的权重继续使用各自的观测定义。横向为相对本局 HOME 的米数。

| 范围 | 动作 | 编号 |
|---|---|---:|
| y ≤ −0.58 | 右移重心正手（平滑版） | 5 |
| −0.58 < y ≤ −0.44 | 视频正手 | 3 |
| −0.44 < y ≤ −0.275 | 原地正手 | 1 |
| −0.275 < y ≤ −0.12 | 原地反手 | 2 |
| −0.12 < y ≤ 0.10 | 左移重心反手 | 6 |
| y > 0.10 | 跨步反手 | 4 |

这些分界是初始路由参数。锁手同时考虑连续两包的横向不确定区间、当前动作的剩余准备时间和首包到达时测得的姿态。三种起始姿态、六个动作在 MuJoCo 中共做 6,336 次配对试验。相对同一起点、0.90 秒完整准备的拍位、拍速、拍面朝向和直立结果，各组达到 80% 基准的最短提前量为 0.32 至 0.60 秒。从同侧共同准备姿态切换到具体动作另做了同样的配对试验，得到 0.26 至 0.50 秒的动作期限。[同侧切换试验](../whole_body_tracking/assets/mixed_six_ft48/flights/style_switch_notice.csv)。这些时限衡量动作准备能力，策略实际回球率需用训练后的权重另测。[分组试验](../whole_body_tracking/assets/mixed_six_ft48/flights/motor_notice.csv)。导出命令 `python tools/build_bundle.py CHECKPOINT OUTPUT` 会生成六动作 ONNX 和与之匹配的 `planner/mixed_six.json`。Runner 需使用本分支的六动作版本，视觉侧的逐帧首包配置为 `dual_causal_stream`。

训练默认 60% 按教授原题练习、40% 读取按来球初态模拟的轨迹和原生 Planner 指令序列。教授原文件记录击球目标、来球速度、旋转和预告时长。这部分直接使用源指令。连续题使用带旋转的 FT48 来球估计、反弹和回球拍速解算。逐帧 Planner 只读取截止当前的带噪相机位置。评分器单独读取干净轨迹的真实击球状态，并用相同的回球解算器生成速度参考。左侧 y 为 +0.50 至 +0.66 m 的区域补入了从对侧发出、过网并在本方反弹的模拟来球，训练 384 球，独立留出 128 球。两组在训练和评估中分别取训练集或留出集。教授题库的 271,976 条合格记录全部保留，其中 217,528 条训练、54,448 条留出。训练保留静态原题的公布时刻和连续来球的真实包序列。前 1,000 轮在六类动作中均衡采样逐球示范。按行核验拍面网格和训练用扫掠碰撞都能合法回球后，该行才能进入示范池。连续示范还要求三种初始准备姿态都能根据公开预测选到对应动作。第 1,000 至 5,000 轮逐渐混入全题库，最后一半采样来自不筛选预测结果的原分布。

有可用示范且动作已确定时，上身学习该球的关节姿态和速度。物理落台分要求当球首次触拍、过网、落到对侧，挥空时仍有拍面接近来球的连续奖励。查看 `task/physical_contact_rate` 和 `task/physical_legal_return_rate` 可分别得到实际接触率和合法回球率。`task/hit_rate` 沿用旧版定义，记录击球时刻位置、速度和朝向同时合格的比例。

v3 在公开击球指令的时间窗口内按球拍靠近目标轨迹的程度加权。所有六类动作都可取得 `direct_face` 和 `direct_drive`。前者按所选拍面的法向与指令方向之间的夹角评分，后者按三维拍速误差相对于指令速度评分。速度反向、过快或偏向一侧都有纠正信号。日志按实际锁定的动作记录首次触拍控制帧的样本数、平均拍面偏角和沿指令方向的平均速度，字段为 `contact_command_samples`、`contact_tick_face_err_deg`、`contact_tick_drive_mps`。零样本窗口的均值占位为零。

高位原地正手有 108 条新增示范通过了两套物理检验。初期示范池实际接入其中 36 条静态题和 14 条连续题，后者来自常规连续训练集，且三种起始姿态都能根据实际包序列锁对动作。重建时给 `tools/real/fit_stream_teachers.py NOHOPE_CHECKOUT` 传入 `--high-forehands CANDIDATES`，然后运行 `tools/real/certify_six_teachers.py CONFIG OUTPUT --fitted CANDIDATES` 核验每条示范的第一次触拍与合法落台。新增示范和沿用的锁定时限由 [v3 配置](../whole_body_tracking/assets/mixed_six_ft48/contract_v3.json) 的 SHA-256 绑定。

教授主线当前发布的 FT48 题库在 0.58 m 平面（容差 0.1 mm）有 184,735 条合格记录，其中 172,057 条带有源合法回球标记。审计网格覆盖 y 从 −1.0 至 +0.7 m、高度从 0.8 至 1.6 m，格宽 10 cm、格高 16 cm。训练和留出分别占据 85/85 格。格外另有 42 条合格记录，高于 1.60 m 的仅 3 条。网格测量的是来球支持范围。六动作策略的回球成功率单独评估。

`python tools/real/audit_ft48.py --verify-main` 查询官方 main 当前提交、读取其 FT48 配置，并核对本地题库的 Git blob。`python evaluate.py CHECKPOINT suite=ft48` 评估留出的教授原题，`suite=stream` 评估留出的因果回放。日志分别统计边缘（y < −0.80 或 y ≥ +0.50 m）、中央和因果来球的尝试、触球及合法回球数。基础示范来自 NoHOPE 的 `e5e55fa`。用 `tools/real/fit_stream_teachers.py NOHOPE_CHECKOUT` 拟合新增连续正手，再用 `tools/real/certify_six_teachers.py CONFIG OUTPUT` 按实际训练时钟和球台坐标复核候选示范。版本化的 `contract_v2.json` 记录两份数据的 SHA-256。

六动作配方默认对世界模型和策略更新启用 CUDA Graph。策略把 32 步内的拍位和来球配对后一起评分。GPU 对每个样本检查是否触球，触球后才从实际接触位置积分出球轨迹。每球第一次接触才能计触球分和落台分。逐步采样和批量策略更新遵守同一规则。采样阶段保留逐步触球、过网和落台诊断。

在 24 GB RTX 4090 上，使用 6,144 个环境、640 步缓冲和 1,024 条策略序列时，稳定的整轮更新约为 1 秒。运行时加上 `profile=true` 可在 `metrics.jsonl` 查看采样、世界模型和策略更新各自的耗时；两项 `*_cuda_graph` 指标记录是否已完成图捕获。[同配置计时和数值核验](../../research/return_planner/dual_causal/six_training_speed.json)

`python tools/real/audit_six_stream.py` 统计到达策略的首包、修正和锁手结果。加上 `--spin-binary /path/to/commit_replay` 可在同一批训练轨迹上对照部署端的回球旋转修正。从中立准备姿态审计，852 个留出球中 581 个收到首包，首包提前量中位数为 0.642 秒，580 个随后得到修正。16 个首包判错手的球中，9 个最终锁对。271 个未出包的来球计入分母。审计中的解锁回放只测后续预测是否转到正确侧；接球与落台仍需在配对仿真中评分。[六动作连续回放审计](../../research/return_planner/dual_causal/six_stream_audit.json)

[教授 FT48 训练配置](https://github.com/hitchopen/HOPE/blob/3f1163f7b5db27be8afbfe0a97a685d8c61d5a9d/hope_training/supermimic_hope/configs/ft48_137000.json) · [nohope 动作改动](https://github.com/1786089174zth-cell/nohope/commit/e5e55fae35caa6072d4d4b7a1842583bf8c08926) · [原题库审计](../whole_body_tracking/assets/mixed_six_ft48/ft48_audit.json) · [逐格样本数](../whole_body_tracking/assets/mixed_six_ft48/plane_coverage.csv) · [平面覆盖图](../whole_body_tracking/assets/mixed_six_ft48/plane_coverage.png)
