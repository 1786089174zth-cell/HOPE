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
