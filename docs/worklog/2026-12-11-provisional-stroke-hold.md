# 临时动作显示滞后（HOPE_PROVISIONAL_HOLD_PACKETS）

分支 `fix/provisional-stroke-hysteresis`，基线 `7e4e443415f9858e125f8f64d3d7120521889c81`（`experiment/ft48-coherent-from-zero`，已含两包确认接收端，默认关闭）。训练和部署的接收逻辑与 FT48-B 100k 的训练提交 `a7556988` 一致，只多了几个默认关闭的开关。

提交：`3bb107ef51b765e2e233aaafd35ad03e9ca67f3c`（代码、测试、证据脚本），以及随后只记录本提交号的文档提交。

## 问题与决定

FT48-B 100k 的题 948782 首次可见后 260 ms 内，actor 看到的临时动作编码依次为 −1、−2、−1、−6、−1、−2、−8，最后才锁成反手（`docs/experiments/ft48-b-100k/evidence/switch-100000/948782-events.csv`）。原因是 `causal_stream.timeline()` 每接受一个包都把第 11 列改成最新落点所在的动作；Runner 的 `obs[81]` 同样每包更新。六种动作的分界只相隔 0.14–0.16 m，而提前 0.4 s 以上的预测半径为 0.12–0.17 m。

本次只改 actor 看到的临时动作：新动作必须连续 N 个被接受的包都一致才显示。锁手、锁动作的判定、目标、时钟和其余观测都不变。锁手时如果显示的临时动作属于另一只手，就立即换成最新候选动作，避免与已锁定的手矛盾。`HOPE_PROVISIONAL_HOLD_PACKETS` 不设、设为 0 或 1 时，行为与原来逐位相同。

Planner 的正反手滞后仍保持 0。Runner 会丢弃 Planner 侧别与训练分界（−0.275）不一致的包，所以只能在 Runner 的临时动作层做滞后。

## 改动

- `hope_training/supermimic_hope/supermimic_hope/core/causal_stream.py`：新增 `provisional_hold_packets()`、`effective_provisional_hold()` 和 `hold_provisional()`，在 `timeline()` 中按开关对第 11 列做滞后，锁手时保证与锁定的手一致。
- `a3_deploy/.../a3_pingpong/pp_policy.hpp`：Runner 读取同名环境变量，新增 `causal_shown_style_` 供 `obs[81]` 使用；锁定判断仍用 `causal_candidate_style_`。非法取值在启动时抛异常。新增 `[pp stroke shown]` 日志。
- `expanded_flights.py` 和 `tools/real/package_six_flights.py`：离线打包的扩充题库表记录滞后值；加载时如果与当前开关不一致就报错。默认值下不写新字段，已发布清单的哈希不变。
- `tests/test_provisional_hold.py`：10 项测试。

## 验证

1. 在 WSL Python 3.12、NumPy 1.26.4 下运行 `tests/test_provisional_hold.py`（PyTorch 不可用，用空模块代替 `torch`；`timeline()` 只依赖 NumPy）：10 passed。对改动的 Python 文件运行 `py_compile`：通过。
2. 用 `evidence/provisional-stroke-hold/replay_hold.py` 回放录制的留出来球。每题都比较了 hold=0/2/3 下除第 11 列外的所有列：

| 归档 | hold | 提交前临时动作平均切换次数 | 切换 ≥2 次的球 | 切换 ≥4 次 | 换手的球 | 提交时显示≠最终动作 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| heldout（851 球） | 0 | 0.16 | 3.8% | 0.9% | 3.6% | 12 |
| | 2 | 0.09 | 1.3% | 0.0% | 3.3% | 19 |
| | 3 | 0.08 | 0.6% | 0.0% | 3.1% | 23 |
| heldout_late（851 球） | 0/2/3 | 0.00 | 0% | 0% | 0% | 7 |

   两份归档中，第 11 列以外的差异都是 0 行。

3. 冻结 EMA 物理回放。本地没有 100k 权重，使用同一接收协议（`mixed_six_early_prepare=true`、`dual_body_mlp_causal_v2`）的上一轮六动作 run `hope-six-two-packet-s17-100k-xVj3xd` 第 58,500 轮 EMA（SHA-256 `20bcadf7841c8cec5d3d09a848a07a98363d94d4edf80656de1b5c5d14c2d59c`）。
   - 脚本：未修改的 `run_58500.py`（SHA-256 `F7D89F8DAC7A00F409A0E9CA6D1D8F3F654B2F883B14CCDB0FF4ED7DC21CBB9D`，复制自 `coherent-target-65205-1796852533581`），通过 `windows_eval.py` 低优先级运行。
   - 设置：852 道留出连续题，seed 17，48 环境/批，nominal native MuJoCo CPU，1 ms 网格评分。`HOPE_EXPERIMENT_TWO_PACKET=1`，coherent 关闭。三组只有 `HOPE_PROVISIONAL_HOLD_PACKETS` 不同。
   - 命令：`D:/APP/miniconda/envs/isaaclab/python.exe run_hold.py 0 2 3`（Python 3.11.15，PyTorch 2.7.0），然后运行 `paired.py` 和 `compare_public.py`。

| hold | 触拍 / 852 | 合法 / 852 | 相对 hold=0 合法得 / 失 | 第 11 列不同的球 | 机器人状态不同的球 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 813 | 722 | — | — | — |
| 2 | 813 | 722 | +0 / −0 | 157 | 82 |
| 3 | 813 | 722 | +0 / −0 | 157 | 82 |

   hold=0 复现了此前 `58500-base` 的 722。打开滞后后，actor 输入和机器人动作在 82 个球上确实改变了，但没有任何球的触拍或合法结果改变。结论：在仿真连续题上，临时动作来回切不是丢球原因；打开开关没有损失，也没有提升。

   证据位于 `D:/CapstoneTraining/validation-runs/provisional-hold-58500-20261211`（`hold{0,2,3}/` 逐球 npz、`by_question.csv`、`summary.json`、`paired.txt`），未放入 Git。启动和分析脚本的副本在 `docs/worklog/evidence/provisional-stroke-hold/`。

## 限制

- C++ 未编译：本机没有 Eigen 和 ONNX Runtime 头文件。改动已逐行对照 Python 复查。合并前需要在 hope 容器里编译 Runner，并运行 Gate3 或 SuperGate。
- 仿真 A/B 只用了 58.5k 和连续题，没有测 100k、FT48 固定通知题和 SuperGate。在这组数据上合法数没有变化，不能证明它在真机上有用。真机包噪声更大，是否有用要看真机日志（`[pp stroke candidate]` 对比 `[pp stroke shown]`，以及对应球的结果）。
- 策略是在每包都更新的临时动作上训练的。打开滞后后，会有短暂时间“显示的临时动作”和“最新落点所在的动作”不一致，这在训练分布里少见。开关只能在 A/B 显示无损后用于真机。微调时打开同一开关，可以消除这个不一致。
- 修改 `causal_stream.py` 会改变 `package_six_flights.py` 打包上下文中的 `timeline` 哈希。已有的打包中间目录需要重新打包；已发布的题库清单不受影响。
