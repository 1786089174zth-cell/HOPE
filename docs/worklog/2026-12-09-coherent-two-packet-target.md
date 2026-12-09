# 连续来球锁定后两包确认的完整击球指令 · 2026-12-09

本地分支 `fix/coherent-two-packet-target`，基线 `experiment/ft48-verified-direct-action` 的 `a7556988532490648fc843b902ef4287fa0407a5`。代码提交 `41eab5bfd45b852afc4d7ec30b342739720f3f19`。按用户要求只留本地。

## 接收规则

原 B 在连续两份异侧预测通过已有一致性检查后，接纳位置，保留旧三维目标拍速，预计触球时刻每次最多调整 60 ms。新实验在锁定动作内，用第二份已确认预测的击球点、三维目标拍速和绝对击球时刻一起更新。新速度也须落在已锁定手的训练速度范围（含原有容差）内，新时刻须在冻结窗口外。该范围只检查目标速度，不代表全身一定可达。异侧两包的一致性检查沿用原先的位置、时刻、序号和来向条件。首包 5 cm 边界及同手校时沿用基线。FT48 奖励沿用该分支。

第 832916 题在发球后 400 ms 通过确认，B 给策略的预计击球时刻为 562.08 ms，三维目标拍速约为 (2.516, −0.078, 0.972) m/s。新指令为 707.93 ms、(2.083, −0.042, 1.578) m/s。两种接收规则均锁定原地反手。这些都是发给策略的目标值。

## 同题物理回放

RunId `coherent-target-65205-1796852533581`。CPU MuJoCo，冻结 EMA，seed 17，48 个并行环境，852 道连续留出题，同顺序和初态，1 ms 网格接触与正式落台评分，训练更新 0。两轮来自两次不同的训练，分别与自己使用 B 的结果配对。

| EMA | 触拍 B → 新版 | 合法 B → 新版 | 救回合法题号 | 新丢合法题号 |
| --- | --- | --- | --- | --- |
| 65,205 | 823 → 823 | 734 → 735 | 592009、746969 | 798759 |
| 58,500 | 813 → 813 | 722 → 725 | 832916、725269、746969 | 无 |

每个 checkpoint 的 43/852 道题改变了策略指令。原始数组核对通过，逐题初态、题号、来球、锁定动作及是否触拍均相同。其余 809 题的逐帧身体状态和评分也相同。65,205 轮原 A 的历史结果为 819 次触拍、738 次合法。冻结策略的得失只适用于这批连续留出题，尚无新配方重训、独立新样本或硬件成绩。

两份 SHA-256、每道题的接收与评分对照见 [65,205 汇总](evidence/coherent-two-packet/65205.json)、[58,500 汇总](evidence/coherent-two-packet/58500.json)、[65,205 逐题](evidence/coherent-two-packet/65205.csv)、[58,500 逐题](evidence/coherent-two-packet/58500.csv)。核对脚本为 [compare.py](evidence/coherent-two-packet/compare.py)。

## 验证与复现

原始输出目录为 `D:/CapstoneTraining/validation-runs/coherent-target-65205-1796852533581`（下文 RUN）。原 B 的 65,205 轮输出取自同机 `validation-runs/same-hand-65205-physical/windows-v2`。检查条件为同题同初态、可归因的逐球翻转、原生与训练回放指令一致。收录比较结果时未以接球率提高作为筛选条件。

- `HOPE_EXPERIMENT_TWO_PACKET=1`。原 B 关闭 `HOPE_COHERENT_TWO_PACKET`，新版设为 `1`。CPU 环境限制为单个 OMP/MKL 线程并隐藏 CUDA。
- 65,205 轮使用 `python windows_eval.py docs/worklog/evidence/locked-opposite-two-packets/run_ema.py REPO final_65205.pt RUN/candidate`。Windows 包装器位于 `validation-runs/same-hand-65205-physical`，仅把 POSIX nice 检查替换为本机的低优先级检查。
- 58,500 轮用同一包装器执行 `python windows_eval.py RUN/run_58500.py REPO model_58500.pt RUN/58500-base` 和 `RUN/58500-candidate`。该评估脚本只更换原脚本的轮次、run 名与文件哈希断言。两个 checkpoint 的哈希分别记录在汇总 JSON。
- `python docs/worklog/evidence/coherent-two-packet/compare.py OLD NEW OUTPUT` 逐球核对轨迹与评分，生成该轮的 JSON 和 CSV。
- `pytest -q hope_training/supermimic_hope/tests/{test_confirmed_impact_target,test_locked_clock_recovery,test_causal_stream}.py` 在 Bash 运行。19 项通过，2 项依赖单独的 Planner 生成器程序而跳过。针对真实 832916 检查了完整指令、超出已锁定手速度范围的包、剩余时间过短的包与关闭开关的行为。
- `RUN/compile.sh` 编译部署 C++ 接收端；`python RUN/compare_native.py emit`、`bash RUN/native.sh`、`python RUN/compare_native.py check` 检查原始相机包对应的 C++ 与 Python 输出。共 852 球、34,040 个控制周期，0 项不一致。详见 `RUN/native.json` 及 `RUN/signals`。
- 使用真实飞行和 IK 分片 00000 的全部 512 个候选，在独立目录执行打包和正式训练加载器。262 道题在 3 种起姿下都有匹配老师，缓存形状 (262, 3, 61, 12)，manifest SHA-256 为 `1260075958bc56bd981d48ebe6888fe30d4bf38a93f1a21d9db3990289c52843`。复现命令为 `python RUN/pilot.py REPO RAW_SOURCE_RUN`，原始目录名为 `expanded-planner-flight-bank-s17-20261207`。

若后续决定用此模式长训，须在打包、训练、评估与部署进程设置同一组开关，在单独目录用 `python hope_training/supermimic_hope/tools/real/package_six_flights.py RAW_SOURCE_RUN --output NEW_RUN` 打包全部扩充库，并让训练配置的 `expanded_planner_sha256` 和 `HOPE_EXPANDED_PLANNER_BANK` 指向对应 manifest 的 SHA-256 和 `NEW_RUN/bank`。本次只做了分片验证；旧 run 的全量缓存和训练进程未改动。
