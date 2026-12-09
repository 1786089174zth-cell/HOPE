# 同手连续修正后的击球校时

日期 2026-12-08。分支 `fix/same-hand-clock-recovery`，B 基线 `82f58d28cc1345bff3fbbc1370f8536dba4f1c48`，接收端与验证代码 `483fc7d942140f4d8a7eca2097f77577a1b70970`。本次验证编号 `same-hand-clock-65205-s17`。B 已包含首包位置范围放宽 5 cm 的提交 `cb038dc`。

## 行为

旧的预计击球时刻过早时，即使同一球的后续预测已更正，原 40 ms 冻结窗口也可能一直挡住修正。部署端和训练回放都沿用 B 的开关 `HOPE_EXPERIMENT_TWO_PACKET=1`。同一来球锁定动作后，连续两条通过范围与拍速检查的同手修正，其生成间隔至多 60 ms、预测位置相差至多 3 cm、预计时刻相差至多 20 ms。若旧时钟已冻结、最新预计击球仍至少在 120 ms 后且比原目标至少晚 80 ms，则这一帧仅允许时钟向后移一个更新上限（默认 60 ms）。后续包继续经过通常的收包判断。无效包打断确认。首包和异侧修正规则沿用 B，未涉及拍面、举拍或奖励。

## 验证

使用 B 已公布的 seed 17、852 题顺序和各题初态索引，比较训练端运行时公开指令。留出包 SHA-256 为 `d0a62900893cca04b0bbfafc86a163848136dd32ce7e8885afdedf5cf840c871`，六动作选择树为 `764b8375947481c76f02f66d7d474251495bb1c2d9490ff32953301cb07df3ec`。

| 题号 | 首次改变指令（发球后 ms） | B 的时刻误差（ms） | 新时刻误差（ms） |
| --- | ---: | ---: | ---: |
| 665477 | 480 | −218.29 | +0.25 |
| 806444 | 600 | −239.03 | −3.87 |
| 603233 | 620 | −157.23 | −0.84 |

849 题整个可见窗口的公开指令逐值一致，含 B 历史记录中全部 823 个触拍、734 个合法回球。三题在 B 中均挥空。852 题硬锁手别和最终动作均相同。这是同一策略的输入对照；三题新的物理结果待原权重复评。

正式 C++ 接收端使用 B 的 `receiver_probe.cpp` 编译并重放原始包，检查可见性、动作编码、目标位置、三维目标拍速和时刻，852 题共 34,040 个控制周期，零处超出原生比对公差（数值 2e-5）。本机使用固定动作输出的 ONNX 测试夹具、原部署 ABI 和真实六动作树验证接收链；该夹具不能评估物理触拍。为全量读取无效包，修正了 native_parity.py 输入序列化中的 NaN 占位，仍以相同生成时间传入无效事件。pytest 通过 14 项，另有两项独立 Planner 生产端测试需要 `HOPE_CAUSAL_REPLAY_BINARY`，本机未运行。

[验收脚本](evidence/same-hand-clock-recovery/check_commands.py) · [B 的逐球物理记录](evidence/locked-opposite-two-packets/results/by_attempt.csv) · [同手校时回归测试](../../hope_training/supermimic_hope/tests/test_locked_clock_recovery.py)

在仓库根目录、项目 CPU 环境执行：

```bash
export PYTHONPATH="$PWD/hope_training/supermimic_hope${PYTHONPATH:+:$PYTHONPATH}"
export HOPE_EXPERIMENT_TWO_PACKET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest -q hope_training/supermimic_hope/tests/{test_causal_stream,test_locked_clock_recovery}.py
python docs/worklog/evidence/same-hand-clock-recovery/check_commands.py
# 在已编译当前接收端 probe 的机器上：
python docs/worklog/evidence/same-hand-clock-recovery/check_commands.py --probe "$PROBE" --bundle "$BUNDLE"
```

## 原训练机的闭环验收

使用原 run `hope-six-expanded-s17-100k-2NCIIb` 的 `final_65205.pt`，预期 SHA-256 为 `164d6aebdea6603273d7c18db48a7d3049744163865b3c8c729200e3963d3281`。本机未取得该权重。以下沿用 B 的 CPU MuJoCo 评估、seed 17、48 个并行环境和 1 ms 网格评分。先执行上一节的环境设置，`OUT` 指向新的输出目录。

```bash
e=docs/worklog/evidence
nice -n 15 python "$e/locked-opposite-two-packets/run_ema.py" "$PWD" "$CK" "$OUT"
python "$e/same-hand-clock-recovery/check_commands.py" --ema-csv "$OUT/by_question.csv"
```

验收逐题报告三个原失球的触拍与合法结果，并核对另外 849 题的评分与 B 一致。B 的物理总数为 823 次触拍和 734 次合法；本次未启动训练。
