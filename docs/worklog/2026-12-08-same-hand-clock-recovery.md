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

849 题整个可见窗口的公开指令逐值一致，含 B 历史记录中全部 823 个触拍、734 个合法回球。三题在 B 中均挥空。852 题硬锁手别和最终动作均相同。末节记录了取得原权重后的物理复评。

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

## 原权重的闭环物理验收

验证编号 `same-hand-65205-physical`。下载原 run `hope-six-expanded-s17-100k-2NCIIb` 的 [final_65205.pt](https://github.com/1786089174zth-cell/HOPE/releases/tag/six-expanded-s17-65205)，实测 SHA-256 为 `164d6aebdea6603273d7c18db48a7d3049744163865b3c8c729200e3963d3281`。两侧均严格加载 `actor_ema`，使用 seed 17、48 个并行环境和原 1 ms 首触网格。B 为 `82f58d2`，修复版为 `7be60a3`。逐批核对 852 球的初态、动作和来球参数，两组完全相同。B 的题序、动作、触拍和合法结果也逐题复现先前发布的记录。

| 指标（分母 852） | B | 同手校时 | 原失球新增 / 原成功丢失 |
| --- | ---: | ---: | ---: |
| 触拍 | 823 | 823 | 0 / 0 |
| 合法回球 | 734 | 734 | 0 / 0 |

| 题号 | B 球与拍面最近间隙 | 修复后最近间隙 | 结果 |
| --- | ---: | ---: | --- |
| 603233 | 17.033 cm | 13.148 cm | 均挥空 |
| 665477 | 12.755 cm | 10.639 cm | 均挥空 |
| 806444 | 15.175 cm | 6.554 cm | 均挥空 |

三题均检测到实际策略输入和机器人运动变化。其余 849 题逐帧记录的机器人状态相同。上述间隙使用评分器同一套碰撞网格，在击球时间锚点前后 74 ms 内每 1 ms 求球与拍的表面距离，取最小值。两份物理结果 CSV 字节完全相同，SHA-256 为 `4b80a05a5e3ca860a75637dc84d9a89171ce4d8288fa3ae15e379737c7473d5d`。结论限于这份 EMA 和这组留出题。训练更新次数为零。

[852 道题的配对结果](evidence/same-hand-clock-recovery/physical_by_question.csv) · [逐帧对照与间隙复算](evidence/same-hand-clock-recovery/compare_physics.py)

复现时先设置上一节的环境变量，`B_REPO` 指向 B 提交的工作树，`CK` 指向发布的权重，`OUT` 为输出父目录。以下为 Linux 命令。

```bash
e=docs/worklog/evidence
nice -n 15 python "$B_REPO/$e/locked-opposite-two-packets/run_ema.py" "$B_REPO" "$CK" "$OUT/baseline"
nice -n 15 python "$e/locked-opposite-two-packets/run_ema.py" "$PWD" "$CK" "$OUT/candidate"
python "$e/same-hand-clock-recovery/check_commands.py" --ema-csv "$OUT/candidate/by_question.csv"
python "$e/same-hand-clock-recovery/compare_physics.py" "$OUT/baseline" "$OUT/candidate" "$OUT/paired.csv"
```

本机使用 Windows CPU、Python 3.11.15、Torch 2.7.0、NumPy 1.26.4、SciPy 1.15.3 和 MuJoCo 3.5.0。两侧使用同一启动脚本，仅将 POSIX `nice` 检查换成 Win32 低优先级设置与读回验证。原始轨迹位于 `D:/CapstoneTraining/validation-runs/same-hand-65205-physical/{baseline,windows-v2}`，同目录的 `windows_eval.py` 为实际启动脚本（SHA-256 `51e8a8b401c17e1aee901233da0e28353e73f855bc34ffbaa06d49d91eeedbac`）。
