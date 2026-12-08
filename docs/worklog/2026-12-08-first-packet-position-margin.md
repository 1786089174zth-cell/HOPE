# 连续来球首次接纳的位置余量

基线为个人 HOPE 的 `fix/planner-late-first-sighting`，提交 `fd598bae077140018c9a29b6aa2b79967aeb6f2a`。接收端、加载器与发布包的提交为 `beabb6e283fb3d65657868c2f290226f376d15f0`。这次仅进行 CPU 离线回放与缓存构建。策略使用原主线 `/home/tianhe/ppq004-view/supermimic-runs/hope-six-expanded-s17-100k-2NCIIb/final_65205.pt` 的 `actor_ema`，SHA-256 为 `164d6aebdea6603273d7c18db48a7d3049744163865b3c8c729200e3963d3281`，优化器更新次数为零。

## 接收与验证

连续六动作指令按原 wire 侧别选取接收框。Y 为预测横向坐标减 HOME 的 Y（−0.4225 m），Z 为相对台面的预测高度加桌高 0.76 m。首个有效指令被采纳之前，Y、Z 的闭区间下限分别减 0.05 m、上限分别加 0.05 m。原坐标直接进入策略。在线首包走原生 Runner 的 engage 流程，利用已消费的来球编号和 producer epoch；同一球的后续修正走原有接收框。训练 timeline 以本球第一个真正采纳的包将可见性置位，两次候选之间的空帧保持该状态。

seed 17 的 852 次连续留出在 A、B 两侧逐题核对初态、来球、旋转、控制时钟与原始尝试编号。评分使用同一份桌心 y = −0.34 m、1 ms 网格的 MuJoCo 球拍网格接触与落台模型。

| 852 次连续来球 | A 原范围 | B 首包放宽 | 新增 | 失去 |
|---|---:|---:|---:|---:|
| 收到有效指令 | 851 | 851 | 0 | 0 |
| 真实触拍 | 814 | 819 | 5 | 0 |
| 合法上台 | 736 | 738 | 2 | 0 |

46 题的首包采纳时间提前，全套题的最终动作码逐题相同。691961 和 986941 从未触拍变为合法，1044061、1044098、1044139 从未触拍变为触拍后未合法。正式 A、B 的动作码、触拍、合法和击球窗口内的仿真状态分别与上一轮独立诊断的 original、first5 全部相同。FT48 的 852 次固定题另外按两侧回放，动作码、逐球触拍和合法标签相同，两侧均为 792 次触拍和 440 次合法。

[852 题逐题 CSV](evidence/first-packet-position-margin/heldout_by_question.csv) · [配对结果](evidence/first-packet-position-margin/paired_results.json)

### 线上接收代码和训练回放

将原生预测解按原 35 ms 求解和传输延迟对齐到 20 ms 控制周期。在本机直接调用部署端的 `PpRacketTargetInput::SetFromFlat` 与 `PpPolicy::ComputeCommand`，使用从这份 EMA 导出的 ONNX、固定 HOME 和固定测量姿态，读取策略实际观察中的可见性、坐标、击球时钟和暂定/锁定动作。和训练侧同一姿态的 timeline 逐帧比对。硬件未连接。6 道真实题和 4 个边界序列合计 354 帧，误差超过容限（坐标和秒均为 2e−5）或离散状态不同的帧为 0。四个边界序列分别测试 Y 和 Z 的两个外沿，含距新边界内外各 1 微米的候选、连续拒收后首次接纳、首包后越界更新和间隔 220 ms 的同编号重现。

另以同一个在线实例运行 128 帧。旧球完成挥拍后，同编号再次提交扩边内、原框外的目标仍被拒收；新编号在相同区域能接纳首包，下一次越出原框的修正又被拒收。六动作位置门以外的速度、40 ms 冻结、侧别锁定和每次时刻修正上限均沿用原实现。

**题 691961。** 新版采纳的原始预测为 (0, −1.385564, 0.259609) m，经固定击球平面和坐标换算，策略收到 (0.58, −0.963064, 1.019609) m。原正手框 Y 为 [−0.920, −0.275]、Z 为 [0.794, 1.548] m，这一包沿 Y 越过原下限 4.31 cm。两份实际 C++ Runner 和训练回放都给出 A 在发球后 660 ms、B 在 240 ms 首次接纳。B 早 420 ms，最后合法上台。

[逐控制周期 CSV](evidence/first-packet-position-margin/receiver_ticks.csv) · [逐序列检查](evidence/first-packet-position-margin/receiver_parity.json) · [跨球编号检查](evidence/first-packet-position-margin/flight_identity.csv) · [691961 的原始包与坐标](evidence/first-packet-position-margin/example_691961.json)

## 实际训练缓存

基础 train、train_boundary、heldout 和 heldout_late 继续读取按哈希校验的原始 Planner 档案，在建立 CausalBank 时用新版 timeline 派生三种初姿的控制表。实际训练采样器中的基础 train 有 2,269 条，125 条的表变化；train_boundary 两侧各有 120 条，两侧共有的记录中 2 条的表变化，修正池另有 1 条进入、1 条退出。留出集仍保留 852 道题。

扩充包的派生结果另行发布。扫描此前已入库的全部 158,291 题，618 个分片、4,615,188 条原始预测输出逐片与上次发布的 SHA-256 一致。8,023 题提前收到首包，其中 10 题在至少一种初姿下的新锁定动作缺同动作验证示范，按原入库条件剔除。余下 158,281 题中，8,013 题的 `tables` 与 `notice` 更新；5,768 题的正反手锁定时刻、18 题的最终动作码、606 题的首包侧别、28 题的修正池标志变化。同题的来球物理初值、教师参数、目标拍速和真值时钟按数组逐项核对相同。字段更新数有重叠。本次迁移的范围为原已发布题库，未对历史未入库候选重新做 IK。

经正常 FourStrokeTask 的 train 入口，逐项比较打包与内存中的 158,281 × 3 × 61 帧表，再检查锁定码、IK 配对、采样池和策略取帧。常规与修正池合并去重从 160,679 题变为 160,669 题，三种初姿均有老师的抽样池从 156,155 题变为 156,133 题。新 manifest 记录接收余量，加载器对旧版扩充控制表报错，避免混用。

| 发布文件 | SHA-256 |
|---|---|
| expanded_planner_train_s17.tar.xz | `45a012555e7ca6ea45f4c5ae404ce27e3110446057b72fe184a058b01b547303` |
| 解压后的 bank/manifest.json | `dc3f78071382092513bbcb1b47b38c5b17d5e0e977b1f09b85b5e6ef39d7ac51` |

压缩包回读验证了 manifest 和全部 15 份 NPY。对应 Python 回归为 25 项通过、5 项 GPU 专项按条件跳过；原生 C++ 离线接收和 CPU 配对评估单独完成。原测试中的首包覆盖断言仍使用上次 Planner 首次识别修复前的 581，这次按实测的 851 和唯一无包题 864802 更新。

[缓存与加载入口核验](evidence/first-packet-position-margin/training_cache.json) · [扩充题变化和剔除明细](evidence/first-packet-position-margin/expanded_changed.csv)

## 复现

在独立工作目录进行，`A` 指向基线 checkout，`B` 指向本分支；两份 checkout 均需通过 Git LFS 取回 physical_tuple_bank.npz。CPU Python 需要项目依赖和 SciPy。示例中的 `CK` 指向上文 EMA。使用 `replay_ema.py` 时输出目录应尚不存在。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e="$B/docs/worklog/evidence/first-packet-position-margin"
prev="$B/docs/worklog/evidence/planner-late-first-sighting"
nice -n 15 "$PYTHON" "$prev/replay_ema.py" "$A" "$CK" "$work/A"
nice -n 15 "$PYTHON" "$prev/replay_ema.py" "$B" "$CK" "$work/B"
nice -n 15 "$PYTHON" "$e/check_pairs.py" "$work/A" "$work/B" "$original_diagnosis" "$work/pair"
```

在线检查使用部署源码和原 EMA 导出，`ORT` 指向 onnxruntime C++ 安装，模板 policy.onnx 需实际取回 LFS 文件。测试程序将本进程的时钟绑定到确定性仿真控制时钟，不调用执行器。

```bash
nice -n 15 "$PYTHON" "$B/hope_training/supermimic_hope/tools/build_bundle.py" "$CK" "$work/bundle"
inc="$B/a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include"
g++ -std=c++20 -O0 -I"$inc" -I/usr/include/eigen3 -I"$ORT/include" "$e/receiver_probe.cpp" \
  -L"$ORT/lib" -Wl,-rpath,"$ORT/lib" -Wl,--wrap=clock_gettime -lonnxruntime -lyaml-cpp -pthread -o "$work/probe"
nice -n 15 "$PYTHON" "$e/compare_receivers.py" "$work/probe" "$work/bundle" "$work/parity"
```

普通训练读取发布包只需解压对应分支的 `expanded_planner_train_s17.tar.xz` 并设置 `HOPE_EXPANDED_PLANNER_BANK` 以及 manifest 的 SHA-256。重建时，`old_bank` 指向基线已解压的 bank。若本地仅有打包后的控制表，可用基线工作记录中的原生可执行文件从原相机序列重建缺少的原始包；618 个分片的原生包均按此前发布的摘要验证。

```bash
nice -n 15 "$PYTHON" "$e/record_packets.py" "$native_planner" "$old_bank" "$prev/expanded_shards.csv" "$work/raw" --workers 4
nice -n 15 "$PYTHON" "$e/refresh_expanded.py" "$old_bank" "$work/raw" "$prev/expanded_shards.csv" "$work/parts" "$work/bank" --workers 4
nice -n 15 "$PYTHON" "$e/verify_training.py" "$B" "$CK" "$work/bank" "$work/train-check"
```
