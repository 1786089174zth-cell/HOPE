# FT48-B 100k 第一阶段微调配方

分支 `experiment/ft48-finetune-s17`，基线 `7e4e443415f9858e125f8f64d3d7120521889c81`（`experiment/ft48-coherent-from-zero`）。本记录只准备配方和启动器，没有训练。

## 问题与决定

FT48-B 100k 的 SuperGate stream 得分 924/1200（77%），目标 ≥90%。之前的分析结论：

- 正手弱于反手（67.5% 对 83.7%）。
- 包少的球弱。
- 触拍后只有约 80% 合法；拍面角误差中位数约 26°，教授的模型是 7–9°。
- 步法反手在 FT48 题上横向偏差大。

教授 ft48_137000 的配方（short_notice 0.3、target_jitter、target_bias、extra_bank 等）不能照搬：六动作出题走 `FourStrokeTask._new_mixed_question`，不读取 short_notice、target_jitter、high/low/edge、extra_bank 和 target_bias。设置这些值不会生效，而且 `extra_probability>0` 会被六动作任务直接拒绝。

拍面奖励 `racket_normal` 的形式是 `exp(-θ²/std²)`，粗项 std 0.2 rad（约 11°）。在 26° 误差处奖励约为 e⁻⁵ ≈ 0.007，几乎没有梯度。所以应该放宽粗项 std，而不是收紧细项。

决定：从 100k 完整 checkpoint 续训（权重、EMA、critic、动力学模型、优化器、任务状态都保留），只改下列 7 项，其余设置全部从 checkpoint 自带的 config 读取。

| 设置 | 100k | 微调 | 目的 |
| --- | ---: | ---: | --- |
| `ema_decay` | 0.99 | 0.999 | 与教授一致，部署权重更平滑 |
| `wm_refit_iterations` | 0 | 200 | 出题分布变化后先让动力学模型适应 |
| `task.causal_stream_probability` | 0.4 | 0.5 | 增加真实包流题的比例 |
| `task.causal_revision_share` | 0.15 | 0.3 | 增加锁定后目标还在变的球 |
| `task.mixed_six_family_weights` | 均匀 | 1.4/0.8/1.4/1.2/1.4/0.8 | 正手三种各 20%，步法反手 17%，另两种反手各 11% |
| `task.racket_normal` | 1.0 | 2.0 | 加大拍面奖励 |
| `task.racket_normal_std` | 0.2 | 0.35 | 26° 处奖励从 0.007 升到约 0.19，梯度恢复 |

接收端与 100k 相同：`HOPE_EXPERIMENT_TWO_PACKET=1`，coherent 和临时动作滞后都关闭。共 30,000 轮（100,000 → 130,000）。学习率按原调度继续衰减。

## 改动

- `supermimic_hope/core/task.py`：新增 `mixed_six_family_weights`。默认为空，此时仍用原来的 `randint`，随机流不变。非空时检查长度和取值，并用 `torch.multinomial` 抽取动作类别。
- `tools/finetune_six.py`：微调启动器。
  - 检查 checkpoint 是否完整、run 名和轮数是否符合配方、题库清单哈希是否与 checkpoint 一致。
  - 只允许修改六动作路径确实会读取的设置；不生效的键直接报错。
  - 写出 `finetune_start.json` 收据（来源哈希、每项改动前后的值、接收端设置、git 提交）。
- `configs/ft48_finetune_s17.json`：配方。

## 用法（在训练机上）

```bash
cd hope_training/supermimic_hope
python tools/finetune_six.py <ft48-B-fresh-s17-100k-WTHzRo>/model_100000.pt \
  <hope-six-long-6dXdpS>/expanded/bank <supermimic-runs>/ft48-ft1-s17-<RunId> --check-only
# 收据核对无误后，去掉 --check-only 正式启动
```

题库必须是清单 SHA-256 为 `ac61053180dbc136644c010783d4f6fdafe6d401d2e94155fee44a33a265ba4f` 的那份（FT48-B 训练时用的 `hope-six-long-6dXdpS/expanded/bank`）。

## 验证

用本机 `isaaclab` 环境（Python 3.11.15、PyTorch 2.7.0、CPU），以同一题库训练的 `hope-six-two-packet-s17-100k-xVj3xd` 第 58,500 轮为替身做冒烟测试（脚本副本在 scratchpad，未入库）：

- `--check-only`：通过 checkpoint 完整性检查、配置合并和白名单检查，最后按预期停在题库哈希检查（本机没有 ac6105… 题库）。
- 白名单：配方里加入 `task.short_notice_probability` 会被拒绝。
- 合并后与 checkpoint 配置相比，只有上表 7 项不同。
- 加权抽样 60 万次，各类比例为 0.200/0.114/0.200/0.172/0.199/0.114，与目标一致。

## 限制

- 没有在 GPU 上构造 Trainer，没有加载 100k，也没有跑任何训练迭代。第一次启动时要确认日志里迭代从 100,001 开始，并检查前几百轮的奖励和 SuperGate 没有崩。
- 配方数值是根据离线分析选的，未经训练验证。建议每 2,500 轮跑一次 SuperGate（stream 和 native）。如果 native 或反手明显下降，就把类别权重调回接近均匀。
- 高球、短预告这两项弱点在六动作路径里没有开关可调，本阶段没有覆盖。
- 已对照教授 nohope 的 `build_8`（`46785ebc9`，2026-12-08）。新部署的 model196000（`ft166_ft165_armrest`）和 model221000（`ft158_ft157_cont`）沿用 FT48 的 C++ packetizer（`ft48_137000/model21800_flight_packetizer.yaml`），deploy.yaml 除哈希外与 137000 相同。所以包协议没有变，本配方不受影响。Planner 只改了两处：`hit_speed_scale` 1.0 → 0.8（两个新模型都改了），以及 221000 的正反手分界 −0.34 → −0.46。分界是四动作策略的设置，六动作策略的 Planner 分界必须保持与训练一致的 −0.275。降速可以单独在真机上试。两个新 run 的名字说明教授是分多段续训到 196k–221k 的；build_8 里没有这两段的训练配置。
