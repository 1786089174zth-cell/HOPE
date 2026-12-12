# 模糊区域固定反手 + 从头训练配方

分支 `experiment/ft48-fresh-backhand-zone`，从 `experiment/ft48-finetune-s17@d664aad` 创建（包含按动作加权抽题和模糊区域分析）。训练没有启动。

## 问题和决定

真机上，分界线正手一侧、头部高度的球会在正手和反手之间犹豫。分析（`2026-12-11-contested-zone-analysis.md`）显示，那里的动作选择树只在碰巧有正手示范的地方选正手，所以会来回切换；反手示范覆盖约 97–99%。

决定：公开 HOME y 在 [−0.475, −0.275]、离地高度 ≥ 1.0 m 时，如果树选了正手，就改用反手。具体用哪个反手：同一棵树在关于 −0.275 的镜像位置（y → −0.55 − y）上的选择；如果镜像处仍是正手，用 1 号（站立反手）。训练和 Runner 用同一套 float32 运算，Planner 不变。

镜像规则对比固定选某个反手（`zone_rule_coverage.py`，训练划分）：区域内树原本选正手的 10,518 道题里，镜像规则使 87.5% 的可用题仍有经过验证的示范，丢掉 1,305 道（占训练题库 220,828 道的 0.6%）。固定 1 号或 5 号会丢掉 18–19%。固定 3 号（踏步反手）只丢 1.8%，但要在身体右侧做踏步反手，没有选。

## 改动

- `supermimic_hope/core/verified_strokes.py`：`StrokeSelector(digest, zone)`，`predict(..., zone=True)`；新增 `backhand_zone()` 校验和 `metadata_zone()`。
- `supermimic_hope/core/task.py`：新增 `TaskCfg.verified_backhand_zone`（默认空，不开启时与旧行为相同）。区域改道后没有对应示范的训练题会移出训练池并打印数量；其他任何示范丢失仍然报错。
- `supermimic_hope/core/expanded_flights.py`：扩充题库 manifest 的 `backhand_zone` 必须和配方一致。
- `tools/real/package_six_flights.py`：新增 `--backhand-zone Y_LO Y_HI Z_MIN`，写入分片、context 和 manifest。
- `tools/build_bundle.py`、`tools/check_gate3_bundle.py`：带区域的模型导出为架构 `dual_body_mlp_causal_six_v5`，并带元数据 `verified_stroke_backhand_zone`。
- Runner：`pp_verified_stroke_selector.hpp` 实现同样的规则，`pp_onnx_policy.hpp` 对 v5 读取区域（缺失就报错）。旧 Runner 不认识 v5，会拒绝加载，不会悄悄退回原来的树。
- `tools/train_coherent_fresh.py`：新增 `--recipe`，回执记录配方 SHA 和区域。
- 新配方 `configs/ft48_backhand_zone_fresh_s17.json`。
- 测试 `tests/test_backhand_zone.py`。

## 配方

以 `ft48_coherent_fresh_s17.json` 为底（seed 17、6,144 环境、100,000 轮、EMA 0.99、不重拟合世界模型、两包确认和成套更新都开启），只改：

| 项 | 原值 | 新值 |
| --- | --- | --- |
| run_name | ft48-coherent-fresh-s17 | ft48-backhand-zone-fresh-s17 |
| verified_backhand_zone | — | [−0.475, −0.275, 1.0] |
| expanded_planner_sha256 | f8993c9b… | 新题库（见下） |
| racket_normal / std | 1.0 / 0.2 | 2.0 / 0.35 |
| mixed_six_family_weights | 均匀 | [1.4, 0.8, 1.4, 1.2, 1.4, 0.8] |
| causal_stream_probability | 0.4 | 0.5 |
| causal_revision_share | 0.15 | 0.3 |

### 新扩充题库

原题库（f8993c9b…）是按旧选手规则打包的，所以按新规则从同一批种子 17 原始数据重新打包（`build_zone_bank.py`，与 2026-12-09 的 `build_parallel.py` 相同，只多了区域参数；两包确认和成套更新都开启）：

```powershell
$env:HOPE_EXPERIMENT_TWO_PACKET='1'; $env:HOPE_COHERENT_TWO_PACKET='1'
python docs/worklog/evidence/contested-zone/build_zone_bank.py <repo> D:/CapstoneTraining/validation-runs/expanded-planner-flight-bank-s17-20261207 D:/CapstoneTraining/validation-runs/backhand-zone-bank-20261211 -0.475 -0.275 1.0
```

- 输出 `D:/CapstoneTraining/validation-runs/backhand-zone-bank-20261211/bank`（1.39 GB，未入库），manifest SHA-256 `3963bb7b81876ac9b1079834d7eedca93d34fbdda9b7a4f8bb91ee7730dfc3a7`。
- 316,071 个候选中加入 160,188 题（不带区域时打包为 158,285 题）；锁定动作没有示范而丢弃的从 20,536 降到 18,633。
- 配方文件 SHA-256 `269258394050bab03457bd6b71a184479e3da36896683b53d16c2ae02c5f41d0`。
- 和 2026-12-09 不同，这次没有按旧公开缓存对齐题序（新规则改变了题目集合，对齐没有意义）。

启动（训练机上，WSL 工作树在本机 Windows Git 下取不到提交号）：

```powershell
python hope_training/supermimic_hope/tools/train_coherent_fresh.py <bank> <new run dir> --recipe hope_training/supermimic_hope/configs/ft48_backhand_zone_fresh_s17.json --check-only
```

## 验证

1. `tests/test_backhand_zone.py`（Windows Python 3.11）：区域只把正手改成反手，区域外和原本的反手不变；镜像规则；非法区域报错；连续来球在区域内锁反手；扩充题库区域不一致时报错。
2. 同一文件的两个 C++ 对比用例（WSL g++，Python 3.12）：用 ONNX 元数据字符串里的数值加载 `pp_verified_stroke_selector.hpp`，在 FT48 全部公开指令加区域附近 4 万个随机点和边界点上，不带区域和带区域的结果都与 Python 逐条相同。4 passed。
3. `g++ -std=c++20 -fsyntax-only` 编译 `pp_onnx_policy.hpp` 和 `pp_policy.hpp`：通过。
4. 相关测试 `test_verified_stroke_teachers / test_confirmed_impact_target / test_locked_clock_recovery`：通过。全部 `tests/`：132 passed、13 skipped、4 failed。失败的是 `test_logging.py` 3 个和 `test_release.py` 1 个，在基础提交 d664aad 上同样失败（本机依赖版本问题），与本次无关。
5. 留出划分任务构造（`zone_task_check.py`，`heldout_task_check.txt`）：55,300 道题里 2,717 道从正手改为反手，全部在区域内；改道后 86.4% 有示范。852 个录制来球里 28 个最终改锁反手。
6. 训练划分任务构造（`zone_train_check.py`，CPU，新配方 + 新题库）：打印"1305 of 10518 rerouted training questions … leave the pool"，与覆盖率分析一致；扩充题库通过逐数组校验。对比不带区域（`train_check_plain.txt`，用 12-09 的 aad9f87f… 题库）：

| | 不带区域 | 带区域（z ≥ 1.0） |
| --- | ---: | ---: |
| 区域内固定指令题中的正手 | 12,797 / 30,437 | 1,564 / 31,394 |
| 最终击球点在区域内的连续来球中锁正手 | 2,397 / 4,829 | 1,781 / 5,789 |

   剩下的正手是锁手时预测点还在区域外的球：规则作用在当时的预测上，不是最终击球点。
7. `train_coherent_fresh.py --check-only`：题库 SHA 和扩充题库加载器检查通过，之后在读取 git 提交号时失败（本机 Windows Git 打不开这个 WSL 工作树），回执没有生成。

### 发现：z ≥ 1.0 的下边缘

用录制来球重放（`zone_flips.py`，heldout + heldout_late 共 1,702 个，`run_zone_compare.sh`）比较锁手前换手的比例：

| 规则 | 全部来球 | 分界线附近 −0.30~+0.10，低于 1.0 m | 高于 1.0 m |
| --- | ---: | ---: | ---: |
| 不带区域 | 1.8% | 5.2% | 5.2% |
| 区域 z ≥ 1.0（本配方） | 1.8% | 5.2% | 5.2% |
| 区域不限高度 | 0.9% | 1.6% | 2.4% |

录制来球里几乎没有分界线附近的高球，所以 z ≥ 1.0 在这批数据上看不出效果；不限高度把换手减少了一半以上。另外，z ≥ 1.0 会在 1.0 m 处留下一条新的上下边界（下方树约 70–95% 选正手，上方强制反手），而换手判断只沿横向探测，探测不到这条边界。不限高度时，训练划分区域内树选正手的 19,276 道题里，镜像规则使 92.3% 的可用题仍有示范，丢 1,470 道（0.7%）。SuperGate 上分界线反手一侧低球的命中率（91–95%）也高于正手一侧（60–82%）。是否改成不限高度，等用户决定；改的话只需改配方并重新打包题库（约 1.5 分钟）。

## 限制

- 还没有训练，也没有 SuperGate 或真机结果。规则是否提高区域命中率，要等训练出的模型做逐球对比。
- 动作抽样只用于不经过分界线另一侧的固定指令题：区域内改成 1 号或 3 号的题目，按原有规则（`side_bounds`）不进入固定指令抽题，只通过连续来球训练。改道前，区域内树已经选反手的题也是这样处理的。
- Runner 头文件只做了编译检查（`g++ -std=c++20 -fsyntax-only`）和选手函数的逐条对比，没有在真机或 SuperGate 上运行 v5 模型。
- 区域范围来自仿真题库和录制来球；本机没有真机日志，没有用真机数据核对。
