# FT48 从公开指令选动作并配对 IK 示范

2026-12-07 · 个人 HOPE · 分支 `feature/verified-stroke-teachers` · 实现提交 `eff2477d99148bdc5426c97bc04d5180fedd02b1`。基线为 `archive/six-stroke-ft48-history` 的 `b48e96addeca63f7e1010ea22b01d92ea14daf7f`。

## 训练如何选动作

原来只要六个动作中有一个通过 IK，这道题就可入池，但给策略的动作仍由横向分区决定。现在从 E10 的训练集建立每个原始题号和动作的配对表。原动作有解就保留。需要替换时优先选同手别，候选之间按腰和右臂关节角修正的 L2 范数选最小者。脚本用这些标签和 seed 17 拟合一棵决策树，输入为相对 HOME 的横向击球位置、世界高度和三个期望拍速分量。固定题使用该题的公开目标，连续来球使用每一条已到达的有效 Planner 指令。留出题和 IK 表不进入 Runner。

新版 `train_mixed_six.sh` 固定动作选择器及 IK 索引的摘要。第一次运行时会按需获取对应 split 的 [E10 已验证示范](https://github.com/1786089174zth-cell/HOPE/releases/tag/six-ft48-project-history-20261207) 并校验 SHA-256。离线使用可通过 `HOPE_VERIFIED_TEACHER_CACHE` 指向已有同名文件的目录。新 checkpoint 导出的 v4 ONNX 内含选择器，部署需使用本分支的 Runner。

训练仍在原有的锁手、锁动作时序下执行。锁定后以题号和实际动作取基础 clip、腰部修正、右臂位置及速度修正。连续来球即使与固定题的选择不同，也用实际锁定动作查表。缺少这条示范时，该次的动作模仿权重为零，来球仍进入物理结果统计。旧 checkpoint 沿用其原有路径。

涉及 `core/{task,causal_stream,verified_strokes}.py`、`tools/real/{build_verified_stroke_tree,paired_stream}.py`、训练启动脚本、bundle 导出与检查、native Runner 的 `pp_policy.hpp`、`pp_onnx_policy.hpp` 和 `pp_verified_stroke_selector.hpp`。训练配置使用原有的 `direct_face` 和动作模仿权重。校准资产的 Git 换行规则固定为 LF，使 Windows 检出的文件也满足归档中的字节摘要。

## 两道题与连续来球

验证会话为 `verified-stroke-teachers-s17-2env-20261207`。使用 MuJoCo-Warp、CUDA、2 个环境、seed 17。验收要求是动作来自公开输入，actor 观察码与该动作一致，击球帧的三个关节修正逐项与 E10 原始配对一致。令状态等于参考姿态时，再检查模仿奖励。

| 原始题号 | 原分配 | 新选动作 | Actor 锁定码 | E10 对应参考 | 对齐参考时的模仿奖励 |
| --- | --- | --- | ---: | --- | ---: |
| 223363 | 原地正手 | 原地正手 | 1 | 腰、右臂角度和右臂速度一致 | 3.0 |
| 247203 | 原地正手 | 原地反手 | 2 | 腰、右臂角度和右臂速度一致 | 3.0 |

在归档的连续预测里，题 820228 从固定指令的原地正手改为锁定原地反手，训练实际使用该题反手示范。题 678178 锁定的另一套正手动作没有对应示范，模仿项实测为零。用零更新的随机 actor 对两道留出题还分别跑通了延迟、立即、首包和晚包四条评估路径。

## 全题库与部署一致性

以下数字是固定公开指令选中的动作有 E10 示范的题数。成功回球需要用训练后的策略另外评估。

| 集合 | 全部题 | 至少一个动作通过 IK | 原规则选中已验证动作 | 本版选中已验证动作 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 220,828 | 216,105 | 184,803 | 216,105 |
| 留出 | 55,300 | 54,089 | 46,202 | 52,014 |

训练集中原动作未通过的 31,302 道全部配对成功。留出集中补上 5,998 道，另有 186 道从原先通过变为选中的动作未通过。共 2,075 道有解留出题未被选中有效动作。该树仅用训练标签拟合。

用 seed 17 的随机 actor 在第 0 次更新导出 ONNX，8 个随机输入上的最大 ONNX/PyTorch 动作差为 `9.78e-09`。G++ 以 C++20 编译包含完整 `pp_policy.hpp` 的检查程序，用原生 `PpOnnxPolicy` 严格模式加载该包。比较训练和留出全部 276,128 个固定指令的动作，Python 与 C++ 输出逐字节一致。此次没有启动策略长训或实机实验。

## 复现与证据

在 `hope_training/supermimic_hope` 下运行下列回归。实际环境使用 Python 3.11、MuJoCo-Warp、PyTorch CUDA，开启 `SUPERMIMIC_GPU_AUDIT=1`，并设置 `HOPE_CAUSAL_REPLAY_BINARY` 指向由归档 `tools/real/commit_replay.cpp` 构建的原生回放程序。

```sh
python -m pytest -q -s tests/test_verified_stroke_teachers.py tests/test_mixed_six.py tests/test_causal_stream.py tests/test_core.py tests/test_body_rewards.py tests/test_four_stroke_port.py
```

上述六组回归在实现提交上共 55 项通过，耗时 45.65 秒，详见 `tests.log`。

选择器可用 `python tools/real/build_verified_stroke_tree.py` 从训练示范重建。此次拟合使用 scikit-learn 1.9.1，树共 21,589 个节点，深度 32。复现 ONNX 检查时，用本地证据目录的 `make_bundle_probe.py` 生成零更新 checkpoint，再运行 `python tools/build_bundle.py zero_update_actor.pt probe_bundle template=<归档35866模板目录> weights=raw`。在证据目录运行 `validate_public.py` 会输出全表计数、特征和期望动作。`native_bundle_check.cpp` 从导出的 ONNX 读同一棵树，逐行对比输出。

本地证据目录为 `D:/CapstoneTraining/validation-runs/verified-stroke-teachers-s17-2env-20261207`。包括 GPU 回归日志、选择计数、ONNX 检查、原生校验源程序、随机模型、导出的包和四模式的逐题 CSV。大型模型与中间数据只作本地实验记录。

| 输入或产物 | SHA-256 |
| --- | --- |
| E10 train | `7286146cb3fb8a61effce0d733a5692d58185be81198e1b04b930359834e6ca1` |
| E10 heldout | `bfffdf6eb74a175b4791d806f6b1a19d06e4355e0531ee068e272b178a3c8a27` |
| IK 资格索引 | `0c536c22947b0a79ccebc67fc0ad0a2d13978c6323c3db1b59b4b39698469fe7` |
| 公开选择器 | `764b8375947481c76f02f66d7d474251495bb1c2d9490ff32953301cb07df3ec` |
| 归档 35,866 ONNX 模板 | `41b85b2ba3cf4f4c814ea46cc37244fe220e017b08393eb28fb0258dba5b13fc` |
| 零更新导出用 checkpoint | `a69b9f9cbd63b2510c3e50831f22ab2e75203e4060332d0e2411c02c25ed1d67` |
| 零更新测试 ONNX | `896c2cd514d260b5d01ce86c4f37e9d158fdd824f5cce410585ceb5d7499420f` |
| Python 和 C++ 的逐题动作输出 | `3ba63544bae15b6e3d2e1b2ba654ddb1b5eb656bb4df053f2ee94ce6769ac0ae` |
