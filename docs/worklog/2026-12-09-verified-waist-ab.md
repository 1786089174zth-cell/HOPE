# 第 25,000 轮腰部跟踪短训对照

本地分支 `experiment/verified-waist-imitation` 从个人 HOPE 的公开基线 `f711f27ce205c69c1455b9177e3aa5e11babbfb8` 分出。训练机记录的提交为 `3b759d594c06cec70a236763491d0525888fc628`。起点权重为新长训 `hope-six-two-packet-s17-100k-xVj3xd` 的第 25,000 轮 EMA，文件 SHA-256 为 `e753eafc56269f7de8a71f4bc6204c73e7bc945c16e6a78d13867d04fdc55e61`。

## 变量

A 的 `task.stroke_waist_imitation=0`，B 为 1。使用同一题、最终锁定动作配对的已验证示范。从预计击球前 500 ms 到预计击球当帧，按三个腰关节实际角度与参考角度的均方误差给分，满分 1/s，误差尺度 0.20 rad。处于 hold 或已记录真实触球后，该项归零。该项进入团队奖励和控制腰部的下半身分支局部奖励。原右臂角度与速度模仿仍用原权重。运行时策略输入和接收端沿用公开基线。

## 实验条件

在训练包目录运行下列命令。`CKPT` 为上述权重，`OUT` 为独立证据目录。两组均使用 `HOPE_EXPERIMENT_TWO_PACKET=1`、seed 17、相同 EMA 初始化、重建的采样缓冲和相同优化器起点。笔记本使用 128 环境、缓冲 128 步、每次世界模型更新 2 批各 128 个样本、策略 batch 128、关闭 CUDA graph，各更新 100 轮。公开扩充库清单哈希为 `dc3f78071382092513bbcb1b47b38c5b17d5e0e977b1f09b85b5e6ef39d7ac51`。原长训为 6,144 环境，清单哈希为 `ac61053180dbc136644c010783d4f6fdafe6d401d2e94155fee44a33a265ba4f`。两版的准备阶段时间契约哈希相同。此实验检验公开数据和小预算下的表现。

```text
python tools/waist_ab.py CKPT OUT/pilot-A A --iterations 100 --laptop-pilot
python tools/waist_ab.py CKPT OUT/pilot-B B --iterations 100 --laptop-pilot
SUPERMIMIC_GPU_AUDIT=1 python -m pytest -q tests/test_body_rewards.py tests/test_verified_stroke_teachers.py
```

原训练机可用同一入口去掉 `--laptop-pilot`，保留 checkpoint 自带的题库校验、采样与优化规模。运行前将 `HOPE_EXPANDED_PLANNER_BANK` 指到对应清单所在目录。

GPU 检查共 6 项通过。真实 FT48 题 223363 和 247203 验证了老师配对、三个腰关节独立扰动、各阶段门控及团队和两个局部分支的奖励增量。评估比较教授原 Planner 的 Supergate main 全 1,200 球、固定 98 球的拍面角度和学生连续留出 852 球。逐球记录触拍与合法落台，预期方向为接触前拍面误差下降、合法回球增加，同时检查连续回球得失。

权重、逐球结果和进程日志位于 `D:/CapstoneTraining/validation-runs/verified-waist-ab-25000`。训练与评估分别使用 CUDA MuJoCo-Warp 和冻结 EMA 的 CPU 物理回放。

## 结果

训练代码提交为 `2fe0db8`。两组各完成 100 次更新，产生第 25,100 轮 EMA。对应 checkpoint SHA-256 为 A `479bcf17e2522749fe2c1377ed487f3096bf720ef0e5b15d55c83e0c79a6677d`、B `3f2a144355c2cb63328066a9f1eaf46e741f4e9b84cbc1073f9b0e9901d7daf9`。代码之外两组配置的差异只有输出目录、run 名和实验权重。起点重新导出的 ONNX 与原 Supergate 评估使用的文件逐字节相同。

| 冻结 EMA | 教授 Planner 触拍 / 1200 | 教授 Planner 合法 / 1200 | 连续触拍 / 852 | 连续合法 / 852 |
| --- | ---: | ---: | ---: | ---: |
| 起点 | 1007 | 452 | 793 | 650 |
| A | 1009 | 426 | 781 | 617 |
| B | 1006 | 447 | 776 | 618 |

B 相对 A 在 Supergate 新增 32 个合法、损失 11 个。连续来球新增 32 个、损失 31 个。预先选定的 98 个困难球，三个策略均打进 2 球。在其中三者都触拍的 90 球上，实际首触前 60 ms 的拍面误差中位数依次为 46.36°、45.63°、45.86°，首触瞬间为 33.64°、32.14°、33.00°。前者用首触时钟匹配最近的控制帧，容差 10.01 ms。全套共同触拍的 971 球上，首触误差依次为 18.71°、18.22°、17.66°。本次保留实验开关，默认值为 0。单 seed 的小预算试验未显示目标困难球改善，两组的全套合法数均低于开始时的 EMA。

在证据目录 `OUT` 运行 `python score_arm.py A` 和 `python score_arm.py B` 可对对应权重复测。该入口使用 `tools/build_bundle.py` 导出 EMA，再用 `score_professor.sh` 运行相同的原生教授 Planner（正反手分界 −0.34 m，6 个分片），并用 `heldout.py` 和原有 Windows CPU 包装器评分 852 个连续题。连续评估继承 `locked-opposite-two-packets/run_ema.py` 的 1 ms 首触评分，更新了允许的 checkpoint 身份、哈希及迭代号。用 `python docs/worklog/evidence/verified-waist-ab-25000/summarize.py OUT` 可从原始记录重新生成[汇总](evidence/verified-waist-ab-25000/comparison.json)、[Supergate 逐球表](evidence/verified-waist-ab-25000/supergate-paired.csv)及[连续逐球表](evidence/verified-waist-ab-25000/continuous-paired.csv)。
