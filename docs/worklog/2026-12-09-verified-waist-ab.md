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
