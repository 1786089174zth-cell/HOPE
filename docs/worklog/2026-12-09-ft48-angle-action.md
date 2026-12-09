# FT48 腰臂电机目标短训

分支 `experiment/ft48-verified-direct-action`，基于 `experiment/verified-waist-imitation` 的 `cbd9b9bb87d74f977203f0e96454ea7209418736`。教授配方的参照为 `dongc1/nohope` 的 `5bae25b17a4b6ffa3f414ce5bdae4fdaa1b8d658`，文件为 `hope_training/supermimic_hope/configs/ft48_137000.json`。

## 实验设计

两组从相同的新长训第 58,500 轮 EMA 开始。对照组将 `stroke_waist_imitation` 设为 1。实验组也启用腰部奖励，并在已锁定、已配对验证示范的固定 FT48 题上启用 `ft48_angle_and_action`。沿用挥拍示范有效期（目标时刻前后各 0.50 秒，排除 hold）。右臂七轴的专项角度项占 100%，原 35% 角速度项退出；另按教授的 `direct_action=1` 给腰三轴、右臂七轴的策略指令打分。两项改动作为一组检验。连续题保持原奖励，固定题和连续题共享策略。

指令目标为示范角度加上 `(0.02 + kd/kp) * 示范角速度` 及静态重力负载除以 `kp`。本实验在六动作示范每帧的姿态上计算静态负载。教授额外题库从两端已存负载插值。六动作参考、已有的腰部跟踪和右臂姿态核函数沿用学生配方。实验开关默认关闭。对两个真实 FT48 示范，分别核对十轴静态负载与 CPU MuJoCo 零速度 `qfrc_bias`、指令满分条件、速度扰动以及无示范、待机、越窗、连续题的门控。

## 复现

RunId 为 `ft48-direct-action-58500-s17`，本机证据目录为 `D:/CapstoneTraining/validation-runs/ft48-direct-action-58500-s17`。起点来自 `hope-six-two-packet-s17-100k-xVj3xd`，权重 SHA-256 为 `20bcadf7841c8cec5d3d09a848a07a98363d94d4edf80656de1b5c5d14c2d59c`。两组都继承模型与优化器状态，以冻结起点的 EMA 初始化 actor；在新的采样缓冲上各更新 100 次。seed 17，128 个 CUDA 环境，buffer 128 步，世界模型每次 2 批各 128，策略 batch 128。笔记本使用公开库 `dc3f78071382092513bbcb1b47b38c5b17d5e0e977b1f09b85b5e6ef39d7ac51`，原长训使用专用库 `ac61053180dbc136644c010783d4f6fdafe6d401d2e94155fee44a33a265ba4f` 和 6,144 环境。

在训练包目录设置 `HOPE_EXPERIMENT_TWO_PACKET=1`，令 `HOPE_EXPANDED_PLANNER_BANK` 指向公开 bank，`HOPE_VERIFIED_TEACHER_CACHE` 指向认证示范目录。`CKPT` 与 `OUT` 分别代表起点权重和本次证据目录。

```text
python tools/waist_ab.py CKPT OUT/waist B --iterations 100 --laptop-pilot
python tools/waist_ab.py CKPT OUT/action B --iterations 100 --laptop-pilot --ft48-angle-and-action
SUPERMIMIC_GPU_AUDIT=1 python -m pytest -q tests/test_body_rewards.py tests/test_verified_stroke_teachers.py
```

两份短训权重各以 `python tools/build_bundle.py model_58600.pt bundle weights=ema` 导出。使用与起点相同的 Supergate main、两个 Planner 各六分片、每片 200 球、1 kHz 物理、50 Hz 策略、8 ms 观测延迟。已有起点成绩及教授发布权重的成绩通过评分回执和逐球标识核对。逐球统计脚本在 [compare.py](evidence/ft48-angle-action-s17/compare.py)。另用 [probe.py](evidence/ft48-angle-action-s17/probe.py) 从 FT48 留出集为六个动作各抽取 32 道有同动作示范的题，以相同初态跑冻结策略。对齐预计击球前 60 ms 的示范，测已到达的关节状态、上一控制步发出的原始目标，逐题比较相同初态与目标的 SHA-256。这 192 题用于解释策略模仿行为，评估成功率的分母为 Supergate 的 1,200 题。

## 结果

实现提交 `1e3096c3b9a97d756f1dbeeeddd12c4580e3725f`。两组均产生第 58,600 轮 EMA 权重。对照组使用与基线提交相同的关闭态配方；两组的训练参数除输出标识和实验开关外一致。权重文件 SHA-256 为对照 `a076cb034c149e97e863aa0b3306e98b144e88c147a42d12d0d797a578006a8b`、实验 `6c0e890f8777449720446ba358ed1230b43abbd5ab236b764e5b59cca8222193`。GPU 回归检查为 6/6 通过。第一笔采集日志中，对照与实验的 `reward/direct_action` 分别为 0 和 0.148，两组均有非零腰部奖励。

| 同批 1,200 球 | 起点触拍 / 合法 | 腰部对照触拍 / 合法 | 新配方触拍 / 合法 | 新配方相对腰部对照的合法得失 |
| --- | --- | --- | --- | --- |
| 教授 Planner | 1008 / 507 | 1006 / 517 | 997 / 533 | 新增 24、丢失 8，净增 16 |
| 学生 Planner | 1158 / 742 | 1160 / 747 | 1150 / 778 | 新增 45、丢失 14，净增 31 |

教授 Planner 下三组均触拍的 990 球，拍面与指令夹角中位数依次为 17.62°、16.84°、15.82°；三维触点速度误差为 0.391、0.425、0.413 m/s。与教授也共同触拍的 962 球，实际拍面平面夹角为 14.56°、13.87°、12.91°。原先跟踪的 98 道困难题，教授 Planner 下分别打进 4、4、7 球。教授 137,000 轮同口径为触拍 1,156、合法 980。

独立的 192 道 FT48 同动作示范对照，击球前 60 ms 的电机指令十轴 RMS 误差中位数为 8.88°、9.45°、9.71°，右臂七轴实际姿态为 8.38°、8.89°、9.67°，腰部三轴为 4.43°、4.00°、4.41°。新配方在两个 Planner 下均提高合法数，同时都降低触拍数。这个时刻的腰臂整体跟踪误差未优于腰部对照。单 seed、100 次更新，同时改变角度配比和电机目标奖励，长期收益与两项各自的贡献尚待检验。

[参数中位数及逐轴得失](evidence/ft48-angle-action-s17/parameters.csv) · [教授 Planner 逐球](evidence/ft48-angle-action-s17/native-1200.csv) · [学生 Planner 逐球](evidence/ft48-angle-action-s17/stream-1200.csv) · [汇总 JSON](evidence/ft48-angle-action-s17/comparison.json)。在训练包目录对各个 checkpoint 运行 `python ../../docs/worklog/evidence/ft48-angle-action-s17/probe.py CKPT OUT/模型名-probe.csv`（模型名为 start、waist、action）。两组导出后，在 WSL 上以 `bash score.sh OUT/组名`、`bash score_stream.sh OUT/组名` 分别评分。运行 `python ../../docs/worklog/evidence/ft48-angle-action-s17/compare.py OUT` 重建汇总。评分脚本的绝对依赖路径对应本机已固定的评分环境。完整权重与原始回放保存在上述本机证据目录；Git 中存放复算脚本和逐题结果。
