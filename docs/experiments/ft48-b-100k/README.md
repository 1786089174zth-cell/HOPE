# HOPE 六动作长训实验档案 · FT48-B / seed 17

交接入口。这里记录了两轮训练、训练采样曲线和逐球评测。当前模型为从零训练的 100,000 轮 FT48-B EMA。连续 Planner SuperGate 的 25 个已测 checkpoint 中，最终模型合法回球 924/1,200，排名第一。分支的代码基线是本轮训练提交 `a7556988532490648fc843b902ef4287fa0407a5`。

## 原始记录索引

| 分类 | 文件数 | 查阅 |
|---|---:|---|
| 配置、提交、数据验收、checkpoint 评测及专项诊断摘要 | 111 | [逐文件路径、大小和 SHA-256](inventory/summary.csv) |
| 扩充库比对、留出评估、SuperGate、FT48 和动作诊断逐球证据 | 227 | [逐文件路径、大小和 SHA-256](inventory/per-ball.csv) |
| 本轮 100,000 轮原始训练记录 | 2 | [逐文件原始及压缩摘要](inventory/current-logs.csv) · [metrics.jsonl.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/ft48-b-fresh-s17-early-milestones/current-metrics.jsonl.gz) · [train.log.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/ft48-b-fresh-s17-early-milestones/current-train.log.gz) |

前两张索引的第二列是相对本实验目录的路径。内容完全相同的文件共用一个归档副本，每条原始路径均保留。日志以 gzip 无损保存，解压即可按行读取。

## 看曲线

两轮各自从第 0 轮对齐。蓝色是 FT48-B，橙色是上一轮六动作。每 25 轮一条原始记录，本轮 4,000 条（0–99,975），上一轮 2,739 条（0–68,450）。停止后的横轴留空。两轮各抽查 100 条 W&B 云端记录，比对 reward、分组计数和综合合法率；详见 [核对记录](data/wandb-crosscheck.json)。

![Rollout and imagined rewards](figures/reward.png)

![FT48, streaming and overall training outcomes](figures/training-outcomes.png)

[前 15,000 轮放大图](figures/training-first-15k.png) · [六项奖励分项图](figures/reward-components.png) · [本轮逐点 CSV](data/current-training.csv) · [上一轮逐点 CSV](data/previous-training.csv) · [W&B 原始对照面板](https://wandb.ai/BerkeleyPingPong/hope_supermimic?nw=3gdpv2pkpax)

每个 CSV 保存全部出现过的 reward 分项。缺测留空。图采用 500 轮分箱，reward 对记录值取均值，率对分子和分母分别求和后相除。FT48 汇总 interior 和 edge，连续来球取 native_stream，综合合并这三个池。触拍率 = 触拍球数 / 尝试球数；合法回球率 = 合法球数 / 尝试球数；触拍后合法率 = 合法球数 / 触拍球数。曲线来自训练采样，其分布随课程和动作采样改变。两轮奖励配方有差异，同一 reward 数值不能单独证明哪套策略更强。高低和波动都保留。

复画训练图：从下方附件取得两轮 metrics.jsonl.gz，解压后在本目录运行 `python curves.py current-metrics.jsonl previous-metrics.jsonl --out .`（依赖 NumPy 和 Matplotlib）。

## 冻结 EMA 和权重

![Frozen EMA SuperGate results](figures/supergate.png)

| 轮次 | 触拍 / 1,200 | 合法 / 1,200 | 合法率 |
|---:|---:|---:|---:|
| 5,000 | 1,142 | 147 | 12.25% |
| 25,000 | 1,149 | 789 | 65.75% |
| 50,000 | 1,149 | 846 | 70.50% |
| 75,000 | 1,159 | 905 | 75.42% |
| 85,000 | 1,159 | 907 | 75.58% |
| 100,000 | 1,148 | 924 | 77.00% |

表中六份完整 checkpoint 属于同一 run。使用 `actor_ema` 做回放。发布的 25k 与旧六动作 run 的同轮权重分别有独立标签。[5k、25k、50k 权重、原始指标和演示视频](https://github.com/1786089174zth-cell/HOPE/releases/tag/ft48-b-fresh-s17-early-milestones) · [75k、85k](https://github.com/1786089174zth-cell/HOPE/releases/tag/ft48-b-fresh-s17-75000-85000) · [100k](https://github.com/1786089174zth-cell/HOPE/releases/tag/ft48-b-fresh-s17-100000)

[全部 25 个 checkpoint 的计数和排名依据](data/supergate.csv) · [每轮六个分片的逐球记录](evidence/supergate) · [固定通知 FT48 评测](evidence/ft48)

## 时间线与证据

1. 扩充库验收。对 158,281 题、三种准备姿态复算，4,954 题指令表变化。旧主线 65,205 轮 EMA 在 seed 17 的 852 题有 823 次触拍、734 次合法。它用于验收。[扩充库与逐题差异](evidence/bank) · [加载器验收](evidence/train-loader) · [852 题复验](evidence/baseline-65205)
2. 上一轮 `hope-six-two-packet-s17-100k-xVj3xd` 在 68,472 轮停止。当前 `ft48-B-fresh-s17-100k-WTHzRo` 独立初始化，seed 17、6,144 个环境、100,000 轮。当前启用固定 FT48 的角度和动作模仿。环境每次抽题约 60% 固定 FT48、40% 连续来球，动作/教师采样另有课程。FT48 在通知时给固定目标和动作；连续来球按已到达的 Planner 包逐步更新。[前轮配置](evidence/previous) · [本轮实际配置](evidence/current)
3. 两种短通知实验须区分。47,500 轮与教授公开模型按同题配对；人为提前 200 ms 的条件用于诊断反应窗口。它不能当作正常在线 Planner 的成绩。[逐球对照](evidence/short-notice-47500)
4. 准备和改手。45,500 轮统计提前准备；75,500 轮题 729968 等站稳后再发球。视频中 −400 ms 是讨论时指定的教授参考时刻，教授在该球的起动未经逐帧核验。100,000 轮题 948782 首报正手、最终反手合法，初始 40 ms 不足以证明明显正手引拍。两颗演示球来自连续留出集。[准备统计](evidence/preparation-45500) · [948782 指令时间轴](evidence/switch-100000) · [旧轮次待机姿态对照](evidence/old-run-standby-22000)
5. 评估边界。Gate3 同时检查 Runner 生命周期，37,500 轮曾出现 26/26 合法但生命周期验收失败。SuperGate 连续版在仿真中在线算包，使用当前球的仿真位置和朝向。77% 是这个协议的仿真成绩；真机传感器效果仍需现场验证。[Gate3 记录](evidence/gate-37500/results.json) · [最终 SuperGate](evidence/supergate/100000/summary.json)
6. 部署交接。冻结权重使用与训练匹配的 Runner 和连续 Planner；ONNX、配置和代码已交到教授仓库的独立分支。[固定版本](https://github.com/dongc1/nohope/tree/3a7b9c026285104fc9f791926718de175168d4e1/a3_deploy/a3_deploy_example/models/ft48-b-fresh-s17-100000)

训练 W&B 页面：[本轮](https://wandb.ai/BerkeleyPingPong/hope_supermimic/runs/ft48-B-fresh-s17-100k-WTHzRo) · [上一轮](https://wandb.ai/BerkeleyPingPong/hope_supermimic/runs/hope-six-two-packet-s17-100k-xVj3xd)。
