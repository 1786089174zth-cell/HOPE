# 六动作双 MLP 归档目录与下载

本归档发布于 2026-12-07。归档分支 `archive/six-stroke-ft48-history` 继承六动作训练提交 `fd4489b`，逐题 IK 验证、采样过滤及配套评估对应提交 `8fcc620`。[中文项目说明](README.md) · [IK 源码提交](https://github.com/1786089174zth-cell/HOPE/commit/8fcc6201ba62d7b877bb8c0bb2efa90538d050c3) · [Release 下载](https://github.com/1786089174zth-cell/HOPE/releases/tag/six-ft48-project-history-20261207)

## 可以核对的规模

[逐文件索引](files.csv)覆盖 **1,965 个来源路径**，按 SHA-256 去重后共 **1,758 份内容、18.27 GB**。本次归档发布 **1,288 项内容，打包前 4.23 GB**，其中三个 checkpoint 合计 **800.82 MB**。537 条路径指向既有公开内容，90 条复用本次归档中的相同内容，50 条仅登记本地路径和哈希。Release 含 26 个数据附件和一份 SHA-256 校验表，实际下载总量为 **2.08 GB**。计量使用十进制。脚本可直接读取 [CSV 原文件](https://raw.githubusercontent.com/1786089174zth-cell/HOPE/six-ft48-project-history-20261207/docs/worklog/six-stroke-project-handoff/files.csv)。

| 归档位置 | 文件数 | 内容 |
|---|---:|---|
| 归档分支原源码路径 | 25 | 相对已公开版本的代码、配置、索引和测试，包括逐题 IK 工具、采样过滤及评估改动 |
| 分支可直接浏览的证据目录 | 125 | 重要逐球表、图、分项奖励、画图/分析脚本、审计报告、测试结果 |
| Release 独立权重附件 | 3 | 初版失败、v2 修复短训、v3 暂停点各一份原始完整 checkpoint，附件名含阶段和哈希前缀 |
| Release 独立视频附件 | 10 | 四/六/七动作来源、模拟机器人回球、正手失败、争议球换手与 IK 等 MP4 |
| Release 独立数据附件 | 4 | 逐题 `per_question.csv.gz` 以及三个 split 的 `*_verified.npz`，可单独下载 |
| Release 分阶段数据包 | 1,121 个成员 | 分成 9 个包，按索引中“Release 数据包成员”的路径收录原始日志、遥测、回放、IK 分片、训练记录及其余复现材料 |

<a id="checkpoints"></a>

## 用哪份 checkpoint 复查哪个问题

| 阶段 | 完整权重下载 | 选择依据 |
|---|---|---|
| E05 · 初版长训 | [final_30315.pt](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E05--final_30315--3415a75d9821.pt) | 35,866 对照诊断中实际加载的六动作失败模型。192 个全新连续来球中仅 13 次触拍，可复查空挥和同侧动作锁错。 |
| E07 · v2 修复短训 | [model_5000.pt](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E07--model_5000--8670b0fb519b.pt) | 来自独立的 5,000 轮运行。同一批 192 个留出球中触拍 77 次，合法落台 1 次，可复查触拍与回球质量的差距。 |
| E09 · v3 长训暂停 | [final_47598.pt](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E09--final_47598--2de2f68e014c.pt) | 正手失败诊断、同球换手和完整 852 球连续留出评估的共同基准。557 球触拍，394 球合法落台，权重产生于新 IK 采样过滤之前。 |

三个文件均按原始 SHA-256 核对，合计 **800,817,145 字节**。已有公开权重中，四动作 35,866 用于基线，**v2** 45,000 用于拍面与教授模型的对照，v2 75,500 用于该版长训最终结果。这三份均有现成下载入口。[35,866 权重与证明](https://github.com/1786089174zth-cell/HOPE/tree/ec94dcece51e5d5baaceaa26afef077b61662047/docs/worklog/evidence/supermimic-4090-a050-s17-35866/checkpoint) · [v2 45,000 权重](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-v2-s17-75500/model_45000.pt) · [v2 75,500 权重](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-v2-s17-75500/model_75500.pt)

索引记录了 **54 份不同的 checkpoint**。16 份已有公开来源，本次新增上述 3 份。另外 35 份训练快照及 6 个额外 ONNX 导出仅登记本地路径与哈希。其余阶段的指标、逐球记录、图片与视频可直接查阅。

## 常用证据入口

| 核对问题 | 直接打开的记录 |
|---|---|
| 初版为什么空挥 | [192 球模型对照](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E06/strike-audit-35866-vs-30315/checkpoint_summary.csv) · [平移球拍的奖励试验](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E06/strike-audit-35866-vs-30315/shifted_teacher_rewards.csv) · [早期 100 球视频](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E05--model_28500_gate3_100--34e591b3c0a0.mp4) |
| 首次修复和后续拍面误差 | [5,000 轮逐阶段统计](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E07/supermimic-runs/mixed-six-ft48-repair-v2-s17-5k/analysis_5000/decision/heldout_progression.csv) · [同站位对照表](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E08/supermimic-runs/mixed-six-ft48-repair-v2-s17-100k-KuRQWF/evaluation/forehand_diagnosis_38000/gate3_by_hand.csv) · [触拍前后拍面图](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-v2-s17-75500/backhand_face_45000.png) |
| 47,598 轮策略 | [完整连续留出逐球表](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E09/supermimic-runs/mixed-six-ft48-v3-s17-100k-6a3nAc/evaluation/offline_ik_sampling_47598/continuous.csv) · [正反手统计](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E09/supermimic-runs/mixed-six-ft48-v3-s17-100k-6a3nAc/evaluation/pause_47598/hand_summary.csv) · [分项奖励图 PDF](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E09/supermimic-runs/mixed-six-ft48-v3-s17-100k-6a3nAc/evaluation/reward_components_18000/reward_components.pdf) |
| 视频 | [机器人接球 MP4](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E09--robot_returns--55a56227c1b2.mp4) · [正手失败 MP4](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E09--forehand_failures--a299bde004ae.mp4) · [同球换手与 IK 视频](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E09--forehand_backhand_ik--611f4cf3ef36.mp4) |
| 每道题有哪些动作通过 IK | [逐题 IK 报告](IK_REPORT.md) · [逐题 CSV.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E10--per_question.csv.gz) · [动作覆盖图](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E10/supermimic-runs/six-stroke-offline-ik-fd4489b/results/coverage.png) · [实际采样核验](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E09/supermimic-runs/mixed-six-ft48-v3-s17-100k-6a3nAc/evaluation/offline_ik_sampling_47598/sampler_check.json) |

## 各阶段的来源和用途

<a id="e01"></a>

### E01 · 四动作 35,866 基线

342 个来源路径。收录基线训练配方、种子、环境数、源码起点、完整权重证明、保存及停止回执、训练指标、TensorBoard 事件、Gate3 固定 100 球与 26 球对照。原始回放涵盖逐球报告、Planner、Runner、MuJoCo 遥测、真实姿态渲染视频和复现脚本。**从 `physical_summary.json` 和对应的发球协议读起**，再查逐球表与“报告 ID 关联/认证结果”的说明。基线的权重、图和部分压缩遥测已有公开归档。[已有基线归档](https://github.com/1786089174zth-cell/HOPE/tree/ec94dcece51e5d5baaceaa26afef077b61662047/docs/worklog/evidence/supermimic-4090-a050-s17-35866)

<a id="e02"></a>

### E02 · 教授原题库、动作来源与覆盖面

48 个来源路径。收录教授原始 `general_questions_v1_g1234_urdf2_home058_split034.npz`（61,542,882 字节），FT48 配置、`ft48_audit.json`、分区计数和覆盖图，六动作模板与已验证教师、动作合约、训练/边界/留出包，以及旧四动作模板。原始题库 SHA-256 是 `1f634507c420042aa447d674c8866d097b872462b0cde4ebdab344a7c0c3dc11`。附 nohope 动作来源、四动作/六动作原版/六动作改版/绿区七动作视频，以及 `HOPE35866-nohope38500-FT48-100.csv`。历史短准备版本的六个动作清单与实际训练的六个动作清单分别标明来源。[教授原始题库](https://github.com/hitchOpen/HOPE/blob/3f1163f7b5db27be8afbfe0a97a685d8c61d5a9d/hope_training/supermimic_hope/assets/general_questions_v1_g1234_urdf2_home058_split034.npz) · [nohope 动作源](https://github.com/1786089174zth-cell/nohope/tree/e5e55fae35caa6072d4d4b7a1842583bf8c08926)

<a id="e03"></a>

### E03 · 从单次目标到连续 Planner

59 个来源路径。已有 Git 内容覆盖这组文件。包括早期现场/USB 处理所得的 `replay.csv`、数据切分和原文件哈希、连续生成器使用的观测与真值约定、`packets.npz`、`lead.csv`、首包及锁手比较、准备时间校准和 35,866 对照。将训练、边界修正、正常留出、晚发留出四种回放分开存放。首包和只给首包的对照使用同一原题号，防止把不同球误作同球改判。[连续回放](../../../research/return_planner/dual_causal) · [现场数据说明](../../../research/return_planner/20261130-spin/README.md)

<a id="e04"></a>

### E04 · 可运行的训练、Planner、Runner 和评分源码

233 个来源路径。归档分支保留完整代码历史，索引列出关键入口与依赖资产的具体版本。包括 `train_mixed_six.sh`、`task.py`、`mixed_six.py`、`causal_stream.py`、`nets.py`、Trainer、`evaluate.py`、`paired_stream.py`、部署 Runner 的 `pp_policy.hpp`、原生 Planner 源码及配置、导出检查、机器人 XML/网格和物理落台评分脚本。按提交可追踪首包、分开锁手和动作、拍面监督及落台奖励的变化。教授后续现场阈值与状态处理另列为上游版本。[本项目训练入口](../../../hope_training/supermimic_hope/train_mixed_six.sh) · [教授现场修复](https://github.com/hitchOpen/HOPE/commit/3f1163f7b5db27be8afbfe0a97a685d8c61d5a9d)

<a id="e05"></a>

### E05 · 六动作初版及 30,315 轮空挥

102 个来源路径。包含初版 `config.json`、`metrics.jsonl`、`train.log`、TensorBoard 原始事件、源码版本、停止回执及 `final_30315.pt`。28,500 的连续 100 球场景、控制器/仿真轨迹和录像也在归档范围内。可从 `rally-100/physical_summary.json` 与同场次的 `pp_*.csv` 核对空挥。需要重新运行 28,500 策略时，可按索引定位本地权重。

<a id="e06"></a>

### E06 · 为什么 35,866 能打，六动作初版却空挥

37 个来源路径。收录 `strike-audit-35866-vs-30315` 的完整报告、原始样本、图和分析脚本。关键文件是 `checkpoint_summary.csv`、`locked_action_summary.csv`、`supervision_by_style.csv`、`shifted_teacher_rewards.csv`、`old_four_stroke_landing_check.csv`。五张诊断图依次覆盖训练、动作监督、真实触拍、奖励位移试验、动作锁定。可从同一击球的原始数据复查“只纠正动作号”和“移动球拍后奖励是否下降”。

<a id="e07"></a>

### E07 · 三项修复与 5,000 轮短训

97 个来源路径。包含修复短训的 `model_5000.pt`、代码和导出验证记录、逐轮日志、留出逐球表、`heldout_progression.csv` 与 `training_5000.png`。早停在 160 轮的工程试跑保留验证记录。500 至 4,500 轮的变化可在训练指标与已保存的分段评估中查阅。触拍后为什么没有合法落台，可以从 `pilot_5000_impacts.csv`、`impact_counterfactual.csv` 和同批 35,866 对照复核。

<a id="e08"></a>

### E08 · v2 长训、教授对照与拍面诊断

447 个来源路径。链接已有的 75,500 Release 和其中的 `training_results.zip`，补充未收录的逐帧原始轨迹及对照脚本。归档 38,000/45,000 的 Gate3 原始结果、0.50/0.58 m 站位、教授单 MLP 对照、早点锁定的重复实验、拍面单独替换和挥拍速度单独替换实验。关键入口为 `gate3_by_hand.csv`、`impact_professor_058.csv`、`impact_six_45000_058.csv`、`impact_six_45000_050.csv`、`teacher_neighborhoods.csv` 和 `forecast_evidence_192.csv`。从 `plot_backhand.py` 可复算 19 个公共触球样本的拍面偏角。[既有权重和诊断附件](https://github.com/1786089174zth-cell/HOPE/releases/tag/six-ft48-v2-s17-75500)

<a id="e09"></a>

### E09 · v3 47,598 暂停点、正手失败与视频

301 个来源路径。权重附件选取 `final_47598.pt`。43,000 至 47,500 的周期权重及预检权重保留本地索引。包含完整指标、总奖励与逐项奖励 CSV/PDF/PNG、18,500 与 47,000 的正手诊断、47,598 的逐球/逐帧接触与拍面数据、争议球换手试验、手型及落台比例。另收录 192 球历史配对、852 道完整连续留出以及固定题抽样的原始输出。

视频重点展示 `robot_returns.mp4`、`forehand_failures.mp4`、`forehand_backhand_ik.mp4`。前两个已核对为 H.264、yuv420p、1152×528，可直接下载 MP4 或查看分支里的预览图。与视频配套的是 `video_examples.csv`、`clips/*.npz`、`ft48_motion.npz`、`heldout_motion.npz` 与渲染脚本，读者可以从视频回到具体题号和姿态。当前评分入口包括 `hand_summary.csv`、`same_ball_summary.csv`、`offline_ik_sampling_47598/continuous.csv` 和 `ft48_sample.json`。

<a id="e10"></a>

### E10 · 全题六动作 IK 验证与下一轮采样资格

299 个来源路径。收录求解器 C++/Python 源码、原始求解分片、补算初值与分片、按题按动作的各阶段状态、独立网格复核、运行配置、摘要和 SHA-256 回执。单独提供 `per_question.csv.gz`、`train_verified.npz`、`heldout_verified.npz`、`professor_unqualified_verified.npz`。图 `coverage.png` 对应 `coverage_bins.npz` 与绘图脚本。暂停后新增的 `ik_eligibility.npz` 和训练入口保留原行号，用于复核 4,723 道零解训练题的过滤。实际采样和回归结果在 E09 的 `sampler_check.json`、`bank_counts.json` 和 `regression_tests.log`。

## 分阶段原始数据包

| 阶段 | 下载 | 压缩后大小 |
|---|---|---:|
| E01 | [E01-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E01-evidence-01.tar.gz) | 231.29 MB |
| E02 | [E02-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E02-evidence-01.tar.gz) | 1.33 MB |
| E05 | [E05-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E05-evidence-01.tar.gz) | 94.67 MB |
| E06 | [E06-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E06-evidence-01.tar.gz) | 2.36 MB |
| E07 | [E07-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E07-evidence-01.tar.gz) | 3.05 MB |
| E08 | [E08-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E08-evidence-01.tar.gz) | 489.22 MB |
| E08 | [E08-evidence-02.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E08-evidence-02.tar.gz) | 253.12 MB |
| E09 | [E09-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E09-evidence-01.tar.gz) | 68.24 MB |
| E10 | [E10-evidence-01.tar.gz](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E10-evidence-01.tar.gz) | 60.96 MB |

每个包内按索引的 `archive_member` 保存路径。完整下载后，在附件目录运行 `sha256sum -c SHA256SUMS.txt` 可检查 26 个文件。[附件校验表](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/SHA256SUMS.txt)

## 怎样使用逐文件索引

| CSV 字段 | 含义 |
|---|---|
| `stage`、`workspace_path` | 上述阶段编号，以及相对工作区 `ppq004-view/` 的原始文件路径。Git 提交和分支名见项目说明。 |
| `local_bytes`、`local_form` | 本地磁盘文件大小和形式。Git LFS 指针通常只有百余字节。 |
| `payload_bytes`、`payload_sha256` | 正文大小与 SHA-256。对 LFS 指针使用其登记的正文大小和 OID，同内容可跨目录匹配。 |
| `disposition` | 标明已有的 Git/LFS/Release 内容、本次归档的源码/证据、Release 单独附件/包内成员、复用的相同内容，或仅本地索引。 |
| `location`、`archive_member` | 公开文件给出 GitHub 浏览或直接下载地址。位于数据包内的文件同时给出精确成员路径。“仅本地索引”的两栏留空，可按 `workspace_path` 和哈希查找原件。 |

本地核对某项时，先按文件名及阶段筛选，区分同名权重所属的运行。再在工作区对正文执行 `sha256sum 路径`。例如，要重查 47,598 的正常连续更新结果，定位 E09 的 `offline_ik_sampling_47598/continuous.csv`，筛选 `mode=delayed`，对 `legal_return` 求和并以全部 852 行为分母。再筛选 `has_verified_ik=1` 得 849 行。两个分母都包括无首包的题。下载后可按索引逐个核对解包成员。

## 原始资料的边界

- 教授固定题保留完整原 NPZ 及原筛选字段。连续题保留可取得的回放、输入构造程序、配置、随机种子和物理真值。历史现场记录保留已发布的逐包数据及 `validation/c3d_hashes.json`。在本次共享工作区内查到的是 10 份 USB C3D 的原文件哈希，原始 C3D 二进制尚缺。
- 本次六动作正式运行可取得 `metrics.jsonl`、TensorBoard 事件、配置和本地训练日志。已在这些运行目录中核查 W&B，尚无可归档的 W&B 运行记录。每个分项的图均可回溯到保存的数值。
- 部分历史逐球表的 `report` 字段和停止回执的 `checkpoint` 字段记录了原机绝对路径。换机器复核时，可用 `files.csv` 的 `workspace_path` 将同一文件定位到解包后的工作区，按正文 SHA-256 确认匹配。
- 工程范围覆盖所列四动作基线、六动作训练、对照仿真及 IK。已安装的第三方依赖、构建缓存、同一权重的硬链接均由版本信息或正文哈希定位。源码分支携带完整 Git 谱系，逐文件清单聚焦复核本项目所需的源码入口和实验证据。
