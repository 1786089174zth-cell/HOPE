# 六动作逐题离线 IK 核验

教授原 FT48 的全部 277,632 道固定题和 4,152 道有击球真值的连续来球，共 281,784 道。每道球均尝试六个动作，合计 1,690,704 个题目与动作组合。
同一颗连续球按原始发球编号核验一次。训练边界档中有 8 颗与主档物理状态相同，晚发首包的留出档与正常留出档共用 852 条物理轨迹。

## 当前训练与评估使用的题目

| 来源 | 题数 | 原指定动作通过 | 仅替代动作通过 | 六种均未通过 |
|---|---:|---:|---:|---:|
| 固定训练题 | 217,528 | 181,845 | 30,988 | 4,695 |
| 连续训练题 | 3,300 | 2,958 | 314 | 28 |
| 固定留出题 | 54,448 | 45,426 | 7,814 | 1,208 |
| 连续留出题 | 852 | 776 | 73 | 3 |
| 合计 | 276,128 | 231,005 | 39,189 | 5,934 |
| 原 FT48 未通过筛选，单独审计 | 5,656 | 1,939 | 2,934 | 783 |

## 教授原标反手、六动作分区改为正手的题

当前使用的题中共有 14,618 道满足这一条件。在本次搜索中，仅反手有通过解 6,969 道，仅正手有通过解 52 道，两侧都有解 7,246 道，尚未找到合格解 351 道。

## 六个动作

| 训练题原指定动作 | 题数 | 原动作通过 | 原动作通过率 | 另有替代解、原动作未通过 |
|---|---:|---:|---:|---:|
| 原地正手 | 31,499 | 12,639 | 40.1% | 18,307 |
| 原地反手 | 26,037 | 21,330 | 81.9% | 3,587 |
| 视频正手 | 22,047 | 14,543 | 66.0% | 7,138 |
| 跨步反手 | 66,349 | 65,246 | 98.3% | 149 |
| 右移重心正手（平滑版） | 34,691 | 33,446 | 96.4% | 649 |
| 左移重心反手 | 40,205 | 37,599 | 93.5% | 1,472 |

## 如何使用这些结果

- [逐题结果](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E10--per_question.csv.gz)包含原题号、训练划分、来源、原手型、六动作分配、各动作验证状态和已验证动作集合。动作编号 0 至 5 依次为原地正手、原地反手、视频正手、跨步反手、右移重心正手（平滑版）、左移重心反手。
- [争议球明细（E10 原始包内的 results/review_examples.csv）](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E10-evidence-01.tar.gz)可直接核对之前讨论的七道题。[训练集击球平面图](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E10/supermimic-runs/six-stroke-offline-ik-fd4489b/results/coverage.png)按位置展示通过比例。
- [动作可替换表](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E10/supermimic-runs/six-stroke-offline-ik-fd4489b/results/stroke_compatibility.csv)按原指定动作列出六种动作各自的通过数。一道题可对应多个动作。
- [训练示范](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E10--train_verified.npz)每个合格的题号和动作组合占一行。字段含原始题号、动作编号、腰部修正、右臂角度与角速度修正、击球时刻余量和实体拍预测落点。关节修正配合当前六个动作片段及训练代码中的时间包络，可还原本次验证的参考动作。
- [留出集示范](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E10--heldout_verified.npz)与[教授原先筛掉的题](https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207/E10--professor_unqualified_verified.npz)独立保存。

## 验证条件

每次固定原题的击球点、期望拍速、来球速度、旋转及相对控制周期的真实击球时刻。在当前参考动作上调整腰部三关节和右臂七关节，并检查关节范围和挥拍速度。

通过解须同时满足训练里的 50 Hz 扫掠接触模型和 MuJoCo 实体拍的首次触球评分。实体拍每 1 ms 检查接触，要求指定拍面且拍边有余量，先碰手臂或拍柄会被排除。回球按 2 ms 步长积分，要求过网且首次下降到台面高度时位于对方台内。另外以 10 ms 间隔复查完整参考挥拍与身体、桌面的间隙至少为 1 cm。动作片段结束后切换到待机指令的瞬间独立于参考挥拍。

对 251,806 个有疑问的组合，又仅用训练集已验证的相近姿态作为初值复算，补得 56,743 个通过解。原版项目评估器分层抽检 427 次，均得到合法回球。两个实现的最大落点差 0.0047 mm。

数值描述给定动作片段下的离线运动学可行性。有限搜索中的失败应保留为待解。真机接球、逐包选动作、实际可用准备时间和闭环成功率需要单独评估。

[数据与校验摘要](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E10/supermimic-runs/six-stroke-offline-ik-fd4489b/results/receipt.json)中记录了覆盖数、版本和结果文件哈希。

## 之前两道争议球的新增解

原地正手在题 132640 上仍未通过。本次跨步反手和右移重心正手（平滑版）都能合法回球。题 223363 同时有原地正手与三种反手的合格解。用原版评估器重放时，这两条新找到的正手参考都由球拍正面触球后落到对方台上。[七道题的逐动作拍面、触拍时刻与落点](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E10/supermimic-runs/six-stroke-offline-ik-fd4489b/results/review_mesh_replay.csv)


[实验原始报告](https://github.com/1786089174zth-cell/HOPE/blob/six-ft48-project-history-20261207/docs/worklog/evidence/six-stroke-history/E10/supermimic-runs/six-stroke-offline-ik-fd4489b/results/summary.md) · [归档目录](UPLOAD_PLAN.md#e10)
