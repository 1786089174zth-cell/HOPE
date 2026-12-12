# 2026-12-12 · 用普通正反手校准 FT48 正手时序

个人 HOPE `feature/ft48-professor-timing` 从 V9 的 `fbe399b95736328a14aca55fd8303f6cb78c8b11` 分出。实现提交 `501209be1a43114ee5a88461e220fb0250a4836c`。会话 `ft48-fast-20261212/prof`。[输入、样本分位数、验证记录及产物哈希](2026-12-12-ft48-professor-timing.json)。

## 设计依据

以仓库中 `wide_stroke_v26_urdf2_plane058_20261110` 的普通正手和反手为准。50 Hz，第 60 帧是按最大前向速度选定的击球代理帧。两条源片的起动点分别约 −580 和 −720 ms，末端静止分别为 +980 和 +920 ms。原训练的时间映射将起动提前量分别压到 500 和 600 ms，最早 +500 ms 即可调入下题。这些时间不说明来球一定提前这么久被看到。

3、5 号都是正手，采用 1 号的准备时间映射、腿臂基准和回位尾帧。2 号用于校验前挥与回收时间范围。由 1 号基准向各自原击球角度和速度作平滑修正，5 号另外保留相对 3 号的右侧腿部与骨盆负载。共用腰臂轨迹，接触前后 100 ms 保留原基准帧和 IK 权重。任务以 500 ms 读取已完成时间映射的 3、5 号，避免二次压缩。取消这两招按通知时长换轨迹的分支，无需等待通知满足固定下限。

`core/professor_timing.py` 负责生成，`task.py` 和 `verified_strokes.py` 应用。新配方 `ft48_timing_fresh_s17.json` 连同 `timing_ik.npz` 由启动器、预检和训练包支持。只在显式传入 `--professor-timing` 时选用。普通正反手、4、6 号、Planner、Runner、默认 V8 配方及运行中的训练均未修改。

## 实测时序

固定训练题每动作抽取 256 个不同题号，NumPy seed 17，V9 与 V10 的 3、5 号逐题配对。用完整可见参考加上逐题 IK 和随挥抬肩，按 MuJoCo 正向运动学算拍心，用 20 ms 中心差分估速。时间单位 ms，相对第 60 帧。起拍为拍速首次超过 0.1 m/s，转向取触球前最后一个纵向局部极小值，随挥取触球后首个纵向局部极大值。回到准备区要求拍心距初始位不超过 10 cm 且拍速不超过 0.4 m/s，此后保持。下表均为中位数。

| 参考 | 起拍 | 转入前挥 | 前向速度峰值 | 随挥最前点 | 回到准备区 |
|---|---:|---:|---:|---:|---:|
| 普通正手 | −480 | −160 | −20 | +260 | +820 |
| 普通反手 | −580 | −240 | −20 | +240 | +820 |
| 3 号 V9 | −580 | −260 | −180 | +200 | +1420 |
| 3 号 V10 | −480 | −180 | 0 | +220 | +840 |
| 5 号 V9 | −720 | −260 | −180 | +220 | +1420 |
| 5 号 V10 | −480 | −180 | 0 | +220 | +860 |

V9 比较使用 380 ms 全幅路径。前挥转向和峰值相对参考的 1–2 帧差异仍存在。两版本都不能由参考曲线推断短通知条件下实际执行的完整程度。

## 验证范围

固定训练池与连续来球存档中各起姿可能调用的已有教师取并集。3 号 10,049 对，5 号 75,358 对，含固定题 8,941 和 33,266 对。首轮分别有 5 和 31 对未通过 1 cm 间距检查。保留原求解器，35 对重拟合接触 IK，1 对只改随挥抬肩。继承 V9 已排除的 34 题，V10 没有再删题。校验补丁后 85,407 对通过关节限位及速度、扫掠接触、网格正面触球、飞行合法落台和 10 ms 整拍采样间距复核。最终根节点过渡的线速度与角速度导数修正不改变位姿、关节、权重或整个接触窗，已比对。未覆盖任意切换组合、未见来球或实机接触。

四栏参考视频依次用原始行 255573、86059、98566、43749，分别按各自来球显示，按计划击球帧对齐。重力视频使用相同的后两题做 V9 和 V10 对照。两球实际通知约 380 ms，MuJoCo 自由基座步长 5 ms，逐球离线优化指令与支撑反馈。实际轨迹再作拍面网格触球检测和带旋转的飞行积分，球冲量未回传机器人。演示反馈未加入训练。两球均合法落台且没有仿真关节越界。额外要求拍面偏差低于 15°、躯干倾斜低于 3°、骨盆横移小于 2 cm，且保持到 +3.2 s。触球后分别 754 和 975 ms 回稳，从实测起拍至回稳为 1.10 和 1.32 s。两球约 2.8% 和 2.4% 的采样存在执行器饱和，5 号左脚约 0.42% 的采样载荷小于 1 N。未证明能及时接住下一球。

## 复现

本机目录 `D:/CapstoneTraining/validation-runs/ft48-fast-20261212/prof`。仓库根 PowerShell，环境变量如下。原始输出目录保留，重跑短训需另取新 RunId。Windows 桥接 WSL 的 `linux/solve.py` 调用同版原生验证库，Linux 可直接运行 `python hope_training/supermimic_hope/tools/real/audit_shared_contact.py RECIPE OUTPUT --threads 6`。

~~~powershell
$v="D:/CapstoneTraining/validation-runs"
$z="$v/ft48-fast-20261212"
$j="$v/ft48-reachable-20261212"
$h="hope_training/supermimic_hope"
$r="$h/tools/real"
$d="$h/configs/ft48_timing_fresh_s17.json"
$w="$z/prof"
$py="D:/APP/miniconda/envs/isaaclab/python.exe"
$env:HOPE_SUPERMIMIC_DEPS="D:/CapstoneTraining/supermimic_fork_deps_py311_20261123"
$env:PYTHONPATH="$((Resolve-Path $h).Path);$v/ft48-adaptive-20261211/deps;$env:HOPE_SUPERMIMIC_DEPS;$((Resolve-Path $r).Path)"
$env:HOPE_VERIFIED_TEACHER_CACHE="$v/verified-waist-ab-25000/teachers"
$env:HOPE_EXPANDED_PLANNER_BANK="$j/bank"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:HOPE_EXPERIMENT_TWO_PACKET="1"
$env:HOPE_COHERENT_TWO_PACKET="1"
& $py -X utf8 -u $w/release.py $d $z
& $py -X utf8 $w/summary.py
& $py -X utf8 -m pytest -q $h/tests/test_smooth_forehands.py $h/tests/test_backhand_zone.py $h/tests/test_ft48_github.py $h/tests/test_causal_stream.py $h/tests/test_mixed_six.py $h/tests/test_verified_stroke_teachers.py $h/tests/test_professor_timing.py
& $py -X utf8 train_ft48_v8.py --professor-timing --inputs $j/isolated/ft48-v8-inputs --large --check-only --output $w/check6144
& $py -X utf8 -u train_ft48_v8.py --professor-timing --inputs $j/isolated/ft48-v8-inputs --smoke --output $w/v10-standing-seed17
~~~

本机脚本均以 `& $py -X utf8 -u $w/脚本名.py $d $z` 调用，基线 `pools.py` 使用 V9 配方，`active.py` 与 `repair2.py` 用未加 V10 补丁的开发配方重新拟合。最终 `full.py`、`release.py` 复核。回放依次用 `savesrc.py`、`adapt.py`、`pdscan.py`、`pdemoverify.py`、`pmesh.py`、`pcompare.py`、`pmovie.py`、`four.py`。支撑搜索 seed 17，第 72、168 行用于两例。视频 `FT48-professor-timing.mp4` 和 `FT48-standing-clock-gravity.mp4` 均通过完整解码。

测试 52 项通过、13 项跳过。6,144 环境只预检。独立短训 `v10-standing-seed17` 从零 2,048 环境、seed 17、策略批量 384、世界模型批量 1,024、预热 1 轮，共 8 轮。更新、图回放、存档通过，最后一轮世界模型损失 0.07636、价值损失 0.3191、想象回报每秒 3.794，击球率 0。没有长训、策略胜率对照、SuperGate 成绩或真机验证。
