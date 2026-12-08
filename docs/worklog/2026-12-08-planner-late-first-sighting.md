# 连续来球首次出现在己方半台时的识别与回放验证

基线分支 `fix/prepacket-ready-pose` 的提交为 `d75179b103d53d822cf229342f503babe61ffcce`，含已验证的待机奖励修复 `9c7a8dd`。正式修复与四份指令档案提交为 `def9f9e28f896fa4a3dbf6ae0cc043ac21923948`。本次改动限于 Planner、连续来球回放、验证工具和证据。验证使用 CPU 和原主线 EMA，全程优化器更新次数为零。

## 同权重的 852 题配对结果

|seed 17 连续留出|旧回放|新回放|新增|失去|
|---|---:|---:|---:|---:|
|策略实际看到有效首包|581|851|270|0|
|1 ms 网格真实触拍|562|814|253|1|
|合法回球|519|736|217|0|

两侧均从训练类 `FourStrokeTask` 的正常留出加载入口取指令。第 65,205 轮 `actor_ema` 严格加载；48 个 CPU MuJoCo 实例按相同 seed 重置。逐题核对尝试编号、初态、题序、来球、旋转、接触时钟和动作。碰撞使用训练场景、原 1 ms 球拍网格评分和桌心 y = −0.34 m。原 checkpoint 位于 `/home/tianhe/ppq004-view/supermimic-runs/hope-six-expanded-s17-100k-2NCIIb/final_65205.pt`，SHA-256 为 `164d6aebdea6603273d7c18db48a7d3049744163865b3c8c729200e3963d3281`。

原有包的 581 题两侧均触拍 556 次、合法 519 次，逐题相同。原无包的 271 题从触拍 6 次、合法 0 次变为触拍 258 次、合法 217 次。题 832916 失去一次原本未回上台的触拍。题 864802 在两版都没有包；它的 8 帧窗口最强来向斜率为 −0.185 m/s，没有通过原来的 −0.25 m/s 确认条件。两版分别与已归档诊断 A/B 的 852 个动作码、触拍、合法标签全部相符。

**题 945347** 的第一次可见球已在 x = 1.135 m。旧版没有发包。新版从发球起 26.7 ms 确认新来球，83.3 ms 产生首个有效解，120 ms 在策略控制帧上首次可见。Planner 再产生 28 个有效修正，策略在首触前实际采纳 26 次目标变化。锁定码 3 对应 `stand_forehand_video`，789 ms 触拍并合法，评分坐标系落点 (2.521, −0.463) m。

[逐题 CSV](evidence/planner-late-first-sighting/heldout_by_question.csv) · [结果、SHA-256 与题 945347 的逐次时刻](evidence/planner-late-first-sighting/paired_results.json)

## 状态机与实际回放

原来的 `kSeekIncoming` 同时要求 8 帧拟合、连续 2 次来速确认，以及观察窗内有 x ≥ 1.42 m 的样本。正式修改仅让初次寻找来球时的来向确认可以独立启动。正常对方回球仍由 `kWaitOutgoing`、`kWaitOpponentReturn` 及对面位置证据识别。击球点预测、首解有效性、后续更新、侧别和动作锁定都沿用原实现。题库工具直接编译 ROS 节点链接的 `hope_planner_cpp/src/incoming_trajectory.cpp`。

裸相机流的相同时间戳曝光直接忽略，时钟回拨沿用源重置语义。向前断流超过 250 ms 时，已认出的来球若在原位置的下游重现（容差沿用 5 cm），清理方向窗口、拟合和旋转估计，并保留同一次来球及修正编号。独立新回合、明确的观测源切换可以重新开始。ROS 的 `LaptopPlayState` 另有观测中断和“续接同一拍”的判定；其传输代次变化会清理旧拟合和重发队列，现在把“续接同一拍”的结果传给轨迹状态机，从而保留物理来球编号。时钟换代及新拍仍走完整重置。

|归档或采样口径|扫描|指令变化|无有效首包变有包|
|---|---:|---:|---:|
|训练基础档案 train|2,432 条|765|765|
|训练基础档案 train_boundary|1,024 条|414|414|
|已打包的扩充训练题|158,291 题|0|0|
|默认 heldout 档案|896 条|285|285|
|其中实际留出题|852 题|270|270|
|可选 heldout_late 对照档案|896 条|285|285|

基础训练两档案共 3,448 个不同题号，其中 1,177 个题号的原始指令变化。训练类按原来的匹配、IK 和修正池规则加载后，旧可抽的 160,647 题中有 721 题现在收到首包；新回放还让 32 题实际满足修正池条件。新版可抽 160,679 个不同题号，其中 753 个得到此前没有的首包。三种初姿下均锁到相应动作的老师抽样池从 155,595 增至 156,155。普通池、修正池可重叠。留出侧保留所有 852 题。晚包档案是同批留出题的独立时序对照。

从原物理初值、原 RNG、时间戳和题号重建相机样本，两个可执行程序均接收相同的有噪位置。旧输出先与原档案对齐，仅更换发生变化的指令；原来的题号、真值、分区、匹配掩码和 IK 参数保持原值。更新的校验索引为 `mixed_six_ft48/contract.json` 的 `flight_sha256`。v2/v3 的校准材料和现有权重绑定；实际 `flight_archive()` 对本次发布的 NPZ 逐个验哈希，随后重建各初姿的控制周期表。扩充包的完整 512 路随机噪声以 `[17, shard, 1]` 生成，再选包内行。316,071 个源候选提供原始排列的噪声位置，逐题新旧双跑的范围是全部 158,291 个已入库题。其 4,615,188 条原始预测输出逐题相同，继续使用现有 `d5b5a7638e6620192495c411094411bfb2970e880660beddc418da1c4a0acaad` 缓存。

[基础档案逐条扫描](evidence/planner-late-first-sighting/archive_rows.csv) · [正式采样器逐条锁定和配对](evidence/planner-late-first-sighting/train_draws.csv) · [采样池规模](evidence/planner-late-first-sighting/training_pools.json) · [扩充包扫描](evidence/planner-late-first-sighting/expanded_scan.json) · [扩充包分片输出哈希](evidence/planner-late-first-sighting/expanded_shards.csv) · [扩充训练集逐题扫描 CSV.GZ](evidence/planner-late-first-sighting/expanded_rows.csv.gz)

## 同一实例连续运行

可访问的原始记录中未找到能以独立真值逐拍标注完整来回的实拍相机流。补测以同一条 3 kHz 重力弹道仿真为真值，包含台面反弹、两端触拍反向、实际接住和另发新球、300 Hz 相机、1 mm 观测噪声及空场。两个 Planner 各自从头到尾使用同一实例。新来球按物理真值的每次朝机器人击出来计数，可包含同一实体球在不同回合的来球。对第一次启动后的同编号修正单独计数。

|版本|真实来球|正确启动|漏识别|同球额外启动|出球/空场误启动|有效首包覆盖|
|---|---:|---:|---:|---:|---:|---:|
|旧版|24|23|1|0|0|23|
|诊断版，仅移除首球位置条件|24|24|0|4|0|24|
|正式修复|24|24|0|0|0|24|

这 24 次来球用到 8 个实体球，相邻来球起点相隔 1.260–1.390 s。覆盖冷启动首见已过网、机器人出球、对方真实回击、4 次近网遮挡 90 ms 和 4 次遮挡 280 ms，以及 7 次对手接住后 50 ms 换另一颗球发出。诊断版在第 5、11、17、23 次来球的长遮挡后重复启动，恢复前后两次有效曝光相隔 283.3 ms；正式版这四次均只有一个来球编号。正式版另有 376 次同编号目标修正。两套实际 ROS `hope_ball_flight_packetizer` 也在隔离的本机 ROS 域同时接收相同曝光；按发布包的来球编号去除重发，旧版覆盖 23，正式版覆盖 24，两者均无重复物理来球或串到下一拍的修正。ROS 发布层与 native 求解层分别留表，异步传输时序会影响收到的修正包数量。

另用连续双球发球机做了 3 对、共 6 次来球，发球间隔分别为 550、650、780 ms。接球端逐颗接住，期间没有反向出球；前两对的两颗实体球在空中有时间重叠，相机每帧只向 Planner 发布当前跟踪球。两个版本在同一条流上均启动 6/6，重复 0、空场误启 0。两套 ROS 节点也均覆盖 6/6。合计两个独立连续会话，旧版正确 29/30，正式版 30/30。[双球启动计数](evidence/planner-late-first-sighting/double_feed.json) · [双球 ROS 发包](evidence/planner-late-first-sighting/feed_ros_packets.json)

本次仿真覆盖单一被跟踪的球，未覆盖两球同时可见时的身份交换、出球和对方回击全程被遮挡、相机把其他物体识别成球或真实硬件网络抖动。本次连续测试评估 Planner 的认球与修正，击球和换球的真值由仿真产生。策略的实际上台数见前面的 852 题评估。

[连续慢放](evidence/planner-late-first-sighting/rally.mp4) · [物理真值、三版启动及两版 ROS 发包共用时间线](evidence/planner-late-first-sighting/rally_timeline.csv) · [逐拍计数](evidence/planner-late-first-sighting/rally_by_stroke.csv) · [ROS 发布层](evidence/planner-late-first-sighting/ros_packets.json)

## 复现

准备一个带 LFS 训练资产的本分支 checkout、原 EMA 文件和具备项目依赖（含 SciPy）的 CPU Python。下列命令从本分支的仓库根目录运行。`CHECKPOINT` 指向上文文件，`PYTHON` 指向该解释器。各输出目录都独立于训练。构建基线事件追踪程序时使用同一份回放前端，只切换底层 Planner 源码。

```bash
root=$(pwd)
work=$(mktemp -d)
old="$work/baseline"
git worktree add --detach "$old" d75179b103d53d822cf229342f503babe61ffcce
git -C "$old" lfs pull --include='hope_training/whole_body_tracking/assets/wide_stroke_v26_urdf2_plane058_20261110/physical_tuple_bank.npz'
pkg="$root/hope_training/supermimic_hope"
e="$root/docs/worklog/evidence/planner-late-first-sighting"
for side in old new; do
  checkout="$root"
  if [ "$side" = old ]; then checkout="$old"; fi
  p="$checkout/hope_ws/src/hope_planner_cpp"
  units=()
  for unit in batch_physics_estimator spin_estimator trajectory_predictor racket_target_planner incoming_trajectory adaptive_flight_commit post_net_one_shot; do
    units+=("$p/src/$unit.cpp")
  done
  g++ -std=c++20 -O2 -fopenmp -I"$p/include" -I/usr/include/eigen3 \
    "$pkg/tools/real/commit_replay.cpp" "${units[@]}" -lyaml-cpp -o "$work/$side-planner"
done
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nice -n 15 "$PYTHON" "$e/refresh_packets.py" "$old" "$work/old-planner" "$work/new-planner" "$work/regenerated"
nice -n 15 "$PYTHON" "$e/check_expanded_packets.py" "$work/old-planner" "$work/new-planner" \
    "$HOPE_EXPANDED_PLANNER_BANK" "$work/expanded_shards.csv"
nice -n 15 "$PYTHON" "$e/replay_ema.py" "$old" "$CHECKPOINT" "$work/A"
nice -n 15 "$PYTHON" "$e/replay_ema.py" "$root" "$CHECKPOINT" "$work/B"
nice -n 15 "$PYTHON" "$pkg/tools/real/check_rally_reacquisition.py" "$work/old-planner" "$work/new-planner" "$work/rally"
nice -n 15 "$PYTHON" "$pkg/tools/real/check_rally_reacquisition.py" "$work/old-planner" "$work/new-planner" "$work/double-feed" --double-feed
```

在装有 ROS 2 Iron 的验证机上，从两侧源码分别构建 `hope_msgs`、`hope_ball_flight_packetizer`。节点回放使用独立 localhost DDS 域，同一个 300 Hz 相机发布器送入两节点。沿用 `model21800_flight_packetizer.yaml`，为这套训练回放显式设置 `commit_gate_x=2.2`、`adaptive_first_valid=true`、`adaptive_stream_period_s=0.02`、`adaptive_scheduling_x_hit=0.0`。每个节点使用独立的 `debug_csv_path`、`play_state_control_key_path` 和临时本地状态端口。运行 `publish_rally_camera.py "$work/rally/rally_frames.csv" "$work/clock.json"`，按 `last_exposure_unix_ns` 减公共起始时钟与真值对齐；相同 `flight_sequence` 的重发只记一次。未接入实体机器人。涉及本改动的 ROS/C++ 检查共 125 项，通过情况见[验证记录](evidence/planner-late-first-sighting/verification.json)。
