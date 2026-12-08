# 扩充六动作连续来球训练题库

2026-12-07 · 分支 `feature/expanded-planner-flight-bank` · RunId `expanded-planner-flight-bank-s17-20261207` · seed 17。以已接入公开动作选择和配对示范的 `a0c4476a9b5f` 为基线。生成和求解代码为 `b1d45c32d710`，训练读取与预检为 `072da5ec6b6a`，题库数据提交为 `c0e04c07f53e`，单球协议与发布复检为 `c939131e8092`。

## 结果

| 同一批数据的筛选步骤 | 独立来球数 |
| --- | ---: |
| 训练侧具备物理发球初态，按父题隔离留出 | 316,071 |
| 击球点可还原、误差在 3 厘米内且球心高于台面至少 2 厘米 | 294,575 |
| 整球越网、己方台面反弹一次，并满足上述条件 | 188,581 |
| 目标拍速经原生物理解算通过 | 188,581 |
| 触球前收到有效的 Planner 指令 | 181,861 |
| 至少一个动作通过 IK 和两套触球回放 | 180,578 |
| 剔除已有题号后的有解来球 | 178,821 |
| 三种准备姿态均有公开动作锁定及其对应示范，最终新增 | **158,291** |

最终新增题源自 **64,438** 个物理父题。4 条在至少一种准备姿态下没有及时锁定，20,526 条至少有一种姿态会锁到缺示范的动作，均保留在本地离线审计中。新增题有 158,279 条在触球前得到至少两条原生指令。按三种准备姿态统计，训练可观察时间窗内实际出现目标更新的题数为 158,262, 158,262, 158,266。

| 动作 | 所有受检来球中该动作有解 | 新题中该动作有解 | 新题在首种准备姿态锁定该动作 |
| --- | ---: | ---: | ---: |
| 原地正手 | 68,538 | 59,281 | 15,701 |
| 原地反手 | 149,028 | 128,936 | 26,100 |
| 视频正手 | 43,747 | 40,729 | 4,847 |
| 跨步反手 | 146,045 | 125,249 | 41,810 |
| 右移重心正手 | 44,979 | 44,500 | 41,562 |
| 左移重心反手 | 130,425 | 111,903 | 28,271 |

同一来球可有多个合格动作。共检验 1,091,166 个题目与动作组合，通过 582,762 个。最终新增题全部保存逐动作腰部和持拍臂修正。原生 Planner 只接收带噪相机观测。离线真值用于筛选、IK 与评分，在线锁定沿用已有公开选择器。

## 使用与验证

在本分支取回 `hope_training/whole_body_tracking/assets/mixed_six_ft48/expanded_planner_train_s17.tar.xz` 的 Git LFS 内容，解压后将 `HOPE_EXPANDED_PLANNER_BANK` 指向其中的 `bank` 目录。训练入口沿用 `hope_training/supermimic_hope/train_mixed_six.sh`，启用扩库的参数为 `task.expanded_planner_sha256=d5b5a7638e6620192495c411094411bfb2970e880660beddc418da1c4a0acaad`。本地已解压目录为 `D:/CapstoneTraining/validation-runs/expanded-planner-flight-bank-s17-20261207/bank`。传输包 133,369,856 字节，SHA-256 为 `805da42abb123859698135785cbb721bb221261b062bda4cf1f3b76e6321c8d2`。

按公开包时序从 3 种准备姿态锁定动作后检查对应老师。6 个 GPU 环境、seed 17、零更新的训练入口预检逐条核对可抽题号和所有腰臂示范参数，六种动作在三种姿态共 18 个触球帧实例通过公开动作码、参考轨迹和模仿奖励检查。600 次按原配方混合抽题中，237 次抽到新增题。启用扩库后，常规与边界修正训练池合并去重后有 **160,647** 道连续来球，启用前为 2,356 道。历史约 3,300 是较宽的原始连续训练题口径。原有 852 球留出集保持完整。

从第一批随机来球的每种动作选 12 条合格示范，用独立的 Python 网格回放器重算，72/72 条合法落台，最大落点差 4.06 微米。另抽 17 条与归档原生 Planner 核对，包数与有效性一致，数值最大绝对差 2.34e-12。最终代码的单球与批量接口在另外 48 条来球、983 个包上逐项一致。两项原有动作选择与示范配对回归通过。本次没有策略训练、闭环成功率评估或真机试验。

在检出的仓库根目录，可以这样取回并校验已生成的题库。下列命令只处理数据。

```sh
asset=hope_training/whole_body_tracking/assets/mixed_six_ft48/expanded_planner_train_s17.tar.xz
git lfs pull --include="$asset" origin
echo "805da42abb123859698135785cbb721bb221261b062bda4cf1f3b76e6321c8d2  $asset" | sha256sum -c -
mkdir -p "$HOME/.cache/hope/planner-flights-s17"
tar -xJf "$asset" -C "$HOME/.cache/hope/planner-flights-s17"
export HOPE_EXPANDED_PLANNER_BANK="$HOME/.cache/hope/planner-flights-s17/bank"
```

## 复现

发球初态取自 `wide_stroke_v26_urdf2_plane058_20261110/physical_tuple_bank.npz`，完整性按物理父题分区及逐条发球状态核对。仿真 900 Hz，相机 300 Hz、1 毫米噪声，指令按 30 毫秒传输和 5 毫秒求解延迟送到 50 Hz 控制时钟。生成分块为 512，末块保留余数。六动作使用训练侧 E10 示范初始化，每个通过组合都经历关节限位、扫掠首次合法回球、拍面网格首次合法回球及 1 厘米间隙检查。先运行生成、求解和打包，再运行训练入口检查。下面的 `RUN`、`REPLAY` 分别指运行目录与原生 Planner 可执行文件，`CFG` 指随附的 v3 配置。

```sh
python tools/real/expand_six_flights.py --binary "$REPLAY" --output "$RUN/flights" --chunk 512 --seed 17
python tools/real/expand_six_ik.py --flights "$RUN/flights" --output "$RUN/ik" --config "$CFG" --threads 12 --grade-batch 384
python tools/real/package_six_flights.py "$RUN"
python tools/real/check_expanded_training.py "$CFG" "$RUN/bank" "$RUN/training.json"
```

现场以 WSL Ubuntu 运行原生 Planner，使用 Windows CUDA、PyTorch 与 MuJoCo 执行 IK，Windows 求解命令额外传入 `--native-dir .` 指向本次编译的 `six_ik_native.pyd`。本地 RunId 目录保留构建命令、分块回放、六动作逐题判定、打包输入、独立检查和日志。输入、配置、生成二进制与交付数组的哈希见[运行回执](evidence/expanded-planner-flight-bank-s17/run.json)、[训练题库清单](evidence/expanded-planner-flight-bank-s17/manifest.json)和[时钟配置](evidence/expanded-planner-flight-bank-s17/v3_config.json)。
