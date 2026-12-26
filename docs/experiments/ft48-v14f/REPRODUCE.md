# 怎样核查这一版

[总览](README.md) · [IK](IK.md) · [Planner](PLANNER.md) · [训练和失分](TRAINING.md)

## 1　只有仓库也能核对什么

在新的 Linux 目录执行。完整检出源码，暂不下载历史 Git LFS 大文件。根目录 `README.md` 由原训练包校验，故保留原貌。新读者从 [AGENTS.md](../../../AGENTS.md) 进入。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch feature/ft48-v14f-methods \
  https://github.com/1786089174zth-cell/HOPE.git HOPE-v14f-read
cd HOPE-v14f-read
D=docs/experiments/ft48-v14f
python3 -B "$D/verify.py"
```

[verify.py](verify.py) 仅用 Python 3.9+ 标准库。它验证 573 个包内文件、配方、公开路由、训练记录对应关系、两套 Planner 源码和参数文件、接收器头文件、IK 摘录，并将 [24 组计数](evidence/shards.csv) 汇成 [四条记录](evidence/frozen.json)。不启动训练、仿真或 W&B。默认核对已发布证据，不能凭汇总表重做比赛。

## 2　不加载模型也能做的两个实验

用 Linux、Python 3.11 和带 C++17、OpenMP 的 g++。本次 IK 样例用 MuJoCo 3.5.0 的 Python 包、NumPy、Python 开发头文件、Eigen3（`/usr/include/eigen3`）和 pybind11 头文件。若缺 pybind11 包，脚本也会查找 PyTorch 自带头文件。接口测试还需 PyTorch、PyYAML 和训练代码的 Python 依赖。使用训练环境时可直接执行下列命令，临时编译文件在退出时移除。

```bash
export CUDA_VISIBLE_DEVICES=""
D=docs/experiments/ft48-v14f
python -B "$D/ik_example.py"
python -B "$D/check_contract.py"
```

- [ik_example.py](ik_example.py) 编译实际求解器，载入 A3 模型和两段迈步参考的击球帧，对两个合成目标求 10 关节 IK，再用 FK 独立核对。4 号左迈反手与 8 号右迈正手的拍心误差分别约 0.175、0.238 mm，法向误差 0.062°、0.097°。8 号仍有 0.3103 m/s 的速度残差。[实测输出](evidence/ik_example.txt) 可供比对。只检验几何求解路径，未检查支撑、全身动力学、碰撞和落台。
- [check_contract.py](check_contract.py) 用相同的 8,505 组边界输入检查训练 Python 与部署 C++ 的基础分区和低球例外。另查锁手后跨区、8 号升级条件中的动作码、配置、教师优先级。用 CPU 飞行模型测虚拟落点，五个用例预期输出为 `[4,0,0,0,0]`。这组测试覆盖代表性条件，不能证明所有在线时间序列完全等价。
- [IK 源码摘录清单](evidence/ik_sources.json) 记录线下实验脚本的来源和指纹。[多初值](ik/search.md)、[受限末端](ik/endpoint.md)、[动态修正](ik/dynamic.md) 和 [步态](ik/steps.md) 保存函数原文，依赖原有实验上下文。能直接执行的最小示例是上面的 `ik_example.py`。

## 3　有原始训练机归档时再做全量复核

[FT48_KIT.json](../../../FT48_KIT.json) 是原训练包清单，SHA-256 为 `94ad6502b1a9772e7c65cc05aca563c44b9447bc0202f871017d656bd5ba68f1`。包内 683 项分成仓库可查的 573 项、继承的 2 项 LFS 和 108 项外部资产。另有 18 个外部输入。精确相对路径见 [资产需求表](evidence/bank_requirements.json)，哈希在清单的 `files` 与 `inputs` 字段。部分原始输入有历史 LFS 来源，完整教师库、原始测试题和评测器运行环境另行保留。[60k 与 65k 权重可单独下载](CHECKPOINTS.md)。下文的 `--checkpoint` 复核 65k，检查 60k 请用 `check_weights.py`。

下列变量均指原始归档的目录或文件。`KIT` 含原版清单，`INPUTS` 含 `bank` 和 `teachers`。`MAIN`、`BLIND` 分别含 `stream`、`native-aligned` 两个结果目录，各有 `run.json`、`summary.json` 和 `env-0-results.csv` 至 `env-5-results.csv`。可按实际持有的材料省去某组参数，`--kit-root` 和 `--inputs` 需成对提供。

```bash
python3 -B docs/experiments/ft48-v14f/verify.py \
  --kit-root "$KIT" --inputs "$INPUTS" \
  --checkpoint "$CKPT" --onnx "$ONNX" \
  --main-results "$MAIN" --blind-results "$BLIND"
```

交接时在原机运行了完整校验，逐球检查每组 1–200 号的顺序和有效计划、触拍、合法、完成计数。对同一球有多次触拍时，只计一次触拍成功。`legal` 按评测器记录累加。模型和逐球文件均按字节核对，没有反序列化 checkpoint。脱敏后的配置保留相对路径。实际启动所需的外部目录应由持有者另行提供。

## 4　重跑和比较时要固定什么

**训练**　[train_ft48_v14_legal.py](../../../train_ft48_v14_legal.py) 会逐项检查清单。先在完整归档上用 `--check-only --inputs "$INPUTS" --output "$NEW_PATH"`，输出路径必须未占用。脚本将短测、300 轮、10k 和正式训练分开，正式入口校验 300 轮验收记录及其哈希，保持 `resume=null`。校验前一阶段的文件不会继承它的权重。只阅读仓库无需执行训练入口。修改源码后应另存新版本并生成对应清单，禁止冒用旧签名。

**评测**　使用 W&B `5bj1ergz` 第 65,000 轮，导出 EMA。两套协议分别用 [对应源码和库哈希](evidence/planner_sources.json)，[模型、场景、初始状态、题集和配置指纹](evidence/frozen.json) 一一对应。归档的两个 `native_batch.cpp` 是入口源码，还依赖外部评测引擎、物理库和运行资产。使用已有的同名默认目录不能保证复现本次库。

| 项目 | 应核对 |
|---|---|
| 模型与运行时 | 同一份 `policy.onnx`，SHA-256 为 `240f7d3a54ddf15f4613179061bac0cb223d1980b9cf5ce68180637a4379dbb3`。离线比赛用 MuJoCo 4.0.1，与几何样例版本分开 |
| 评测时钟 | 20 s WAIT 预热，1 kHz 物理、250 Hz 观测、50 Hz 策略、固定 8 ms 传输 |
| 位置参数 | `SUPERGATE_HOME_X=-0.58`，`SUPERGATE_LEFT_HAND=0.847,0.1128` |
| 支持范围 | 两套 `SUPERGATE_FH_BAND=-0.92,-0.275`。Streaming 的 BH 为 `-0.275,0.661`，Native 对齐版为 `-0.27499999999999997,0.64` |
| 球次 | 各 6 个环境、6 个线程，每环境按原序连续 200 球。保留组内身体和策略历史，不能逐球重置。新种子为 `8928601467608`，还须匹配题集指纹 |
| 分数 | `100 × 合法次数 / 全部发球次数`。触拍率、训练虚拟落点、接触后合法率分别报告。原卷 Streaming 91.25、Native 82.67，盲测 92.25、83.83 |
| 范围 | 离线核心仿真，不覆盖外层 Runner、DDS、HAL、现场标定及真机安全验证。成绩只对这份模型和上述条件成立 |

**以后换模型时**　另存版本和种子，保留原记录。先记录模型、动作表、Planner、配置和输入清单指纹，再运行同一协议。汇报变化时同时列出总尝试、触拍、合法、原来成功现在失败和原来失败现在成功的配对数。若只改一项，保留其他条件相同的对照。不要拿单球扰动通过率替代跨球能力。
