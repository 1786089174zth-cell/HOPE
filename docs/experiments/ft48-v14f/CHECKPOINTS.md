# FT48 V14-F 的 60k 和 65k checkpoint

[交接总览](README.md) · [GitHub Release](https://github.com/1786089174zth-cell/HOPE/releases/tag/ft48-v14f-s17-60000-65000) · [模型指纹与每组计数](evidence/checkpoints.json) · [CPU 校验程序](check_weights.py)

两份都是从零长训 `FT48-V14-FT166-legal-6144-Fresh-100K-S17` 的原始周期文件，W&B 运行号 `5bj1ergz`。文件名中的数字表示训练 iteration。**比赛取 `actor_ema`**。原始 `actor`、Critic、世界模型、优化器、配置和任务状态也保留在文件里。检查点中保留原始输出目录字段，本机复核不依赖该路径。

| 原始文件 | 字节 | SuperGate 3 v1 原卷 Streaming 触拍 | 合法回球 | 得分 |
|---|---:|---:|---:|---:|
| [model_60000.pt](https://github.com/1786089174zth-cell/HOPE/releases/download/ft48-v14f-s17-60000-65000/model_60000.pt) | 188,420,301 | 1,197/1,200 | 1,095/1,200 | 91.25 |
| [model_65000.pt](https://github.com/1786089174zth-cell/HOPE/releases/download/ft48-v14f-s17-60000-65000/model_65000.pt) | 188,420,301 | 1,197/1,200 | 1,095/1,200 | 91.25 |

同一套题、同一评测库，按组号与组内发球序号对齐。两轮都合法 1,087 球，60k 成功而 65k 失败 8 球，65k 挽回 8 球，两轮都失败 97 球。若要复核已归档的 Native 82.67 或盲测 Streaming 92.25，选 65k。这两项结果未给 60k 赋值。

## 直接下载和校验

在新目录运行。也可用浏览器从上方 Release 下载同名附件。训练权重是 Release 附件，`git clone` 不会自动下载它们。

```bash
gh release download ft48-v14f-s17-60000-65000 -R 1786089174zth-cell/HOPE
sha256sum -c SHA256SUMS
unzip ft48-v14f-code.zip
python3 -B ft48-v14f-code/docs/experiments/ft48-v14f/check_weights.py .
```

只需一个模型时，下载对应的 `.pt`，脚本最后一个参数改为该文件的路径。校验默认仅用标准库读文件，核对长度、SHA-256 和训练包清单。需要实际加载时使用带 NumPy、PyTorch 的 Python。交接时用 Python 3.11、PyTorch 2.7.0 在 CPU 上检查，无需 GPU。

```bash
python -B ft48-v14f-code/docs/experiments/ft48-v14f/check_weights.py . --load
```

`--load` 会先核对哈希，再用 `weights_only=True` 加载，逐项比较训练配置，分别严格加载两套 Actor，并让合成的 10 帧输入通过网络，检查 31 维输出、数值和被动关节。该测试不测击球能力。若使用 Git 源码，在源码根目录执行 `python -B docs/experiments/ft48-v14f/check_weights.py /path/to/weights --load`。

## 如何继续查源码

- [精简源码包](https://github.com/1786089174zth-cell/HOPE/releases/download/ft48-v14f-s17-60000-65000/ft48-v14f-code.zip) 从 Release 标签对应的 Git 提交生成。含训练和部署代码、评测 Planner、配方、技术文档、公开分区表及 IK 样例所需模型和动作。读者可从 `AGENTS.md` 进入。仓库全量校验 `verify.py` 需要完整检出源码和仓库内资产，精简包请先使用 `check_weights.py`。
- [保存和读取](../../../hope_training/supermimic_hope/supermimic_hope/core/trainer.py) · [单 MLP 结构](../../../hope_training/supermimic_hope/supermimic_hope/core/nets.py) · [导出工具](../../../hope_training/supermimic_hope/tools/build_bundle.py)。复现原评测的导出选择 `weights=ema`。导出需要匹配的模板及其 LFS 文件，部署还需配套接收器和 Planner。
- 完整重训另需 [外部资产](REPRODUCE.md)，Release 不分发大型教师库和评测题。阶段 checkpoint 没有保存完整回放缓存和仿真现场，不能保证中断后续训与原连续轨迹相同。
