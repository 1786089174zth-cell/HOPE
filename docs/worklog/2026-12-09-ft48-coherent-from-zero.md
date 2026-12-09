# 从第 0 轮训练带新版接收端的 FT48 腰臂配方

日期 2026-12-09。本地分支 `experiment/ft48-coherent-from-zero`。用户指定的起点为 `experiment/ft48-verified-direct-action@a7556988532490648fc843b902ef4287fa0407a5`，接入接收端代码 `41eab5bfd45b852afc4d7ec30b342739720f3f19`，本次分支从其回放记录提交 `fb7589c4897e5e8d2f05b06c774ebda83b5adcd3` 创建。新配方、启动入口和样本对齐工具在 `68297d4762b11e1f2f808c1989a9bad62b7bea13`。用户选择在另一台机器启动，本地仅生成可转移的离线包。

## 配方与数据

原始参数取自第 58,500 轮归档的 config（来源文件 SHA-256 `20bcadf7841c8cec5d3d09a848a07a98363d94d4edf80656de1b5c5d14c2d59c`）。seed 17，6,144 环境，100,000 轮，500 轮存盘，固定 FT48 与连续来球共用策略。训练读取 JSON 配方并新建 Trainer，检查优化起始迭代、环境步数和 resumed_at 为零。腰部模仿权重 1，启用固定 FT48 有同动作老师时的纯右臂角度和 direct_action。两包确认、成套更新均启用。首包放宽 5 cm、同手校时与首包前举拍配方继承指定的代码。输出路径必须为全新目录。

已用正式 pack 逻辑处理完整种子 17 的 618 个原始 flight/IK 分片。316,071 个候选中，158,285 个满足三种起姿下的配对条件。对齐基线只保留公开 5 cm 缓存原有的 158,281 题及原始顺序，不引入 4 个历史库外题。与该公开缓存相比，4,826 道题的指令表变化、840 道的修正池标记变化。其余每一项数组逐题核验相等，包括父题、来球初态、动作码和 IK 参数。训练机旧 run 的专用缓存 ac610531… 未在本机取得，逐项等价比较的对象为公开缓存 dc3f7807…。启动包使用新版完整 manifest 的固定 SHA-256 `f8993c9bdfa36bc52319946bcfee397c632e554dccc34117788e8646e4b1faa4`。

## 验证和复现

本地运行编号 `coherent-fresh-20261209`。原始产物均在 `D:/CapstoneTraining/validation-runs/coherent-fresh-20261209`。分支仅在本地，训练机从 Git bundle 取代码。正式训练尚未在本机启动；六环境预检的更新次数为零。

1. 开启 `HOPE_EXPERIMENT_TWO_PACKET=1` 和 `HOPE_COHERENT_TWO_PACKET=1`，执行 `python hope_training/supermimic_hope/tools/real/package_six_flights.py RAW_S17 --output DERIVED`。本地通过 run 目录的 `build_parallel.py` 并行预制相同 packing 分片，然后调用同一主程序校验关联的源文件和发布缓存。运行 `python docs/worklog/evidence/coherent-from-zero/keep_training_rows.py OLD_5CM DERIVED/bank KIT/bank` 对齐原题序。
2. 运行 `python hope_training/supermimic_hope/tools/train_coherent_fresh.py KIT/bank NEW_OUTPUT --check-only`。正式加载器已核对全部数组哈希以及每道题三种起姿的标签与老师，回显 resume=null、6144 环境、两个接收开关均为 1。
3. 在训练包下运行 `python tools/real/check_expanded_training.py configs/ft48_coherent_fresh_s17.json KIT/bank sampler.json`。6 个真实 CUDA MuJoCo-Warp 环境、seed 17，600 次混合抽样抽到扩充题 235 次。正常与修正池去重的连续可抽题 160,733，852 道留出题与扩充题零重叠。6 种动作 × 3 种起姿的标签及示范检查通过。[采样器回执](evidence/coherent-from-zero/sampler.json)
4. 解压交付包，在原长训使用的 Linux 环境调用 `bash launch.sh --check-only /path/to/HOPE /path/to/run-parent`。正式运行改用 `--start`。脚本校验 bundle，建立独立工作树，定位校验过的题库与老师，给新 run 分配标识。检查训练机的 fresh_start.json、第一份 model_1.pt 和后续 metrics.jsonl 来确认从零开训。TensorBoard/W&B 同步和留出评估使用训练机原有的外部进程，新建 run ID，令评估和部署进程一并使用两个接收开关。
