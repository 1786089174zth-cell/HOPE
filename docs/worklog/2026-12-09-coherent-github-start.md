# 从个人 GitHub 分支启动新版接收端长训

2026-12-09，分支 `experiment/ft48-coherent-from-zero`。沿用 `33de39c123a569d7bc68796847cc43f927c933a8` 的训练代码和配置（起点 `a755698`）。这次按用户要求发布到个人 HOPE，让训练机直接取得原启动包中的已验证题库。仓库内 Git LFS 文件 `expanded_planner_coherent_s17.tar.gz` 含 158,281 道连续训练题。归档 SHA-256 为 `fb22717a48ab7d86f332bde565d112bb30318d9567ef640073259194e7e39aa9`，大小为 171,310,566 字节。打包后逐文件读回，15 个数组分别与 manifest 的 SHA-256 相同，manifest 与配方锁定的 `f8993c9bdfa36bc52319946bcfee397c632e554dccc34117788e8646e4b1faa4` 相同。

在训练机上进入该分支的独立、干净工作树，激活旧长训所用 Python/CUDA 环境。以下命令在仓库根目录执行。先设置 `RUNS` 为训练输出父目录的绝对路径。已有认证老师缓存时可沿用 `HOPE_VERIFIED_TEACHER_CACHE`，训练入口也支持按固定哈希获取老师。首次预检会读回完整题库。

```bash
set -eu
: "${RUNS:?set RUNS to an absolute training output parent}"
asset=hope_training/whole_body_tracking/assets/mixed_six_ft48/expanded_planner_coherent_s17.tar.gz
physical=hope_training/whole_body_tracking/assets/wide_stroke_v26_urdf2_plane058_20261110/physical_tuple_bank.npz
git lfs pull --include="$asset,$physical" --exclude=""
printf '%s  %s\n' fb22717a48ab7d86f332bde565d112bb30318d9567ef640073259194e7e39aa9 "$asset" | sha256sum -c -
mkdir -p "$RUNS"
data=$(mktemp -d "$RUNS/coherent-s17-data-XXXXXX")
tar -xzf "$asset" -C "$data"
export HOPE_EXPANDED_PLANNER_BANK="$data/bank"
export HOPE_EXPERIMENT_TWO_PACKET=1 HOPE_COHERENT_TWO_PACKET=1
run="$RUNS/ft48-coherent-s17-$(basename "$data")"
entry=hope_training/supermimic_hope/tools/train_coherent_fresh.py
python -u "$entry" "$HOPE_EXPANDED_PLANNER_BANK" "$run" --check-only
python -u "$entry" "$HOPE_EXPANDED_PLANNER_BANK" "$run"
```

在训练机的持久会话中运行。实际使用的 commit、从零启动的计数和开关会写入新输出目录的 `fresh_start.json`。采样检查、六动作配方、留出评估与 W&B 沿用[原启动记录](2026-12-09-ft48-coherent-from-zero.md)。此次发布本身没有启动训练。
