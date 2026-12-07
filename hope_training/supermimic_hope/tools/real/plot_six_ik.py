"""Plot per-cell offline verification rates using the training split of FT48."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bins", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.bins) as data:
        y, z, count, hits = (data[k] for k in ("y_edges", "z_edges", "count", "hits"))
    font_file = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_file.exists():
        fontManager.addfont(str(font_file))
        plt.rcParams["font.family"] = FontProperties(fname=str(font_file)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7), sharey=True, constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e9edef")
    titles = ["原指定动作通过", "至少一个动作通过", "仅反手有通过解"]
    for ax, title, numerator in zip(axes,titles,hits):
        fraction = np.divide(100*numerator, count, out=np.full(count.shape, np.nan), where=count>=5)
        mesh = ax.pcolormesh(y, z, fraction.T, cmap=cmap, vmin=0, vmax=100, shading="flat")
        ax.axvline(-.275, color="white", lw=1.1, ls="--")
        ax.axvline(-.34, color="white", lw=.8, ls=":")
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("击球点横向位置 y / 米")
    axes[0].set_ylabel("击球点高度 z / 米")
    fig.colorbar(mesh, ax=axes, shrink=.74, label="格内题目比例 / %")
    fig.suptitle(f"FT48 固定训练题的六动作可行性   ·   {count.sum():,} 道\n"
                 "每格 4 cm × 4 cm，灰色为少于 5 道，白色虚线为六动作分界，点线为教授分界", fontsize=14)
    fig.savefig(args.output, dpi=155, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    main()
