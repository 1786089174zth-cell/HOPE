"""Audit the FT48 commands on the fixed plane; optionally verify the official main release with gh."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six as six


def verify_main():
    def api(path):
        return json.loads(subprocess.check_output(["gh", "api", "repos/hitchopen/HOPE/" + path]))

    commit = api("branches/main")["commit"]["sha"]
    config_path = "hope_training/supermimic_hope/configs/ft48_137000.json"
    import base64

    config = json.loads(base64.b64decode(api(f"contents/{config_path}?ref={commit}")["content"]))
    path = "hope_training/supermimic_hope/" + config["task"]["extra_bank"]
    blob = api(f"contents/{path}?ref={commit}")["sha"]
    local = subprocess.check_output(["git", "hash-object", str(six.FT48)], text=True).strip()
    if path != six.FT48.relative_to(six.ROOT).as_posix() or local != blob:
        raise ValueError("The official FT48 recipe or question bank changed; review the new release")
    return dict(repository="hitchopen/HOPE", branch="main", commit=commit, path=path, git_blob=blob)


def audit():
    with np.load(six.FT48) as bank:
        xyz = bank["target_position_offset"]
        qualified = bank["qualified"]
        legal = bank["source_legal"] & qualified
        plane = np.abs(xyz[:, 0] - 0.58) <= 0.0001
        population = np.flatnonzero(qualified)
        test = (np.arange(len(xyz), dtype="int64") * 2654435761 % 2**32) % 5 == 0
        contract = json.loads((six.ASSETS / "contract.json").read_text())
        styles = six.styles(xyz[:, 1])
        admitted = qualified.copy()
        for key, v in (("position_support", xyz), ("velocity_support", bank["target_velocity"])):
            bounds = np.asarray(contract[key])[styles % 2].reshape(-1, 3, 2)
            admitted &= ((v >= bounds[:, :, 0]) & (v <= bounds[:, :, 1])).all(axis=1)
        yedges, zedges = np.linspace(-1, 0.7, 18), np.linspace(0.8, 1.6, 6)
        counts = [
            np.histogram2d(*xyz[mask, 1:].T, bins=(yedges, zedges))[0].astype(int)
            for mask in (
                qualified & plane,
                legal & plane,
                qualified & plane & ~test,
                qualified & plane & test,
            )
        ]
        cells = [
            [round(v, 2) for v in (yedges[i], yedges[i + 1], zedges[j], zedges[j + 1])]
            + [int(grid[i, j]) for grid in counts]
            for i, j in np.ndindex(counts[0].shape)
        ]
        report = dict(
            bank_sha256=hashlib.sha256(six.FT48.read_bytes()).hexdigest(),
            rows=len(xyz),
            qualified=len(population),
            qualified_and_source_legal=int(legal.sum()),
            ft48_train=int((qualified & ~test).sum()),
            ft48_heldout=int((qualified & test).sum()),
            fixed_plane_qualified=int((qualified & plane).sum()),
            fixed_plane_qualified_legal=int((legal & plane).sum()),
            plane_tolerance_m=0.0001,
            fixed_plane_ranges_m=np.stack(
                (xyz[qualified & plane].min(0), xyz[qualified & plane].max(0)), axis=1
            ).tolist(),
            occupied_cells=int(np.sum(counts[0] > 0)),
            train_occupied_cells=int(np.sum(counts[2] > 0)),
            heldout_occupied_cells=int(np.sum(counts[3] > 0)),
            grid_cells=len(cells),
            qualified_outside_grid_on_plane=int((qualified & plane).sum() - counts[0].sum()),
            qualified_outside_runner_position_or_velocity_bounds=int((qualified & ~admitted).sum()),
        )
    return report, cells


def plot_plane(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    with np.load(six.FT48) as bank:
        xyz = bank["target_position_offset"]
        use = bank["qualified"] & (abs(xyz[:, 0] - 0.58) <= 0.0001)
        # Include both tails beyond the standard 85-cell training audit.
        y = np.linspace(-1, 0.7, 18)
        z = np.r_[0.76, np.linspace(0.8, 1.6, 6), 1.76]
        hist, _, _ = np.histogram2d(xyz[use, 1], xyz[use, 2], bins=(y, z))
    fig, ax = plt.subplots(figsize=(8.4, 4.7), constrained_layout=True)
    ax.set_facecolor("#e7eaed")
    mesh = ax.pcolormesh(
        y,
        z,
        np.ma.masked_equal(hist.T, 0),
        cmap="viridis",
        norm=LogNorm(vmin=1, vmax=hist.max()),
        edgecolors="white",
        linewidth=0.4,
    )
    bar = fig.colorbar(mesh, ax=ax, pad=0.025)
    bar.set_label("Qualified commands per cell")
    ax.set_xlabel("Lateral target from HOME, y (m)   ·   robot right to left")
    ax.set_ylabel("Height, z (m)")
    ax.set_yticks([0.8, 0.96, 1.12, 1.28, 1.44, 1.6, 1.76])
    ax.set_title(
        f"FT48 at the 0.58 m strike plane   |   {int(hist.sum()):,} qualified commands",
        loc="left",
        fontsize=13,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-main", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot", type=Path, help="Write a PNG coverage map")
    args = parser.parse_args()
    report, cells = audit()
    if args.verify_main:
        report["upstream"] = verify_main()
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        (args.output / "ft48_audit.json").write_text(json.dumps(report, indent=2) + "\n")
        with (args.output / "plane_coverage.csv").open("w") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(
                (
                    "y_min_m",
                    "y_max_m",
                    "z_min_m",
                    "z_max_m",
                    "qualified",
                    "qualified_and_source_legal",
                    "train",
                    "heldout",
                )
            )
            writer.writerows(cells)
    if args.plot:
        plot_plane(args.plot)
    print(json.dumps(report, indent=2))
