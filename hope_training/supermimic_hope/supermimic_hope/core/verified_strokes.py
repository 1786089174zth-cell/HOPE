"""Certified per-stroke teachers and the public FT48 packet selector."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

from . import mixed_six

RELEASE = "https://github.com/1786089174zth-cell/HOPE/releases/download/six-ft48-project-history-20261207"
DIGESTS = {
    "train": "7286146cb3fb8a61effce0d733a5692d58185be81198e1b04b930359834e6ca1",
    "heldout": "bfffdf6eb74a175b4791d806f6b1a19d06e4355e0531ee068e272b178a3c8a27",
}
TREE = mixed_six.ASSETS / "verified_stroke_tree.npz"


REACHABLE_TREE = mixed_six.ASSETS / "reachable_stroke_tree.npz"
ADAPTIVE_TREE = mixed_six.ASSETS / "adaptive_stroke_tree.npz"


def preferred_zones(x):
    """v6: HOME-relative lateral position, absolute world height, float32 boundaries."""
    y, z = x[:, 0], x[:, 1]
    return ((y >= -.475) & (y < -.075) & (z >= 1.15),
            (y >= -.575) & (y < -.375) & (z < 1.15))


def teacher_file(split):
    """One verified atomic cache entry per split; training never reads held-out teachers."""
    name = f"E10--{split}_verified.npz"
    digest = DIGESTS[split]
    cache = Path(os.environ.get("HOPE_VERIFIED_TEACHER_CACHE", Path.home() / ".cache/hope/verified-strokes"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if path.is_file():
        if mixed_six.sha(path) != digest:
            raise ValueError(f"Invalid certified teacher archive: {path}")
        return path
    with NamedTemporaryFile(dir=cache, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        checksum = hashlib.sha256()
        with urlopen(f"{RELEASE}/{name}", timeout=90) as response, partial.open("wb") as output:
            while block := response.read(1024 * 1024):
                checksum.update(block)
                output.write(block)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def teacher_arrays(split, rows, eligible):
    """Return row/family -> adapter index. Index zero is the explicit no-teacher sentinel."""
    with np.load(teacher_file(split), allow_pickle=False) as data:
        raw, family = data["raw"], data["family"].astype(np.int64)
        i = np.searchsorted(rows, raw)
        if (np.any(i == len(rows)) or not np.array_equal(rows[i], raw)
                or np.any((family < 0) | (family >= 6))):
            raise ValueError("Certified teacher pairs do not belong to this split")
        index = np.zeros((len(rows), 6), dtype=np.int32)
        index[i, family] = np.arange(1, len(i) + 1, dtype=np.int32)
        if np.count_nonzero(index) != len(i) or not np.array_equal(index.any(axis=1), eligible):
            raise ValueError("Certified teacher pairs differ from the question eligibility index")
        params = np.column_stack([data[k] for k in ("waist", "delta_q", "delta_dq")])
        if params.shape != (len(i), 17) or not np.isfinite(params).all():
            raise ValueError("Invalid certified waist/arm corrections")
    return index, np.vstack((np.zeros((1, 17), np.float32), params))


def backhand_zone(values):
    """Validate (y_lo, y_hi, z_min): public HOME y in [y_lo, y_hi] and world z >= z_min force a backhand.

    The replacement backhand is the tree's choice at the y mirrored about y_hi (normally the hand split);
    a forehand there falls back to the stand backhand. Empty means the plain tree.
    """
    zone = tuple(float(v) for v in values)
    if zone and (len(zone) != 3 or not all(np.isfinite(zone)) or not zone[0] < zone[1]):
        raise ValueError("verified_backhand_zone must be (y_lo, y_hi, z_min) with y_lo < y_hi")
    return zone


def add_adaptive_teachers(rows, family, pairs, params, selector_digest, digest):
    """Merge only missing TRAIN pairs matching the recipe's public selector."""
    path = mixed_six.ASSETS / "adaptive_teachers.npz"
    if mixed_six.sha(path) != digest:
        raise ValueError("Adaptive teacher checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        raw, stroke, extra = data["raw"], data["family"], data["params"]
        idx = np.searchsorted(rows, raw)
        if (str(data["selector"]) != selector_digest or len(np.unique(raw)) != len(raw)
                or np.any(idx >= len(rows)) or not np.array_equal(rows[idx], raw)
                or not np.array_equal(family[idx], stroke) or pairs[idx, stroke].any()
                or extra.shape != (len(idx), 17) or not np.isfinite(extra).all()):
            raise ValueError("Adaptive teacher identity or shape mismatch")
        pairs[idx, stroke] = len(params) + np.arange(len(idx))
        return np.concatenate((params, extra))


class StrokeSelector:
    """Preorder tree on public HOME y, world z and requested world vx, vy, vz."""
    def __init__(self, expected_digest, zone=(), *, v11=False):
        self.v11 = v11
        self.adaptive = mixed_six.sha(TREE) != expected_digest
        source = ADAPTIVE_TREE if self.adaptive else TREE
        self.reachable = self.adaptive and mixed_six.sha(source) != expected_digest
        if self.reachable:
            source = REACHABLE_TREE
        if self.adaptive and zone:
            raise ValueError("v6 zones cannot be stacked with v5")
        if not source.exists() or mixed_six.sha(source) != expected_digest:
            raise ValueError("Public stroke selector differs from the checkpoint")
        with np.load(source, allow_pickle=False) as model:
            self.nodes = model["nodes"]
        self.feature = self.nodes[:, 0].astype(np.int32)
        self.cut = self.nodes[:, 1]
        self.right = self.nodes[:, 2].astype(np.int32)
        self.zone = backhand_zone(zone)

    def metadata_nodes(self):
        return ",".join(format(x, ".17g") for x in self.nodes.flat)

    def metadata_zone(self):
        return ",".join(format(x, ".17g") for x in self.zone)

    def predict(self, features, zone=True):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 5 or not np.isfinite(x).all():
            raise ValueError("Expected finite public y, z and three target velocity components")
        family = self._tree(x)
        if getattr(self, "v11", False) and zone:
            from .ft48_v11 import route
            family = route(x, family)
        if self.adaptive and not self.reachable and zone:
            high, low = preferred_zones(x)
            family[high & (family % 2 == 0)] = 1
            family[low & (family % 2 == 1)] = 0
        if zone and self.zone:
            # Float32 throughout, exactly as VerifiedStrokeSelector::code in the Runner.
            lo, hi, z_min = (np.float32(v) for v in self.zone)
            hit = np.flatnonzero((x[:, 0] >= lo) & (x[:, 0] <= hi) & (x[:, 1] >= z_min) & (family % 2 == 0))
            if len(hit):
                mirrored = x[hit].copy()
                mirrored[:, 0] = np.float32(2.0 * self.zone[1]) - mirrored[:, 0]
                backhand = self._tree(mirrored)
                family[hit] = np.where(backhand % 2 == 0, 1, backhand)
        return family

    def _tree(self, x):
        ids = np.arange(len(x))
        node = np.zeros(len(x), dtype=np.int32)
        while len(ids):
            ids = ids[self.feature[node[ids]] >= 0]
            active = node[ids]
            node[ids] = np.where(x[ids, self.feature[active]] <= self.cut[active],
                                 active + 1, self.right[active])
        return self.right[node]

    def packet_routes(self, packets, cfg):
        # Evaluate once per archive. Each radius has a central and two lateral probe commands.
        x = np.column_stack((packets[:, 6] - cfg["home_y"], packets[:, 7] + cfg["table_z"], packets[:, 14:17]))
        smooth = cfg.get("smooth_forehands", False)
        if smooth and not self.adaptive:
            raise ValueError("v7 requires the adaptive tree")
        width = 7 if smooth else 5 if self.adaptive else 3
        result = np.zeros((len(x), len(cfg["radius_m"]), width), dtype=np.int8)
        valid = (packets[:, 13] == 1) & np.isfinite(x).all(axis=1)
        x = x[valid]
        center = self.predict(x)
        vertical, margins = [], []
        if self.adaptive:
            delta = np.array([0, .05, 0, 0, 0])
            vertical = [self.predict(x-delta), self.predict(x+delta)]
        if smooth:
            # Two Schmitt bands evaluated against the actual tree, including its z boundaries.
            for width in (.025, .05):
                probes = []
                for axis in (0, 1):
                    delta = np.eye(5)[axis] * width
                    probes.extend(vertical if axis == 1 and width == .05 else
                                  (self.predict(x-delta), self.predict(x+delta)))
                margins.append(np.all(np.stack(probes) % 2 == center % 2, axis=0))
        for j, radius in enumerate(cfg["radius_m"]):
            offset = np.array([radius, 0, 0, 0, 0])
            probes = [center, self.predict(x-offset), self.predict(x+offset)]
            probes.extend(vertical)
            probes.extend(margins)
            result[valid, j] = np.column_stack(probes)
        return result


def apply_refinement(cfg, raw, family, pairs, params):
    path = mixed_six.ASSETS / "reachable_ik.npz"
    if not cfg.reachable or mixed_six.sha(path) != cfg.refined_ik_sha256:
        raise ValueError("Invalid v8 IK asset")
    with np.load(path, allow_pickle=False) as data:
        rows, stroke, new = data["raw"], data["family"], data["params"]
        idx = np.searchsorted(raw, rows)
        if (str(data["selector"]) != cfg.verified_selector_sha256
                or len(np.unique(rows)) != len(rows) or np.any(idx >= len(raw))
                or not np.array_equal(raw[idx], rows) or not np.array_equal(family[idx], stroke)
                or not pairs[idx, stroke].all() or new.shape != (len(idx), 17) or not np.isfinite(new).all()):
            raise ValueError("Refinement must replace existing certified pairs only")
        params[pairs[idx, stroke]] = new


def apply_shared_ik(cfg, raw, family, pairs, params, limit):
    """Map the V9 supplement onto original fixed rows after bank expansion."""
    path = mixed_six.ASSETS / "shared_ik.npz"
    if (not cfg.shared_forehands or cfg.planner_replay_split != "train"
            or mixed_six.sha(path) != cfg.shared_ik_sha256):
        raise ValueError("Invalid V9 IK asset or split")
    with np.load(path, allow_pickle=False) as data:
        rows, stroke, new = data["raw"], data["family"], data["params"]
        amp, valid = data["amp"], data["valid"]
        idx = np.searchsorted(raw, rows)
        if (str(data["selector"]) != cfg.verified_selector_sha256 or str(data["ik"]) != cfg.refined_ik_sha256
                or rows.ndim != 1 or not np.all(rows[1:] > rows[:-1]) or np.any(idx >= limit)
                or not np.array_equal(raw[idx], rows) or not np.array_equal(family[idx], stroke)
                or not np.isin(stroke, [2, 4]).all() or valid.shape != rows.shape or valid.dtype != bool
                or new.shape != (len(rows), 17) or not np.isfinite(new).all()
                or amp.shape != rows.shape or not np.isin(amp, np.array([0, .12, .24, .36], np.float32)).all()):
            raise ValueError("V9 expects sorted fixed forehand teachers")
        keys = pairs[idx, stroke]
        if (not keys.all() or len(np.unique(keys)) != len(keys)
                or not np.array_equal(params[keys], data["previous"])):
            raise ValueError("V9 base IK mismatch")
        params[keys[valid]] = new[valid]
        lift = np.zeros(len(params), np.float32)
        lift[keys[valid]] = amp[valid]
    return lift, idx[~valid]


def apply_timing_ik(cfg, raw, pairs, params, lifts):
    """Update only the V9 training pairs affected by the standing clock."""
    path = mixed_six.ASSETS / "timing_ik.npz"
    if (cfg.planner_replay_split != "train" or not cfg.professor_timing
            or mixed_six.sha(path) != cfg.timing_ik_sha256):
        raise ValueError("Invalid standing timing supplement or split")
    with np.load(path, allow_pickle=False) as patch:
        rows, family = patch["raw"], patch["family"]
        new, amp = patch["params"], patch["amp"]
        idx = np.searchsorted(raw, rows)
        if (str(patch["parent"]) != cfg.shared_ik_sha256 or not patch["ok"].all()
                or np.any(idx >= len(raw)) or not np.array_equal(raw[idx], rows)
                or family.shape != rows.shape or not np.isin(family, [2, 4]).all()
                or new.shape != (len(rows), 17) or not np.isfinite(new).all()
                or amp.shape != rows.shape or not np.isin(amp, np.array([0., .12, .24, .36], np.float32)).all()):
            raise ValueError("Invalid standing timing pairs")
        keys = pairs[idx, family]
        if (not keys.all() or len(np.unique(keys)) != len(keys)
                or not np.array_equal(params[keys], patch["previous"])
                or not np.array_equal(lifts[keys], patch["old_lift"])):
            raise ValueError("Standing timing requires the matching original IK and lift")
        params[keys], lifts[keys] = new, amp


def short_ready_pairs(cfg, raw, family, pairs, limit, lead):
    path = mixed_six.ASSETS / "reachable_short.npz"
    if not cfg.reachable or mixed_six.sha(path) != cfg.short_ready_sha256:
        raise ValueError("Invalid short ready asset")
    with np.load(path, allow_pickle=False) as data:
        rows, stroke, ticks = data["keys"].T
        idx = np.searchsorted(raw, rows)
        if (str(data["ik"]) != cfg.refined_ik_sha256 or not (ticks == 8).all()
                or np.any(idx >= limit) or not np.array_equal(raw[idx], rows)
                or not np.array_equal(family[idx], stroke) or set(stroke) != {0, 1}
                or not pairs[idx, stroke].all() or (lead[idx] < .16-1e-6).any()):
            raise ValueError("Expected certified fixed forehand/backhand rows at 160 ms")
    return [idx[stroke == f] for f in range(2)]
