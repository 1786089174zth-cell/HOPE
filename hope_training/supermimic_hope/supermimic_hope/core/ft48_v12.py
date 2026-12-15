"""FT48 V12: public replay curriculum, physical supervision and paired IK."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from .expanded_flights import ExpandedFlights, file_sha
from .mixed_six import ASSETS

GROUPS = ("mid_fast", "high_fast", "low", "ordinary")
# Conditional on Streaming. Sample actual notice bins within each group.
WEIGHTS = (
    (0.10, 0.10, 0.25, 0.55),
    (0.15, 0.15, 0.25, 0.45),
    (0.20, 0.20, 0.25, 0.35),
    (0.18, 0.17, 0.25, 0.40),
)
NOTICE = (0.02, 0.08, 0.15, 0.20, 0.25, 0.30)
EDGES = (0.20, 0.25, 0.30, 0.35, 0.45)
PROFILES = {"center": 0.0, "offset": -0.34}


def group_ids(z, speed):
    return np.where(z < 1, 2, np.where(speed < 4, 3, np.where(z < 1.2, 0, 1)))


def read_part(file, digest, split):
    if file_sha(file) != digest:
        raise ValueError(f"V12 replay hash mismatch: {file}")
    with np.load(file, allow_pickle=False) as src:
        parent = src["parent"]
        hold = (parent * 2654435761 % 2**32) % 5 == 0
        take = hold if split == "heldout" else ~hold
        d = {k: src[k][take] for k in src.files if k not in ("params", "available", "change", "events")}
        params = np.full((len(parent), 6, 17), np.nan, "f4")
        params[src["available"]] = src["params"]
        d["parameters"] = params[take]
        changes = np.unpackbits(src["change"], axis=-1, count=61)
        events = src["events"]
        if not changes[:, :, 0].all() or changes.sum() != len(events) or not np.isfinite(events).all():
            raise ValueError("Invalid V12 control history")
        index = np.cumsum(changes, dtype=np.int32).reshape(changes.shape) - 1
        d["tables"] = events[index[take]]
    return d


class Flights(ExpandedFlights):
    def __init__(self, digest, split, home):
        path = ASSETS / "v12_bank.json"
        if split not in ("train", "heldout") or home not in ("mixed", *PROFILES) or file_sha(path) != digest:
            raise ValueError("Invalid V12 split, HOME profile or replay manifest")
        self.home, self.split = home, split
        meta = json.loads(path.read_text())
        if meta["version"] != 1 or file_sha(ASSETS / "v12_fixed.npz") != meta["fixed"]:
            raise ValueError("Invalid V12 fixed IK file")
        parts = [read_part(ASSETS / k, sha, split) for k, sha in meta["files"].items()]
        d = {k: np.concatenate([p.pop(k) for p in parts]) for k in list(parts[0])}
        n = len(d["row"])
        codes = d["codes"]
        if (
            len(np.unique(d["parent"])) != n
            or not np.array_equal(d["row"], d["parent"])
            or (codes < 0).any()
            or (codes > 5).any()
            or not np.isin(d["center"], np.array([0, -0.34], "f4")).all()
            or not np.array_equal(d["tables"][:, :, 0, 10], codes + 1)
            or not np.isfinite(d["incoming"]).all()
            or not np.isfinite(d["cmd"]).all()
        ):
            raise ValueError("Invalid V12 identity, pose or physical label")
        self.available = np.isfinite(d["parameters"]).all(2)
        if not self.available[np.arange(n)[:, None], codes].all():
            raise ValueError("Missing V12 pose teacher")
        groups = group_ids(d["pos"][:, 2], np.linalg.norm(d["incoming"][:, :3], axis=1))
        if np.bincount(groups, minlength=4).tolist() != meta["splits"][split]["groups"]:
            raise ValueError("V12 coverage differs from the training contract")
        self.data = d

    def append_replays(self, causal, raw, dt):
        # Keep the legacy distribution separate. V12 draws from explicit strata.
        pools, revisions = list(causal.pools), list(causal.revisions)
        start = len(causal.rows)
        super().append_replays(causal, raw, dt)
        causal.pools, causal.revisions = pools, revisions
        self.sampler = Sampler(causal, start, self.data["center"], self.home, self.split)


def repair_fixed(raw, family, pairs, params, lifts):
    with np.load(ASSETS / "v12_fixed.npz", allow_pickle=False) as z:
        idx = np.searchsorted(raw, z["raw"])
        if not np.array_equal(raw[idx], z["raw"]) or not np.array_equal(family[idx], z["family"]):
            raise ValueError("V12 repair row mismatch")
        ok = z["ok"]
        keys = pairs[idx[ok], family[idx[ok]]]
        if not keys.all() or len(np.unique(keys)) != len(keys) or not np.isfinite(z["params"][ok]).all():
            raise ValueError("V12 teacher pair mismatch")
        params[keys] = z["params"][ok]
        lifts[keys] = 0
        # Use physical feedback on unsupported fixed commands without mimicking stale poses.
        return idx[~ok]


class Sampler:
    def __init__(self, causal, start, centers, home, split):
        dev = causal.rows.device
        height = causal.intercept[:, 2].cpu().numpy()
        speed = causal.incoming[:, :3].norm(dim=-1).cpu().numpy()
        g = group_ids(height, speed)
        b = np.searchsorted(EDGES, causal.notice_lead.cpu().numpy(), side="right")
        center = np.full(len(g), -0.34, "f4")
        center[start:] = centers
        self.center = torch.as_tensor(center, device=dev)
        allowed = np.ones(len(g), bool) if home == "mixed" else center == np.float32(PROFILES[home])
        self.group = torch.as_tensor(g, dtype=torch.long, device=dev)
        self.bins = torch.as_tensor(b, dtype=torch.long, device=dev)
        self.new = torch.arange(len(g), device=dev) >= start
        # Split each populated cell between legacy and new launches, giving
        # ordinary and low shots from the older bank an explicit regression share.
        pools, masses = [], []
        for group in range(4):
            weights = []
            for bucket, weight in enumerate(NOTICE):
                mask = allowed & (g == group) & (b == bucket)
                if not mask.any():
                    continue
                chunks = [np.flatnonzero(mask[:start]), start + np.flatnonzero(mask[start:])]
                present = [x for x in chunks if len(x)]
                pools.extend(present)
                weights.extend([weight / len(present)] * len(present))
            if not weights:
                raise ValueError(f"No V12 flights for {GROUPS[group]} in {split}/{home}")
            masses.append(np.asarray(weights) / sum(weights))
        self.indices = torch.as_tensor(np.concatenate(pools), dtype=torch.long, device=dev)
        length = np.asarray(list(map(len, pools)))
        self.count = torch.as_tensor(length, dtype=torch.long, device=dev)
        self.begin = torch.as_tensor(np.cumsum(length) - length, dtype=torch.long, device=dev)

        def cdf(mix):
            weights = np.concatenate([v * w for v, w in zip(masses, mix)])
            return torch.as_tensor(weights.cumsum()[:-1], dtype=torch.float32, device=dev)

        self.stages = [cdf(w) for w in WEIGHTS]
        self.cdf = self.stages[0 if split == "train" else -1].clone()

    def update(self, iteration):
        self.cdf.copy_(self.stages[sum(iteration >= t for t in (10000, 30000, 70000))])

    def draw(self, u, v):
        cell = torch.searchsorted(self.cdf, u, right=True)
        return self.indices[self.begin[cell] + (v * self.count[cell]).long()]


def components(normal, velocity, command):
    unit = F.normalize(command, dim=-1)
    cos = (normal * unit).sum(-1).clamp(-1.0, 1.0)
    # Work in a local tangent basis without atan2 or acos singularities.
    yaw = F.normalize(torch.stack((-unit[:, 1], unit[:, 0], torch.zeros_like(cos)), 1), dim=-1)
    pitch = torch.cross(unit, yaw, dim=-1)
    error = velocity - command
    drive = (error * unit).sum(-1)
    tangent = error - drive[:, None] * unit
    return cos, (normal * pitch).sum(-1), (normal * yaw).sum(-1), drive, tangent.square().sum(-1)


def contact_bonus(normal, surface, command, active, legal):
    cos, pitch, yaw, drive, slip = components(normal, surface, command)
    face = 1 / (1 + 2 * (1 - cos) / 0.18**2)
    axes = (0.5 / (1 + (pitch / 0.14) ** 2) + 0.5 / (1 + (yaw / 0.14) ** 2)) * (0.5 + 0.5 * cos)
    velocity = 0.55 / (1 + (drive / 0.38) ** 2) + 0.45 / (1 + slip / 0.45**2)
    return active * (0.36 * face + 0.24 * axes + 0.30 * velocity + 0.10 * legal.float()), cos


def tracking(normal, velocity, command, remaining):
    cos, pitch, yaw, drive, slip = components(normal, velocity, command)
    face = (0.5 / (1 + (pitch / 0.20) ** 2) + 0.5 / (1 + (yaw / 0.20) ** 2)) * (0.5 + 0.5 * cos)
    speed = 0.6 / (1 + (drive / 0.5) ** 2) + 0.4 / (1 + slip / 0.55**2)
    # Ramp alignment from -100 to -20 ms. Peak drive in the contact window.
    align = ((0.10 - remaining) / 0.08).clamp(0, 1) * ((remaining + 0.04) / 0.02).clamp(0, 1)
    peak = ((0.055 - remaining.abs()) / 0.035).clamp(0, 1)
    return 0.70 * align * face + 0.50 * peak * speed


def errors(normal, surface, command):
    unit = F.normalize(command, dim=-1)

    def angles(n):
        return (torch.atan2(n[:, 2], n[:, :2].norm(dim=-1)), torch.atan2(n[:, 1], n[:, 0]))

    a, b = angles(normal)
    c, d = angles(unit)
    yaw = torch.atan2((b - d).sin(), (b - d).cos())
    diff = surface - command
    return torch.stack(
        (torch.ones_like(a), (a - c).rad2deg(), yaw.abs().rad2deg(), diff.norm(dim=-1), (diff * unit).sum(-1)),
        dim=1,
    )


def record(sampler, totals, ids, stream, history, visible_hit, values, done, outcomes, notice):
    # Complete attempts only. Keep contact metrics missing for invisible or missed shots.
    history.copy_(torch.where((visible_hit & (history[:, 0] == 0))[:, None], values, history))
    members = torch.cat(
        (
            F.one_hot(sampler.group[ids], 4),
            F.one_hot(sampler.bins[ids], 6),
            F.one_hot((sampler.center[ids] == 0).long(), 2),
            F.one_hot(sampler.new[ids].long(), 2),
        ),
        dim=-1,
    )
    stats = torch.cat((outcomes.float(), history, notice[:, None], (notice < 0.3).float()[:, None]), dim=1)
    totals.add_((members * (stream & done)[:, None]).float().T @ stats)


def report(totals, out):
    labels = GROUPS + (
        "lt200",
        "200_250",
        "250_300",
        "300_350",
        "350_450",
        "ge450",
        "offset",
        "center",
        "legacy",
        "generated",
    )
    for name, row in zip(labels, totals.clone()):
        n, hit, legal, count, pitch, yaw, speed, drive, lead, short = row
        key = "v12/" + name + "_"
        out[key + "attempts"] = n
        out[key + "contacts"] = count
        if n > 0:
            out[key + "hit_rate"] = hit / n
            out[key + "legal_rate"] = legal / n
            out[key + "notice_ms"] = 1000 * lead / n
            out[key + "lt300_fraction"] = short / n
        if count > 0:
            out[key + "pitch_bias_deg"] = pitch / count
            out[key + "abs_yaw_deg"] = yaw / count
            out[key + "speed_err_mps"] = speed / count
            out[key + "drive_bias_mps"] = drive / count
    totals.zero_()


def compact(tables):
    """Lossless run-length indexing. Retain every public field at every policy tick."""
    rows, offsets, total = [], [], 0
    # Work by pose so flattening never duplicates the original multi-GB tensor.
    for pose in tables.unbind(0):
        for chunk in pose.split(8192):
            change = torch.ones(chunk.shape[:-1], device=chunk.device, dtype=torch.bool)
            change[:, 1:] = (chunk[:, 1:] != chunk[:, :-1]).any(-1)
            events = chunk[change]
            index = change.flatten().cumsum(0, dtype=torch.int32).view_as(change) + (total - 1)
            if not torch.equal(events[index - total], chunk):
                raise ValueError("V12 replay compression changed a public observation")
            rows.append(events)
            offsets.append(index)
            total += len(events)
    return torch.cat(rows), torch.cat(offsets).reshape(tables.shape[:-1])
