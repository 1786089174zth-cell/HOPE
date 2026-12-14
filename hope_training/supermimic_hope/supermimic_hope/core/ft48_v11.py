"""FT48 V11 parameters shared by archive replay, the trainer and ONNX export."""
import hashlib

import numpy as np
import torch

from . import mixed_six

# Velocity cells in the narrow right-low strip. Use searchsorted on explicit
# float32 edges in training and on the wire; never consult a future ball.
EDGES = [[-.575, -.500, -.425], [.79, .87, .95], [.5, 1.1, 1.7, 2.3, 2.9],
         [-.40, 0., .40, .80, 1.20], [-.5, 0., .5, 1., 1.5, 2.]]

def low_cells(x):
    code = np.zeros(len(x), dtype=np.int32)
    for col, cuts in zip(x.T, EDGES):
        code = code * (1 + len(cuts)) + np.searchsorted(np.asarray(cuts, 'f4'), col, side="right")
    return code

# Fitted on training only: >=12 original 1/3 teachers and zero missing
# stand-backhand teachers per cell. Keep the tree outside this support.
LOW = (1317, 1362, 1366, 1369, 1410, 1569, 1577, 1614, 1615, 1654, 1664,
       2326, 2368, 2370, 2371, 2411, 2585, 2613, 2621, 2622, 2623, 2672)


def route(x, family):
    switch = np.isin(family, (0, 2)) & np.isin(low_cells(x), LOW)
    return np.where(switch, 1, family)


def receiver(cfg):
    """Provisional deadlines in seconds, before the receiver's 40 ms reserve.

    Use the same lead for 3 and 5. Allow two extra ticks coming out of
    a backhand. These are deadlines, not minimum accepted notice times.
    """
    cfg["v11"] = True
    for f in (2, 4):
        cfg["style_lock_lead_s"][f] = .38
        for pose, (hand, style) in enumerate(zip(cfg["pose_lock_lead_s"], cfg["style_switch_lead_s"])):
            hand[f] = .42 if pose == 2 else .38
            style[f] = .38 if pose == 2 else .34
    return cfg


def asset(name, expected):
    path = mixed_six.ASSETS / ("v11_" + name + ".npz")
    if mixed_six.sha(path) != expected:
        raise ValueError(f"V11 {name} checksum mismatch")
    return np.load(path, allow_pickle=False)


def apply_packets(data, digest, delta):
    """Restore exact arrays from full three-pose replay, without a second 1.5 GB download."""
    with asset("packets", delta) as d:
        take = d["take"]
        if str(d["base"]) != digest or take.min() < -1 or take.max() >= len(data["row"]):
            raise ValueError("V11 replay requires the matching V8 input archive")
        for k, src in data.items():
            dst = np.ascontiguousarray(src[take])
            dst.reshape(-1)[d[k + "_index"]] = d[k]
            if hashlib.sha256(memoryview(dst).cast("B")).hexdigest() != str(d[k + "_sha"]):
                raise ValueError(f"V11 replay differs from packet reconstruction: {k}")
            data[k] = dst


def fixed_targets(cfg, raw, bank, n, selector, eligible, pairs):
    """Only the training split gets corrected commands. Preserve historical scoring."""
    features = np.column_stack((bank["target_position_offset"][:n, 1:], bank["target_velocity"][:n]))
    family = selector.predict(features).astype(np.int64)
    trust = np.ones(len(raw), np.float32)
    original = np.ones(len(raw), dtype=bool)
    if cfg.planner_replay_split == "train":
        with asset("targets", cfg.v11_targets) as d:
            ix = np.searchsorted(raw[:n], d["raw"])
            if (str(d["source"]) != mixed_six.FT48_SHA or str(d["selector"]) != cfg.verified_selector_sha256
                    or np.any(ix >= n) or not np.array_equal(raw[ix], d["raw"])
                    or not np.array_equal(family[ix], d["family"]) or not eligible[ix].all()
                    or not np.array_equal(features[ix, 2:], d["old"])):
                raise ValueError("V11 target row or original command mismatch")
            features[ix, 2:] = d["velocity"]
            if (not np.array_equal(selector.predict(features[ix]), family[ix])
                    or not pairs[np.arange(n), family][eligible[:n]].all()):
                raise ValueError("V11 correction changed a stroke or lost a V10 teacher")
            bank["target_velocity"][ix] = d["velocity"]
            trust[ix[d["skip"]]] = 0.
            # The special 160 ms certificate is tied to the exact original
            # command. Even small repairs need a separate short-stroke test.
            original[ix] = False
    return family, trust, original


def contact_bonus(normal, surface, command, active, legal):
    """First physical crossing, not the end of the enclosing 20 ms tick."""
    unit = torch.nn.functional.normalize(command, dim=-1)
    cos = (normal * unit).sum(-1).clamp(-1., 1.)
    # Chordal error avoids acos gradients at perfect agreement. A broad tail
    # retains a slope beyond 20 degrees, even for very inaccurate early swings.
    face = 1. / (1. + 2 * (1 - cos) / .18**2)
    drive = 1. / (1. + (surface - command).square().sum(-1) / .50**2)
    value = active * (.35 + .65 * legal.float()) * face * (.65 + .35 * drive)
    return value, cos


def completed_angles(cache, cos, visible_hit, done):
    """Book the first visible hit only when the same shot enters physical attempts."""
    deg = cos.acos().rad2deg()
    cache.copy_(torch.where(visible_hit, deg, cache))
    active = (cache >= 0.) & done
    return torch.stack((active, torch.where(active, cache, 0.), active & (cache <= 10.),
                        active & (cache > 20.))).sum(1)


def curriculum(iteration):
    # Fixed questions only. Natural short notices retain their own clock.
    delayed = 0. if iteration < 10000 else .10 if iteration < 30000 else .20
    progress = min(1., max(0., (iteration - 10000) / 20000))
    return delayed, .02 * progress, .25 * progress


def delayed_lead(lead, family, draw, probability, amount):
    # Never delay more than three ticks; the fast backhands support shorter cues.
    floor = torch.where((family == 1) | (family == 5), .24, .32)
    shortened = torch.maximum(lead - .02 * amount, floor)
    return torch.where(draw < probability, torch.minimum(lead, shortened), lead)
