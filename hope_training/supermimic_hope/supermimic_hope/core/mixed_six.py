"""Six stroke references, routed from the public lateral target in fixed HOME coordinates."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
ASSETS = ROOT / "hope_training/whole_body_tracking/assets/mixed_six_ft48"
BASE = ASSETS.parent / "wide_stroke_v26_urdf2_plane058_20261110"
FT48 = ROOT / "hope_training/supermimic_hope/assets/general_questions_v1_g1234_urdf2_home058_split034.npz"
ARCHIVES = ASSETS / "flights"
FT48_SHA = "1f634507c420042aa447d674c8866d097b872462b0cde4ebdab344a7c0c3dc11"
NAMES = (
    "stand_forehand",
    "stand_backhand",
    "stand_forehand_video",
    "step_backhand",
    "stand_forehand_right_load_smooth",
    "stand_backhand_left_load",
)
# Ordered from the robot's right to left. The third cut is the existing HOPE hand boundary.
CUTS = (-0.58, -0.44, -0.275, -0.12, 0.10)
LANES = (4, 2, 0, 1, 5, 3)


def side_preparation(clips, hold, per_stroke=False):
    """Partial public backswings with the feet and base at ready."""
    from .task import RIGHT_ARM
    import torch

    count = len(clips) if per_stroke else 2
    ref = hold.expand(count, clips.shape[1], -1).clone()
    # Frame 45 is 300 ms before impact. A provisional stroke can prepare but cannot
    # demand the forward swing or the committed step, even if no more packets arrive.
    frames = torch.arange(clips.shape[1], device=clips.device).clamp_max(45)
    joints = [2, 5, 8, *RIGHT_ARM]
    for i in range(count):
        clip = clips[i] if per_stroke else clips[i::2].mean(0)
        source = clip[frames]
        ref[i, :, [13 + j for j in joints]] = source[:, [13 + j for j in joints]]
        ref[i, :45, [44 + j for j in joints]] = source[:45, [44 + j for j in joints]]
    return ref


def styles(y):
    return np.take(LANES, np.searchsorted(CUTS, y, side="left"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_digest(raw):
    return hashlib.sha256(np.asarray(raw, dtype="<i8").tobytes()).hexdigest()


def ik_eligibility(split, raw, expected_sha256=""):
    """Read the offline IK result in exactly the order of this complete split."""
    path = ASSETS / "ik_eligibility.npz"
    digest = sha(path)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Six-stroke IK eligibility differs from the training recipe")
    with np.load(path) as index:
        if (index["contract_sha256"].item() != sha(ASSETS / "contract_v3.json")
                or index["motion_sha256"].item() != sha(ASSETS / "manifest.json")
                or index[split + "_rows_sha256"].item() != row_digest(raw)):
            raise ValueError(f"Six-stroke IK audit does not match the {split} bank")
        verified = index[split]
    if verified.dtype != np.bool_ or verified.shape != raw.shape:
        raise ValueError(f"Invalid six-stroke IK eligibility for {split}")
    return verified, digest


def legal_return_summary(attempts, legal_returns):
    attempts, legal_returns = int(attempts), int(legal_returns)
    return dict(attempts=attempts, legal_returns=legal_returns,
                legal_return_rate=legal_returns / attempts if attempts else None)


def flight_archive(name):
    contract = json.loads((ASSETS / "contract.json").read_text())
    path = ARCHIVES / name / "packets.npz"
    if sha(path) != contract["flight_sha256"][name]:
        raise ValueError(f"Six-stroke flight archive differs from training contract: {name}")
    return np.load(path)


def load_bank(split, revised=False, early_prepare=False):
    """Keep source row IDs and the unmodified public FT48 tuple. Replay IDs occupy a separate namespace."""
    if early_prepare and not revised:
        raise ValueError("Provisional strokes require the revised six-stroke teacher bank")
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    if sha(FT48) != FT48_SHA or sha(ASSETS / "teachers.npz") != manifest["teachers_sha256"]:
        raise ValueError("FT48 source or six-stroke reference pair file differs from the manifest")
    with np.load(FT48) as src:
        offset = len(src["qualified"])
        ids = np.flatnonzero(src["qualified"])
        is_test = (ids * 2654435761 % 2**32) % 5 == 0
        prof = ids[is_test if split == "heldout" else ~is_test]
        pos, vel, vin, spin, lead = (
            src[k][prof]
            for k in (
                "target_position_offset",
                "target_velocity",
                "incoming_velocity",
                "incoming_spin",
                "time_to_strike",
            )
        )
    # Absolute native forecasts are reused unchanged. Only the reference for the live ball is reassigned.
    groups = ["heldout"] if split == "heldout" else ["train", "train_boundary"]
    origin = {}
    for name in groups:
        with flight_archive(name) as bank:
            mask = bank["match"]
            for row, truth, incoming, target in zip(*(bank[k][mask] for k in ("rows","truth","incoming","target_velocity"))):
                origin[int(row)] = ([0.58, truth[2] + 0.4225, truth[3] + 0.76], incoming, truth[0], target)
    orig = np.array(sorted(origin))
    points = np.array([origin[i][0] for i in orig], np.float32)
    states = np.array([origin[i][1] for i in orig])
    replay_vel = np.asarray([origin[i][3] for i in orig], dtype=np.float32)
    raw = np.r_[prof, offset + orig]
    public = np.concatenate((pos, points))
    family = styles(public[:, 1])
    bank = dict(
        target_position_offset=public,
        target_velocity=np.concatenate((vel, replay_vel)),
        incoming_velocity=np.concatenate((vin, states[:, :3])),
        incoming_spin=np.concatenate((spin, states[:, 3:])),
        time_to_strike=np.r_[lead, [origin[i][2] for i in orig]].astype("f4"),
    )
    shape = (len(raw), 7)
    adapter = dict(
        family=family,
        qualified=np.ones(len(raw), bool),
        delta_q=np.zeros(shape, "f4"),
        delta_dq=np.zeros(shape, "f4"),
    )
    reference = np.zeros(len(raw), bool)
    with np.load(ASSETS / "teachers.npz") as t:
        use = np.isin(t["raw"], raw)
        ix = np.searchsorted(raw, t["raw"][use])
        if not np.array_equal(family[ix], t["family"][use]):
            raise ValueError("Reference belongs to another stroke")
        adapter["delta_q"][ix], adapter["delta_dq"][ix] = t["delta_q"][use], t["delta_dq"][use]
        reference[ix] = True
    if revised:
        extra = ASSETS / "stream_teachers_v2.npz"
        contract = json.loads((ASSETS / "contract_v2.json").read_text())
        if sha(extra) != contract["stream_teacher_sha256"]:
            raise ValueError("Continuous-flight teacher set differs from the calibrated recipe")
        adapter["waist"] = np.zeros((len(raw), 3), np.float32)
        with np.load(extra) as t:
            use = np.isin(t["raw"], raw)
            ix = np.searchsorted(raw, t["raw"][use])
            if not np.array_equal(family[ix], t["family"][use]) or np.any(ix < len(prof)):
                raise ValueError("Native teacher has the wrong flight or stroke")
            for key in ("delta_q", "delta_dq", "waist"):
                adapter[key][ix] = t[key][use]
            reference[ix] = True
        checks = ASSETS / "teacher_checks_v2.npz"
        if sha(checks) != contract["teacher_checks_sha256"]:
            raise ValueError("Six-stroke physical teacher checks differ from the calibrated recipe")
        with np.load(checks) as t:
            passed = t["mesh_legal"] & t["swept_legal"]
            reference &= np.isin(raw, t["raw"][passed])
    if early_prepare and split == "train":
        extra = ASSETS / "high_forehand_teachers_v3.npz"
        contract = json.loads((ASSETS / "contract_v3.json").read_text())
        if sha(extra) != contract["high_forehand_teachers_sha256"]:
            raise ValueError("High forehand demonstrations differ from the v3 contract")
        with np.load(extra) as t:
            ix = np.searchsorted(raw, t["raw"])
            if (np.any(ix >= len(raw)) or not np.array_equal(raw[ix], t["raw"])
                    or not np.array_equal(family[ix], t["family"])
                    or not (t["mesh_legal"] & t["swept_legal"]).all()):
                raise ValueError("Each high forehand demonstration must match a certified training row")
            for key in ("delta_q", "delta_dq", "waist"):
                adapter[key][ix] = t[key]
            reference[ix] = True
    return bank, adapter, raw, reference, len(prof), offset


def use_smooth_forehand(lead, family):
    """Zero-based stroke ids. Only use the paired PD-tested first-notice windows."""
    return (lead >= .36-1e-6) & (((family == 2) & (lead <= .64+1e-6))
                               | ((family == 4) & (lead <= .70+1e-6)))


# Each blend is constant throughout a shot. Check all four with the IK verifier.
SHARED_FOREHAND_BLENDS = ((.38, 1.), (.40, .65), (.42, .45), (.44, .25))


def shared_forehand_weight(lead, family):
    """First visible notice in seconds, never the evolving time to strike."""
    import torch

    weight = torch.zeros_like(lead)
    for end, amount in reversed(SHARED_FOREHAND_BLENDS):
        weight = torch.where(lead <= end + 1e-6, amount, weight)
    enabled = ((family == 2) | (family == 4)) & (lead >= .36 - 1e-6)
    return torch.where(enabled, weight, 0.)


def recovery_profile(t):
    """C2 shoulder lift for low balls. Starts after the certified impact stencil."""
    import torch

    def ramp(start, span):
        u = ((t-start)/span).clamp(0., 1.)
        return u**3*(10.+u*(-15.+6.*u)), 30.*u.square()*(1.-u).square()/span

    up, du = ramp(.10, .18)
    down, dd = ramp(.46, .42)
    return torch.where(t > .10, up-down, 0.), torch.where(t > .10, du-dd, 0.)


def recover_forehands(t, family, lift, angle, velocity, rest):
    """Return swing angles and their derivatives, keeping other families intact."""
    import torch

    up, speed = recovery_profile(t)
    enabled = (family == 2) | (family == 4)
    lift = torch.where(enabled, lift, 0.)
    angle = angle.clone()
    velocity = velocity.clone()
    # [waist yaw, roll, pitch, right shoulder pitch, ...]
    angle[:, 3] -= lift*up
    velocity[:, 3] -= lift*speed
    u = ((t-1.)/.56).clamp(0., 1.)[:, None]
    w = u**3*(10.+u*(-15.+6.*u))
    dw = 30.*u.square()*(1.-u).square()/.56
    enabled = enabled[:, None]
    return (torch.where(enabled, torch.lerp(angle, rest, w), angle),
            torch.where(enabled, (1.-w)*velocity + dw*(rest-angle), velocity))


def shared_forehands(original, hold):
    """Same nominal waist/arm swing for 3 and 5; keep their different leg loads.

    Per-ball IK is applied afterwards. Both lobes have zero displacement, speed
    and acceleration at their endpoints. Rejoin the original pose and rates at
    -100 ms so the IK contact stencil, follow-through and recovery are intact.
    """
    import torch
    from .task import RIGHT_ARM

    clips = original.clone()
    swing = (2, 5, 8, *RIGHT_ARM)
    _shape_joints(clips, hold, swing, 31, 55)
    # Seed-17 paired PD fit. Radians in waist yaw/roll/pitch, RIGHT_ARM order.
    pulses = (
        (31, (-.36851, .00046, .00007, .14264, -.08050, .01269, .08704, -.00140, .01385, .05176)),
        (41, (-.02336, .02325, .00357, .38840, -.12158, -.19715, .17853, .00885, -.01058, .01734)),
    )
    # Keep the source right-load legs on 5. For 3, pair the shorter backswing
    # with a hip counter-rotation and small bilateral support corrections.
    from ..a3 import JOINTS
    legs = [JOINTS.index(f"{side}_{part}_joint")
            for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
            for side in ("left", "right")]
    support = ((.00049, -.03102, -.04548, -.00647, -.00144, -.00056),
               (-.00953, -.00549, -.08508, -.00606, -.00146, -.00342))
    frames = torch.arange(55, device=clips.device, dtype=clips.dtype)
    for (start, offset), (hip, roll, yaw, bias, pitch, ankle) in zip(pulses, support):
        x = ((frames - start) / (55 - start)).clamp(0, 1)
        w = 64*x**3*(1-x)**3
        dw = 192*x**2*(1-x)**2*(1-2*x)/(.02*(55-start))
        delta = clips.new_tensor(offset)
        for f in (2, 4):
            clips[f, :55, [13+j for j in swing]] += w[:, None]*delta
            clips[f, :55, [44+j for j in swing]] += dw[:, None]*delta
        stance = clips.new_tensor((hip+bias, hip-bias, roll, roll, yaw, yaw, -1.4*hip, -1.4*hip,
                                   pitch+bias, pitch-bias, ankle, ankle))
        clips[2, :55, [13+j for j in legs]] += w[:, None]*stance
        clips[2, :55, [44+j for j in legs]] += dw[:, None]*stance
    return clips


def shape_forehands(clips, hold, yaw=(-.06, -.08)):
    import torch
    from .task import RIGHT_ARM
    # Begin at the shoulder and elbow, then bring the waist and wrist through.
    # Both strokes retain their original stance, balance shift, and impact.
    _shape_joints(clips, hold, RIGHT_ARM[:4], 30, 49)
    _shape_joints(clips, hold, (5, 8, *RIGHT_ARM[4:]), 38, 55)
    # Keep the recorded yaw timing. A bounded pulse adds momentum without
    # changing position, speed or acceleration at either end of the splice.
    x = ((torch.arange(55, device=clips.device, dtype=clips.dtype)-26)/29).clamp(0, 1)
    for f, angle in zip((2, 4), yaw):
        clips[f, :55, 13+2] += angle*64*x**3*(1-x)**3
        clips[f, :55, 44+2] += angle*192*x**2*(1-x)**2*(1-2*x)/(.02*29)


def _shape_joints(clips, hold, joints, start, join):
    """v7. Replace only the 3/5 waist and racket arm before the verified impact window."""
    import torch
    from .task import STRIKE_FRAME, NJ

    if not 0 <= start < join <= STRIKE_FRAME - 5:
        raise ValueError("The complete +/-100 ms impact stencil must remain unchanged")
    pos, vel = [13+j for j in joints], [13+NJ+j for j in joints]
    dt = .02
    duration = (join-start)*dt
    u = ((torch.arange(join, device=clips.device, dtype=clips.dtype)-start)/(join-start)).clamp_min(0)[:, None]
    # Quintic Hermite from the actual ready pose, with zero initial velocity and acceleration.
    # Match the recorded position, velocity and local acceleration at the splice.
    for f in (2, 4):
        q = clips[f]
        delta = q[join, pos] - hold[pos]
        v = q[join, vel] * duration
        a = (q[join+1, vel] - q[join-1, vel]) * (duration**2 / (2*dt))
        c3 = 10*delta - 4*v + .5*a
        c4 = -15*delta + 7*v - a
        c5 = 6*delta - 3*v + .5*a
        q[:join, pos] = hold[pos] + u**3 * (c3 + u*(c4 + u*c5))
        q[:join, vel] = u**2 * (3*c3 + u*(4*c4 + 5*u*c5)) / duration


def short_ready_weight(remaining):
    """C2 transition from ready to the original final 100 ms, on the 50 Hz clock."""
    x = ((.36-remaining)/.26).clamp(0., 1.)
    return x**3 * (10.-15.*x+6.*x*x), 30.*x.square()*(1.-x).square()/.26
