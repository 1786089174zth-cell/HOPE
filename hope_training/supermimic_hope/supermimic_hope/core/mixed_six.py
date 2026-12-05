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


def styles(y):
    return np.take(LANES, np.searchsorted(CUTS, y, side="left"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flight_archive(name):
    contract = json.loads((ASSETS / "contract.json").read_text())
    path = ARCHIVES / name / "packets.npz"
    if sha(path) != contract["flight_sha256"][name]:
        raise ValueError(f"Six-stroke flight archive differs from training contract: {name}")
    return np.load(path)


def load_bank(split):
    """Keep source row IDs and the unmodified public FT48 tuple. Replay IDs occupy a separate namespace."""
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
    return bank, adapter, raw, reference, len(prof), offset
