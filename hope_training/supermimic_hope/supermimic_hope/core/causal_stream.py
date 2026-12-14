"""Sample actor-visible commands from causal, row-matched native Planner recordings."""

import hashlib
import json
import os

import numpy as np
import torch

from .. import a3

DATA = a3.REPO / "research/return_planner/dual_causal"
FIRST_PACKET_POSITION_MARGIN_M = 0.05
# Formerly zero previous-action channels of the two passive head motors in a 110-D frame.
RADIUS_SLOT, LOCK_SLOT = (65 + i for i in a3.PASSIVE)


def coherent_two_packet_enabled():
    return (os.getenv("HOPE_EXPERIMENT_TWO_PACKET") == "1"
            and os.getenv("HOPE_COHERENT_TWO_PACKET") == "1")


def contract_file(data, revised=False):
    return data / ("contract_v2.json" if revised else "contract.json")


def contract_sha256(data=DATA, revised=False, early_prepare=False):
    payload = contract_file(data, revised).read_bytes()
    if early_prepare:
        if not revised:
            raise ValueError("Provisional strokes require the two-stage six-stroke calibration")
        # Bind the new observation and teacher bank to the measured v2 packet calibration.
        manifest = (data / "contract_v3.json").read_bytes()
        if json.loads(manifest)["calibration_sha256"] != hashlib.sha256(payload).hexdigest():
            raise ValueError("Six-stroke preparation calibration differs from the v3 contract")
        payload = manifest
    return hashlib.sha256(payload).hexdigest()


def replay_revision_info(flight, cfg, dt=0.02):
    """Retain invalid wire events that interrupt a pair, even between control ticks."""
    valid = np.flatnonzero(flight[:, 13] == 1)
    arrivals = np.ceil((flight[:, 0] + cfg["transport_s"] + cfg["solve_s"]) / dt - 1e-8).astype(int)
    after = np.minimum(valid + 1, len(flight) - 1)
    invalid_after = (flight[after, 13] != 1) & (arrivals[after] == arrivals[valid])
    return dict(revision_ids=valid + 1, invalid_after=invalid_after)


def timeline(events, cfg, first_only=False, immediate=False, ticks=140, dt=0.02, pose=0, early_prepare=False, routes=None,
             revision_ids=None, invalid_after=None, audit=None):
    """Evaluate only the latest arrived packet, on consecutive robot ticks since launch.
    No terminal ball state, correct side, true clock or final packet is an input.
    Columns 8/9 are the hard side and visibility. Six-stroke columns 10/11 are the
    committed stroke and (v3 only) the latest accepted provisional stroke, both one-based.
    """
    six = "style_cuts" in cfg
    two_stage = "style_switch_lead_s" in cfg
    # v6 routes include vertical probes. Never hold the target or clock for a style vote.
    smooth = cfg.get("smooth_forehands", False)
    if smooth and (routes is None or routes.shape[-1] != 7 or not early_prepare):
        raise ValueError("v7 needs spatial probes and a preparation timeline")
    adaptive = routes is not None and routes.shape[-1] in (5, 7)
    reachable = cfg.get("reachable", False)
    if reachable and not smooth:
        raise ValueError("v8 needs spatial votes")
    reliable, prior_deadline = False, None
    arm_start = None
    vote, votes, last_revision, last_source = -1, 0, -1, -1.
    style_count, candidate = 0, -1
    cuts = np.asarray(cfg.get("style_cuts", []))
    if early_prepare and not two_stage:
        raise ValueError("Early preparation needs separately calibrated hand and stroke locks")
    out = np.zeros((ticks, 10 + int(six) + int(early_prepare)), np.float32)
    arrivals = np.ceil((events[:, 0] + cfg["transport_s"] + cfg["solve_s"]) / dt - 1e-8).astype(int)
    packet = np.zeros(out.shape[1])
    cursor, confident, last_side = 0, 0, 0
    confirm_locked_revisions = routes is not None and os.getenv("HOPE_EXPERIMENT_TWO_PACKET") == "1"
    coherent_pair = confirm_locked_revisions and coherent_two_packet_enabled()
    pending = None  # Local to this physical flight and measured starting pose.
    for tick in range(ticks):
        now = tick * dt
        end = np.searchsorted(arrivals, tick, side="right")
        if end > cursor and not (first_only and packet[9]):
            event = events[end - 1]
            y, z, vx, vy, vz = event[6] - cfg["home_y"], event[7] + cfg["table_z"], *event[14:17]
            side = 1 if y <= cfg["split_y"] else -1
            clip = int(side < 0)
            bounds = cfg["position_support"][clip]  # wire support always uses the original Planner convention
            if routes is not None:
                style = int(routes[end - 1, 0, 0])
                side = 1 if style % 2 == 0 else -1
            remaining = event[4] - now
            box = cfg["velocity_support"][clip]
            velocity_ok = all(
                box[2 * k] - 0.30 <= speed <= box[2 * k + 1] + 0.30 for k, speed in enumerate((vx, vy, vz))
            )
            # Visibility latches only on acceptance and survives gaps within this flight.
            margin = FIRST_PACKET_POSITION_MARGIN_M if six and not packet[9] else 0.0
            frozen = bool(packet[9]) and packet[6] - now < cfg["freeze_s"] - 1e-8
            in_bounds = (
                velocity_ok
                and remaining > 0
                and bounds[2] - margin <= y <= bounds[3] + margin
                and bounds[4] - margin <= z <= bounds[5] + margin
            )
            atomic = cfg.get("v11", False)
            # Never splice a newer position and velocity onto a clipped old clock.
            # Opposite-side revisions have a separate adjacent-pair test below.
            jump = packet[9] and abs(event[4] - packet[6]) > .060 + 1e-9
            supported = in_bounds and not frozen and not (atomic and jump)
            if confirm_locked_revisions and packet[8] and packet[10]:
                opposite = packet[8] != side
                prev = pending
                pending = None
                rev = end if revision_ids is None else int(revision_ids[end - 1])
                before = packet.copy() if audit is not None and opposite else None
                decision = "reject"
                eligible = in_bounds and (not opposite or (not frozen and abs(y - packet[1]) <= .05 + 1e-12))
                if opposite and coherent_pair:
                    locked_box = cfg["velocity_support"][int(packet[8] < 0)]
                    eligible = eligible and remaining >= cfg["freeze_s"] and all(
                        locked_box[2*k] - .30 <= v <= locked_box[2*k+1] + .30
                        for k, v in enumerate((vx, vy, vz)))
                if eligible and (invalid_after is None or not invalid_after[end - 1]):
                    pending = (rev, side, event[0], y, z, event[4])
                    decision = "pending"
                    if (prev is not None and rev == prev[0] + 1 and side == prev[1]
                            and prev[2] < event[0] <= prev[2] + .060 + 1e-9
                            and np.hypot(y - prev[3], z - prev[4]) <= .030 + 1e-12
                            and abs(event[4] - prev[5]) <= .020 + 1e-9):
                        if opposite:
                            if coherent_pair:
                                # The strike point, deadline and impact velocity describe one solve.
                                packet[:7] = [cfg["plane_x"], y, z, vx, vy, vz, event[4]]
                            else:
                                packet[:3] = [cfg["plane_x"], y, z]
                                packet[6] += np.clip(event[4] - packet[6], -.060, .060)
                            decision = "confirm"
                        elif not atomic and frozen and remaining >= .120 - 1e-9 and event[4] - packet[6] >= .080 - 1e-9:
                            # The old deadline closed the gate early. Reopen only the clock;
                            # later packets still pass the normal position and velocity gates.
                            packet[6] += .060
                if audit is not None and opposite:
                    audit.append((tick, rev, decision, end-1, before, packet.copy(), side, supported))
            else:
                pending = None
            if supported and packet[8] in (0, side):
                stamp = (packet[6] + np.clip(event[4] - packet[6], -0.06, 0.06)) if packet[9] and not atomic else event[4]
                if adaptive and not packet[10]:
                    revision = end if revision_ids is None else int(revision_ids[end - 1])
                    # A confidence pair must describe the same physical interception.
                    if reachable:
                        reliable = (prior_deadline is not None and revision == last_revision + 1
                                    and 0 < event[0] - last_source <= .060 + 1e-9
                                    and np.hypot(y-packet[1], z-packet[2]) <= .030 + 1e-12
                                    and abs(event[4]-prior_deadline) <= .020 + 1e-9)
                        prior_deadline = event[4]
                        if invalid_after is not None and invalid_after[end-1]:
                            prior_deadline, reliable = None, False
                    if (candidate < 0 or (reachable and candidate != style)) and stamp - now <= .30 + 1e-8:
                        # Late first sighting: avoid a step or a full right load in the central reach.
                        if style == 3 and -.475 <= y <= .10:
                            style = 1
                        elif style == 4 and -.575 <= y <= -.275:
                            style = 0
                    repeated = (style == vote and revision == last_revision + 1
                                and 0 < event[0] - last_source <= .060 + 1e-9)
                    votes = votes + 1 if repeated and (not reachable or reliable) else 1
                    vote, last_revision, last_source = style, revision, event[0]
                    if invalid_after is not None and invalid_after[end - 1]:
                        votes = 0
                    if candidate >= 0 and style != candidate:
                        near = np.hypot(y - packet[1], z - packet[2]) < .05
                        needed = 3 if near else 2
                        if smooth:
                            # Count only the elapsed public preparation, never time before first sight.
                            deep = arm_start is not None and event[0] - arm_start >= .10 - 1e-9
                            if reachable and pose:
                                deep = True
                            crossing = style % 2 != candidate % 2
                            if crossing and not routes[end-1, 0, 5 + int(deep)]:
                                votes = 0
                            needed += int(deep)
                        if votes < needed:
                            style = candidate
                    if smooth and (candidate < 0 or style != candidate):
                        arm_start = event[0] if reachable else event[0] + max(0., stamp - now - .60)
                    side = 1 if style % 2 == 0 else -1
                packet[:7] = [cfg["plane_x"], y, z, vx, vy, vz, stamp]
                radius_bin = np.searchsorted(cfg["lead_upper_s"], stamp - now)
                radius = cfg["radius_m"][radius_bin]
                packet[7], packet[9] = radius, 1
                clear = abs(y - cfg["split_y"]) > radius
                if routes is not None:
                    probes = routes[end - 1, radius_bin, :5]
                    clear = np.all(probes % 2 == style % 2)
                    if adaptive and probes[0] != style:
                        probes = np.concatenate(([style], probes[1:]))
                if reachable and not reliable:
                    confident = style_count = 0
                confident = ((confident if side == last_side else 0) + 1) if clear else 0
                last_side = side
                if two_stage:
                    if routes is None:
                        style = cfg["style_lanes"][np.searchsorted(cuts, y)]
                        clear_style = np.min(abs(cuts - y)) > radius
                    else:
                        clear_style = np.all(probes == style)
                    style_count = (1 + (style_count if candidate == style else 0)) if clear_style else 0
                    candidate = style
                    if early_prepare:
                        packet[11] = style + 1
                        if reachable:
                            # Before commitment expose only the hand, never a provisional style.
                            packet[11] = 1 + style % 2 if reliable or packet[8] else 0
        cursor = end
        had_hand = bool(packet[8])
        if packet[9] and not packet[8]:
            y = packet[1]
            family = (2 if y < cfg["step_fh_y"] else 0) if last_side > 0 else (3 if y > cfg["step_bh_y"] else 1)
            near = abs(y - cfg["split_y"]) <= cfg["boundary_width_m"] and family < 2
            deadline = cfg["boundary_lock_lead_s"][family] if near else cfg["lock_lead_s"][family]
            if six:
                style = candidate if routes is not None else cfg["style_lanes"][np.searchsorted(cfg["style_cuts"], y)]
                deadlines = cfg.get("pose_lock_lead_s")
                deadline = deadlines[pose][style] if deadlines else cfg["style_lock_lead_s"][style]
            if adaptive:
                deadline = deadline + .04 if smooth else max(deadline, .30)
            if (smooth or not adaptive or packet[6] - now <= .60 + 1e-8) and (
                    immediate or confident >= cfg["clear_packets"] or packet[6] - now <= deadline + 1e-8):
                packet[8] = last_side
                if reachable:
                    packet[11] = 1 + candidate % 2
                if six and not two_stage:
                    packet[10] = style + 1
        if two_stage and packet[8] and not packet[10]:
            y, radius = packet[1], packet[7]
            lo, hi = np.searchsorted(cuts, [y - radius, y + radius])
            nearby = cfg["style_lanes"][lo:hi+1] if routes is None else probes
            possible = [f for f in nearby if f % 2 == candidate % 2]
            deadline = max(cfg["style_switch_lead_s"][pose][f] for f in possible)
            if adaptive:
                deadline = deadline + .04 if smooth else max(deadline, .30)
            # Allow a tick for hand-only preparation unless already at the style deadline.
            if (immediate or ((not reachable or had_hand) and style_count >= cfg["style_clear_packets"])
                    or packet[6] - now <= deadline + 1e-8):
                packet[10] = candidate + 1
        out[tick] = packet
    return out


class CausalBank:
    def __init__(self, split, mode, first_only, keep, device, dt, strike_frame, enrich=False, mixed_offset=None,
                 revised=False, early_prepare=False, train_eligible=None, selector=None, row_families=None, smooth_forehands=False):
        if split not in ("train", "heldout") or mode not in ("delayed", "immediate", "late"):
            raise ValueError("Unknown causal replay split or timing mode")
        if train_eligible is not None and split != "train":
            raise ValueError("Held-out flights must keep their complete original sample")
        if split == "train" and mode == "late":
            raise ValueError("Late-packet comparison uses the held-out native archive")
        name = "heldout_late" if mode == "late" else split
        from . import mixed_six
        mixed = mixed_offset is not None
        cfg = json.loads(contract_file(mixed_six.ASSETS if mixed else DATA, revised).read_text())
        cfg["smooth_forehands"] = smooth_forehands
        cfg["reachable"] = getattr(selector, "reachable", False)
        if getattr(selector, "v11", False):
            from .ft48_v11 import receiver
            receiver(cfg)
        pose_count = len(cfg.get("pose_lock_lead_s", [None]))
        pose_tables = [[] for _ in range(pose_count)]
        pose_locks = [[] for _ in range(pose_count)]
        tables, starts, bank_ids, intercepts, first_sides = [], [], [], [], []
        raw_rows, contact_offsets, incoming = [], [], []
        notice_leads, lock_leads = [], []
        count = len(mixed_six.NAMES) if mixed else 4
        regular, revisions = [[] for _ in range(count)], [[] for _ in range(count)]
        archives = [name, "train_boundary"] if enrich and split == "train" else [name]
        for archive in archives:
            with (mixed_six.flight_archive(archive) if mixed else np.load(DATA / archive / "packets.npz")) as z:
                rows, truth, family = z["rows"], z["truth"], z["family"]
                offsets, archive_packets, incoming_states = z["offsets"], z["packets"], z["incoming"]
                matched = np.flatnonzero(z["match"])
                if mixed:
                    rows = rows.astype(np.int64) + mixed_offset
                    family = mixed_six.styles(truth[:,2] - cfg["home_y"])
            routes = selector.packet_routes(archive_packets, cfg) if selector is not None else None
            for i in matched:
                bank_id = int(np.searchsorted(keep, rows[i]))
                if bank_id == len(keep) or keep[bank_id] != rows[i]:
                    raise ValueError(f"Causal archive row {rows[i]} outside configured four-stroke bank")
                if train_eligible is not None and not train_eligible[bank_id]:
                    continue
                flight = archive_packets[offsets[i] : offsets[i + 1]]
                valid = flight[:, 13] == 1
                events = flight[valid]
                options = dict(early_prepare=early_prepare, **replay_revision_info(flight, cfg, dt))
                if routes is not None:
                    options["routes"] = routes[offsets[i]:offsets[i + 1]][valid]
                    family[i] = row_families[bank_id]
                seq = timeline(events, cfg, first_only, mode != "delayed", **options)
                strike = int(np.rint(truth[i, 0] / dt))
                public = np.flatnonzero(seq[: strike + 1, 9])
                sides = np.where(seq[public, 1] <= cfg["split_y"], 1, -1)
                reversed_side = len(sides) > 0 and np.any(sides != sides[0])
                # Keep the original wire-boundary sampling criterion, independent of the learned route.
                if routes is not None:
                    shown = seq[public, 11]
                    sides = np.where(shown[shown > 0].astype(int) % 2 == 1, 1, -1)
                if archive == "train_boundary" and not reversed_side:
                    continue
                if archive == name:
                    regular[family[i]].append(len(tables))
                if reversed_side:
                    revisions[family[i]].append(len(tables))
                index = strike - np.arange(strike_frame + 1)
                table = seq[np.clip(index, 0, len(seq) - 1)].copy()
                table[index < 0] = 0.0
                # Residual to the simulation tick. The public countdown continues past contact.
                table[:, 6] -= strike * dt
                locked = np.flatnonzero(seq[: strike + 1, 8])
                notice_leads.append(truth[i, 0] - public[0] * dt if len(public) else 0.0)
                lock_leads.append(truth[i, 0] - locked[0] * dt if len(locked) else 0.0)
                for pose in range(1, pose_count):
                    other = timeline(events, cfg, first_only, mode != "delayed", pose=pose, **options)
                    timed = other[np.clip(index, 0, len(other)-1)].copy()
                    timed[index < 0] = 0
                    timed[:, 6] -= strike * dt
                    pose_tables[pose].append(timed)
                    locked_pose = np.flatnonzero(other[:strike+1,8])
                    pose_locks[pose].append(truth[i,0] - locked_pose[0]*dt if len(locked_pose) else 0.)
                first_sides.append(int(sides[0]) if len(sides) else 0)
                starts.append(min(strike_frame, strike))
                tables.append(table)
                bank_ids.append(bank_id)
                raw_rows.append(rows[i])
                contact_offsets.append(truth[i, 0] - strike * dt)
                incoming.append(incoming_states[i])
                intercepts.append([cfg["plane_x"], truth[i, 2] - cfg["home_y"], truth[i, 3] + cfg["table_z"]])
        self.notice_lead = torch.tensor(notice_leads, device=device, dtype=torch.float32)
        self.lock_lead = torch.tensor(lock_leads, device=device, dtype=torch.float32)
        self.raw_rows = np.asarray(raw_rows)
        self.contact_offset = torch.tensor(contact_offsets, device=device, dtype=torch.float32)
        self.incoming = torch.tensor(np.stack(incoming), device=device, dtype=torch.float32)
        self.pose_tables = self.pose_lock_leads = None
        if pose_count > 1:
            pose_tables[0], pose_locks[0] = tables, lock_leads
            self.pose_tables = torch.tensor(np.asarray(pose_tables), device=device)
            self.pose_lock_leads = torch.tensor(pose_locks, dtype=torch.float32, device=device)
            self.tables = self.pose_tables[0]
            if revised:
                ticks = torch.arange(strike_frame + 1, device=device)
                first_style = torch.where(self.pose_tables[...,10] > 0, ticks, -1).amax(-1)
                self.style_leads = torch.where(first_style >= 0, first_style * dt + self.contact_offset, 0.)
            self.pose_joints = torch.tensor(cfg["pose_joints"], device=device)
            self.pose_anchors = torch.tensor(cfg["pose_anchors"], dtype=torch.float32, device=device)
        else:
            self.tables = torch.tensor(np.stack(tables), device=device)
        self.first_side = torch.tensor(first_sides, device=device)
        self.start = torch.tensor(starts, device=device) * dt
        self.rows = torch.tensor(bank_ids, device=device)
        self.intercept = torch.tensor(intercepts, device=device, dtype=torch.float32)
        self.pools = [torch.tensor(pool, device=device) for pool in regular]
        self.revisions = [torch.tensor(pool, device=device, dtype=torch.long) for pool in revisions]

    def draw(self, family, u, use_revision):
        result = torch.zeros_like(family)
        for f, pool in enumerate(self.pools):
            normal = pool[(u * len(pool)).long()]
            revision = self.revisions[f]
            if len(revision):
                normal = torch.where(use_revision, revision[(u * len(revision)).long()], normal)
            result = torch.where(family == f, normal, result)
        return result
