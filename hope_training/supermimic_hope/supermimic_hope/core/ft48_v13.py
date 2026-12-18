"""Optional V13 execution layer. The wire receiver, its clocks and eligibility are unchanged."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .expanded_flights import file_sha
from .mixed_six import ASSETS

# Public coordinates in mm. Five cm spatial cells, two forward speed bands,
# and two requested lift directions. No IDs or terminal labels are route inputs.
SHAPE = (34, 20, 2, 2)
SIZE = int(np.prod(SHAPE))
ROOT = ASSETS / "v13_candidates"


def load_index(digest, base, root=ROOT):
    path = root / "index.json"
    if file_sha(path) != digest:
        raise ValueError("V13 candidate index checksum")
    index = json.loads(path.read_text())
    if (index["schema"] != 1 or index["bank"] != base or
            file_sha(ASSETS / "v12_bank.json") != base or
            file_sha(root/"route.npz") != index["route"]):
        raise ValueError("V13 bank or router identity")
    return index


def table(root=ROOT):
    with np.load(root/"route.npz", allow_pickle=False) as data:
        scores = data["scores"]
        times = data["lead_ms"]
    if (scores.shape != (SIZE,6) or scores.dtype != np.uint8 or scores.max() > 100
            or times.shape != (3,6) or times.dtype != np.int32 or times.min() < 1 or times.max() > 1000):
        raise ValueError("V13 selector dimensions or score range")
    return scores, times


def metadata(digest, base):
    load_index(digest, base)
    scores, times = table()
    return dict(ft48_v13_index=digest, ft48_v13_route=",".join(map(str,scores.ravel())),
                ft48_v13_leads_ms=",".join(map(str,times.ravel())))


def attach(flights, digest, base, root=ROOT):
    index = load_index(digest, base, root)
    source = json.loads((ASSETS / "v12_bank.json").read_text())
    start = 0
    for name, sha in source["files"].items():
        path = root/("candidates_"+name)
        if file_sha(path) != index["teachers"][name]:
            raise ValueError("V13 candidate checksum")
        with np.load(path, allow_pickle=False) as d:
            if str(d["source_sha256"]) != sha:
                raise ValueError("Candidates use another shard")
            hold = (d["row"] * 2654435761 % 2**32) % 5 == 0
            take = hold if flights.split == "heldout" else ~hold
            dest = slice(start, start + int(take.sum()))
            if not np.array_equal(flights.data["row"][dest],d["row"][take]):
                raise ValueError("V13 split or order mismatch")
            available = d["available"]
            params = np.full((len(hold),6,17), np.nan, dtype="f4")
            params[available] = d["params"]
            if not np.isfinite(params[available]).all():
                raise ValueError("Nonfinite V13 teacher")
            old = flights.available[dest]
            if not np.array_equal(params[take][old],flights.data["parameters"][dest][old]):
                raise ValueError("An original teacher was overwritten")
            extra = available[take] & ~old
            if (d["after"][take][extra] != 12).any():
                raise ValueError("Uncertified V13 teacher")
            flights.data["parameters"][dest] = params[take]
            flights.available[dest] = available[take]
            start = dest.stop
    if start != len(flights.available):
        raise ValueError("V13 missing source rows")


def cell(x):
    """x = HOME y, world z, commanded vx,vy,vz. Invalid or unsupported => -1."""
    ok = np.isfinite(x).all(1) & (np.abs(x) < 100).all(1)
    a = np.rint(np.where(ok[:,None], x, 0.).astype(np.float32) * 1000).astype(np.int32)
    u, v = (a[:,0]+1000)//50, (a[:,1]-750)//50
    ids = ((u*20+v)*2+(a[:,2]>=2000))*2+(a[:,4]>=0)
    return np.where(ok & (u>=0)&(u<34)&(v>=0)&(v<20),ids,-1)


def choose(scores, times, x, lead, pose, side):
    """Return 0 for the original policy. Called once at the original hand latch."""
    keys = cell(x)
    ok = (keys>=0)&(pose>=0)&(pose<=2)&(np.abs(side)==1)&np.isfinite(lead)&(lead>0)&(lead<10)
    ms = np.rint(np.where(ok,lead,0).astype(np.float32)*1000).astype(np.int32)
    q = scores[keys].astype(np.int32)
    # Discounts are design parameters, not measured success probabilities.
    lateness = np.maximum(times[np.clip(pose,0,2)] - ms[:,None], 0)
    value = q - (lateness+9)//10
    signs = np.array([1,-1,1,-1,1,-1])
    # Preserve pose when a change is costly and the evidence nearly tied.
    prior = np.where(pose==1,1,np.where(pose==2,-1,0))
    value += 4*(prior[:,None]==signs)
    same = signs == side[:,None]
    best_same = np.where(same,value,-10000).max(1)
    other = np.where(~same,value,-10000)
    j = other.argmax(1)
    i = np.arange(len(q))
    change = (ok & (q[i,j]>=75) & (other[i,j]>=best_same+8)
              & (lateness[i,j]<=60))
    return np.where(change,j+1,0).astype(np.int8)


def latch(tables, dt):
    """Use the first locked PUBLIC tick, never a terminal teacher lookup.

    Input runs backwards: tick 0 is strike. Do not alter packet validity, targets,
    clock, observation start, hand/style deadlines or any pre-latch fields.
    """
    tick = np.arange(tables.shape[1])
    idx = np.where((tables[:,:,8]!=0)&(tables[:,:,9]>0),tick,-1).max(1)
    first = tables[np.arange(len(idx)),idx.clip(min=0)]
    lead = first[:,6] + idx*dt
    return idx,first,lead


def apply_routes(poses, scores, times, dt):
    for pose in range(len(poses)):
        for t in poses[pose].split(8192):
            view = t.detach().cpu().numpy()
            idx, first, lead = latch(view,dt)
            code = choose(scores,times,first[:,1:6],lead,np.full(len(idx),pose),first[:,8])
            code[idx<0] = 0
            pick = torch.as_tensor(code,device=t.device,dtype=t.dtype)[:,None]
            change = (pick>0)&(t[:,:,8]!=0)&(t[:,:,9]>0)
            sign = torch.where(pick%2==1,1.,-1.)
            t[:,:,8] = torch.where(change,sign,t[:,:,8])
            t[:,:,11] = torch.where(change,2-sign.clamp_min(0),t[:,:,11])
            t[:,:,10] = torch.where(change & (t[:,:,10]>0),pick,t[:,:,10])


def tracking(normal, velocity, command, remaining):
    """Bounded shaping. No constant tilt offset, negative pitch costs more."""
    from .ft48_v12 import components
    cos, pitch, yaw, drive, slip = components(normal, velocity, command)
    # Restrict the preference to motion toward the accepted direction.
    # On a correct target this remains exactly the original tracking peak.
    scale = torch.where(pitch<0, .15, .20)
    face = (.5/(1+(pitch/scale)**2)+.5/(1+(yaw/.16)**2))*(.5+.5*cos)
    speed = .6/(1+(drive/.5)**2)+.4/(1+slip/.55**2)
    align = ((.10-remaining)/.08).clamp(0,1)*((remaining+.04)/.02).clamp(0,1)
    peak = ((.055-remaining.abs())/.035).clamp(0,1)
    return .70*align*face+.50*peak*speed


def backhand_site_target(path,normal,tape):
    """Convert the public ball-centre command to the IK site on the backhand.

    The six-action solver offsets the site by 33.6 mm along the target normal:
    20 mm ball radius + 13.6 mm to the back surface in site coordinates.
    Never change the ball data used by the physical scorer or the actor.
    """
    lock=tape["hand_locked"]
    ready=((lock==2)|(lock==4)|(lock==6)) & (tape["public_face_sign"]<0)
    ready=ready & (tape["goal_visible"]>0) & (tape["prior_contact"]==0) & (tape["in_hold"]==0)
    t=tape["obs_tts"]
    # Ease in during the final approach. No new post-impact incentive.
    share=ready.float()*((.12-t)/.06).clamp(0.,1.)*((t+.02)/.02).clamp(0.,1.)
    return path - .0336*share[:,None]*normal,share


def center_kernel(original,error2,share,width):
    """Keep a bounded gradient for multi-centimetre misses outside the fine peak."""
    broad=1./(1.+error2/width**2)
    return torch.lerp(original,broad,.5*share)


def grip_score(rotation, reference, offset):
    """Blade normal leaves one free twist. Match wrist-to-blade direction as well."""
    axis = torch.nn.functional.normalize(offset,dim=0)
    err = (rotation @ axis) - (reference @ axis)
    return 1/(1+err.square().sum(-1)/.35**2)


def grip_mix(score, actual, reference, offset, tape, *, sequence=False):
    # Use the certified reference only after an explicit public stroke lock.
    # Preserve the peak and the previous reward exactly outside this window.
    ready = ((tape["hand_locked"]>0)&(tape["stroke_reference"]>0)&
             (tape["goal_visible"]>0)&(tape["prior_contact"]==0)&(tape["in_hold"]==0))
    lead = tape["obs_tts"]
    mix = .35*ready.float()*((.20-lead)/.10).clamp(0,1)*((lead+.02)/.02).clamp(0,1)
    if sequence:
        # The new labels concern backhands only. Do not increase the weight of
        # a final grip when the live target still substantially disagrees with it.
        # This is a reward-side confidence only. No extra fields in frame().
        distance=(tape["obs_tpos"][:,1:]-tape["tpos"][:,1:]).norm(dim=-1)
        speed=(tape["obs_tvel"]-tape["tvel"]).norm(dim=-1)
        trust=((.10-distance)/.07).clamp(0,1)*((.70-speed)/.50).clamp(0,1)
        mix=mix*(tape["hand_locked"].remainder(2)==0).float()*trust
    return torch.lerp(score,grip_score(actual,reference,offset),mix)


def safe_probes(old,new):
    """No previously legal return, blade-first hit or hand clearance may be lost."""
    lost=(old==5)&(new!=5)
    lost_blade=np.isin(old,[1,5])&~np.isin(new,[1,5])
    hazard=(new==4)&(old!=4)
    return ~(lost|lost_blade|hazard).any(1)


def validate_probes(probes,n):
    if (probes.shape!=(n,2,6) or probes.dtype!=np.int8 or (probes<0).any() or
            (probes>6).any() or not safe_probes(probes[:,0],probes[:,1]).all()):
        raise ValueError("Invalid V13 sequence replay probes")


def supervision_metadata(task):
    """Record teacher provenance separately from the optional runtime router."""
    mode=task.get("v13_refit","")
    digest=task.get("v13_refit_sha256","")
    if mode and (mode not in ("approach","wrist","sequence","professor") or len(digest)!=64 or
                 any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Invalid V13 teacher metadata")
    if not mode and digest:
        raise ValueError("Unexpected V13 teacher metadata")
    fields={}
    if mode:
        fields.update(ft48_v13_teacher_mode=mode,ft48_v13_teacher_sha256=digest)
    for field in ("v13_grip","v13_tracking","v13_center"):
        if task.get(field):
            fields["ft48_"+field]="1"
    return fields


def attach_refit(flights, digest, base, mode, root=ASSETS):
    """One explicit, checksum-bound teacher experiment at a time, training data only.

    The held-out split is independently refit for offline inspection. No masks,
    assignments or public inputs come from those labels at inference.
    """
    if mode not in ("wrist","approach","sequence") or flights.split not in ("train","heldout"):
        raise ValueError("Unknown teacher experiment or split")
    root = root / ("v13_"+mode)
    path = root/"index.json"
    if file_sha(path) != digest:
        raise ValueError("V13 refit checksum")
    index = json.loads(path.read_text())
    bank = ASSETS/"v12_bank.json"
    if (index["schema"] != 1 or index["mode"] != mode or index["bank"] != base or file_sha(bank) != base):
        raise ValueError("Wrong V13 teacher source")
    src = json.loads(bank.read_text())["files"]
    if set(src) != set(index["teachers"]):
        raise ValueError("Missing teacher part")
    data = flights.data
    rows = data["row"]
    order = np.argsort(rows)
    keys = rows[order]
    parts = []
    for name, sha in src.items():
        file = root/name
        if file_sha(file) != index["teachers"][name]:
            raise ValueError("V13 refit shard checksum")
        with np.load(file,allow_pickle=False) as z:
            ids, fam, prm = z["row"], z["family"], z["params"]
            if (str(z["source_sha256"]) != sha or ids.dtype != np.int64 or fam.dtype != np.int8
                    or ids.ndim != 1 or fam.shape != ids.shape or prm.shape != (len(ids),17)
                    or prm.dtype != np.float32 or not np.isfinite(prm).all()
                    or not np.isin(fam,[1,3,5]).all()):
                raise ValueError("Invalid V13 alternate teacher")
            if mode=="sequence":
                if "probes" not in z.files:
                    raise ValueError("Missing first-contact probes")
                validate_probes(z["probes"],len(ids))
            held = (ids*2654435761 % 2**32)%5 == 0
            take = held if flights.split == "heldout" else ~held
            loc = np.searchsorted(keys,ids[take])
            if np.any(loc>=len(order)) or not np.array_equal(keys[loc],ids[take]):
                raise ValueError("Misplaced V13 teacher")
            parts.append((order[loc],fam[take],prm[take]))
    idx, family, prm = (np.concatenate(a) for a in zip(*parts))
    if (len(np.unique(idx))!=len(idx) or not np.array_equal(data["codes"][idx,0],family)
            or not flights.available[idx,family].all() or (np.abs(prm[:,10:])>10.00001).any()):
        raise ValueError("V13 alternate teacher does not match V12")
    if mode=="approach" and not np.array_equal(data["parameters"][idx,family,:10],prm[:,:10]):
        raise ValueError("V13 approach correction altered a strike pose")
    data["parameters"][idx,family] = prm
    return len(idx)
