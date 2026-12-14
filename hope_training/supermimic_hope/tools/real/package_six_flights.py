"""Package genuinely new flights whose actual public locks have a paired teacher for each ready pose."""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.causal_stream import (
    FIRST_PACKET_POSITION_MARGIN_M, coherent_two_packet_enabled, replay_revision_info, timeline,
)
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE, ADAPTIVE_TREE, REACHABLE_TREE, backhand_zone
from supermimic_hope.core.task import STRIKE_FRAME
from supermimic_hope.core.expanded_flights import file_sha as sha
from expand_six_flights import save_shard

DT = .02


def pack(flight, ik, selector, cfg, old_stream, offset):
    rows = flight["rows"] + offset
    candidates = np.flatnonzero(flight["match"])
    np.testing.assert_array_equal(ik["row"], rows[candidates])
    keep = (ik["stage"] == 12).any(1) & ~np.isin(rows[candidates], old_stream)
    truth, incoming, velocity, parent = (flight[k] for k in ("truth", "incoming", "target_velocity", "parent"))
    offsets, packets = flight["offsets"], flight["packets"]
    passed = ik["stage"] == 12
    routes = selector.packet_routes(packets, cfg)
    tables, locks, latest, notice, first_side, reverse, selected, captures = [], [], [], [], [], [], [], []
    counters = dict(candidates=len(rows), physical=int(flight["physical"].sum()), scored=int(flight["score_ok"].sum()),
                    timely=len(candidates), solved=int(passed.any(1).sum()), new_solved=int(keep.sum()),
                    no_public_lock=0, locked_without_teacher=0)
    poses = len(cfg["pose_lock_lead_s"])
    coherent = coherent_two_packet_enabled()
    for k in np.flatnonzero(keep):
        i = candidates[k]
        sl = slice(offsets[i], offsets[i+1])
        valid = packets[sl, 13] == 1
        events, predictions = packets[sl][valid], routes[sl][valid]
        strike = int(np.rint(truth[i, 0] / DT))
        # Only commands available at or before the contact tick can influence this sample.
        countdown = strike - np.arange(STRIKE_FRAME + 1)
        revisions = replay_revision_info(packets[sl], cfg, DT) if coherent else {}
        seqs = [timeline(events, cfg, ticks=strike + 1, pose=pose, early_prepare=True, routes=predictions, **revisions)
                for pose in range(poses)]
        codes = np.array([int(seq[-1, 10]) for seq in seqs])
        if (codes == 0).any():
            counters["no_public_lock"] += 1
            continue
        if not passed[k, codes - 1].all():
            counters["locked_without_teacher"] += 1
            continue
        pose_tables = np.stack([seq[countdown.clip(min=0)] for seq in seqs])
        pose_tables[:, countdown < 0] = 0.
        pose_tables[:, :, 6] -= strike*DT
        tables.append(pose_tables)
        seq = seqs[0]
        public = np.flatnonzero(seq[:, 9])
        sides = seq[public, 1] <= cfg["split_y"]
        reverse.append(np.any(sides != sides[0]))
        visible = np.flatnonzero(seq[:, 11])
        first_side.append(1 if int(seq[visible[0], 11]) % 2 == 1 else -1)
        notice.append(truth[i, 0] - public[0]*DT)
        locks.append([truth[i, 0] - np.flatnonzero(s[:, 8])[0]*DT for s in seqs])
        latest.append(codes - 1)
        selected.append(k)
        captures.append(strike)
    sel = np.array(selected, dtype=int)
    ix = candidates[sel]
    n = len(ix)
    return dict(row=rows[ix], parent=parent[ix], pos=np.column_stack((np.full(n,.58), truth[ix,2]+.4225,
                    truth[ix,3]+.76)).astype("f4"), incoming=incoming[ix].astype("f4"), cmd=velocity[ix].astype("f4"),
                arrival=truth[ix,0], contact_offset=(truth[ix,0]-np.asarray(captures)*DT).astype("f4"),
                start=(np.minimum(STRIKE_FRAME, captures)*DT).astype("f4"), notice=np.asarray(notice,"f4"),
                locks=np.asarray(locks,"f4").reshape(n,poses), codes=np.asarray(latest,"i1").reshape(n,poses),
                first_side=np.asarray(first_side,"i1"), revision=np.asarray(reverse,bool),
                parameters=ik["parameters"][sel], tables=np.asarray(tables,"f4").reshape(n,poses,STRIKE_FRAME+1,12),
                counters=np.array(json.dumps(counters)),
                **({"coherent_two_packet": True} if coherent else {}))


def shard_zone(z):
    return [float(v) for v in z["backhand_zone"]] if "backhand_zone" in z.files else []


def assemble(shards, destination, stages, selector_sha, zone=()):
    destination.parent.mkdir(parents=True, exist_ok=True)
    published = destination / "manifest.json"
    if published.is_file():
        meta = json.loads(published.read_text())
        if (meta.get("coherent_two_packet", False) != coherent_two_packet_enabled()
                or meta.get("first_packet_position_margin_m") != FIRST_PACKET_POSITION_MARGIN_M
                or meta.get("backhand_zone", []) != list(zone)
                or meta["stages"] != stages or meta["selector_sha256"] != selector_sha):
            raise ValueError(f"Another training bank is already published at {destination}")
        for key, digest in meta["sha256"].items():
            if sha(destination / (key + ".npy")) != digest:
                raise ValueError(f"Published training array failed verification: {key}")
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        candidate = Path(staging) / "bank"
        candidate.mkdir()
        write_bank(shards, candidate, stages, selector_sha, zone)
        try:
            candidate.rename(destination)
        except OSError:
            if not published.is_file():
                raise
            if (candidate / "manifest.json").read_bytes() != published.read_bytes():
                raise ValueError(f"A different training bank was published at {destination}")


def write_bank(shards, destination, stages, selector_sha, zone=()):
    counts, totals, xyz = [], {}, {}
    for sh in shards:
        with np.load(sh) as z:
            if bool(z.get("coherent_two_packet", False)) != coherent_two_packet_enabled():
                raise ValueError(f"Receiver rules differ from packed shard: {sh}")
            if shard_zone(z) != list(zone):
                raise ValueError(f"Forced-backhand zone differs from packed shard: {sh}")
            counts.append(len(z["row"]))
            for k, v in json.loads(str(z["counters"])).items():
                totals[k] = totals.get(k, 0) + v
            if not xyz:
                xyz = {k: (z[k].shape[1:], z[k].dtype) for k in z.files
                       if k not in ("counters", "flight_sha", "ik_sha", "coherent_two_packet", "backhand_zone")}
    if not sum(counts):
        raise ValueError("No verified public flights")
    arrays = {k: np.lib.format.open_memmap(destination / (k+".npy"), "w+", dtype, (sum(counts),*shape))
              for k,(shape,dtype) in xyz.items()}
    start = 0
    for sh, n in zip(shards, counts):
        with np.load(sh) as z:
            for k, v in arrays.items():
                v[start:start+n] = z[k]
        start += n
    for a in arrays.values():
        a.flush()
    rows, parents = arrays["row"], arrays["parent"]
    if len(np.unique(rows)) != len(rows) or ((parents * 2654435761 % 4294967296) % 5 == 0).any():
        raise ValueError("Duplicate launch or evaluation parent")
    totals.update(added=len(rows), parents=len(np.unique(parents)),
                  by_locked_ready_pose=[np.bincount(arrays["codes"][:,i], minlength=6).tolist() for i in range(arrays["codes"].shape[1])],
                  by_verified_stroke=np.isfinite(arrays["parameters"][:,:,0]).sum(0).tolist())
    meta = dict(version=2, first_packet_position_margin_m=FIRST_PACKET_POSITION_MARGIN_M, totals=totals, stages=stages, selector_sha256=selector_sha,
                calibration=sha(six.ASSETS / "contract_v2.json"), clock=sha(six.ASSETS / "contract_v3.json"),
                motion=sha(six.ASSETS / "manifest.json"), sha256={k:sha(destination/(k+".npy")) for k in arrays})
    tmp = destination / "manifest.tmp"
    if coherent_two_packet_enabled():
        meta["coherent_two_packet"] = True
    if zone:
        meta["backhand_zone"] = list(zone)
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, destination / "manifest.json")
    print("complete", totals, "manifest sha256", sha(destination/"manifest.json"), flush=True)


def _init_worker(runs, output, digest, zone, cfg, old_stream, offset):
    global _inputs
    _inputs = runs, output, StrokeSelector(digest, zone, v11=cfg.get("v11", False)), zone, cfg, old_stream, offset


def _worker(number):
    runs, output, selector, zone, cfg, old_stream, offset = _inputs
    flight = runs / "flights" / f"flight-{number:05d}.npz"
    ik = runs / "ik" / f"ik-{number:05d}.npz"
    dest = output / f"pack-{number:05d}.npz"
    fs, ks = sha(flight), sha(ik)
    if dest.exists():
        with np.load(dest) as z:
            if str(z["flight_sha"]) != fs or str(z["ik_sha"]) != ks or shard_zone(z) != zone:
                raise ValueError(f"Package inputs changed: {dest}")
        return dest
    with np.load(flight) as z, np.load(ik) as k:
        if str(k["flight_sha"]) != fs:
            raise ValueError(f"IK input differs: {ik}")
        part = pack(z, k, selector, cfg, old_stream, offset)
    save_shard(dest, **part, backhand_zone=np.array(zone, np.float64),
               flight_sha=np.array(fs), ik_sha=np.array(ks))
    return dest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Store derived packing shards and bank separately from the source run")
    parser.add_argument("--backhand-zone", type=float, nargs=3, default=[], metavar=("Y_LO", "Y_HI", "Z_MIN"),
                        help="Force the selector's forehands to backhands in this public HOME y / world z zone "
                             "(the training recipe's verified_backhand_zone)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel repacking of a complete IK run")
    parser.add_argument("--adaptive", action="store_true", help="v6 short-notice and dual-zone receiver")
    parser.add_argument("--smooth-forehands", action="store_true", help="v7 spatial and preparation hysteresis")
    parser.add_argument("--reachable", action="store_true", help="v8 learned support and causal confidence")
    parser.add_argument("--v11", action="store_true", help="Replay V11 locks and atomic revisions")
    args=parser.parse_args()
    if args.v11:
        args.reachable = True
    if args.reachable:
        args.smooth_forehands = True
    if args.smooth_forehands:
        args.adaptive = True
    if args.adaptive and not coherent_two_packet_enabled():
        parser.error("v6 requires coherent two-packet updates")
    zone=list(backhand_zone(args.backhand_zone))
    runs=args.run
    destination = args.output or runs
    output=destination/"packing"
    output.mkdir(parents=True, exist_ok=True)
    manifest=json.loads((runs/"flights/manifest.json").read_text())
    cfg=json.loads((six.ASSETS/"contract_v2.json").read_text())
    cfg["smooth_forehands"] = args.smooth_forehands
    cfg["reachable"] = args.reachable
    old_stream=[]
    with np.load(six.FT48) as z:
        offset=len(z["qualified"])
    for group in ("train", "train_boundary", "heldout"):
        with six.flight_archive(group) as z:
            old_stream.extend(z["rows"][z["match"]]+offset)
    old_stream=np.unique(old_stream)
    sel_sha=sha(REACHABLE_TREE if args.reachable else ADAPTIVE_TREE if args.adaptive else TREE)
    selector=StrokeSelector(sel_sha, zone, v11=args.v11)
    if args.v11:
        from supermimic_hope.core import ft48_v11
        ft48_v11.receiver(cfg)
    stages={k:sha(runs/k/"manifest.json") for k in ("flights","ik")}
    if args.smooth_forehands:
        stages["receiver"] = "reachable-v8" if args.reachable else "smooth-v7"
    if args.v11:
        stages.update(receiver="v11", calibration_v11=sha(Path(ft48_v11.__file__)))
    context=dict(**stages,pack=sha(Path(__file__)),selector=sel_sha,calibration=sha(six.ASSETS/"contract_v2.json"),
                 timeline=sha(Path(timeline.__code__.co_filename)))
    stamp=output/"context.json"
    if coherent_two_packet_enabled():
        context["coherent_two_packet"] = True
    if zone:
        context["backhand_zone"] = zone
    if args.adaptive and not stamp.exists() and any(output.glob("pack-*.npz")):
        raise ValueError("Cannot reuse unversioned shards with the v6 receiver")
    if stamp.exists() and json.loads(stamp.read_text())!=context:
        raise ValueError("Packing context changed")
    stamp.write_text(json.dumps(context,indent=2))
    shards=[]
    count = (manifest["candidates"]+manifest["chunk"]-1)//manifest["chunk"]
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                 initargs=(runs, output, sel_sha, zone, cfg, old_stream, offset)) as pool:
            for n, path in enumerate(pool.map(_worker, range(count)), 1):
                shards.append(path)
                if n % 40 == 0:
                    print(n, "/", count, flush=True)
        assemble(shards,destination/"bank",stages,sel_sha,zone)
        return
    for number in range(count):
        flight=runs/"flights"/f"flight-{number:05d}.npz"
        ik=runs/"ik"/f"ik-{number:05d}.npz"
        while not ik.exists():
            time.sleep(2)
        dest=output/f"pack-{number:05d}.npz"
        shards.append(dest)
        if dest.exists():
            with np.load(dest) as z:
                if str(z["flight_sha"])!=sha(flight) or str(z["ik_sha"])!=sha(ik) or shard_zone(z)!=zone:
                    raise ValueError(f"Package inputs changed: {dest}")
            continue
        with np.load(flight) as z, np.load(ik) as t:
            if str(t["flight_sha"])!=sha(flight):
                raise ValueError(f"IK input differs: {ik}")
            part=pack(z,t,selector,cfg,old_stream,offset)
        extra=dict(backhand_zone=np.array(zone,np.float64)) if zone else {}
        save_shard(dest,**part,**extra,flight_sha=np.array(sha(flight)),ik_sha=np.array(sha(ik)))
        print(number,"ready",len(part["row"]),part["counters"],flush=True)
    assemble(shards,destination/"bank",stages,sel_sha,zone)


if __name__=="__main__":
    main()
