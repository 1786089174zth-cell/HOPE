"""Paired v6/v7/v8 observed packet decisions. No actor, physical score or oracle in the receiver."""
import argparse
import json
from pathlib import Path

import numpy as np

from supermimic_hope.core import causal_stream as cs, mixed_six as six, verified_strokes as vs


def replay(split, smooth, reachable=False):
    cfg = json.loads((six.ASSETS/"contract_v2.json").read_text())
    cfg["smooth_forehands"] = smooth
    cfg["reachable"] = reachable
    selector = vs.StrokeSelector(six.sha(vs.REACHABLE_TREE if reachable else vs.ADAPTIVE_TREE))
    with six.flight_archive(split) as bank:
        offset = None
        if split.startswith("heldout"):
            _, _, raw, _, _, offset = six.load_bank("heldout", revised=True, early_prepare=True)
            eligible, _ = six.ik_eligibility("heldout", raw)
            pairs, _ = vs.teacher_arrays("heldout", raw, eligible)
            ids = np.searchsorted(raw, offset + bank["rows"])
            np.testing.assert_array_equal(raw[ids[bank["match"]]], (offset+bank["rows"])[bank["match"]])
        offsets, packets, truth = bank["offsets"], bank["packets"], bank["truth"]
        matched = np.flatnonzero(bank["match"])
        labels = selector.predict(np.c_[truth[matched, 2]-cfg["home_y"], truth[matched, 3]+cfg["table_z"],
                                        bank["target_velocity"][matched]])
    routes = selector.packet_routes(packets, cfg)
    rows = []
    for i, label in zip(matched, labels):
        sl = slice(offsets[i], offsets[i+1])
        flight = packets[sl]
        valid = flight[:, 13] == 1
        seq = cs.timeline(flight[valid], cfg, ticks=1+int(np.rint(truth[i, 0]/.02)),
                          routes=routes[sl][valid], early_prepare=True, **cs.replay_revision_info(flight, cfg))
        locked = np.flatnonzero(seq[:, 8])
        final = np.flatnonzero(seq[:, 10])
        if not len(final):
            continue
        assert len(set(seq[locked, 8])) == 1 and len(set(seq[final, 10])) == 1
        shown = (seq[:, 9] > 0) & ((seq[:, 8] != 0) | (seq[:, 6]-np.arange(len(seq))*.02 <= .60+1e-8))
        if reachable:
            shown = seq[:, 8] != 0
        codes = np.where(seq[:, 10], seq[:, 10], seq[:, 11])[shown].astype(int)
        hand = truth[i, 0] - locked[0]*.02
        stroke = truth[i, 0] - final[0]*.02
        correct = codes[-1] == label+1
        ready = hand >= cfg["pose_lock_lead_s"][0][label] and stroke >= cfg["style_switch_lead_s"][0][label]
        certified = 0 if offset is None else int(pairs[ids[i], codes[-1]-1] > 0)
        # Hand-only to specific is a commitment, not switching an already announced stroke.
        switches = np.count_nonzero(np.diff(codes)) if not reachable else np.count_nonzero(np.diff(codes%2))
        rows.append([i, codes[-1]%2 == (label+1)%2, correct, correct and ready,
                     np.count_nonzero(np.diff(codes%2)), switches, hand, stroke, certified])
    data = np.asarray(rows)
    return data[:, 0], dict(matched=len(matched), locked=len(rows),
        certified=int(data[:,8].sum()) if offset is not None else None, hand_match=int(data[:,1].sum()),
        stroke_match=int(data[:,2].sum()), matched_in_budget=int(data[:,3].sum()),
        hand_switches=int(data[:,4].sum()), stroke_switches=int(data[:,5].sum()),
        median_hand_ms=round(1000*np.median(data[:,6])), median_stroke_ms=round(1000*np.median(data[:,7])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not cs.coherent_two_packet_enabled():
        parser.error("Enable coherent two-packet replay")
    result = {}
    for name in ("heldout", "heldout_late", "train_boundary"):
        ids, old = replay(name, False)
        paired, new = replay(name, True)
        np.testing.assert_array_equal(ids, paired)
        paired, current = replay(name, True, True)
        np.testing.assert_array_equal(ids, paired)
        result[name] = dict(v6=old, v7=new, v8=current)
        print(name, old, new, current, flush=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
