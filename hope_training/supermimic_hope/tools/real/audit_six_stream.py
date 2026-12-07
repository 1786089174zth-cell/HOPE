"""Measure actor-visible updates and missed hand corrections on matched native flights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import contract_file, contract_sha256, timeline


def audit(split, contract, early_prepare=False):
    # Diagnostic only. Let every supported side through until the existing 40 ms freeze.
    observe_both = {**contract, "clear_packets": 1000, "style_lock_lead_s": [0.0] * 6}
    observe_both.pop("pose_lock_lead_s", None)
    lead, correction_lead = [], []
    style_leads = []
    counts = dict.fromkeys((
        "matched", "no_snapshot", "seen", "revised", "locked_on_first_tick",
        "wrong_first", "wrong_first_locked_correct", "locked_wrong", "style_locked", "correct_style", "hand_before_style",
        "wrong_first_later_correct_if_unlocked", "wrong_first_final_correct_if_unlocked",
        "stroke_available_on_first_packet", "provisional_stroke_changed",
        "far_left_matched", "far_left_seen", "far_right_matched", "far_right_seen",
    ), 0)
    with mixed_six.flight_archive(split) as archive:
        packets, offsets = archive["packets"], archive["offsets"]
        truth, match = archive["truth"], archive["match"]
        ys = truth[match, 2] - contract["home_y"]
        for i in np.flatnonzero(match):
            flight = packets[offsets[i]:offsets[i + 1]]
            events = flight[flight[:, 13] == 1]
            y = truth[i, 2] - contract["home_y"]
            correct_fh = y <= contract["split_y"]
            strike = truth[i, 0]
            # Match CausalBank's 50 Hz observation horizon including the nominal strike tick.
            ticks = int(np.rint(strike / .02)) + 1
            seq = timeline(events, contract, ticks=ticks, early_prepare=early_prepare)
            visible = np.flatnonzero(seq[:, 9])
            counts["matched"] += 1
            counts["no_snapshot"] += int(len(flight) == 0)
            counts["far_left_matched"] += int(y >= .5)
            counts["far_right_matched"] += int(y < -.8)
            if not len(visible):
                continue
            first = visible[0]
            seen = seq[visible]
            counts["stroke_available_on_first_packet"] += int(seen[0, 10] > 0 or (early_prepare and seen[0, 11] > 0))
            if early_prepare:
                chosen = np.where(seen[:, 10] > 0, seen[:, 10], seen[:, 11])
                counts["provisional_stroke_changed"] += int(np.any(chosen != chosen[0]))
            counts["seen"] += 1
            counts["far_left_seen"] += int(y >= .5)
            counts["far_right_seen"] += int(y < -.8)
            lead.append(strike - first * .02)
            counts["revised"] += int(np.any(np.abs(np.diff(seen[:, :7], axis=0)) > 1e-6))
            counts["locked_on_first_tick"] += int(seen[0, 8] != 0)
            locked = seen[-1, 8]
            style = int(seen[-1, 10])
            if style:
                counts["style_locked"] += 1
                counts["correct_style"] += int(style == mixed_six.styles(y) + 1)
                style_tick = np.flatnonzero(seq[:,10])[0]
                counts["hand_before_style"] += int(np.flatnonzero(seq[:,8])[0] < style_tick)
                style_leads.append(strike - style_tick * .02)
            counts["locked_wrong"] += int(locked != 0 and (locked > 0) != correct_fh)
            if (seen[0, 1] <= contract["split_y"]) == correct_fh:
                continue
            counts["wrong_first"] += 1
            counts["wrong_first_locked_correct"] += int(locked != 0 and (locked > 0) == correct_fh)
            watch = timeline(events, observe_both, ticks=ticks)
            corrected = np.flatnonzero((watch[:, 9] > 0) & ((watch[:, 1] <= contract["split_y"]) == correct_fh))
            if len(corrected):
                counts["wrong_first_later_correct_if_unlocked"] += 1
                correction_lead.append(strike - corrected[0] * .02)
            counts["wrong_first_final_correct_if_unlocked"] += int((watch[-1, 1] <= contract["split_y"]) == correct_fh)
    return {
        **counts,
        "no_public_command": counts["matched"] - counts["seen"],
        "stroke_lock_lead_median_s": float(np.median(style_leads)) if style_leads else None,
        "first_lead_median_s": float(np.median(lead)) if lead else None,
        "first_correct_lead_if_unlocked_median_s": float(np.median(correction_lead)) if correction_lead else None,
        "true_y_range_m": [float(ys.min()), float(ys.max())],
    }


def compare_spin(binary):
    from causal_bank import camera_tracks, launches, native

    _, _, _, position, velocity, spin, _, _ = launches(12, 17, "train")
    tracks, _, _ = camera_tracks(position, velocity, spin, 1., 18)
    differences = []
    for track in tracks:
        baseline = native(binary, track, "first-valid-ft48-estimator")
        field = native(binary, track, "first-valid-ft48-spin")
        np.testing.assert_array_equal(baseline[:, :13], field[:, :13])
        valid = (baseline[:, 13] == 1) & (field[:, 13] == 1)
        if valid.any():
            differences.append(np.linalg.norm(field[valid, 14:17] - baseline[valid, 14:17], axis=1))
    speeds = np.concatenate(differences)
    return {
        "sampled_training_flights": len(tracks),
        "flights_with_paired_commands": len(differences),
        "paired_commands": len(speeds),
        "speed_vector_difference_over_0p01_mps": int((speeds > .01).sum()),
        "speed_vector_difference_median_mps": float(np.median(speeds)),
        "speed_vector_difference_p90_mps": float(np.quantile(speeds, .9)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spin-binary", type=Path, help="Also compare racket solves using this native replay binary")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--legacy", action="store_true", help="Score the original single lock six-stroke contract")
    version.add_argument("--v2", action="store_true", help="Score the two-stage policy without first-packet preparation")
    args = parser.parse_args()
    early_prepare = not (args.legacy or args.v2)
    contract_path = contract_file(mixed_six.ASSETS, revised=not args.legacy)
    config = json.loads(contract_path.read_text())
    result = {
        "contract_sha256": contract_sha256(mixed_six.ASSETS, not args.legacy, early_prepare),
        "regular_training": audit("train", config, early_prepare),
        "heldout": audit("heldout", config, early_prepare),
    }
    if args.spin_binary:
        result["return_spin_ablation"] = compare_spin(args.spin_binary.resolve())
    print(json.dumps(result, indent=2))
