"""Rebuild the packet selector from TRAIN labels. Only rebuilding needs scikit-learn."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six as six, verified_strokes as vs


def expansion(root, offset):
    manifest = json.loads((root/"flights/manifest.json").read_text())
    cfg = json.loads((six.ASSETS/"contract_v2.json").read_text())
    for i in range((manifest["candidates"]-1)//manifest["chunk"]+1):
        with np.load(root/f"flights/flight-{i:05d}.npz") as z, np.load(root/f"ik/ik-{i:05d}.npz") as ik:
            keep = z["match"]
            np.testing.assert_array_equal(ik["row"], offset + z["rows"][keep])
            if ((z["parent"][keep].astype("i8") * 2654435761 % 4294967296) % 5 == 0).any():
                raise ValueError("Evaluation parent in fit")
            truth = z["truth"][keep]
            x = np.c_[truth[:, 2]-cfg["home_y"], truth[:, 3]+cfg["table_z"], z["target_velocity"][keep]]
            yield x, ik["stage"] == 12


def main(root):
    bank, _, rows, _, _, offset = six.load_bank("train", revised=True, early_prepare=True)
    eligible, _ = six.ik_eligibility("train", rows)
    pairs, params = vs.teacher_arrays("train", rows, eligible)
    x = np.column_stack((bank["target_position_offset"][:, 1:], bank["target_velocity"]))
    old = six.sha(vs.ADAPTIVE_TREE)
    previous = vs.StrokeSelector(old).predict(x)
    vs.add_adaptive_teachers(rows, previous, pairs, params, old, six.sha(six.ASSETS/"adaptive_teachers.npz"))
    features, ok = x[eligible].astype("f4"), pairs[eligible] > 0
    more, passed = [np.concatenate(v) for v in zip(*expansion(root, offset))]
    all_x = np.concatenate((features, more[passed.any(1)])).astype("f4")
    all_ok = np.concatenate((ok, passed[passed.any(1)]))
    _, low = vs.preferred_zones(all_x)
    # Estimate support for each stroke. Prefer forehand when similarly supported.
    clf = DecisionTreeClassifier(max_depth=9, min_samples_leaf=48, random_state=17)
    clf.fit(all_x[low], all_ok[low].astype(int))
    support = np.stack([p[:, -1] if len(c)>1 else np.full(len(p), c[0])
                        for p, c in zip(clf.predict_proba(features), clf.classes_)], axis=1)
    preferred = previous[eligible].copy()
    high, low = vs.preferred_zones(features)
    miss = ~ok[np.arange(len(ok)), preferred]
    score = .1 * ((preferred[:, None] % 2) == (np.arange(6) % 2))
    score[low] += support[low]
    score[high, 1::2] += 1.
    score[:, :2] += .05
    score[~ok] = -np.inf
    preferred[low | miss] = score.argmax(1)[low | miss]
    print("legacy missing", miss.sum(), "low totals", np.bincount(preferred[low], minlength=6))
    if not ok[np.arange(len(ok)), preferred].all():
        raise ValueError("Uncertified label")
    model = DecisionTreeClassifier(random_state=17).fit(features, preferred)
    tree = model.tree_
    leaf = tree.children_left < 0
    if not np.array_equal(tree.children_left[~leaf], np.flatnonzero(~leaf) + 1):
        raise ValueError("Export requires preorder tree nodes")
    pred = model.predict(features)
    if not np.array_equal(preferred, pred):
        raise ValueError(f"{np.count_nonzero(preferred != pred)} conflicting train labels for public commands")
    nodes = np.column_stack((np.where(leaf, -1, tree.feature), np.where(leaf, 0., tree.threshold),
                             np.where(leaf, model.classes_[tree.value[:, 0].argmax(axis=1)], tree.children_right)))
    np.savez_compressed(vs.REACHABLE_TREE, nodes=nodes)
    print(f"{len(pred)} training commands, {len(nodes)} nodes, depth {tree.max_depth}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
