"""Rebuild the packet selector from TRAIN labels. Only rebuilding needs scikit-learn."""
import sys
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six, verified_strokes


def main(adaptive=False):
    bank, adapter, rows, _, _, _ = mixed_six.load_bank("train", revised=True, early_prepare=True)
    eligible, _ = mixed_six.ik_eligibility("train", rows)
    pairs, params = verified_strokes.teacher_arrays("train", rows, eligible)
    pairs = pairs[eligible]
    original = adapter["family"][eligible]
    # Original when feasible, else prefer the same hand. Within a hand use the smallest pose correction.
    cost = np.linalg.norm(params[pairs, :10], axis=2)
    other_hand = (np.arange(6) % 2) != original[:, None] % 2
    any_same = ((pairs > 0) & ~other_hand).any(axis=1)
    cost[(pairs == 0) | (any_same[:, None] & other_hand)] = np.inf
    preferred = np.where(pairs[np.arange(len(pairs)), original] > 0, original, cost.argmin(axis=1))
    features = np.column_stack((bank["target_position_offset"][:, 1:], bank["target_velocity"]))[eligible]
    if adaptive:
        # Train split only. Prefer compact strokes, then certified alternatives on that side.
        # Explicitly count holes, never treat a different stroke as a valid demonstration.
        for mask, order in zip(verified_strokes.preferred_zones(features.astype(np.float32)),
                               ((1, 5, 3), (0, 2, 4))):
            available = pairs[:, order] != 0
            selected = np.asarray(order)[available.argmax(axis=1)]
            preferred[mask] = selected[mask]
            print("zone rows / missing teacher", mask.sum(), (mask & ~available.any(axis=1)).sum())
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
    np.savez_compressed(verified_strokes.ADAPTIVE_TREE if adaptive else verified_strokes.TREE, nodes=nodes)
    print(f"{len(pred)} training commands, {len(nodes)} nodes, depth {tree.max_depth}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive", action="store_true")
    main(parser.parse_args().adaptive)
