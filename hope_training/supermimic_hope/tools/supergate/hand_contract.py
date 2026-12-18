"""Resolve public hand bands before launching Native. Historical runs are opt-in."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def contract(bundle, protocol="auto", split=None, reach=None):
    path = Path(bundle)/"planner/mixed_six.json"
    model = Path(bundle)/"exported/policy.onnx"
    if protocol not in ("historical", "auto", "aligned"):
        raise ValueError("Unknown protocol")
    if protocol == "historical":
        plan = {}
    else:
        plan = json.loads(path.read_text())["hope_planner"]["ros__parameters"] if path.exists() else {}
    # Keep legacy non-V12 launchers independent of ONNX when explicitly requested.
    if protocol != "historical":
        try:
            import onnx
        except ImportError as exc:
            raise RuntimeError("Set SUPERGATE_META_PYTHON to the bundle exporter Python (onnx required)") from exc
        items = onnx.load(str(model), load_external_data=False).metadata_props
        meta = {item.key: item.value for item in items}
        if len(meta) != len(items):
            raise ValueError("Duplicate ONNX metadata")
        is_v12 = "ft48_v12_bank" in meta
        if is_v12 != bool(plan.get("ft48_v12")):
            raise ValueError("V12 planner JSON and ONNX generation mismatch")
        if protocol == "aligned" and not is_v12:
            raise ValueError("No V12 hand contract")
    else:
        is_v12 = False
    if is_v12:
        bounds = list(map(float, meta["causal_hand_bounds"].split(",")))
        if len(bounds)!=3 or not all(map(math.isfinite,bounds)) or not bounds[0] < bounds[1] < bounds[2]:
            raise ValueError("Invalid ONNX hand bounds")
        boxes = [list(map(float,box.split(","))) for box in meta["hitter_pure_pos_support_per_clip"].split(";")]
        if len(boxes)!=2 or any(len(box)!=6 or not all(map(math.isfinite,box)) for box in boxes):
            raise ValueError("Invalid clip support")
        pivot = bounds[1]
        left, f = plan["swing_side_fh_y_range"]
        b, right = plan["swing_side_bh_y_range"]
        if (plan["swing_side_reference_mode"] != "session_home_v1" or
                plan["swing_side_hysteresis_y"] != 0 or
                boxes[0][2:4]!=[left,f] or boxes[1][2:4]!=[b,right] or
                not f == b == pivot == plan["swing_side_split_y"] or
                not left < bounds[0] < bounds[2] < right):
            raise ValueError("Planner HOME, side, support or split differs from ONNX")
        if split and float(split) != pivot:
            raise ValueError("Conflicting split override. Use historical explicitly for a baseline.")
        # Do not expand the historical Native support when isolating the split error.
        lo, hi = map(float,(reach or "-0.92,0.64").split(","))
        if lo < left or hi > right:
            raise ValueError("Native support exceeds planner support")
        name = "aligned"
    else:
        lo, hi = map(float,(reach or "-0.92,0.64").split(","))
        pivot = float(split or "-0.34")
        name = "historical"
    if not all(map(math.isfinite,(lo,pivot,hi))) or not lo < pivot < hi:
        raise ValueError("Invalid reach/split")
    # Native uses two closed intervals with a separate overlap tie-breaker.
    # Match Runner's y <= split exactly, including the two adjacent doubles.
    start = math.nextafter(pivot,math.inf) if is_v12 else pivot
    if not start < hi:
        raise ValueError("Empty backhand band")
    return dict(protocol=name, split=pivot, fh=f"{lo},{pivot}", bh=f"{start},{hi}",
                model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                planner_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if is_v12 else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--protocol", default="auto")
    ap.add_argument("--split")
    ap.add_argument("--reach")
    ap.add_argument("--receipt",type=Path)
    args = ap.parse_args()
    data = contract(args.bundle,args.protocol,args.split,args.reach)
    if args.receipt:
        with args.receipt.open("x") as f:
            json.dump(data,f,indent=2)
    print(data["fh"],data["bh"],data["protocol"])
