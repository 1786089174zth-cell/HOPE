"""Package a separate V13 overlay with a train-only public hand-lock lookup."""
from pathlib import Path
import argparse
import shutil
import json

import numpy as np

from supermimic_hope.core import ft48_v13 as v
from supermimic_hope.core.ft48_v11 import receiver
from supermimic_hope.core.ft48_v12 import read_part


def smooth(count):
    # Separable 1:2:1 smoothing in position only. Never cross speed bins.
    x = count.reshape(*v.SHAPE,-1)
    for axis in (0,1):
        pad = [(0,0)]*5
        pad[axis] = (1,1)
        a = np.pad(x,pad)
        x = (np.take(a,np.arange(x.shape[axis]),axis=axis) + 2*x +
             np.take(a,2+np.arange(x.shape[axis]),axis=axis))/4
    return x.reshape(v.SIZE,-1)


def publish(build, root):
    root.mkdir(exist_ok=False,parents=True)
    bank = v.ASSETS/"v12_bank.json"
    manifest = json.loads(bank.read_text())
    idx = dict(schema=1,bank=v.file_sha(bank),teachers={})
    masses = np.zeros((v.SIZE,1))
    total = np.zeros((v.SIZE,6))
    train_ids = []
    for name,sha in manifest['files'].items():
        target = root/("candidates_"+name)
        shutil.copyfile(build/target.name,target)
        idx["teachers"][name] = v.file_sha(target)
        d = read_part(v.ASSETS/name,sha,"train")
        with np.load(target) as data:
            if str(data["source_sha256"]) != sha:
                raise ValueError(name)
            rows = data["row"]
            take = (rows*2654435761%2**32)%5 != 0
            np.testing.assert_array_equal(rows[take],d["row"])
            train_ids.append(rows[take])
            all_ok = data["available"]
            if np.any(data["after"] != 12,where=all_ok):
                raise ValueError("Failed to re-certify an original teacher")
            ok = all_ok[take]
            p = np.zeros((*all_ok.shape,17),"f4")
            p[all_ok] = data["params"]
            p = p[take]
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite candidate")
        # Quality surrogate for a *verified* motion, not a probability of success.
        # All unsafe candidates contribute zero. Prefer smaller shoulder/wrist and
        # arm-rate corrections. The nominal 1.2 rad and 10 rad/s are solver caps.
        arm = np.abs(p[:,:,3:10]).max(2)/1.2
        rate = np.abs(p[:,:,10:17]).max(2)/10.
        quality = ok * (100-12*np.square(arm)-12*np.square(rate))
        # Each source contributes unit mass in total, not three independent balls.
        for pose in range(3):
            ticks,first,_ = v.latch(d["tables"][:,pose],.02)
            keys = v.cell(first[:,1:6])
            visible = (ticks>=0)&(keys>=0)
            np.add.at(masses[:,0],keys[visible],1./3)
            np.add.at(total,keys[visible],quality[visible]/3.)
    if len(np.unique(np.concatenate(train_ids))) != sum(manifest['splits']['train']['groups']):
        raise ValueError("Duplicate or missing calibration rows")
    n = smooth(masses)
    scores = np.rint(np.where(n>=12,smooth(total)/n.clip(min=1),0)).clip(0,100).astype('u1')
    cfg = receiver(json.loads((v.ASSETS/"contract_v2.json").read_text()))
    lead = np.rint(1000*np.array(cfg["pose_lock_lead_s"])).astype("i4")
    np.savez_compressed(root/"route.npz",scores=scores,lead_ms=lead,mass=n)
    idx["route"] = v.file_sha(root/"route.npz")
    (root/"index.json").write_text(json.dumps(idx,indent=2)+"\n")
    print(v.file_sha(root/"index.json"), "populated",int((n>=12).sum()),"of",v.SIZE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build",type=Path)
    parser.add_argument("--output",type=Path,default=v.ROOT)
    args = parser.parse_args()
    publish(args.build,args.output)
