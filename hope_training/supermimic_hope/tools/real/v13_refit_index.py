"""Publish, validate and checksum a sidecar from the V13 offline solvers."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np

from supermimic_hope.core import ft48_v13 as v
from supermimic_hope.core.ft48_v12 import Flights



def combine(parts, target):
    target.mkdir(parents=True,exist_ok=False)
    for name,sha in json.loads((v.ASSETS/"v12_bank.json").read_text())["files"].items():
        sources=[]
        for source in parts:
            with np.load(source/name,allow_pickle=False) as d:
                if str(d["source_sha256"])!=sha:
                    raise ValueError("Mismatched V12 part")
                sources.append({k:d[k] for k in ("row","family","params")})
        joined={k:np.concatenate([d[k] for d in sources]) for k in sources[0]}
        if len(np.unique(joined["row"]))!=len(joined["row"]):
            raise ValueError("Refusing conflicting teacher replacements")
        np.savez_compressed(target/name,**joined,source_sha256=sha)


def publish(build, mode, root):
    dest = root/("v13_"+mode)
    if dest.exists():
        raise FileExistsError(dest)
    bank = v.ASSETS/"v12_bank.json"
    manifest = json.loads(bank.read_text())
    base = v.file_sha(bank)
    index = dict(schema=1,mode=mode,bank=base,teachers={})
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder)/dest.name
        tmp.mkdir()
        for name in manifest["files"]:
            shutil.copyfile(build/name,tmp/name)
            index["teachers"][name] = v.file_sha(tmp/name)
        (tmp/"index.json").write_text(json.dumps(index,indent=2)+"\n")
        digest = v.file_sha(tmp/"index.json")
        for split in ("heldout","train"):
            flights=Flights(base,split,"mixed")
            print(mode,split,v.attach_refit(flights,digest,base,mode,Path(folder)),flush=True)
            del flights
        tmp.rename(dest)
    print(dest,digest)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("wrist","approach","sequence"))
    p.add_argument("build",type=Path)
    p.add_argument("--root",type=Path,default=v.ASSETS)
    p.add_argument("--merge",type=Path,nargs="+")
    args=p.parse_args()
    if args.merge:
        if args.mode!="approach":
            p.error("Only merge disjoint sets of approach styles")
        combine(args.merge,args.build)
    publish(args.build,args.mode,args.root)
