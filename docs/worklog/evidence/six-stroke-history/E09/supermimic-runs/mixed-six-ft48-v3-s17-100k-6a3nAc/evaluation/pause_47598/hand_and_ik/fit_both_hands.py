"""Refit the same FT48 tuple using both hands with the six committed stroke clips."""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
for arg in ("package", "nohope", "out"):
    parser.add_argument(arg, type=Path)
args = parser.parse_args()
sys.path[:0] = [str(args.package), str(args.package / "tools/real")]
import train  # configure paths for the original model and simulator
from supermimic_hope import a3 as _active_model
from supermimic_hope.core import task as _active_task
import build_mixed_six as builder
from build_mixed_six import six

waist_ids = [2, 5, 8]
choices = [(0,0,0), (0,0,.18), (0,-.09,.25), (-.18,-.08,.23), (.18,.12,-.12),
           (.28,.18,-.18), (-.18,.16,-.12), (.30,-.10,.10), (0,.25,0)]
offsets = [(0.,0.),(.04,.12),(-.04,0.),(.055,0.),(-.055,.04),(-.06,-.04)]

def init():
    global fit_bank
    # The original fitter resolves its anchor bank through the imported WBT location.
    _active_task.WBT = args.nohope / "hope_training/whole_body_tracking"
    import supermimic_hope.core as active_core
    active_core.__path__.append(str(args.nohope / "hope_training/supermimic_hope/supermimic_hope/core"))
    builder.setup_solver(args.nohope)
    import build_planner_six as b
    fit_bank = {}
    for family, original in enumerate(builder.fits):
        b.ASSETS = six.BASE if family in (0,1,3) else six.ASSETS
        fit_bank[family] = []
        for angles in choices:
            torso = np.array(angles, dtype=float)
            if not torso.any():
                fit_bank[family].append((torso,original));continue
            fit=b.Fit(family,original.anchors,original.initial,(original.trace.model,original.trace.data))
            q=fit.trace.clip["joint_pos"];v=fit.trace.clip["joint_vel"]
            a,_,da,_=fit.trace.weights
            q[:,waist_ids]+=a*torso
            v[:,waist_ids]+=da*torso
            if (q[:,waist_ids]<b.a3.QDES_LO[waist_ids]).any() or (q[:,waist_ids]>b.a3.QDES_HI[waist_ids]).any():
                continue
            frame=b.STRIKE_FRAME
            fit.q[waist_ids],fit.v[waist_ids]=q[frame,waist_ids],v[frame,waist_ids]
            fit.base[fit.idx["qpos"][waist_ids]]=fit.q[waist_ids]
            fit.speed[fit.idx["dof"][waist_ids]]=fit.v[waist_ids]
            fit_bank[family].append((torso,fit))

def search(job):
    row,f,point,cmd,vin,spin=job
    candidates=[];attempts=0
    for torso,fit in fit_bank[f]:
        for offset,lift in offsets:
            attempts+=1
            solved=fit.fit(point,cmd,vin,spin,offset,lift,arm_limit=1.2)
            if solved is not None and abs(solved[7][1]+.34)<.7325:
                candidates.append((row,f,solved[1],solved[2],torso,solved[6],solved[7]))
                break  # separate waist seeds; only one candidate per successful seed
        if len(candidates)>=4:break
    return row,f,attempts,candidates

def main():
    import csv
    rows=[132640,159470,223363,192614,246773,138684,236772]
    with np.load(six.FT48) as ft:
        keys=["target_position_offset","target_velocity","incoming_velocity","incoming_spin"]
        data={key:ft[key][rows].astype(float) for key in keys}
    jobs=[(row,f,*(data[key][j] for key in keys)) for j,row in enumerate(rows) for f in range(6)]
    init()  # initialize once; child workers own their MuJoCo data after forking
    with mp.get_context("fork").Pool(5) as pool:
        results=list(pool.imap_unordered(search,jobs,chunksize=1))
    solutions=[candidate for *_,group in sorted(results) for candidate in group]
    with (args.out/"ik_search.csv").open("w") as handle:
        writer=csv.writer(handle);writer.writerow(["row","family","seeds_tried","source_candidates"])
        for row,f,n,good in sorted(results):writer.writerow([row,f,n,len(good)])
    keys=["raw","family","delta_q","delta_dq","waist","net_margin_source","landing_source"]
    np.savez_compressed(args.out/"ik_candidates.npz",**{k:np.asarray(v) for k,v in zip(keys,zip(*solutions))})
    print(len(jobs),"row/stroke pairs;",len(solutions),"candidate reference clips",flush=True)

if __name__=="__main__":
    main()
