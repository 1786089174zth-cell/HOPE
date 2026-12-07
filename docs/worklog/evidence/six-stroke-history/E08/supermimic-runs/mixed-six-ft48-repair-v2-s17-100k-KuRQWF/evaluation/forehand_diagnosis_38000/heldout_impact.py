"""Diagnose the existing paired 192-ball rollout at the first collision of each hit."""
import argparse
import csv
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("package", type=Path)
ap.add_argument("evaluation", type=Path)
ap.add_argument("output", type=Path)
ap.add_argument("--iteration", type=int, default=45000)
args = ap.parse_args()
sys.path[:0] = [str(args.package), str(args.package / "tools/real")]
import paired_stream as ps
import check_window_landing as mesh

original_frame = ps.FourStrokeTask.frame
original_score = ps.score
original_contact, original_fly = mesh.paddle_contact, mesh.fly
score_count = 0
command_frames, velocity_frames, details = [], [], []


def record_command(self, state, previous, tape, noise=True):
    if score_count % 4 == 0:
        tick=int(self.k[0])
        if tick >= ps.STRIKE_FRAME - 15:
            velocity=self.racket(self.kin(state), tape["sign"])[1]
            velocity_frames.append(velocity.detach().cpu().numpy().copy())
        if tick >= ps.STRIKE_FRAME - 5:
            command_frames.append(tape["obs_tvel"].detach().cpu().numpy().copy())
    return original_frame(self, state, previous, tape, noise)


def inspect_impact(t, states, family, centers, incoming, spins, shifts, net_x, **kwargs):
    global score_count
    if score_count % 4 != 0:
        score_count += 1
        return original_score(t, states, family, centers, incoming, spins, shifts, net_x, **kwargs)
    import torch
    saved = {}

    def contact(vin, vel, normal, spin, **opts):
        saved.update(vin=vin, vel=vel, normal=normal, spin=spin)
        return original_contact(vin, vel, normal, spin, **opts)

    def fly(point, vo, wo, net_x, table_y):
        saved.update(point=point)
        return original_fly(point, vo, wo, net_x, table_y)

    mesh.paddle_contact, mesh.fly = contact, fly
    try:
        result = original_score(t, states, family, centers, incoming, spins, shifts, net_x, **kwargs)
    finally:
        mesh.paddle_contact, mesh.fly = original_contact, original_fly
    measured = kwargs["mesh_result"]
    ids = np.flatnonzero(measured["touch"][:,0])
    batch = [dict(contact=0, legal=0, face_angle_deg=None, speed_error_mps=None,
                  desired_speed_mps=None, speed_along_desired_mps=None, contact_vs_plane_s=None,
                  **{label+"_"+k:None for label in ("actual_v","desired_v") for k in "xyz"},
                  **{f"center_along_at_{ms}ms":None for ms in (-60,-40,-20,0,20,40,60,80)},
                  observed_landing_x=None, observed_landing_y=None, speed_only=None,
                  face_only=None, speed_and_face=None) for _ in states]
    if ids.size:
        assert len(command_frames) == len(t) and len(ids) == len(saved["point"])
        cmd_tick = np.searchsorted(t, measured["touch_time"][ids,0], side="right") - 1
        actual = saved["vel"]
        cmd = torch.as_tensor(np.stack(command_frames)[cmd_tick,ids], dtype=actual.dtype)
        want = cmd / torch.linalg.vector_norm(cmd,dim=1,keepdim=True)
        assert torch.isfinite(want).all()
        vt=(np.arange(len(velocity_frames))-15)*.02
        assert np.isclose(vt[-1],t[-1])
        speeds=np.einsum("tij,ij->ti",np.stack(velocity_frames)[:,ids],want.numpy())
        normal = saved["normal"]
        angle = torch.acos(torch.abs((normal*want).sum(dim=1)).clamp(0,1)).rad2deg()
        for j, i in enumerate(ids):
            batch[i].update(contact=1, face_angle_deg=angle[j].item(),
                            speed_error_mps=torch.linalg.vector_norm(cmd[j]-actual[j]).item(),
                            desired_speed_mps=torch.linalg.vector_norm(cmd[j]).item(),
                            speed_along_desired_mps=(actual[j]*want[j]).sum().item(),
                            contact_vs_plane_s=(measured["touch_time"][i,0]-kwargs["arrival_offset"][i]))
            for k,v,w in zip("xyz",actual[j].tolist(),cmd[j].tolist()):
                batch[i]["actual_v_"+k],batch[i]["desired_v_"+k]=v,w
            for ms in (-60,-40,-20,0,20,40,60,80):
                when=measured["touch_time"][i,0]+ms/1000
                if vt[0]<=when<=vt[-1]:
                    batch[i][f"center_along_at_{ms}ms"]=np.interp(when,vt,speeds[:,j])
        for label, speed, n in [("legal",actual,normal),("speed_only",cmd,normal),
                                ("face_only",actual,want),("speed_and_face",cmd,want)]:
            vo, wo = original_contact(saved["vin"],speed,n,saved["spin"],with_spin=True)
            xy,ok=original_fly(saved["point"],vo.numpy(),wo.numpy(),net_x,kwargs["table_y"])
            if label=="legal":
                np.testing.assert_array_equal(ok,measured["legal"][ids,0])
            for ix, (i, passed) in enumerate(zip(ids,ok)):
                batch[i][label] = int(passed)
                if label=="legal":
                    batch[i].update(observed_landing_x=xy[ix,0], observed_landing_y=xy[ix,1])
    command_frames.clear()
    velocity_frames.clear()
    details.extend(batch)
    score_count += 1
    return result


ps.FourStrokeTask.frame = record_command
ps.score = inspect_impact
with tempfile.TemporaryDirectory() as tmp:
    verify = Path(tmp)/"rollout.csv"
    ps.run(SimpleNamespace(checkpoint=args.evaluation/f"model_{args.iteration}.pt",
                           worlds=96,seed=37,limit=192,reference_actor=False,out=verify))
    with verify.open() as f: rerun=list(csv.DictReader(f))
with (args.evaluation/f"heldout_{args.iteration}.csv").open() as f: prior=list(csv.DictReader(f))
assert len(rerun)==len(prior)==768
for a,b in zip(rerun,prior):
    for key in ("row","mode","true_side"):
        if a[key]!=b[key]: raise ValueError((key,a,b))
combined=[]
reference = [r for r in prior if r["mode"]=="delayed"]
for base,original,metrics in zip((r for r in rerun if r["mode"]=="delayed"),reference,details):
    assert int(base["mesh_contact"])==metrics["contact"] and int(base["legal_return"])==metrics["legal"]
    combined.append({**base,**metrics,"previous_mesh_contact":original["mesh_contact"],
                     "previous_legal_return":original["legal_return"]})
assert len(combined)==len(details)==192
with args.output.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(combined[0]),lineterminator="\n")
    w.writeheader(); w.writerows(combined)
