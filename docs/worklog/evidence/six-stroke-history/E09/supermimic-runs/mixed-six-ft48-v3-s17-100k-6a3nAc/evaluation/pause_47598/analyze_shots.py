import argparse,csv,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
p=argparse.ArgumentParser();p.add_argument('pkg',type=Path);args=p.parse_args()
out=Path(__file__).resolve().parent
sys.path[:0]=[str(args.pkg),str(args.pkg/'tools/real'),str(out)]
import paired_stream
import check_window_landing as mesh
import torch
from replay_geometry import *
shots=rows(out/'completed_shots.csv')
ftimpact={ikey(r):r for r in rows(out/'contact_counterfactuals.csv') if num(r,'stream')==0}
w=defaultdict(list)
for line in np.load(out/'ft48_motion.npz')['windows']:w[int(line[0]),int(line[1])].append(line)
ft=[]
for r in shots:
    if num(r,'stream'):continue
    id=ikey(r);m=ftimpact.get(id);a=np.asarray(w[id])
    contact=int(num(r,'mesh_proxy_contact'));legal=int(num(r,'training_legal'));assert contact==bool(m)
    cross=len(a) and (a[:,3]>0).any()
    radial=float(a[a[:,3]>0,4].min()) if cross else None
    if len(a):assert bool(a[:,5].any())==bool(contact)
    reason=m['fault'] if contact else ('outside_blade' if cross else 'no_plane_crossing' if len(a) else 'no_window')
    ft.append(dict(env=id[0],serial=id[1],row=int(num(r,'row')),family=int(num(r,'family')),hand='forehand' if int(num(r,'family'))%2==0 else 'backhand',
                   contact=contact,legal=legal,fault=reason,min_cross_radius_m=radial,
                   horizontal_face_error_deg='' if not m else (num(m,'face_yaw_deg')-num(m,'wanted_yaw_deg')+180)%360-180,
                   face_yaw_only='' if not m else int(m['face_yaw_only'])))
write_rows(out/'ft48_balls.csv',ft)
recs=[r for r in rows(out/'heldout_trace_check.csv') if r['mode']=='delayed']
base=[r for r in rows(out/'heldout_modes.csv') if r['mode']=='delayed']
assert len(recs)==len(base)==192
z=np.load(out/'heldout_motion.npz')
np.testing.assert_array_equal([int(r['row']) for r in recs],z['row'])
ids=np.flatnonzero(z['contact'])
v,spin,speed,n,cmd=[torch.tensor(z[k][ids],dtype=torch.double) for k in ('vin','spin','surface','normal','cmd')]
unit=lambda a: torch.nn.functional.normalize(a,dim=1)
want=unit(cmd);facing=torch.where(((n*want).sum(1)>=0)[:,None],n,-n)
yaw=lambda v:torch.atan2(v[:,1],v[:,0]);q=yaw(want);pitch=facing[:,2].clamp(-1,1).asin()
yawonly=torch.stack([pitch.cos()*q.cos(),pitch.cos()*q.sin(),pitch.sin()],dim=1)
error=(torch.rad2deg(yaw(facing)-q)+180)%360-180
variants={}
for nm,sv,face in [('actual',speed,n),('face_yaw_only',speed,yawonly),('face_only',speed,want),('speed_only',cmd,n),('both',cmd,want)]:
    vo,wo=mesh.paddle_contact(v,sv,face,spin,with_spin=True)
    xy,legal=mesh.fly(z['point'][ids],vo.numpy(),wo.numpy(),NET,CENTER_Y)
    variants[nm]=dict(zip(ids,legal))
    if nm=='actual':
        np.testing.assert_array_equal(legal,z['legal'][ids])
        np.testing.assert_allclose(xy,z['xy'][ids],atol=1e-6)
by_yaw=dict(zip(ids,error.numpy()))
hold=[]
for i,(a,orig) in enumerate(zip(recs,base)):
    cont=int(a['mesh_contact']);passed=int(a['legal_return']);visible=bool(a['first_lead_s'])
    fault='miss_with_packet' if visible else 'no_packet'
    if cont:
        ts,xyz,net,g,fault=flight(z['point'][i],z['vout'][i],z['wout'][i])
        assert g==bool(passed) and np.allclose(xyz[-1,:2],z['xy'][i],atol=2e-6)
    hold.append(dict(i=i,row=a['row'],family=a['family'],true_hand='forehand' if a['true_side']=='1' else 'backhand',
        locked_hand={'0':'unlocked','1':'forehand','-1':'backhand'}[a['locked_side']],locked_stroke=a['locked_stroke'],
        first_lead_s=a['first_lead_s'],contact=cont,legal=passed,fault=fault,
        landing_x=z['xy'][i,0] if cont else '',landing_y=z['xy'][i,1] if cont else '',
        horizontal_face_error_deg=by_yaw.get(i,''),**{k:(int(v[i]) if cont else '') for k,v in variants.items() if k!='actual'}))
write_rows(out/'heldout_by_ball.csv',hold)
for name,balls,key in [('heldout_target',hold,'true_hand'),('heldout_locked',hold,'locked_hand'),('ft48',ft,'hand')]:
    for hand in sorted(set(r[key] for r in balls)):
        subset=[r for r in balls if r[key]==hand]
        print(name,hand,len(subset),sum(r['contact'] for r in subset),sum(r['legal'] for r in subset),Counter(r['fault'] for r in subset))
for label,group in [('heldout FH', [r for r in hold if r['true_hand']=='forehand' and r['contact']]),('ft48 FH',[r for r in ft if r['hand']=='forehand' and r['contact']])]:
    print(label, 'yaw abs median',np.median([abs(r['horizontal_face_error_deg']) for r in group]),'yaw only',sum(r['face_yaw_only'] for r in group))
