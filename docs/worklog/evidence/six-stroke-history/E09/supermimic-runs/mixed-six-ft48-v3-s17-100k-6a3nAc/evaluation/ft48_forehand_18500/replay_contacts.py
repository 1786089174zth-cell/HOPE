"""Replay only first contacts, holding position, incoming velocity and spin fixed across interventions."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
import torch
ap=argparse.ArgumentParser()
ap.add_argument('package',type=Path)
ap.add_argument('out',type=Path)
args=ap.parse_args()
sys.path[:0]=[str(args.package),str(args.package/'tools/supergate')]
import train
from supermimic_hope.core import task, mixed_six
from check_window_landing import fly
def read(name):
    with (args.out/name).open() as f:return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
def write(name,rows):
    with (args.out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
shots=read('completed_shots.csv')
r=read('impact_states.csv')
def col(key):return np.asarray([row[key] for row in r])
def vec(name):return torch.as_tensor(np.array([[row[name+'_'+a] for a in 'xyz'] for row in r]),dtype=torch.float32)
def un(v):return torch.nn.functional.normalize(v,dim=1)
def length(v):return v.norm(dim=1)
def inner(a,b):return (a*b).sum(1)
def deg(v):return v.clamp(-1,1).acos().rad2deg()
def pitch(v):return un(v)[:,2].clamp(-1,1).asin().rad2deg()
def yaw(v):return torch.atan2(v[:,1],v[:,0]).rad2deg()
p,vin,w,surf,n,cmd,obs,true_p,true_v=(vec(k) for k in ('point','vin_hit','spin','surface','normal','cmd','public_cmd','nominal','nominal_vin'))
want=un(cmd)
facing=torch.where((inner(n,want)>=0)[:,None],n,-n)
cen=vec('center_vel')
def predictions(point,v0,spin,speed,face):
    vo,wo=task.paddle_contact(v0,speed,face,spin,with_spin=True)
    xy,clear,landed=task._masked_landing(point,vo,wo,torch.ones(len(point),dtype=torch.bool),check_net=True)
    margin=torch.minimum(torch.minimum(xy[:,0]-1.95,3.32-xy[:,0]),.7625-(xy[:,1]+.34).abs())
    good=landed & (clear>0) & (margin>0)
    return tuple(a.numpy() for a in (xy,clear,landed,good,vo,wo))
vset={'measured':(surf,n),'face_only':(surf,want),'velocity_only':(cmd,n),'both':(cmd,want),
      'face_quarter':(surf,un(.75*facing+.25*want)),'velocity_quarter':(.75*surf+.25*cmd,n),
      'both_quarter':(.75*surf+.25*cmd,un(.75*facing+.25*want)),
      'speed_magnitude_only':(un(surf)*length(cmd)[:,None],n),
      'velocity_direction_only':(want*length(surf)[:,None],n),
      'normal_speed_component_only':(surf+inner(cmd-surf,want)[:,None]*want,n),
      'both_half':(.5*surf+.5*cmd,un(.5*facing+.5*want))}
def direction(horizontal, elevation):
    h=yaw(horizontal).deg2rad()
    a=pitch(elevation).deg2rad()
    return torch.stack((a.cos()*h.cos(),a.cos()*h.sin(),a.sin()),dim=1)
vset['face_yaw_only']=(surf,direction(want,facing))
vset['face_pitch_only']=(surf,direction(facing,want))
pred={key:predictions(p,vin,w,v,f) for key,(v,f) in vset.items()}
xy,clear,land,legal,vo,wo=pred['measured']
assert np.array_equal(legal,col('training_legal').astype(bool))
assert np.allclose(vo,vec('vout').numpy(),atol=3.e-5,rtol=1.e-6)
assert np.allclose(xy,np.column_stack([col('landing_'+a) for a in 'xy']),atol=4.e-5,rtol=1.e-5)
assert np.allclose(clear,col('net_clearance'),atol=3.e-5)
_,fine=fly(p.numpy().astype(float),vo.astype(float),wo.astype(float),1.95,-.34)
nom=predictions(true_p,true_v,w,cmd,want)
fields={'face_deg':deg(inner(un(n),want).abs()),'oriented_face_err_deg':deg(inner(un(vec('signed_face')),want)),
        'face_pitch_deg':pitch(facing),'wanted_pitch_deg':pitch(want),'face_yaw_deg':yaw(facing),'wanted_yaw_deg':yaw(want),
        'actual_speed':length(surf),'center_speed':length(cen),'target_speed':length(cmd),'along_cmd':inner(surf,want),
        'velocity_err':length(surf-cmd),'velocity_direction_err_deg':deg(inner(un(surf),want)),
        'reference_face_deg_at_tick':deg(inner(un(vec('ref_face')),want).abs()),
        'reference_vel_err_at_tick':length(vec('ref_vel')-cmd),'center_to_ref_at_tick':length(vec('actual_pos')-vec('ref_pos')),
        'surface_vx':surf[:,0],'surface_vy':surf[:,1],'surface_vz':surf[:,2],'cmd_vx':cmd[:,0],'cmd_vy':cmd[:,1],'cmd_vz':cmd[:,2],
        'cmd_vs_public_mps':length(cmd-obs),'distance_to_nominal_m':length(p-true_p)}
fields={k:a.numpy() for k,a in fields.items()}
fail=np.select([legal,vo[:,0]<=0,clear<=-.99999,clear<=0,~land,(xy[:,0]<=1.95),(xy[:,0]>=3.32),(np.abs(xy[:,1]+.34)>=.7625)],
          ['legal','backward','short_of_net','net_too_low','no_landing','short_after_net','long','wide'],default='unknown')
assert not np.any(fail=='unknown')
details=[]
for i,record in enumerate(r):
    item={k:record[k] for k in ('env','serial','row','family','stream','teacher','lead','impact_clock_s')}
    item.update({k:float(v[i]) for k,v in fields.items()})
    item.update(out_vx=float(vo[i,0]),out_vy=float(vo[i,1]),out_vz=float(vo[i,2]),fault=fail[i],net_clearance=float(clear[i]),
       landing_x=float(xy[i,0]),landing_y=float(xy[i,1]),fine_legal=int(fine[i]),ideal_at_nominal=int(nom[3][i]))
    item.update({k:int(v[3][i]) for k,v in pred.items()})
    details.append(item)
write('contact_counterfactuals.csv',details)
rows=[]; errrows=[]
for source in ('ft48','stream'):
    for fam,group in [([0,2,4],'all_forehands'),([1,3,5],'all_backhands')]+[([i],x) for i,x in enumerate(mixed_six.NAMES)]:
        mask=(col('stream')==(source=='stream')) & np.isin(col('family'),fam)
        for teachers in ('all','with_teacher','without_teacher'):
            subset=mask if teachers=='all' else mask & (col('teacher')==(teachers=='with_teacher'))
            attempts=[s for s in shots if bool(s['stream'])==(source=='stream') and s['family'] in fam and (teachers=='all' or bool(s['teacher'])==(teachers=='with_teacher'))]
            if not subset.any():continue
            n=int(subset.sum())
            assert sum(int(s['mesh_proxy_contact']) for s in attempts)==n
            info=dict(source=source,stroke=group,teacher_subset=teachers,attempts=len(attempts),contacts=n)
            vals={k:int(result[3][subset].sum()) for k,result in pred.items()}
            rec=dict(**info,**vals,fine_legal=int(fine[subset].sum()),ideal_at_nominal=int(nom[3][subset].sum()),
                median_lead_all_s=float(np.median([s['lead'] for s in attempts])),
                median_impact_time_ms=float(np.median(col('impact_clock_s')[subset])*1000),
                **{'median_'+k:float(np.median(v[subset])) for k,v in fields.items()})
            for reason in ('backward','short_of_net','net_too_low','no_landing','short_after_net','long','wide'):
                rec['failed_'+reason]=int(((fail==reason)&subset).sum())
            rows.append(rec)
write('diagnosis_by_stroke.csv',rows)
for o in rows:
    if o['teacher_subset']=='all' and (o['source']=='ft48' or o['stroke']=='all_forehands'):
        print(o['source'],o['stroke'],o['attempts'],o['contacts'],{k:o[k] for k in ('measured','face_only','velocity_only','both','fine_legal')}, 'medians',*[round(o['median_'+k],2) for k in ('face_deg','along_cmd','target_speed','impact_time_ms')], 'faults',[o['failed_'+k] for k in ('backward','short_of_net','net_too_low','long','wide')])
