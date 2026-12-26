"""Additional professor step forehand. Keep the left step and all six original motor IDs intact."""
import torch
import numpy as np
from . import mixed_six
from .rotations import quat_to_matrix
from .ft48_direct import curve

RIGHT_SHA='caec35308ab97ca437167762d55806c8dcfe262e92fdc3a21c17d78618f74a44'
RIGHT_CODE=8

def source_clip():
    path=mixed_six.BASE/'step_forehand.npz'
    if mixed_six.sha(path)!=RIGHT_SHA:
        raise ValueError('Professor step_forehand asset mismatch')
    with np.load(path,allow_pickle=False) as z:
        quat=torch.tensor(z['body_quat_w'][:,0])
        ang=(quat_to_matrix(quat).transpose(-1,-2)@torch.tensor(z['body_ang_vel_w'][:,0])[...,None])[...,0]
        clip=torch.cat((torch.tensor(z['body_pos_w'][:,0]),quat,torch.tensor(z['body_lin_vel_w'][:,0]),
                        ang,torch.tensor(z['joint_pos']),torch.tensor(z['joint_vel'])),-1).float()
        if clip.shape!=(140,75) or z['fps'].item()!=50 or not torch.isfinite(clip).all():
            raise ValueError('Invalid step motion or clock')
    return clip

def motion(clip,rest,joints,lo,hi,lab,remaining):
    # Step timing from the FT48 extra bank. Interpolate fractional phases before
    # composing the separately fitted waist and arm. Post-strike source time is unchanged.
    span=lab[...,20].clamp_min(.02)
    extra=(.56-span).clamp_min(0.)
    u=(remaining/span).clamp(0.,1.)
    src=remaining+extra*u*u*(3.-2.*u)
    phase=(60.-src/.02).clamp(0.,139.)
    j=phase.long()
    w=(phase-j)[...,None]
    left,right=clip[j],clip[(j+1).clamp_max(139)]
    body=torch.lerp(left,right,w)
    b=right[...,3:7]
    b=torch.where((left[...,3:7]*b).sum(-1,keepdim=True)<0,-b,b)
    body[...,3:7]=torch.nn.functional.normalize(torch.lerp(left[...,3:7],b,w),dim=-1)
    scale=(1.+extra/span*6.*u*(1.-u))[...,None]
    body[...,7:13]*=scale
    body[...,44:]*=scale
    q,dq=curve(lab,remaining,rest[13+joints],lo[joints],hi[joints])
    body[...,13+joints]=q
    body[...,44+joints]=dq
    return blend_balance_arm(body,rest,span,remaining)


def blend_balance_arm(body,rest,span,remaining):
    # Only the non-racket arm eases in from HOLD during the first 140 ms.
    # No clock shift. The step, torso, racket and recovery come from motion().
    x=((span-remaining)/.14).clamp(0.,1.)[...,None]
    weight=x*x*(3-2*x)
    rate=6*x*(1-x)/.14
    for j in (12,17,21,23,25,27,29):
        q=body[...,13+j:14+j]
        delta=q-rest[13+j]
        body[...,44+j:45+j]=body[...,44+j:45+j]*weight+delta*rate
        body[...,13+j:14+j]=rest[13+j]+delta*weight
    return body

from .ft48_v13 import file_sha
PATH=mixed_six.ASSETS/'v13_region'/'step-right.npz'
PREF_SCALE=np.array([.045,.038,.036,.36,.38,.38,.068,.09])


def choose(public,stream,cells,prefs,extension=None,veto=None):
    """Public first committed packet. No question or trace ID, future state or final target."""
    x=np.asarray(public,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=9:
        raise ValueError('Expected position, command velocity, lead, radius, side')
    valid=np.isfinite(x).all(1)&(np.abs(x)<10).all(1)&(np.abs(x[:,8])==1)&(x[:,7]>=0)
    code=np.zeros(len(x),np.int8)
    j=np.where(valid & (-x[:,1]>=.80) & (x[:,6]>=.36-1e-6) & (x[:,8]==1))[0]
    if len(j):
        boxes=cells[cells[:,0]==int(stream)]
        # Intersect lateral range first. Use the same integer coordinates as the V13 router.
        a=np.rint(x[j,:8].astype('f4')*1000).astype(np.int64)
        order=np.argsort(a[:,1]);y=a[order,1]
        for c in boxes:
            lo,hi=np.searchsorted(y,[c[2],c[10]])
            u=order[lo:hi]
            match=((a[u]>=c[1:9])&(a[u]<c[9:17])).all(1)
            code[j[u[match]]]=RIGHT_CODE
    # The normal 80 cm minimum still applies to all original cells. Only
    # fully verified public command ranges can cross the nominal boundary.
    if extension is not None:
        j=np.flatnonzero(valid & (x[:,8]==1) & (x[:,6]>=.36-1e-6) & (-x[:,1]>=.78))
        a=np.rint(x[j,:8].astype('f4')*1000).astype(np.int64)
        for c in extension[extension[:,0]==int(stream)]:
            match=((a>=c[1:9])&(a<c[9:17])).all(1)
            code[j[match]]=RIGHT_CODE
    # Keep the original right-load forehand for close matches. Never
    # force a hand change or react to a private teacher label.
    if veto is not None:
        j=np.flatnonzero(code==RIGHT_CODE)
        for c in veto[veto[:,0]==int(stream)]:
            d2=(((x[j,:8]-c[3:11])/PREF_SCALE)**2).sum(1)
            code[j[(d2<=c[2]**2)&(x[j,8]==c[1])]]=0
    for p in prefs:
        if bool(p[0])!=bool(stream):
            continue
        candidate=valid&(x[:,8]==p[1])&(-x[:,1]<.68)&(np.abs(x[:,1]-p[5])<PREF_SCALE[1])
        j=np.flatnonzero(candidate)
        d=((x[j,:8]-p[4:12])/PREF_SCALE)**2
        j=j[d.sum(1)<=p[3]]
        if np.any(code[j]) or (stream and p[1]!=1-2*((int(p[2])-1)%2)):
            raise ValueError('Overlapping or post-lock hand preference')
        code[j]=int(p[2])
    return code


def public_source(t,stream):
    if not stream:
        n=t.professor_count
        return np.column_stack([t.q_pos[:n].cpu().numpy(),t.q_vel[:n].cpu().numpy(),
                                t.q_lead[:n].cpu().numpy(),np.zeros(n),1-2*(t.q_family[:n].cpu().numpy()%2)])
    parts=[]
    for part in t.v12_ticks[0].split(4096):
        e=t.v12_events[part.long()].cpu().numpy()
        idx=np.where((e[:,:,9]>0)&(e[:,:,10]>0),np.arange(e.shape[1]),-1).max(1)
        v=e[np.arange(len(idx)),idx.clip(min=0)]
        parts.append(np.column_stack([v[:,:6],idx*t.dt+v[:,6],v[:,7],np.where(idx>=0,v[:,8],0)]))
    return np.vstack(parts)



# Public-only packet table. A frozen evaluator never reads the training teacher rows.
PUBLIC = PATH.with_name('step-right-public.npz')
PUBLIC_SHA = 'b6e6226b2874318c4d7e69c231bcadfe847ea3bf74fd51baf1a8ed79acfe858b'
TEACHER_SHA = 'c75c008bb3a6f3cf00956a1fb017696bd7ac3846558aa6d3ff6023b24bbad10e'
PARENT_SHA = '7672f70a511a014668a459036e525e2136a02f652ae8a725f40b423093268246'
RECOVERY_TICKS = 30  # same 0.60 s follow-through as ft48_direct.curve


def public_rules(task):
    if (task['v13_right_sha256'] != TEACHER_SHA or task['v13_shadow_sha256'] != PARENT_SHA
            or not task['v13_mask_actor_radius'] or task.get('v13_s3_preview')
            or task.get('v13_whole_preview') or task.get('retime_probability')
            or task.get('v13_refit') != 'professor' or file_sha(PUBLIC) != PUBLIC_SHA):
        raise ValueError("Public right-step recipe mismatch")
    with np.load(PUBLIC, allow_pickle=False) as archive:
        data = dict(archive)
    if set(data) != {'cells', 'extension', 'prefs', 'veto'}:
        raise ValueError("Unexpected non-public field")
    return data


def metadata(task):
    if task.get('v13_right_sha256', '') == '':
        return {}
    fields = public_rules(task)
    # A legacy receiver must reject a B model rather than silently route its actions as A.
    out = {'ft48_v13_right_version':'2' if task.get('v13_b_sha256') else '1', 'ft48_v13_right_public':PUBLIC_SHA}
    for name,x in fields.items():
        out['ft48_v13_right_'+name] = ','.join(map(str,x.ravel()))
    return out


def attach_evaluation(t):
    if t.cfg.planner_replay_split!='heldout' or t.motor_count!=8 or t.dt!=.02:
        raise ValueError("Wrong evaluation mode for reviewed motions")
    rules=public_rules(vars(t.cfg))
    dev=t.q_family.device
    # Only visible committed packets. No training slot, label, true ball or IK lookup.
    for stream in (False, True):
        x=public_source(t,stream)
        c=choose(x,stream,**rules)
        if stream:
            c[(c>0)&(x[:,8]!=np.where((c==8)|(c%2==1),1,-1))]=0
        key=torch.as_tensor(np.r_[c,0],device=dev,dtype=torch.long)
        setattr(t,'right_stream' if stream else 'right_fixed',key)
    t.right_code=torch.arange(9,device=dev)
    t.right_eval_leads=t.q_lead.clone()
    t.shadow_ready=torch.zeros_like(t.causal_active)
    t.right_fresh=torch.zeros_like(t.causal_active)
    t.right_eval=True
    t.right_enabled=True


def eligible_start(t,ids,resetting):
    # Never initiate an extra step partway through a swing. For subsequent
    # balls allow a new normal-pose decision only after the reference returns.
    if resetting:
        return True
    return t.k[ids] >= 60+RECOVERY_TICKS


def read(cfg):
    if (not cfg.v13_shadow_sha256 or cfg.v13_s3_preview or cfg.v13_whole_preview
            or cfg.planner_replay_split!='train' or cfg.retime_probability
            or not cfg.v13_mask_actor_radius or file_sha(PATH)!=cfg.v13_right_sha256):
        raise ValueError('Right step requires its verified lab recipe and parent V13 bank')
    with np.load(PATH,allow_pickle=False) as data:
        z=dict(data)
    e,v=z['extension'],z['veto']
    if (e.ndim!=2 or e.shape[1]!=18 or not len(e) or (e[:,17]<2).any()
            or not (e[:,1:9]<e[:,9:17]).all() or (e[:,10]>-780).any()
            or not np.all(e[:,0]==1) or not np.isfinite(e).all()
            or v.ndim!=2 or v.shape[1]!=11 or not len(v) or not np.isfinite(v).all()
            or not np.all(v[:,1]==1) or not np.isin(v[:,0],[0,1]).all()
            or (v[:,2]<=0).any() or (v[:,2]>1).any()):
        raise ValueError('Invalid reviewed command ranges')
    for name,values in public_rules(vars(cfg)).items():
        if not np.array_equal(z[name],values):
            raise ValueError("Teacher bank differs from public rules")
    n=len(z['slot'])
    ix=z['code']==8
    if (str(z['parent'])!=cfg.v13_shadow_sha256 or str(z['source'])!=RIGHT_SHA
            or not (0<ix.sum()<n) or z['label'].shape!=(n,22) or z['tr'].shape[1:]!=(140,75)
            or not np.isfinite(z['label']).all() or not np.isfinite(z['tr']).all()
            or not np.isin(z['code'],[1,2,3,4,5,6,8]).all() or not np.isin(z['old'],range(1,7)).all()
            or np.any(z['old'][ix]!=5) or not (z['proof']==1200).all() or z['proof'].shape!=(n,3)
            or not (z['guard']==21).all() or not np.all(z['label'][ix,20]>=.36-1e-6)
            or np.any(z['label'][ix,20]>np.minimum(z['lead'][ix],z['lock'][ix])+1e-6)
            or not np.array_equal(np.sort(z['ref_id'][~ix]),np.arange(1,1+(~ix).sum()))
            or len(z['tr'])!=(~ix).sum() or np.any(z['ref_id'][ix]) or (z['cells'][:,-1]<2).any()):
        raise ValueError('Unqualified step or six-motion teacher')
    source_clip()
    return z


def attach(t):
    if t.cfg.planner_replay_split=='heldout':
        return attach_evaluation(t)
    z=read(t.cfg)
    if t.dt!=.02 or not t.shadow_enabled or t.motor_count!=8:
        raise ValueError('Wrong clock or receiver')
    dev=t.q_family.device
    def tensor(x):
        return torch.as_tensor(x,device=dev)
    for stream in (False,True):
        x=public_source(t,stream)
        chosen=choose(x,stream,z['cells'],z['prefs'],z['extension'],z['veto'])
        which=z['stream']==stream
        # Every route must have exactly one certified teacher. No private fallback for an actor decision.
        slots=z['slot'][which]
        if (slots<0).any() or (slots>=len(x)).any() or len(np.unique(slots))!=len(slots):
            raise ValueError('Invalid source slot')
        desired=np.zeros(len(x),np.int64)
        desired[slots]=np.where(z['code'][which]==z['old'][which],0,z['code'][which])
        if not np.array_equal(chosen,desired) or not np.allclose(x[slots],z['public'][which],rtol=0,atol=1e-7):
            raise ValueError('Public route and certified set differ')
        j=tensor(slots).long()
        row=t.causal.rows[j] if stream else j
        raw=t.causal.raw_rows[slots] if stream else t.raw_bank_rows[slots]
        if stream:
            q=torch.cat((t.q_pos[row],t.causal.incoming[j],t.causal.contact_offset[j,None]),1)
            lead=t.causal.notice_lead[j]
            mode=t.v12_sampler.center[j]
            e=t.v12_events[t.v12_ticks[0,j].long()]
            orig=e[:,0,10].long()
            ticks=torch.arange(e.shape[1],device=dev)[None]
            good=(e[:,:,9]>0)&(e[:,:,10]==orig[:,None])&(e[:,:,8]==1-2*((orig[:,None]-1)%2))
            lock=torch.where(good,ticks,-1).amax(1)
            if not (good==(ticks<=lock[:,None])).all() or not np.allclose(lock.cpu().numpy()*.02,z['lock'][which],atol=1e-6,rtol=0):
                raise ValueError('Handoff or stroke lock changed')
        else:
            q=torch.cat([t.q_pos[row],t.q_vin[row],t.q_spin[row],torch.zeros((len(row),1),device=dev)],1)
            lead=t.q_lead[row]
            mode=torch.full_like(lead,-.34)
            base=t.region_codes[0,row].long()
            orig=torch.where(base>0,base,t.q_family[row]+1)
        if not np.array_equal(raw,z['raw'][which]):
            raise ValueError('Wrong training data')
        for k,val in dict(q=q,cmd=t.q_vel[row],row=row,lead=lead,center=mode,old=orig).items():
            if not np.array_equal(val.cpu().numpy(),z[k][which]):
                raise ValueError('Input mismatch '+k)
        keys=np.zeros(len(x)+1,np.int64)
        keys[slots]=1+np.flatnonzero(which)
        setattr(t,'right_stream' if stream else 'right_fixed',tensor(keys))
    t.right_clip=source_clip().to(dev)
    t.right_ref=tensor(np.concatenate([np.zeros((1,140,75),'f4'),z['tr']]))
    t.right_label=tensor(np.vstack((np.zeros((1,22),'f4'),z['label'])))
    for name in ['old','code','ref_id']:
        setattr(t,'right_'+name,tensor(np.r_[0,z[name]].astype('int64')))
    t.right_fresh=torch.zeros_like(t.causal_active)
    t.right_enabled=True
    print('Right step opt-in',int((z['code']==8).sum()),'six-motion updates',len(z['tr']),flush=True)


def active(t,public):
    stream=t.causal_active
    key=torch.where(stream,t.right_stream[t.causal_id],t.right_fixed[t.row.clamp_max(t.professor_count)])
    if getattr(t,'right_eval',False):
        # The default six-style wire code is checked only after its lock.
        # Revisions never replace the decision computed at the first style commitment.
        locked=(public[:,9]>0)&(public[:,10]>0)
        compatible=(key!=8)|(public[:,10]==5)
        live=((t.causal_pose==0)&(t.notice==t.causal.start[t.causal_id])&locked
              &compatible&(public[:,8]==torch.where((key==8)|(key%2==1),1,-1)))
        fixed=t.shadow_ready&(t.notice==t.right_eval_leads[t.row])&((key!=8)|(t.family==4))
        return torch.where(t.right_fresh&(t.hold==0)&torch.where(stream,live,fixed),key,0)
    old=t.right_old[key]
    live=((t.causal_pose==0)&(t.notice==t.causal.start[t.causal_id])&(public[:,9]>0)
          &(public[:,10]==old)&(public[:,8]==1-2*((old-1)%2)))
    fixed=t.shadow_ready&(t.notice==t.q_lead[t.row])&(t.family+1==old)
    return torch.where(t.right_fresh&(t.hold==0)&torch.where(stream,live,fixed),key,0)


def reference(t,public,ref,true,in_hold):
    if getattr(t,'right_eval',False):
        return ref
    i=active(t,public)
    step=motion(t.right_clip,t.hold_ref,t.stroke_joints,t.soft_lo,t.soft_hi,t.right_label[i],true)
    regular=t.right_ref[t.right_ref_id[i],t.k.clamp(0,139)]
    new=torch.where((t.right_code[i]==RIGHT_CODE)[:,None],step,regular)
    return torch.where(((i>0)&~in_hold.bool())[:,None],new,ref)


def overlay(t,public,tape):
    i=active(t,public)
    valid=i>0
    code=t.right_code[i]
    positive=(code==8)|(code%2==1)
    side=torch.where(positive,1.,-1.)
    tape['hand_locked']=torch.where(valid,code.float(),tape['hand_locked'])
    tape['family']=torch.where(valid,(code-1).float(),tape['family'])
    for k in ('sign','public_face_sign'):
        tape[k]=torch.where(valid,side,tape[k])
    if getattr(t,'right_eval',False):
        # No matching train-time supervision may be claimed on a heldout command.
        tape['stroke_reference']=torch.where(valid,0.,tape['stroke_reference'])
    else:
        tape['stroke_reference']=torch.where(valid,(~tape['in_hold'].bool()).float(),tape['stroke_reference'])
