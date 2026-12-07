"""At physical mesh contact substitute reference joint groups, recompute the face by MuJoCo FK."""
import numpy as np
import torch
import mujoco
from scipy.interpolate import CubicSpline
from supermimic_hope import a3
from supermimic_hope.core.task import RIGHT_ARM
import check_window_landing as mesh

def interpolate(t,states,when):
    q=np.concatenate([states[:,:7],states[:,13:44]],axis=1).astype(float)
    for j in range(1,len(q)):
        if q[j-1,3:7]@q[j,3:7]<0:q[j,3:7]*=-1
    p=CubicSpline(t,q,axis=0)(when)
    p[3:7]/=np.linalg.norm(p[3:7])
    return p

def inspect(t,states,refs,commands,families,centres,incoming,spins,target,row_ids,has_ref,trial0):
    model=mujoco.MjModel.from_xml_path(str(a3.GATE3_XML))
    data=mujoco.MjData(model)
    site=model.site(a3.RACKET_SITE).id
    qadr=[model.joint(j).qposadr[0] for j in a3.JOINTS]
    torch_paddle,fly=mesh.paddle_contact,mesh.fly
    saved={}
    def paddle(vin,surface,face,spin,**kw):
        saved.update(vin=vin,surface=surface,normal=face,spin=spin)
        return torch_paddle(vin,surface,face,spin,**kw)
    def flight(point,vo,wo,net_x,table_y):
        saved['point']=point
        return fly(point,vo,wo,net_x,table_y)
    result=dict(touch=np.zeros((len(states),1),bool),touch_time=np.full((len(states),1),np.nan))
    mesh.paddle_contact,mesh.fly=paddle,flight
    try:
        mesh.score(t,states,families,centres,incoming,spins,np.array([0.]),1.95,mesh_result=result,table_y=-.34)
    finally:mesh.paddle_contact,mesh.fly=torch_paddle,fly
    ids=np.flatnonzero(result['touch'][:,0])
    if len(ids)==0:return [],result
    shoulder=list(RIGHT_ARM[:3]);elbow=[RIGHT_ARM[3]];wrist=list(RIGHT_ARM[4:]);arm=list(RIGHT_ARM)
    waist=[i for i,n in enumerate(a3.JOINTS) if 'waist_' in n]
    assert len(waist)==3
    groups={'base':[],'waist':waist,'shoulder':shoulder,'elbow':elbow,'wrist':wrist,'arm':arm,'waist_arm':waist+arm,
            **{a3.JOINTS[j].replace('right_','').replace('_joint',''):[j] for j in waist+arm}}
    records=[];faces={}
    for h,i in enumerate(ids):
        tm=result['touch_time'][i,0]
        actual=interpolate(t,states[i],tm); ref=interpolate(t,refs[i],tm)
        cmd=commands[i,np.searchsorted(t,tm,side='right')-1]
        poses={'measured':actual,'all_reference':ref}
        for name,joints in groups.items():
            pose=actual.copy()
            if name=='base': pose[3:7]=ref[3:7]
            else: pose[7+np.asarray(joints)]=ref[7+np.asarray(joints)]
            poses[name]=pose
        for name,joints in [('wrist_pd',wrist),('arm_pd',arm),('waist_arm_pd',waist+arm)]:
            pose=actual.copy();pose[7+np.asarray(joints)]=cmd[joints]
            poses[name]=pose
        record=dict(trial=trial0+i,row=int(row_ids[i]),family=int(families[i]),teacher=int(has_ref[i]),
                    touch_time_ms=1000*tm,measured_legal=int(result['legal'][i,0]))
        for name,pose in poses.items():
            data.qpos[:]=model.qpos0;data.qpos[:7]=pose[:7];data.qpos[qadr]=pose[7:]
            mujoco.mj_kinematics(model,data)
            normal=data.site_xmat[site].reshape(3,3)[:,1].copy()
            if name=='measured':np.testing.assert_allclose(normal,saved['normal'][h].numpy(),rtol=0,atol=4.e-6)
            faces.setdefault(name,[]).append(normal)
        for j in waist+arm:
            key=a3.JOINTS[j].replace('right_','').replace('_joint','')
            record['actual_minus_ref_deg_'+key]=np.rad2deg(actual[7+j]-ref[7+j])
            record['pd_minus_ref_deg_'+key]=np.rad2deg(cmd[j]-ref[7+j])
        records.append(record)
    want=target[ids].astype(float);want=want/np.linalg.norm(want,axis=1,keepdims=True)
    faces['command_face']=want
    for name,ns in faces.items():
        ns=np.asarray(ns)
        angle=np.rad2deg(np.arccos(np.clip(abs((ns*want).sum(1)),0,1)))
        vo,wo=torch_paddle(saved['vin'],saved['surface'],torch.as_tensor(ns,dtype=torch.double),saved['spin'],with_spin=True)
        _,legal=fly(saved['point'],vo.numpy(),wo.numpy(),1.95,-.34)
        if name=='measured':np.testing.assert_array_equal(legal,result['legal'][ids,0])
        for r,a,ok in zip(records,angle,legal):
            r[name+'_face_error']=a
            r[name+'_legal']=int(ok)
    return records,result
