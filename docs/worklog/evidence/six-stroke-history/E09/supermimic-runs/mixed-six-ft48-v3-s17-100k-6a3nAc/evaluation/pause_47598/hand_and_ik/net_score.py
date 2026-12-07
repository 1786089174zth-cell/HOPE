"""Augment the project's mesh scorer with the first forward net-plane crossing of each return."""
import numpy as np
import check_window_landing as mesh
original_score,original_fly,original_paddle=mesh.score,mesh.fly,mesh.paddle_contact
def measured_score(*args,**kw):
    saved={}
    def paddle(vin,speed,normal,spin,**opts):
        saved["normal"]=normal.numpy().copy()
        return original_paddle(vin,speed,normal,spin,**opts)
    def measured_fly(points,velocities,spins,net_x,table_y):
        xy,ok=original_fly(points,velocities,spins,net_x,table_y)
        p,v=points.copy(),velocities.copy()
        dt=.002;live=np.ones(len(p),bool)
        net_y=np.full(len(p),np.nan); height=np.full(len(p),np.nan)
        for _ in range(600):
            v1=v+dt*mesh.acceleration(v+.5*dt*mesh.acceleration(v,spins),spins)
            p1=p+.5*dt*(v+v1)
            crosses=live & (p[:,0]<net_x)&(p1[:,0]>=net_x)
            alpha=(net_x-p[crosses,0])/(p1[crosses,0]-p[crosses,0])
            net_pos=p[crosses]+alpha[:,None]*(p1[crosses]-p[crosses])
            net_y[crosses]=net_pos[:,1]
            height[crosses]=net_pos[:,2]-(.76+.1525+.02)
            landed=live & (p[:,2]>=.78)&(p1[:,2]<.78)
            live[landed]=False
            if not live.any():break
            p,v=p1,v1
        same=(height>0)&(xy[:,0]>net_x)&(xy[:,0]<net_x+1.37)&(np.abs(xy[:,1]-table_y)<.7625)
        np.testing.assert_array_equal(same,ok)
        saved.update(point=points.copy(),vout=velocities.copy(),wout=spins.copy(),xy=xy.copy(),net_y=net_y,height=height)
        return xy,ok
    mesh.paddle_contact,mesh.fly=paddle,measured_fly
    try:original_score(*args,**kw)
    finally:mesh.paddle_contact,mesh.fly=original_paddle,original_fly
    measured=kw['mesh_result'];mask=measured['touch'][:,0];n=len(mask)
    result={}
    for key,val in saved.items():
        assert len(val)==mask.sum()
        full=np.full((n,*val.shape[1:]),np.nan);full[mask]=val;result[key]=full
    return result
