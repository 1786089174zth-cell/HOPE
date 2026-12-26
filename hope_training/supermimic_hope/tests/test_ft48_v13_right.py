"""Exercise the exported packet rules independently of any model or train teacher."""
from pathlib import Path
import os, subprocess, json
import numpy as np
from supermimic_hope.core import ft48_region as r, ft48_right as right
T=Path(__file__).resolve().parents[1]
CPP=T.parents[1]/"a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong"
SRC=r'''
#include "pp_hand_router.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
int main(int argc,char**argv){
 std::ifstream in(argv[1]);
 auto read=[&](){int n=0;in>>n;std::vector<double> v(n);for(double& a:v) in>>a;return v;};
 auto a=read(),b=read(),c=read(),d=read(),e=read(),p=read(),v=read();
 if(!in)return 2;
 a3_pingpong::HandRouter router;router.load_region(a,b);router.load_cells(c);router.load_reviewed(d,e,p,v);
 double x[13];
 while(fread(x,sizeof(double),13,stdin)==13){
   signed char code=router.reviewed_motor(x[0],x[1],x[2],x[3],x[4],x[5],x[6],int(x[10]),int(x[8]),x[7],bool(x[9]),int(x[11]),bool(x[12]));
   if(fwrite(&code,1,1,stdout)!=1)return 3;
 }
}
'''
def task():
 c=json.load(open(T/'configs/ft48_v12_fresh_s17.json'))['task']
 c.update(json.load(open(T/'configs/ft48_v13_right_candidate.json'))['task'])
 return c
def compile_router(folder):
 meta=r.metadata(task())
 assert meta['ft48_v13_right_version']=='1' and meta['ft48_v13_right_public']==right.PUBLIC_SHA
 fields=['samples','risk','cells','right_cells','right_extension','right_prefs','right_veto']
 s=folder/'reviewed.cpp';s.write_text(SRC);p=folder/'reviewed'
 info=folder/'public.txt'
 with info.open('w') as f:
  for name in fields:
   x=meta['ft48_v13_'+name].split(',')
   print(len(x),*x,file=f)
 subprocess.run(['g++','-I',str(CPP),'-std=c++17','-O2',str(s),'-o',str(p)],check=True)
 def run(packet,stream,pose=0,base=5,ready=True):
  tile=lambda x:np.broadcast_to(x,(len(packet),))
  x=np.ascontiguousarray(np.c_[packet[:,:9],tile(stream),tile(pose),tile(base),tile(ready)],dtype='d')
  assert x.shape[1]==13
  y=subprocess.check_output([str(p),str(info)],input=x.tobytes())
  return np.frombuffer(y,'i1')
 return run
def test_reviewed_export(tmp_path):
 c=task();pub=right.public_rules(c)
 assert set(pub)=={'prefs','extension','veto','cells'}
 assert not right.metadata({})
 z=dict(np.load(right.PATH))
 run=compile_router(tmp_path);x=z['public']
 out=run(x,z['stream'],base=z['old'])
 expected=np.where(z['old']==z['code'],0,z['code'])
 np.testing.assert_array_equal(out,expected)
 assert not run(x,z['stream'],pose=2).any() and not run(x,z['stream'],ready=False).any()
 assert not run(x,z['stream'],base=0).any()
 step=x[z['code']==8].copy()
 assert not run(step,z['stream'][z['code']==8],base=4).any()
 step[:,6]=.300
 assert not run(step,z['stream'][z['code']==8]).any()
 for field in ['v13_shadow_sha256','v13_right_sha256','v13_mask_actor_radius']:
  from pytest import raises
  with raises(ValueError):right.metadata(dict(c,**{field:False}))
 assert right.metadata(dict(c,v13_right_sha256=''))=={}
 with raises(ValueError):right.metadata(dict(c,v13_right_sha256='0'*64))
