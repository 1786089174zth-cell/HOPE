"""V13 public-only fixed and streaming decisions, including the Runner."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from supermimic_hope.core.ft48_region import Region, ROOT

CPP = (Path(__file__).resolve().parents[3] /
       "a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong")

# Read the same integral columns serialized into the ONNX metadata.
SRC = r"""
#include "pp_hand_router.hpp"
#include <iostream>
int main() {
  int a, b; std::cin >> a >> b;
  std::vector<int> samples(a), risk(b);
  for (auto& x:samples) std::cin >> x;
  for (auto& x:risk) std::cin >> x;
  a3_pingpong::HandRouter r;
  r.load_region(samples,risk);
  double x,y,z,vx,vy,vz,t,radius; int p,h,s;
  while(std::cin>>x>>y>>z>>vx>>vy>>vz>>t>>p>>h>>radius>>s)
    std::cout << r.region(x,y,z,vx,vy,vz,t,p,h,radius,s) << '\n';
}
"""


def fixture():
    # A synthetic well supported cell where style 3 always improves on the prior.
    x = [.58, -.25, 1.33, 2., .1, .2]
    anchors = np.tile([580,-250,1330,2000,100,200, 0,0,0,0, 1,1,2,-1, 0,0,0,0], (50,1))
    risk = np.tile([-250,1330,2000,100,200,400,100,0,1,0], (50,1))
    return Region(anchors.astype('i2'),risk.astype('i2')), np.array(x)


def test_public_only_pose_and_fallback():
    rule, x = fixture()
    v = np.tile(x,(9,1))
    v[4,0] = .62
    v[5,1] = np.nan
    v[6,2] = .9
    v[8,3] = 4.
    a = rule.choose(v, np.array([.4, .4, .4, .37, .4, .4, .4, .4, .4]),
                    np.array([0,1,2,0,0,0,0,0,0]),np.array([-1]*7+[1,-1]))
    assert a.tolist() == [3,3,0,0,0,0,0,0,0]


def test_causal_latch_and_no_early_style():
    rule, x = fixture()
    a = torch.zeros(3, 2, 61, 12)
    a[:, :, :24, :6] = torch.tensor(x)
    a[:, :, :24, 7] = .1
    a[:, :, :24, 9] = 1
    a[:, :, :21, 8] = -1
    a[:, :, :21, 11] = 2
    a[:, :, :19, 10] = 4
    a[:, 1, :20, 1] = .4  # later observations must not affect the decision
    b = a.clone()
    rule.stream(a,.02)
    assert torch.equal(a[:,:,:,:8],b[:,:,:,:8])
    assert torch.equal(a[:,:,:,9],b[:,:,:,9])
    assert torch.equal(a[:,:,21:],b[:,:,21:])
    assert torch.equal(a[2],b[2])
    assert (a[:2,:,:21,8] == 1).all() and (a[:2,:,:21,11] == 1).all()
    assert (a[:2,:,:19,10] == 3).all() and (a[:,:,19:,10] == 0).all()
    rule.risk[:, 8] = 0
    c=b.clone()
    rule.stream(c,.02)
    assert torch.equal(c,b)


def parity(rule, rows, tmp_path):
    cpp = tmp_path/'decision.cpp'
    cpp.write_text(SRC)
    binary = tmp_path/'decision'
    subprocess.run(['g++','-I',str(CPP),'-std=c++17','-O2',str(cpp),'-o',str(binary)],check=True)
    text = f'{rule.samples.size} {rule.risk.size}\n'
    text += ' '.join(map(str,np.r_[rule.samples.ravel(),rule.risk.ravel()])) + '\n'
    text += '\n'.join(' '.join([*(str(float(v)) for v in r[:7]),str(int(r[7])),
                              str(int(r[8])),str(float(r[9])),str(int(r[10]))]) for r in rows)
    reply = subprocess.check_output([str(binary)],input=text,text=True)
    actual = np.fromstring(reply,dtype='i8',sep=' ')
    expected = np.zeros(len(rows),dtype=int)
    for stream in [0,1]:
        picks=rows[:,10]==stream
        q=rows[picks]
        expected[picks]=rule.choose(q[:,:6],q[:,6],q[:,7].astype(int),q[:,8],
                                    q[:,9] if stream else None)
    np.testing.assert_array_equal(actual,expected)
    return expected


def test_real_cpp_parity(tmp_path):
    if not (ROOT/'public.npz').exists():
        pytest.skip('V13 public region not installed')
    rule=Region(**dict(np.load(ROOT/'public.npz')))
    rng=np.random.default_rng(10213)
    j=rng.integers(0,len(rule.samples),3000)
    x=rule.samples[j,:6]*.001
    x+=rng.normal(size=x.shape)*[.004,.005,.005,.02,.03,.03]
    lead=rng.choice([.379,.38,.4,.42,.52,.64],len(x))
    rows=np.c_[x,lead,rng.integers(0,3,len(x)),rng.choice([-1,1],len(x)),np.full(len(x),.119),rng.integers(0,2,len(x))]
    out=parity(rule,rows,tmp_path)
    assert (out>0).any() and (out==0).any()
