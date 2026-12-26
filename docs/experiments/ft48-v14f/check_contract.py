"""Small CPU exercises of the actual training and deployment interfaces, no weight loading."""
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from verify import HERE, REPO, require
sys.path.insert(0, str(REPO / 'hope_training/supermimic_hope'))
from supermimic_hope.core import ft48_b as b, ft48_region, ft48_b_profiles, ft48_right
from supermimic_hope.core import ft48_teacher_p0 as p0, task

CPP = REPO / 'a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong'
PROBE = r"""
#include "pp_motor_b.hpp"
#include <iostream>
int main() {
  double y,z,vx,vz,t;
  ft48b::Plane plane;
  while(std::cin>>y>>z>>vx>>vz>>t){
    int p=plane.proposal(y,z);
    std::cout<<p<<" "<<a3_pingpong::MotorB::first_offer(p,y,z,vx,vz,t)<<"\n";
  }
  ft48b::Receiver r;
  if (r.update(2,true,true,false,false,true,0,0)!=-8) return 1;
  if (r.update(3,true,true,true,false,true,0,3)!=2) return 2;
  if (r.update(6,true,true,true,false,true,0,6)!=2) return 3;
  r.reset();
  if (r.update(5,true,true,true,true,true,0,5)!=8) return 4;
  r.reset();
  if (r.update(5,true,true,true,true,false,0,5)!=0) return 5;
  if (r.update(5,true,true,true,true,true,0,1)!=5) return 6;
}
"""


def routing(tmp, cfg):
    meta = ft48_region.metadata(cfg)
    require(meta['ft48_v13_b'] == 'home-47-35-30-lowdrive-v2', 'route version')
    require(meta['ft48_v13_right_public'] == ft48_right.PUBLIC_SHA, 'right rule')
    ft48_b_profiles.write(tmp / 'bundle')
    ft48_b_profiles.check(tmp / 'bundle', json.loads((tmp / 'bundle/streaming/planner.json').read_text()))
    path = tmp / 'compare.cpp'
    path.write_text(PROBE)
    binary = tmp / 'compare'
    subprocess.run(['g++', '-std=c++17', '-I', str(CPP), str(path), '-o', str(binary)], check=True)
    def near(values):
        return [n + eps for n in values for eps in (-.001, 0., .001)]
    points = np.array([[-x/100, z/100, vx, vz, t] for x, z, vx, vz, t in
                       itertools.product(near([-25, 10, 30, 35, 47, 52, 65]),
                                         near([85, 95, 125, 135, 140]),
                                         [1.8, 1.9, 2.1], [-.2, 0., .1], [.29, .30, .38])], dtype=np.float32)
    rows = ''.join(' '.join(map(str, map(float, row))) + '\n' for row in points)
    result = subprocess.check_output([str(binary)], input=rows, text=True)
    cpp = np.fromstring(result, sep=' ', dtype=int).reshape(-1, 2)
    plane = b.Plane()
    proposed = plane.packet(*points[:, :2].T)
    adjusted = b.hand_offer(proposed, *points.T)
    np.testing.assert_array_equal(cpp, np.column_stack([proposed, adjusted]))
    # A late change across hands must not overwrite the original hand.
    timeline = np.zeros((1, 61, 12), dtype='f')
    timeline[0, [21, 18], 9] = 1
    timeline[0, [21, 18], 8] = 1
    timeline[0, 21, 1:3] = [-.32, 1.28]
    timeline[0, 18, 1:3] = [-.41, 1.28]
    timeline[0, 18, 10] = 3
    h, s, _, tick = b.public_locks(timeline, low=True)
    require((int(h[0]), int(s[0]), int(tick[0]), int(plane.commit(h, s)[0])) == (2, 3, 18, 2), 'latch')
    print('Deployment and training agree on', len(points), 'boundary inputs. Latches and profiles OK.')


def rewards(cfg):
    # Use actual CPU ball flight computation. This checks the gate, not physical scoring.
    point = torch.tensor([[.58, -.34, 1.15]]).repeat(5, 1)
    zero = torch.zeros_like(point)
    good = [4.8, 0., 1.7]
    out = [4.8, 5., 1.7]
    bad = [1., 0., -1.]
    e = torch.tensor([good, good, bad, out, good])
    c = torch.tensor([good, out, good, out, good])
    g = torch.tensor([1., 1., 1., 1., 0.])
    r = task.professor_window_landing(SimpleNamespace(**cfg), point, e, zero, c, zero, g,
                                      table_y=point[:, 1])
    torch.testing.assert_close(r, torch.tensor([4., 0., 0., 0., 0.]))
    # Source is private supervision metadata. Check missing / B / D / high / P0.
    table = torch.tensor([[1, 0, 20, 1], [4, 4, 20, 1], [4, 4, 20, 0],
                          [2, 2, 20, 1], [2, 2, 20, 1], [2, 2, 20, 0]])
    mask = torch.tensor
    actual = p0.resolve(table, mask([-1,-1,0,-1,-1,-1]), mask([-1,-1,-1,0,0,-1]),
                        mask([-1,-1,-1,-1,0,-1]))
    require(actual.tolist() == [0,1,2,3,4,0], 'teacher order')
    print('FT166 legal window (five cases) and P0 source resolution OK.')


if __name__ == '__main__':
    cfg = json.loads((HERE / 'evidence/effective_config.json').read_text())['task']
    with tempfile.TemporaryDirectory() as tmp:
        routing(Path(tmp), cfg)
    rewards(cfg)
