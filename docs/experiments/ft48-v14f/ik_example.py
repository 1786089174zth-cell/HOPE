"""CPU geometry check on two synthetic inputs. No test ball, teacher bank or policy."""
from pathlib import Path
import hashlib
import importlib
import subprocess
import sys
import sysconfig
import tempfile

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / 'hope_training/supermimic_hope'
sys.path.insert(0, str(PKG))
from supermimic_hope import a3

ASSET = ROOT / 'hope_training/whole_body_tracking/assets'
CLIPS = ASSET / 'wide_stroke_v26_urdf2_plane058_20261110'
SEED = ASSET / 'mixed_six_ft48/v13_professor/direct_stroke_seed_59000.npz'
Q = np.array([2, 5, 8, 13, 18, 22, 24, 26, 28, 30])
# Same margins as tools/real/v13_professor.py Direct. These are joint radians.
MARGIN = np.array([[.03, .03]] * 3 + [[.10, .10], [.28, .03], [.05, .05],
                                      [.05, .10], [.05, .05], [.05, .05], [.05, .05]])


def compiler(tmp):
    lib = Path(mj.__file__).resolve().parent
    try:
        import pybind11
        headers = Path(pybind11.get_include())
    except ImportError:
        headers = Path(sysconfig.get_path('purelib')) / 'torch/include'
        if not (headers / 'pybind11/pybind11.h').exists():
            raise SystemExit('Install the pybind11 Python package in this environment.')
    engine = next(lib.glob('libmujoco.so.*'))
    subprocess.run(['g++', '-std=c++17', '-O1', '-fPIC', '-shared', '-fopenmp',
                    '-DEIGEN_DONT_PARALLELIZE', '-I' + str(headers), '-I/usr/include/eigen3',
                    '-I' + sysconfig.get_path('include'), '-I' + str(lib / 'include'),
                    str(PKG / 'tools/real/six_ik_native.cpp'), '-o',
                    str(Path(tmp) / 'six_ik_native.so'), '-L' + str(lib),
                    '-Wl,-rpath,' + str(lib), '-l:' + engine.name], check=True)
    sys.path.insert(0, tmp)
    return importlib.import_module('six_ik_native')


def posture(clip, k):
    with np.load(CLIPS / (clip + '.npz'), allow_pickle=False) as src:
        return np.r_[src['body_pos_w'][k, 0], src['body_quat_w'][k, 0], src['joint_pos'][k]].astype(float)


def main():
    if hashlib.sha256(a3.GATE3_XML.read_bytes()).hexdigest() != a3.GATE3_XML_SHA256:
        raise ValueError('Wrong robot XML')
    if hashlib.sha256(SEED.read_bytes()).hexdigest() != '1918aab70a5a974ecd863c412e9f51270fcda0e913c7d076c22728f1211b5fbb':
        raise ValueError('Wrong IK seed')
    m = mj.MjModel.from_xml_path(str(a3.GATE3_XML))
    d = mj.MjData(m)
    joints = [int(m.joint(n).qposadr[0]) for n in a3.JOINTS]
    ready = posture('stand_backhand', 0)
    limits = np.stack([a3.QDES_LO[Q] + MARGIN[:, 0], a3.QDES_HI[Q] - MARGIN[:, 1]])
    limits[:, :3] = ready[7 + Q[:3]] + np.array([[-1., -.25, -.15], [1., .25, .40]])
    with tempfile.TemporaryDirectory() as tmp, np.load(SEED, allow_pickle=False) as seeds:
        native = compiler(tmp)
        # direct_ik uses kinematics and the site Jacobian only. An empty outline is
        # intentional for this one method. Never call mesh/clear with this object.
        solver = native.Batch(str(a3.GATE3_XML), list(a3.JOINTS), Q.tolist(),
                              np.empty((0, 3)), 0., 1, -.34)
        for code, hand, direction, y in [(4, 'backhand', -1, .42), (8, 'forehand', 1, -.84)]:
            pose = posture('step_' + hand, 60)
            goal = np.array([.58, y, 1.14])
            vel = np.array([2., -.24 if code == 4 else .28, .24])
            sol = solver.direct_ik(pose, goal[None], vel[None], seeds[hand], limits, direction)[0]
            d.qpos[:7] = pose[:7]
            d.qpos[joints] = pose[7:]
            d.qpos[np.asarray(joints)[Q]] = sol[:10]
            mj.mj_kinematics(m, d)
            site = d.site('right_racket')
            face = direction * site.xmat.reshape(3, 3)[:, 1]
            err = np.linalg.norm(goal - site.xpos)
            cosine = face @ vel / np.linalg.norm(vel)
            np.testing.assert_allclose([err, cosine], sol[20:22], atol=1e-7)
            angle = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
            print(f'ID {code} | FK error {err*1000:.3f} mm | normal {angle:.3f} deg | '
                  f'10-joint speed residual {sol[22]:.4f} m/s')
            if not np.isfinite(sol).all() or err > .03 or angle > 10:
                raise ValueError('Geometry check failed')


if __name__ == '__main__':
    main()
