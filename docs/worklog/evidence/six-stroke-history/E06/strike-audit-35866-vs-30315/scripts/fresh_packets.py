"""Obtain the continuous stream for each new physical flight from the project C++ Planner."""
import csv, json, sys, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
pkg,binary,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(pkg));sys.path.insert(0,str(pkg/'tools/real'))
from causal_bank import native,camera_tracks
from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import timeline
with (out/'fresh_launches.csv').open() as f: rows=list(csv.DictReader(f))
def cols(keys):return np.array([[float(r[k]) for k in keys] for r in rows])
config=json.loads((mixed_six.ASSETS/'contract.json').read_text())
track,truth,_=camera_tracks(cols(['launch_x','launch_y','launch_z']),cols(['launch_vx','launch_vy','launch_vz']),cols(['launch_wx','launch_wy','launch_wz']),1.,92732)
np.testing.assert_allclose(truth[:,0],cols(['arrival']).ravel(),atol=1e-9,rtol=0)
with ThreadPoolExecutor(8) as pool:
    packets=list(pool.map(lambda t:native(binary,t,'first-valid-ft48-spin'),track))
tables=[]
for pose in range(len(config['pose_lock_lead_s'])):
    pose_tables=[]
    for batch,flight in enumerate(packets):
        seq=timeline(flight[flight[:,13]==1],config,pose=pose)
        strike=round(truth[batch,0]/.02)
        ix=strike-np.arange(61)
        table=seq[np.clip(ix,0,len(seq)-1)].copy()
        table[ix<0]=0;table[:,6]-=strike*.02
        pose_tables.append(table)
    tables.append(pose_tables)
np.savez_compressed(out/'fresh_packet_table.npz',tables=np.asarray(tables))
print('fresh streams',len(rows),'hash',hashlib.sha256(binary.read_bytes()).hexdigest())
