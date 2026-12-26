"""B Planner inputs. Native is the field.49 one-shot protocol, Streaming keeps the training clock."""
from pathlib import Path
import json

import yaml

CONFIG = Path(__file__).resolve().parents[4]/'hope_ws/src/hope_planner_cpp/config'


def profiles(streaming=None):
    base = CONFIG/'ft48_v13_b'
    current = json.loads((base/'streaming.json').read_text())
    native = json.loads((base/'planner.json').read_text())
    if streaming is not None and streaming != current:
        raise ValueError("B receiver does not match the compiled Streaming profile")
    params = dict(current['hope_planner']['ros__parameters'])
    params.update(batch_estimator_min_span_s=.08, batch_estimator_min_samples=24)
    if native['hope_planner']['ros__parameters'] != params:
        raise ValueError("B Native must preserve HOME, target, spin and input support")
    if (params["swing_side_fh_y_range"]!=[-.92,-.275]
            or params["swing_side_bh_y_range"]!=[-.275,.661]
            or params["swing_side_split_y"]!=-.275):
        raise ValueError("B wire support is not paired with the receiver")

    packet='model21800_flight_packetizer.yaml'
    solver='model21800_hardware.yaml'
    result={}
    for mode, profile, directory in [('native',native,base),('streaming',current,CONFIG/'ft48_v13')]:
        pk=yaml.safe_load((CONFIG/packet).read_text())
        p=pk['hope_ball_flight_packetizer']['ros__parameters']
        p.update(yaml.safe_load((directory/packet).read_text())['hope_ball_flight_packetizer']['ros__parameters'])
        # An old Console state would silently override the selected timing at initialization.
        p['ft89_feature_state_file']=''
        live=mode=='streaming'
        if (p['adaptive_first_valid'] is not live or p['adaptive_stream_period_s']!=(.02 if live else 0.)
                or p['commit_gate_x']!=2.2 or p['adaptive_policy_lead_s']!=.35
                or p['adaptive_scheduling_x_hit']!=0. or not p['adaptive_commit_enabled']):
            raise ValueError("Inconsistent B packet clock")
        solve=yaml.safe_load((CONFIG/solver).read_text())
        solve['hope_planner']['ros__parameters'].update(profile['hope_planner']['ros__parameters'])
        result[mode+'/planner.json']=json.dumps(profile,indent=2)+'\n'
        result[mode+'/'+packet]=yaml.safe_dump(pk,sort_keys=False)
        result[mode+'/'+solver]=yaml.safe_dump(solve,sort_keys=False)
    return result


def write(directory, streaming=None):
    for name, text in profiles(streaming).items():
        dest = Path(directory)/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("x") as f:
            f.write(text)


def check(directory, streaming):
    for name, text in profiles(streaming).items():
        file=Path(directory)/name
        if yaml.safe_load(file.read_text()) != yaml.safe_load(text):
            raise ValueError("B Planner differs from selected receiver: "+name)
