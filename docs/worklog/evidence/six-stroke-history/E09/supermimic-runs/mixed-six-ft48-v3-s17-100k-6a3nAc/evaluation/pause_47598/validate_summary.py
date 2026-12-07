import csv
from pathlib import Path
from collections import Counter
import numpy as np
from replay_geometry import rows, write_rows
p=Path(__file__).resolve().parent
he=rows(p/'heldout_by_ball.csv')
ft=rows(p/'ft48_balls.csv')
hist=rows(p.parent/'no_first_packet_59.csv')
missing={r['row'] for r in he if not r['first_lead_s']}
assert missing=={r['row'] for r in hist}
assert all(float(r['max_x_before_impact_m'])<float(r['required_opponent_x_m']) and int(r['native_forecast_count'])==0 for r in hist)
assert len(he)==len({r['row'] for r in he})==192
of=rows(p/'heldout_modes.csv')
assert [(r['row'],r['mesh_contact'],r['legal_return']) for r in of if r['mode']=='delayed']==[(r['row'],r['contact'],r['legal']) for r in he]
written=[]
for dataset,group,question,metric in [('heldout_EMA',he,'by_target','true_hand'),('heldout_EMA',he,'by_locked_stroke','locked_hand'),('ft48_frozen_online',ft,'by_target','hand')]:
    S=sum(int(r['legal']) for r in group)
    for label in dict.fromkeys(['forehand','backhand']+(['unlocked'] if question=='by_locked_stroke' else [])):
        sub=[r for r in group if r[metric]==label];h=sum(int(r['contact']) for r in sub);l=sum(int(r['legal']) for r in sub);n=len(sub)
        written.append(dict(dataset=dataset,group_by=question,hand=label,balls=n,contacts=h,legal=l,
                            legal_pct_of_this_hand=round(100*l/n,3),share_pct_of_all_legal=round(100*l/S,3)))
write_rows(p/'hand_summary.csv',written)
print('Verified no packet and opponent-side evidence',len(missing),'FH',sum(r['true_hand']=='forehand' and r['row'] in missing for r in he))
for key in ('outside_blade','no_plane_crossing','no_window'):
    rr=[r for r in ft if r['hand']=='forehand' and r['fault']==key]
    print(key,len(rr),round(float(np.median([float(r['min_cross_radius_m']) for r in rr])),4) if key=='outside_blade' else '')
