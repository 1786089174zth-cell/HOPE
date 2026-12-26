"""Only real per-log-window counters. Does not modify the local trainer row."""
import math
import sys

ABC = ('attempts', 'contacts', 'legal_returns')
BUCKETS = ('mid_fast', 'high_fast', 'low', 'ordinary')


def scalars(row, limit):
    out = {k:v for k,v in row.items() if isinstance(v,(int,float)) and math.isfinite(v)}
    families = sorted(k.split('/')[1] for k in row if k.startswith('ft48/') and k.endswith('/attempts') and k.count('/') == 2)
    def counts(prefix):
        a,h,l = (row[f'{prefix}/{key}'] for key in ABC)
        if not 0 <= l <= h <= a or any(int(x)!=x for x in (a,h,l)):
            raise ValueError('Inconsistent physical counts for '+prefix)
        return a,h,l
    def add(*triples):
        return tuple(map(sum,zip(*triples)))
    def ratio(key,n,d):
        if d:
            out[key]=n/d
        else:
            out.pop(key,None)
    def guard(prefix,den,keys):
        if not row.get(prefix+den):
            for key in keys.split():
                out.pop(prefix+key,None)
    def publish(name,triple):
        a,h,l=triple
        for key,v in zip(ABC,triple):
            out[name+'/physical_'+key]=v
        ratio(name+'/physical_contact_rate',h,a)
        ratio(name+'/physical_legal_return_rate',l,a)
        ratio(name+'/physical_legal_given_contact',l,h)
        ratio(name+'/physical_miss_rate',a-h,a)
    by={'ft48':add(counts('ft48_interior'),counts('ft48_edge')), 'stream':counts('native_stream')}
    for source,expected in by.items():
        if add(*(counts(source+'/'+f) for f in families))!=expected:
            raise ValueError('Motion and source count mismatch in '+source)
    for f in families:
        publish(f,add(*(counts(s+'/'+f) for s in by)))
        p=f+'/'
        guard(p,'contact_command_samples','contact_tick_face_err_deg contact_tick_drive_mps')
        guard(p,'short_notice_strikes','short_notice_hit_rate')
        guard(p,'window_strikes','hit_rate strike_pos_err_m return_err_mps face_rate_deg_s')
        guard(p,'window_landings','landing_err_m')
        guard(p,'window_rush_strikes','rush_hit_rate')
    by['combined']=add(*by.values())
    if by['combined'][0]!=row['task/physical_attempts']:
        raise ValueError('Combined attempt mismatch')
    for label,(a,h,l) in by.items():
        ratio('physical/'+label+'_legal_rate',l,a)
        ratio('physical/'+label+'_contact_rate',h,a)
        ratio('physical/'+label+'_legal_given_contact',l,h)
    publish('task',by['combined'])
    ratio('physical/stream_fraction',by['stream'][0],by['combined'][0])
    for d,keys in (('strikes','hit_rate position_pass_rate virtual_hit_rate strike_pos_err_m strike_vel_err_mps strike_normal_err_deg return_err_mps return_within_0p3_mps face_rate_deg_s table_touch_rate'),('short_notice_strikes','short_notice_hit_rate'),('rush_strikes','rush_hit_rate'),('landing_samples','landing_err_m landing_within_0p2_m'),('stroke_ticks','torque_at_limit_stroke_tick_rate')):
        guard('task/',d,keys)
    guard('impact/','visible_contacts','angle_deg within_10 over_20')
    for name,key in [('received','first'),('locked','lock'),('stroke_locked','stroke_lock')]:
        guard('planner/',name,'mean_'+key+'_lead_s')
    # A hand lock is counted even if the concrete stroke never locks.
    # In selector mode these are support tests, not an oracle of the best stroke.
    for what,den in (('hand','locked'),('stroke','stroke_locked')):
        key='planner/'+what+'_correct'
        if key in row:
            ratio('planner/'+what+'_support_rate',row[key],row['planner/'+den])
    for k in list(out):
        if k.startswith('retime/') and not k.endswith('_strikes') and not row.get(k.split('_')[0]+'_strikes'):
            out.pop(k)
    if 'v12/low_attempts' in row:
        groups=['v12/'+q+'_' for q in BUCKETS]
        n=by['stream'][0]
        if sum(row[g+'attempts'] for g in groups)!=n:
            raise ValueError('Streaming bucket denominators disagree')
        for k in list(row):
            if k.startswith('v12/') and k.endswith('_attempts'):
                pre=k[:-8]
                ratio(pre+'share',row[k],n)
                guard(pre,'attempts','hit_rate legal_rate notice_ms lt300_fraction')
                guard(pre,'contacts','pitch_bias_deg abs_yaw_deg speed_err_mps drive_bias_mps')
        visible=sum(row[g+'contacts'] for g in groups)
        if visible:
            for key in ('pitch_bias_deg','abs_yaw_deg','speed_err_mps','drive_bias_mps'):
                out['visible_stream/'+key]=sum(row[g+key]*row[g+'contacts'] for g in groups if row[g+'contacts'])/visible
    if row.get('it_per_s',0)>0:
        out['progress/eta_hours']=max(0,limit-row['iteration']-1)/row['it_per_s']/3600.
    for k in row:
        if k.startswith('review/') and k.endswith('_ticks'):
            for field in ('terminated','torque','range','posture'):
                counter=k[:-5]+field
                if not 0<=row[counter]<=row[k]:
                    raise ValueError('Invalid control tick count for '+counter)
                ratio(counter+'_rate',row[counter],row[k])
    torch=sys.modules.get('torch')
    if torch and torch.cuda.is_initialized():
        free,total=torch.cuda.mem_get_info()
        out.update({'gpu/device_used_MiB':(total-free)/1048576,'gpu/torch_peak_reserved_MiB':torch.cuda.max_memory_reserved()/1048576,'gpu/torch_peak_allocated_MiB':torch.cuda.max_memory_allocated()/1048576})
    return out
