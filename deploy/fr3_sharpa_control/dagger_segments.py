"""DAgger v0.5 section 3.2, evaluated per native sample and per body part."""
import numpy as np

PART_SIZES = (7, 22, 7, 22)


def classify(stamps, owners, contexts, events, info, *, purpose, follow_trim_s=.3,
             pre_takeover_s=1., latest_round=None, auto_weight=.3, gap_s=.05):
    if purpose not in ('bc','recap') or min(follow_trim_s,pre_takeover_s) < 0:
        raise ValueError('Invalid purpose or negative split durations')
    stamps=np.asarray(stamps,dtype=np.int64);owners=np.asarray(owners,dtype=np.int8)
    if owners.shape != (len(stamps),4) or not len(stamps) or np.any(np.diff(stamps)<=0):
        raise ValueError('Ownership clock must be increasing N×4')
    context_index=0;current={};follow_start=np.full(4,-1,dtype=np.int64)
    previous=np.zeros(4,dtype=np.int8)
    starts=[t for t,e in events if e.get('event_type',e.get('event'))=='human_start']
    labels=[];segments=[];control=[];weights=[];stage_tokens=[]
    demo=info.get('source_type')=='initial_demo'
    optional_auto=(latest_round is not None and (info.get('dagger') or {}).get('round')==latest_round
                   and info.get('task_result')=='success')
    for i,(stamp,owner) in enumerate(zip(stamps,owners)):
        while context_index<len(contexts) and contexts[context_index][0]<=stamp:
            current=contexts[context_index][1];context_index+=1
        mode=current.get('mode')
        if not mode:raise ValueError('Ownership precedes the first control context')
        identifier=current.get('intervention_id')
        segments.append(-1 if identifier is None else identifier)
        control.append('resuming' if mode=='RESUMING' else 'intervening' if np.any(owner==2)
                       else 'auto' if mode=='POLICY' and np.any(owner==1) else 'hold')
        stage_tokens.append((current.get('stage'),current.get('generation'),identifier))
        row=[];weight=[]
        for group in range(4):
            if owner[group]==2 and (previous[group]!=2 or i and stamp-stamps[i-1]>gap_s*1e9):
                follow_start[group]=stamp
            if demo:kind='initial_demo'
            elif mode=='RESUMING':kind='resuming'
            elif mode in ('HOLD','HOLDING','IDLE','STOPPED') or owner[group]==0:kind='hold'
            elif owner[group]==2 and stamp-follow_start[group]<round(follow_trim_s*1e9):kind='follow_start'
            elif owner[group]==2:kind='human_correction'
            elif any(start-round(pre_takeover_s*1e9)<=stamp<start for start in starts):kind='pre_takeover'
            else:kind='policy_auto'
            row.append(kind)
            keep=(kind in ('initial_demo','human_correction') or
                  purpose=='recap' and kind in ('pre_takeover','policy_auto') or
                  purpose=='bc' and optional_auto and kind=='policy_auto')
            weight.append((auto_weight if kind=='policy_auto' and purpose=='bc' else 1.) if keep else 0.)
        labels.append(row);weights.append(weight);previous=owner.copy()
    weights=np.asarray(weights,dtype=np.float32)
    return dict(labels=np.asarray(labels),group_weight=weights,group_mask=weights>0,
        segment_id=np.asarray(segments,dtype=np.int64),control_state=np.asarray(control),
        stage_tokens=stage_tokens)


def horizon_lengths(stamps, group_mask, segments, tokens, *, fps=30, gap_s=.05):
    """Native discontinuities also cut windows; callers resample only afterwards."""
    stamps=np.asarray(stamps,dtype=np.int64);mask=np.asarray(group_mask,dtype=bool)
    ends=np.zeros(mask.shape,dtype=np.int64)
    last=np.full(4,len(stamps)-1,dtype=np.int64)
    for i in range(len(stamps)-1,-1,-1):
        boundary=(i==len(stamps)-1 or stamps[i+1]-stamps[i]>gap_s*1e9
                  or segments[i+1]!=segments[i] or tokens[i+1]!=tokens[i])
        for g in range(4):
            if not mask[i,g]:last[g]=i-1
            elif boundary or i+1<len(stamps) and not mask[i+1,g]:last[g]=i
            if mask[i,g]:ends[i,g]=max(0,(int(stamps[last[g]])-int(stamps[i]))*fps//1_000_000_000+1)
    return ends


def excluded_ranges(stamps, mask):
    stamps=np.asarray(stamps,dtype=np.int64);mask=np.asarray(mask,dtype=bool)
    result=[]
    for group in range(4):
        start=None
        for i in range(len(stamps)+1):
            excluded=i<len(stamps) and not mask[i,group]
            if excluded and start is None:start=i
            if not excluded and start is not None:
                result.append(dict(group=group,start_frame=start,end_frame_exclusive=i,
                    start_time_ns=int(stamps[start]),last_time_ns=int(stamps[i-1])))
                start=None
    return result
