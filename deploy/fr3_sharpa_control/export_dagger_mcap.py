"""Offline MCAP → LeRobot v2.1 BC/RECAP datasets with an explicit mask contract.

Images are decoded from original MCAP, never from deployment preview videos.
The generated dataset must be consumed by a mask-aware training adapter; see
load_action_chunk(). It is deliberately not a generic unmasked BC dataset.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import uuid

import numpy as np

from .check_dagger import control_records, inspect
from .dagger_segments import classify, excluded_ranges, horizon_lengths, PART_SIZES
from .mcap_actions import GROUPS, output_topic
from .mcap_storage import digest
from .recording import write_json
from .dagger_mcap_io import messages, numeric_streams


def align(rows, timeline, max_age_s):
    stamps=np.asarray([r[0] for r in rows],dtype=np.int64)
    values=np.asarray([r[1] for r in rows],dtype=np.float32)
    indices=np.searchsorted(stamps,timeline,side='right')-1
    valid=(indices>=0)&(timeline-stamps[np.maximum(indices,0)]<=round(max_age_s*1e9))
    return values[np.maximum(indices,0)],valid


def video_frames(episode, topic):
    import av
    codec=av.CodecContext.create('h264','r')
    previous=-1
    for _,stamp,value in messages(episode,[topic]):
        if value.format.lower() not in ('h264','avc'):raise ValueError('Expected H.264 access units')
        if stamp<=previous:raise ValueError('Video topic duplicated across files or nonmonotonic')
        previous=stamp
        frames=codec.decode(av.Packet(bytes(value.data)))
        if len(frames)!=1:raise ValueError('Expected one decoded frame per low-latency access unit')
        yield stamp,frames[0]


def write_video(episode, topic, timeline, path, *, max_age_s=.25):
    import av
    path.parent.mkdir(parents=True,exist_ok=True)
    samples=iter(video_frames(episode,topic));upcoming=next(samples,None);current=None
    shape=None
    with av.open(str(path),'w') as output:
        stream=output.add_stream('libx264',rate=30);stream.pix_fmt='yuv420p'
        stream.options={'crf':'18','preset':'fast','color_range':'tv','colorspace':'bt709',
                        'color_primaries':'bt709','color_trc':'iec61966-2-1'}
        stream.codec_context.thread_count=1
        for index,stamp in enumerate(timeline):
            while upcoming is not None and upcoming[0]<=stamp:
                current=upcoming;upcoming=next(samples,None)
            if current is None or stamp-current[0]>round(max_age_s*1e9):
                raise ValueError('Missing/stale causal RGB frame: '+topic)
            frame=current[1]
            if shape is None:
                shape=[frame.height,frame.width,3];stream.height,stream.width=shape[:2]
            if shape[:2]!=[frame.height,frame.width]:raise ValueError('Video resolution changed')
            # A fresh frame avoids mutating a repeated decoder frame's timestamp.
            copy=av.VideoFrame.from_ndarray(frame.to_ndarray(format='rgb24'),format='rgb24')
            copy=copy.reformat(format='yuv420p',src_colorspace='ITU709',dst_colorspace='ITU709',
                               src_color_range='JPEG',dst_color_range='MPEG')
            copy.pts=index;copy.time_base=Fraction(1,30)
            for packet in stream.encode(copy):output.mux(packet)
        for packet in stream.encode():output.mux(packet)
    with av.open(str(path)) as check:
        if sum(1 for _ in check.decode(video=0))!=len(timeline):raise ValueError('Video readback frame count mismatch')
    return dict(dtype='video',shape=shape,names=['height','width','channel'],info={
        'video.fps':30,'video.height':shape[0],'video.width':shape[1],'video.channels':3,
        'video.codec':'h264','video.pix_fmt':'yuv420p','video.is_depth_map':False,'has_audio':False})


def write_package(episode, output, task_card, *, purpose, cameras, follow_trim_s=.3,
                  pre_takeover_s=1., latest_round=None, auto_weight=.3, numeric_only=False, format_report=None):
    """One input episode per immutable output package; never modifies raw MCAP."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    episode=Path(episode).resolve();output=Path(output).absolute()
    if purpose not in ('bc','recap') or not all(math.isfinite(v) and v>=0 for v in (follow_trim_s,pre_takeover_s)) or not 0<auto_weight<1:
        raise ValueError('Invalid purpose, split durations or auto weight')
    if output.exists() or output.resolve().is_relative_to(episode):
        raise ValueError('Output must be new and outside the original episode')
    if not numeric_only and not cameras:raise ValueError('RGB export requires explicit --camera key=topic mapping')
    report=inspect(episode,task_card)
    if report['status']!='PASSED':raise ValueError('DAgger gates failed: '+'; '.join(report['failures']))
    info=json.loads((episode/'episode.json').read_text())
    if not numeric_only:
        if not format_report or format_report.get('status')!='PASSED' or format_report.get('episode_uid')!=info['episode_uid'] or format_report.get('manifest_sha256')!=digest(episode/'manifest.json'):
            raise ValueError('RGB training export requires current episode-bound check_mcap format report')
    if info['source_type'] in ('eval','deployment'):raise ValueError('Evaluation data is excluded to prevent training leakage')
    if purpose=='recap' and info['task_result'] not in ('success','failure'):raise ValueError('RECAP requires a known episode result')
    if (purpose=='bc' and not info.get('dagger',{}).get('segments') and
            info['source_type']!='initial_demo' and not (latest_round is not None and
            info.get('dagger',{}).get('round')==latest_round and info['task_result']=='success')):
        raise ValueError('BC has no eligible intervention/demo or explicitly selected latest-round success')
    events,contexts,ownership=control_records(episode)
    native_stamps=np.asarray([t for t,_ in ownership],dtype=np.int64)
    native=classify(native_stamps,[v for _,v in ownership],contexts,events,info,purpose=purpose,
                    follow_trim_s=follow_trim_s,pre_takeover_s=pre_takeover_s,
                    latest_round=latest_round,auto_weight=auto_weight)
    bounds=horizon_lengths(native_stamps,native['group_mask'],native['segment_id'],native['stage_tokens'])
    streams=numeric_streams(episode)
    lower=max([native_stamps[0]]+[rows[0][0] for rows in streams.values()])
    if not numeric_only:
        for topic in cameras.values():
            first=next(video_frames(episode,topic),None)
            if first is None:raise ValueError('Empty camera topic: '+topic)
            lower=max(lower,first[0])
    origin=int(native_stamps[0]);start=math.ceil((lower-origin)*30/1e9)
    indices=np.arange(start,(int(native_stamps[-1])-origin)*30//1_000_000_000+1,dtype=np.int64)
    timeline=origin+indices*1_000_000_000//30
    if not len(timeline):raise ValueError('Episode has no complete policy-clock sample')
    native_indices=np.searchsorted(native_stamps,timeline,side='right')-1
    weights=native['group_weight'][native_indices].copy()
    mask=native['group_mask'][native_indices].copy()
    mask&=(timeline-native_stamps[native_indices]<=50_000_000)[:,None]
    actions=[];states=[]
    for g,group in enumerate(GROUPS):
        action,valid_action=align(streams[output_topic(group)],timeline,.05)
        state,valid_state=align(streams[output_topic(group).replace('/action/command','/state/joints')],timeline,.25)
        actions.append(action);states.append(state)
        mask[:,g]&=valid_action
        # Every observation uses all four body parts, so stale state excludes all.
        mask[~valid_state,:]=False
    weights*=mask
    safe_horizon=bounds[native_indices].copy()
    for g in range(4):
        remaining=0
        for i in range(len(timeline)-1,-1,-1):
            remaining=remaining+1 if mask[i,g] else 0
            safe_horizon[i,g]=min(safe_horizon[i,g],remaining)
    expanded_mask=np.repeat(mask,PART_SIZES,axis=1)
    expanded_weight=np.repeat(weights,PART_SIZES,axis=1)
    eligible=np.any(mask,axis=1)
    if not eligible.any():raise ValueError('No eligible frames after split and freshness checks')
    segment=native['segment_id'][native_indices]
    mode=native['control_state'][native_indices]
    count=len(timeline)
    # Preserve per-stage prompts; a single episode may contain five/seven tasks.
    ci=0;context={};task_ids=[];task_names=[]
    for stamp in timeline:
        while ci<len(contexts) and contexts[ci][0]<=stamp:context=contexts[ci][1];ci+=1
        prompt=context.get('prompt') or info.get('task_description') or info['task_id']
        if prompt not in task_names:task_names.append(prompt)
        task_ids.append(task_names.index(prompt))
    columns={'observation.state':np.concatenate(states,axis=1),'action':np.concatenate(actions,axis=1),
        'timestamp':(np.arange(count)/30).astype(np.float32),'frame_index':np.arange(count,dtype=np.int64),
        'episode_index':np.zeros(count,dtype=np.int64),'index':np.arange(count,dtype=np.int64),
        'task_index':np.asarray(task_ids,dtype=np.int64),'source_timestamp_ns':timeline,
        'dagger.is_intervention':segment>=0,'dagger.segment_id':segment,'dagger.control_state':mode,
        'dagger.action_mask':expanded_mask,'dagger.action_weight':expanded_weight,
        'dagger.max_horizon':safe_horizon.astype(np.int64),'dagger.excluded':~eligible}
    if purpose=='recap':
        columns['dagger.steps_to_end']=(np.cumsum(eligible[::-1])[::-1]-eligible).astype(np.int64)
        columns['dagger.task_success']=np.full(count,info['task_result']=='success')
    temporary=output.with_name('.'+output.name+'-'+uuid.uuid4().hex+'.partial')
    temporary.mkdir(parents=True)
    try:
        features={}
        data={}
        names=[n for _,ns in GROUPS.values() for n in ns]
        for key,value in columns.items():
            data[key]=(pa.FixedSizeListArray.from_arrays(pa.array(value.ravel()),value.shape[1])
                       if value.ndim==2 else pa.array(value.tolist()))
            features[key]=dict(dtype='string' if value.dtype.kind in ('U','O') else str(value.dtype),
                shape=[value.shape[1] if value.ndim==2 else 1],
                names=names if key in ('action','observation.state') else None)
        data_path=temporary/'data/chunk-000/episode_000000.parquet';data_path.parent.mkdir(parents=True)
        pq.write_table(pa.table(data),data_path,compression='zstd')
        if pq.read_table(data_path).num_rows!=count:raise ValueError('Parquet readback count mismatch')
        for key,topic in ({} if numeric_only else cameras).items():
            video_key='observation.images.'+key
            features[video_key]=write_video(episode,topic,timeline,temporary/f'videos/chunk-000/{video_key}/episode_000000.mp4')
        meta=temporary/'meta';meta.mkdir()
        excluded=excluded_ranges(timeline,mask)
        write_json(meta/'info.json',dict(codebase_version='v2.1',robot_type='franka-sharpa',fps=30,
            total_episodes=1,total_frames=count,total_tasks=len(task_names),total_chunks=1,chunks_size=1000,
            total_videos=0 if numeric_only else len(cameras),splits={'train':'0:1'},features=features,
            data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'))
        record=dict(episode_index=0,tasks=task_names,length=count,source_episode_uid=info['episode_uid'],
            task_result=info['task_result'],end_reason=info['end_reason'],excluded=excluded,
            source_id=info['source_id'],dagger=info.get('dagger'))
        (meta/'episodes.jsonl').write_text(json.dumps(record,ensure_ascii=False)+'\n')
        (meta/'tasks.jsonl').write_text(''.join(json.dumps(dict(task_index=i,task=t),ensure_ascii=False)+'\n' for i,t in enumerate(task_names)))
        stats={}
        for key,value in columns.items():
            if value.dtype.kind not in 'bifu':continue
            values=value.astype(np.float64)
            if key=='action':
                # Excluded drift/holds must not contaminate action normalization.
                per_dimension=[values[expanded_mask[:,g],g] for g in range(58)]
                stats[key]={name:[float(fn(v)) if len(v) else default for v in per_dimension]
                    for name,fn,default in [('min',np.min,0.),('max',np.max,0.),('mean',np.mean,0.),('std',np.std,1.)]}
                stats[key]['dimension_count']=[len(v) for v in per_dimension]
            else:
                if key=='observation.state':values=values[eligible]
                stats[key]={name:np.atleast_1d(v).tolist() for name,v in dict(min=values.min(axis=0),
                    max=values.max(axis=0),mean=values.mean(axis=0),std=values.std(axis=0)).items()}
            stats[key]['count']=[int(eligible.sum()) if key in ('action','observation.state') else count]
        (meta/'episodes_stats.jsonl').write_text(json.dumps(dict(episode_index=0,stats=stats))+'\n')
        protocol=dict(schema='sharpa.dagger.export.v1',specification='DAgger v0.5',purpose=purpose,
            fps=30,follow_trim_s=follow_trim_s,pre_takeover_s=pre_takeover_s,latest_round=latest_round,
            optional_auto_weight=auto_weight,source_type_mapping={'dagger':'hg_dagger','deployment':'eval'},
            group_order=list(GROUPS),group_dimensions=PART_SIZES,action_basis=info.get('action_semantics'),
            cameras=cameras,numeric_only=numeric_only,source_episode=str(episode),
            source_manifest_sha256=digest(episode/'manifest.json'),
            source_episode_sha256=digest(episode/'episode.json'),excluded=excluded,
            required_training_adapter='load_action_chunk; MUST use action_mask, action_weight and max_horizon',
            format_certification='NOT_APPLICABLE_NUMERIC_FIXTURE' if numeric_only else format_report,
            advantage='computed_by_training_side',
            roi='only_explicit_recorded_camera_topics; no_synthetic_human_ROI')
        write_json(meta/'platform_protocol.json',protocol)
        write_json(meta/'dagger_validation.json',report)
        (meta/'task_card.yaml').write_text(__import__('yaml').safe_dump(task_card,allow_unicode=True,sort_keys=True))
        files=[p for p in sorted(temporary.rglob('*')) if p.is_file()]
        (temporary/'checksums.sha256').write_text(''.join(digest(p)+'  '+p.relative_to(temporary).as_posix()+'\n' for p in files))
        output.parent.mkdir(parents=True,exist_ok=True);temporary.rename(output)
    except BaseException:
        # Keep failed output for diagnostics; never publish it as a final dataset.
        write_json(temporary/'export_failure.json',{'status':'FAILED'})
        raise
    return dict(status='COMPLETE',purpose=purpose,frames=count,eligible_frames=int(eligible.sum()),
        output=str(output),training_adapter_required=True,numeric_only=numeric_only)


def load_action_chunk(package, frame_index, horizon=50):
    """Mask-safe adapter primitive: no padding/cross-boundary copying of labels."""
    import pyarrow.parquet as pq
    if type(frame_index) is not int or type(horizon) is not int or horizon<1:
        raise ValueError('Frame index and positive horizon must be integers')
    table=pq.read_table(Path(package)/'data/chunk-000/episode_000000.parquet')
    if not 0<=frame_index<table.num_rows:raise IndexError(frame_index)
    rows=table.slice(frame_index,min(horizon,table.num_rows-frame_index)).to_pydict()
    count=len(rows['action']);mask=np.asarray(rows['dagger.action_mask'],dtype=bool)
    weights=np.asarray(rows['dagger.action_weight'],dtype=np.float32)
    lengths=np.repeat(np.asarray(rows['dagger.max_horizon'][0]),PART_SIZES)
    boundary_mask=np.arange(count)[:,None]<lengths[None,:]
    mask&=boundary_mask;weights*=mask
    return dict(action=np.asarray(rows['action'],dtype=np.float32),action_mask=mask,action_weight=weights)


def main():
    import yaml
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--task-card',type=Path,required=True)
    p.add_argument('--purpose',choices=('bc','recap'),required=True)
    p.add_argument('--format-report',type=Path,help='check_mcap 生成的 dagger-format-validation.json；RGB训练导出必需')
    p.add_argument('--camera',action='append',default=[],help='dataset_key=/MCAP/video/topic; repeat for each RGB view')
    p.add_argument('--numeric-only',action='store_true',help='Validation artifact only; no RGB training input')
    p.add_argument('--follow-trim-s',type=float,default=.3);p.add_argument('--pre-takeover-s',type=float,default=1.)
    p.add_argument('--latest-round',type=int);p.add_argument('--auto-weight',type=float,default=.3)
    a=p.parse_args();cameras={}
    for mapping in a.camera:
        key,topic=mapping.split('=',1)
        if not re.fullmatch(r'[A-Za-z0-9_]+',key) or key in cameras or not topic.startswith('/'):
            p.error('Camera mapping requires a unique safe key and absolute topic')
        cameras[key]=topic
    if not math.isfinite(a.auto_weight) or not 0<a.auto_weight<1:p.error('Auto weight must be between zero and one')
    print(json.dumps(write_package(a.episode,a.out,yaml.safe_load(a.task_card.read_text()),purpose=a.purpose,
        cameras=cameras,follow_trim_s=a.follow_trim_s,pre_takeover_s=a.pre_takeover_s,
        latest_round=a.latest_round,auto_weight=a.auto_weight,numeric_only=a.numeric_only,
        format_report=json.loads(a.format_report.read_text()) if a.format_report else None),ensure_ascii=False))


if __name__=='__main__':main()
