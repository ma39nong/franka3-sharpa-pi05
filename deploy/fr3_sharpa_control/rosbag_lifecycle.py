"""DAgger sqlite rosbag lifecycle adapter and read-only postflight (no MCAP imports).

This standalone module is vendored byte-for-byte into the two conversion services.
Persistent states are evidence, never a replacement for validating the actual bag.
"""
from collections import Counter, defaultdict
from bisect import bisect_right
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import time
import uuid
from copy import deepcopy
import threading

import yaml

VERSION = 'dagger-rosbag-postflight-v1'
_CACHE = {}
_CACHE_LOCK = threading.RLock()
MAX_GAP_NS = 200_000_000
MAX_CLOCK_DELTA_NS = 2_000_000_000
HAND = ('thumb_CMC_FE','thumb_CMC_AA','thumb_MCP_FE','thumb_MCP_AA','thumb_IP',
        'index_MCP_FE','index_MCP_AA','index_PIP','index_DIP','middle_MCP_FE','middle_MCP_AA','middle_PIP','middle_DIP',
        'ring_MCP_FE','ring_MCP_AA','ring_PIP','ring_DIP','pinky_CMC','pinky_MCP_FE','pinky_MCP_AA','pinky_PIP','pinky_DIP')
STATUS = '/teleop/arm_command_status'
VALIDATED = '/teleop/validated_arm_commands'
LEGACY_HANDS = '/openpi/executed_joint_targets'
CORE = {**{f'/cam{i}/color/image_raw':'sensor_msgs/msg/Image' for i in range(3)},
        **{f'/{side}/franka/joint_states':'sensor_msgs/msg/JointState' for side in ('left','right')},
        **{f'/sharpa/{side}/{kind}':'sensor_msgs/msg/JointState' for side in ('left','right') for kind in ('joint_states','command')},
        VALIDATED:'sensor_msgs/msg/JointState',STATUS:'teleop_interfaces/msg/ArmCommandStatus'}
STATUS_DEF = 'std_msgs/Header header\nstring source\nstring session_id\nuint64 sequence\nstring[] accepted_sides\nstring[] faults\n'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


_MODULE_SHA256 = sha(__file__)


def _json(path):
    value=json.loads(Path(path).read_text())
    if not isinstance(value,dict):raise ValueError(f'Expected JSON object: {path}')
    return value


def evidence(path,run_directory=None):
    """Never let compact fallback hide an explicit FAILED/RECORDING report."""
    path=Path(path);reports=[];files={};quality={};identity={}
    def consume(folder,external=False):
        nonlocal quality,identity
        p=folder/'episode.json'
        if p.is_file():
            doc=_json(p);files[str(p.resolve())]=sha(p)
            report=doc.get('run_summary',{}).get('recording.json')
            if report:reports.append(report)
            quality=doc.get('quality') or quality
            identity={k:doc[k] for k in ('episode_uid','episode_id','recording_id') if k in doc}
        p=folder/'recording.json'
        if p.is_file():reports.append(_json(p));files[str(p.resolve())]=sha(p)
        p=folder/'data_quality.json'
        if p.is_file():quality=_json(p);files[str(p.resolve())]=sha(p)
    consume(path)
    if run_directory is not None and Path(run_directory).resolve()!=path.resolve():consume(Path(run_directory),True)
    persisted=path/'collection_state.json'
    prior=_json(persisted) if persisted.is_file() else {}
    if prior and prior.get('adapter')!=VERSION and (prior.get('finalized') is not True or prior.get('state')!='finalized' or prior.get('failures')):
        raise ValueError('Explicit collection_state is not finalized or reports failures')
    if prior.get('adapter')==VERSION:
        original=prior.get('original_evidence',{})
        if original.get('recording'):reports.append(original['recording'])
        if not quality:quality=original.get('quality',{})
        if not identity:identity=original.get('identity',{})
    if not reports:raise FileNotFoundError(f'Missing DAgger recording lifecycle evidence: {path}; use --run-directory for old sidecar layout')
    for report in reports:
        if not isinstance(report,dict) or report.get('status')!='COMPLETE' or report.get('error'):
            raise ValueError('Recording lifecycle is not COMPLETE: '+str(report.get('status') if isinstance(report,dict) else report))
    starts={r.get('started_unix_ns') for r in reports};ends={r.get('ended_unix_ns') for r in reports}
    if len(starts)!=1 or len(ends)!=1:raise ValueError('Conflicting lifecycle start/end evidence')
    start,end=next(iter(starts)),next(iter(ends))
    if type(start) is not int or type(end) is not int or not 0<start<end:raise ValueError('Missing or invalid recording close time')
    execution=quality.get('execution',{})
    if execution:
        normal=execution.get('outcome')=='FINISHED' and execution.get('returncode') in (0,130,None)
        operator=(execution.get('outcome')=='STOPPED' and execution.get('reason') in ('operator stop','execution exit code: 130') and execution.get('returncode') in (0,130))
        if not (normal or operator) or execution.get('recorder_closed') is not True:
            raise ValueError('Execution/recorder cleanup not successfully finalized: '+str(execution))
    return dict(recording=reports[0],quality=quality,identity=identity),files,prior


def _snapshot(path):
    return {str(p.resolve()):(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns,p.stat().st_ino,p.stat().st_dev)
            for p in Path(path).rglob('*') if p.is_file()}


def _header(data):
    if len(data)<16 or data[:2] not in (b'\x00\x01',b'\x00\x00'):raise ValueError('Invalid CDR1 header')
    endian='<' if data[1] else '>'
    sec,ns,n=struct.unpack_from(endian+'iII',data,4)
    if sec<0 or ns>=10**9 or sec==ns==0 or n<1 or n>4096:raise ValueError('Invalid source header timestamp/frame id')
    if len(data)<16+n or data[16+n-1]!=0:raise ValueError('Invalid CDR frame_id string')
    data[16:16+n-1].decode('utf-8')
    return sec*10**9+ns,16+n,endian


def _image(data,total):
    stamp,pos,endian=_header(data)
    def u32():
        nonlocal pos
        pos=4+((pos-4+3)//4)*4
        v=struct.unpack_from(endian+'I',data,pos)[0];pos+=4;return v
    height,width=u32(),u32();n=u32()
    if not 1<=n<=128:raise ValueError('Invalid Image encoding string')
    if len(data)<pos+n or data[pos+n-1]!=0:raise ValueError('Invalid CDR Image encoding string')
    encoding=data[pos:pos+n-1].decode('ascii');pos+=n
    byteorder=data[pos];pos+=1;step=u32();length=u32()
    pixel={'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4,'mono8':1,'mono16':2}
    bpp=pixel.get(encoding)
    if bpp is None:
        import re
        match=re.fullmatch(r'(8[US]|16[US]|32[SF]|64F)C([1-9][0-9]*)',encoding)
        if match:bpp=int(match[1][:-1])//8*int(match[2])
    if not bpp or min(width,height)<=0 or byteorder not in (0,1) or step<width*bpp or length!=height*step or pos+length!=total:
        raise ValueError('Invalid Image size/encoding/stride/payload length')
    return stamp,(height,width,encoding,step)


def _joint(message,topic):
    names=list(message.name);n=len(names)
    if not n or len(set(names))!=n or len(message.position)!=n:raise ValueError('Invalid JointState names/position dimensions: '+topic)
    for field in ('position','velocity','effort'):
        values=getattr(message,field)
        if len(values) not in (0,n) or any(not math.isfinite(float(x)) for x in values):raise ValueError('Invalid/nonfinite JointState '+field+': '+topic)
    groups=[]
    if topic==LEGACY_HANDS:
        expected={f'{side}_fr3_joint{i}' for side in ('left','right') for i in range(1,8)} | {side+'_'+j for side in ('left','right') for j in HAND}
        if set(names)!=expected:raise ValueError('Invalid legacy 58D dispatched-target names')
        # Never use the legacy arm portion as post-gateway accepted commands.
        groups=['command.left_hand','command.right_hand']
    elif topic==VALIDATED:
        allowed={f'{s}_fr3v2_joint{i}' for s in ('left','right') for i in range(1,8)}
        if not set(names)<=allowed:raise ValueError('Unexpected validated arm joint names')
        for side in ('left','right'):
            required={f'{side}_fr3v2_joint{i}' for i in range(1,8)};present=required&set(names)
            if present and present!=required:raise ValueError('Partial arm joint group')
            if present:groups.append('command.'+side+'_arm')
    elif topic.startswith('/sharpa/'):
        side=topic.split('/')[2];command=topic.endswith('/command')
        expected=set(HAND) if command else {side+'_'+x for x in HAND}
        if set(names)!=expected:raise ValueError('Unexpected 22-joint hand names: '+topic)
        groups.append(('command.' if command else 'state.')+side+'_hand')
    elif topic in ('/left/franka/joint_states','/right/franka/joint_states'):
        side=topic.split('/')[1];required={f'{side}_fr3_joint{i}' for i in range(1,8)}
        if set(names)!=required:raise ValueError('Unexpected 7-joint arm names: '+topic)
        groups.append('state.'+side+'_arm')
    return groups


def _validate(path,*,run_directory=None):
    """Read every header/numeric sample, validate counts/SQLite/hashes and source window.

    Does not mutate the bag. Failure never becomes finalized, even if the writer
    said COMPLETE. Source-time gaps >200 ms are rejected, not silently repaired.
    """
    path=Path(path).resolve();before=_snapshot(path)
    result=dict(adapter=VERSION,state='incomplete',finalized=False,failures=[],validation_report={},validated_unix_ns=time.time_ns())
    try:
        meta=yaml.safe_load((path/'metadata.yaml').read_text())['rosbag2_bagfile_information']
        if meta.get('storage_identifier')!='sqlite3' or meta.get('compression_format'):raise ValueError('Only uncompressed sqlite3 rosbag inputs supported; MCAP is not handled')
        original,proof,prior=evidence(path,run_directory)
        result.update(original_evidence=original,lifecycle_files=proof,
                      source_recording_id=original['identity'].get('episode_uid') or original['identity'].get('recording_id') or original['quality'].get('run_id') or prior.get('source_recording_id') or 'dagger-'+hashlib.sha256((str(original['recording']['started_unix_ns'])+':'+str(original['recording']['ended_unix_ns'])+':'+sha(path/'metadata.yaml')).encode()).hexdigest())
        start,end=original['recording']['started_unix_ns'],original['recording']['ended_unix_ns']
        required=dict(CORE)
        for topic,kind in original['recording'].get('topics',{}).items():
            if ('/depth/' in topic and topic.endswith('/image_raw')) or ('/tactile/' in topic and not topic.endswith('/contact_point')):required[topic]=kind
        expected={};types={}
        for entry in meta['topics_with_message_count']:
            spec=entry['topic_metadata'];topic=spec['name']
            if topic in expected or spec.get('serialization_format')!='cdr':raise ValueError('Duplicate topic or non-CDR serialization')
            expected[topic]=entry['message_count'];types[topic]=spec['type']
        # Older reports may omit the enabled-topic inventory. An actual
        # continuous depth/tactile stream still participates in the window;
        # never validate RGB alone while silently ignoring a recorded modality.
        for topic,kind in types.items():
            continuous_depth='/depth/' in topic and topic.endswith('/image_raw')
            continuous_tactile='/tactile/' in topic and not topic.endswith('/contact_point')
            if expected[topic] and (continuous_depth or continuous_tactile):
                wanted=('std_msgs/msg/UInt64MultiArray' if topic.endswith('/sample_info') else
                        'geometry_msgs/msg/WrenchStamped' if topic.endswith('/wrench') else 'sensor_msgs/msg/Image')
                if kind!=wanted:raise ValueError('Unexpected continuous modality type: '+topic)
                required[topic]=wanted
        legacy_sides=[side for side in ('left','right') if f'/sharpa/{side}/command' not in types]
        if legacy_sides:
            if types.get(LEGACY_HANDS)!='sensor_msgs/msg/JointState':raise ValueError('No canonical or legacy SDK hand command evidence')
            for side in legacy_sides:required.pop(f'/sharpa/{side}/command')
            required[LEGACY_HANDS]='sensor_msgs/msg/JointState'
        for topic,kind in required.items():
            if types.get(topic)!=kind or expected.get(topic,0)<2:raise ValueError('Missing/type mismatch/insufficient required stream: '+topic)
        for name in ('*.partial','*.tmp','*-wal','*-shm'):
            if list(path.rglob(name)):raise ValueError('Unclosed/temporary bag files present')
        from rosbags.typesys import Stores,get_typestore,get_types_from_msg
        store=get_typestore(Stores.ROS2_HUMBLE);store.register(get_types_from_msg(STATUS_DEF,'teleop_interfaces/msg/ArmCommandStatus'))
        times=defaultdict(list);counts=Counter();shapes={};volumes=[];last_source={};rx_first=None;rx_last=None;arm_statuses=defaultdict(list);missing_joint_fields=defaultdict(Counter)
        relative=meta['relative_file_paths']
        if not relative or len(set(relative))!=len(relative):raise ValueError('Invalid/duplicate bag volumes')
        # Order volumes by their declared recording order, and rows by receipt time.
        for name in relative:
            raw=path/name;f=raw.resolve()
            if not f.is_relative_to(path) or raw.is_symlink() or not f.is_file():raise ValueError('Missing or unsafe bag volume: '+str(name))
            with sqlite3.connect(f.as_uri()+'?mode=ro',uri=True) as db:
                db.execute('PRAGMA query_only=ON')
                if db.execute('PRAGMA quick_check').fetchall()!=[('ok',)]:raise ValueError('SQLite quick_check failed')
                local={i:(n,t,s) for i,n,t,s in db.execute('SELECT id,name,type,serialization_format FROM topics')}
                for tid,(topic,kind,encoding) in local.items():
                    if types.get(topic)!=kind or encoding!='cdr':raise ValueError('SQLite/metadata topic type mismatch: '+topic)
                for mid,tid,rx,total,prefix in db.execute('SELECT id,topic_id,timestamp,length(data),substr(data,1,8192) FROM messages ORDER BY timestamp,id'):
                    if tid not in local:raise ValueError('Orphaned topic_id in messages')
                    topic,kind,_=local[tid];counts[topic]+=1
                    rx_first=rx if rx_first is None else min(rx_first,rx);rx_last=rx if rx_last is None else max(rx_last,rx)
                    if not start<=rx<=end:raise ValueError('Message outside actual recording gate: '+topic)
                    if kind=='sensor_msgs/msg/Image':
                        stamp,shape=_image(prefix,total)
                        if topic in shapes and shapes[topic]!=shape:raise ValueError('Image shape/encoding changed: '+topic)
                        shapes[topic]=shape
                    elif kind in ('sensor_msgs/msg/JointState','geometry_msgs/msg/WrenchStamped','teleop_interfaces/msg/ArmCommandStatus','std_msgs/msg/UInt64MultiArray'):
                        data=db.execute('SELECT data FROM messages WHERE id=?',(mid,)).fetchone()[0]
                        msg=store.deserialize_cdr(data,kind)
                        if kind=='std_msgs/msg/UInt64MultiArray':
                            if not topic.endswith('/sample_info'):continue
                            if len(msg.data)!=3:raise ValueError('Invalid tactile sample clock metadata')
                            stamp=int(msg.data[1])
                        else:stamp=_header(prefix)[0]
                        if kind=='sensor_msgs/msg/JointState':
                            for field in ('velocity','effort'):
                                if not len(getattr(msg,field)):missing_joint_fields[topic][field]+=1
                            for group in _joint(msg,topic):
                                if topic!=LEGACY_HANDS or group.split('.')[1].removesuffix('_hand') in legacy_sides:times[group].append(stamp)
                        elif kind=='geometry_msgs/msg/WrenchStamped':
                            if any(not math.isfinite(float(getattr(v,k))) for v in (msg.wrench.force,msg.wrench.torque) for k in 'xyz'):raise ValueError('Nonfinite wrench: '+topic)
                        elif kind=='teleop_interfaces/msg/ArmCommandStatus':
                            if len(set(msg.accepted_sides))!=len(msg.accepted_sides) or any(side not in ('left','right') for side in msg.accepted_sides):raise ValueError('Invalid gateway accepted_sides')
                            if msg.faults:raise ValueError('Gateway reports faults inside recording: '+str(msg.faults))
                            for side in ('left','right'):
                                arm_statuses[side].append((stamp,side in msg.accepted_sides))
                    else:continue  # Other event/calibration payloads are counted and hashed; not continuous streams.
                    if stamp<=0 or abs(rx-stamp)>MAX_CLOCK_DELTA_NS:raise ValueError('Invalid/foreign source clock: '+topic)
                    if topic in required:
                        if stamp<=last_source.get(topic,0):raise ValueError('Non-increasing source timestamps: '+topic)
                        last_source[topic]=stamp;times[topic].append(stamp)
            volumes.append(dict(name=name,size=f.stat().st_size,sha256=sha(f)))
        if any(counts[t]!=n for t,n in expected.items()) or set(counts)-set(expected) or sum(counts.values())!=meta['message_count']:
            raise ValueError('SQLite/metadata message counts differ')
        metadata_start=meta.get('starting_time',{}).get('nanoseconds_since_epoch',meta.get('starting_time',{}).get('nanoseconds'))
        if metadata_start!=rx_first or abs(meta.get('duration',{}).get('nanoseconds',-1)-(rx_last-rx_first))>1:
            raise ValueError('Metadata recording start/duration differs from actual messages')
        if {p.resolve() for p in path.rglob('*.db3')}!={(path/v['name']).resolve() for v in volumes}:
            raise ValueError('Unlisted SQLite bag volume')
        recorder_counts=original['recording'].get('counts')
        if isinstance(recorder_counts,dict) and any(counts[t]!=n for t,n in recorder_counts.items()):raise ValueError('Recorder/SQLite message counts differ')
        # A side explicitly inactive in gateway status may hold its last
        # accepted target. Do not reject that legitimate DAgger hold as a gap,
        # or truncate the episode at that side's last command.
        for side in ('left','right'):
            commands=times['command.'+side+'_arm']
            if not commands:raise ValueError('No complete accepted command stream: '+side)
        continuous={t:times[t] for t in required if t!=VALIDATED}
        continuous.update({k:v for k,v in times.items() if k.startswith('state.') or (k.startswith('command.') and k.endswith('_hand'))})
        for topic,ts in continuous.items():
            ordered=sorted(set(ts))
            if len(ordered)<2:raise ValueError('Insufficient source-time samples: '+topic)
            if max(b-a for a,b in zip(ordered,ordered[1:]))>MAX_GAP_NS:raise ValueError('Source-time gap exceeds 200 ms: '+topic)
        common_start=max(v[0] for v in continuous.values());common_end=min(v[-1] for v in continuous.values())
        effective_start=max(common_start,start);effective_end=min(common_end,end)
        # Boundary callbacks may precede the first accepted target by a few
        # microseconds. Evaluate freshness only inside the computed common
        # source window, never use a future target to fill an internal gap.
        for side in ('left','right'):
            statuses=arm_statuses[side];commands=times['command.'+side+'_arm']
            index=bisect_right([t for t,_ in statuses],effective_start)-1
            if index>=0 and statuses[index][1]:effective_start=max(effective_start,commands[0])
        if effective_end<=effective_start:raise ValueError('Empty common validated source-time window')
        for side in ('left','right'):
            commands=times['command.'+side+'_arm']
            for stamp,active in arm_statuses[side]:
                if not active or not effective_start<=stamp<=effective_end:continue
                index=bisect_right(commands,stamp)-1
                if index<0 or stamp-commands[index]>MAX_GAP_NS:
                    raise ValueError('Active arm lacks a fresh accepted command: '+side)

        if prior.get('adapter')==VERSION:
            old={v['name']:v['sha256'] for v in (prior.get('validation_report') or prior.get('previous_validation_report',{})).get('volumes',[])}
            if old and old!={v['name']:v['sha256'] for v in volumes}:raise ValueError('Previously validated payload changed')
        for filename,digest in proof.items():
            if sha(filename)!=digest:raise ValueError('Lifecycle evidence changed during validation')
        if before!=_snapshot(path):raise ValueError('Bag changed during validation')
        result.update(state='finalized',finalized=True,validation_report=dict(
            validator=VERSION,validator_sha256=_MODULE_SHA256,max_source_gap_ns=MAX_GAP_NS,max_source_receive_clock_delta_ns=MAX_CLOCK_DELTA_NS,
            source_common_start_time_ns=common_start,source_common_end_time_ns=common_end,
            source_effective_start_time_ns=effective_start,source_effective_end_time_ns=effective_end,
            recording_gate_start_ns=start,recording_gate_end_ns=end,
            topics={t:dict(message_count=counts[t],source_first_ns=v[0],source_last_ns=v[-1]) for t,v in continuous.items()},
            message_count=sum(counts.values()),volumes=volumes,metadata_sha256=sha(path/'metadata.yaml'),
            image_shapes={t:list(v) for t,v in shapes.items()},missing_joint_fields={t:dict(v) for t,v in missing_joint_fields.items()},
            action_sources={**{side+'_arm':VALIDATED for side in ('left','right')},
                            **{side+'_hand':LEGACY_HANDS if side in legacy_sides else f'/sharpa/{side}/command' for side in ('left','right')}},
            legacy_hand_selector='named side-prefixed 22 joints only; legacy arm values are not accepted targets',
            checks=['sqlite_quick_check','topic_types','message_counts','CDR_image_structure','joint_names_dimensions_finiteness',
                    'source_clock','source_continuity','status_aware_accepted_arm_commands','common_source_window','payload_sha256','unchanged_input']))
    except Exception as error:
        result['failures']=[f'{type(error).__name__}: {error}']
    return result


def validate(path,*,run_directory=None):
    # Process-local receipts are never trusted across restarts. Archive grading
    # may move pending/episodeXX while the read-only scan runs; retry once via
    # the run's stable rosbag alias, without locking the GUI for a multi-GB scan.
    alias=Path(path)
    for attempt in range(2):
        actual=alias.resolve()
        try:
            files=_snapshot(actual)
            external=_snapshot(run_directory) if run_directory is not None else {}
            key=(str(actual),tuple(sorted(files.items())),tuple(sorted(external.items())))
        except OSError:return _validate(actual,run_directory=run_directory)
        with _CACHE_LOCK:
            if key in _CACHE:return deepcopy(_CACHE[key])
        result=_validate(actual,run_directory=run_directory)
        if result['finalized']:
            with _CACHE_LOCK:
                if len(_CACHE)>=16:_CACHE.pop(next(iter(_CACHE)))
                _CACHE[key]=deepcopy(result)
            return result
        if attempt==0 and alias.is_dir() and alias.resolve()!=actual:continue
        return result



def write_state(path,*,run_directory=None):
    path=Path(path)
    try:meta=yaml.safe_load((path/'metadata.yaml').read_text())
    except (OSError,yaml.YAMLError):meta={}
    identifier=meta.get('rosbag2_bagfile_information',{}).get('storage_identifier') if isinstance(meta,dict) else None
    if identifier is not None and identifier!='sqlite3':
        raise ValueError('Refuse rosbag lifecycle writes for non-sqlite3 storage')
    state=validate(path,run_directory=run_directory)
    out=path/'collection_state.json'
    if out.exists() and _json(out).get('adapter')!=VERSION:raise ValueError('Refuse to replace a native collector collection_state.json')
    if out.exists() and not state['finalized']:
        old=_json(out)
        baseline=old.get('validation_report') or old.get('previous_validation_report')
        if baseline:state['previous_validation_report']=baseline
    temp=out.with_name('.collection-state-'+uuid.uuid4().hex+'.tmp')
    with temp.open('w') as f:
        json.dump(state,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.replace(out)
    return state


def has_dagger_evidence(path):
    path=Path(path)
    try:
        meta=yaml.safe_load((path/'metadata.yaml').read_text())
        if isinstance(meta,dict) and meta.get('rosbag2_bagfile_information',{}).get('storage_identifier')=='mcap':return False
    except (OSError,yaml.YAMLError):pass
    if (path/'recording.json').is_file():return True
    if (path/'episode.json').is_file():
        return bool(_json(path/'episode.json').get('run_summary',{}).get('recording.json'))
    return False


def is_dagger_source(path):
    path=Path(path)
    if has_dagger_evidence(path):return True
    return any((path/name).is_file() and _json(path/name).get('adapter')==VERSION
               for name in ('collection_state.json','source_collection_state.json'))


def install_hand_aliases(bag):
    """Logical canonical hand view of legacy CDR, without modifying source bytes."""
    bag.dagger_hand_aliases={}
    if LEGACY_HANDS not in bag.topics:return
    recognized=has_dagger_evidence(bag.path)
    for name in ('collection_state.json','source_collection_state.json'):
        if (bag.path/name).is_file() and _json(bag.path/name).get('adapter')==VERSION:recognized=True
    if not recognized:return
    if any(kind!='sensor_msgs/msg/JointState' for _,_,kind in bag.topics[LEGACY_HANDS]):raise ValueError('Legacy SDK hand source has wrong type')
    for side in ('left','right'):
        topic=f'/sharpa/{side}/command'
        if topic not in bag.topics:
            bag.topics[topic]=bag.topics[LEGACY_HANDS]
            bag.dagger_hand_aliases[topic]=side


def legacy_hand_message(message,side):
    from copy import copy
    import numpy as np
    _joint(message,LEGACY_HANDS)
    indices={name:i for i,name in enumerate(message.name)}
    selected=[indices[side+'_'+name] for name in HAND]
    result=copy(message);result.name=list(HAND)
    for field in ('position','velocity','effort'):
        source=getattr(message,field)
        setattr(result,field,np.asarray([source[i] for i in selected],dtype=np.float64) if len(source) else np.array([],dtype=np.float64))
    return result


def load_dagger_state(path):
    path=Path(path)
    # No cross-directory guessing during upload: producer/explicit offline CLI can
    # embed the old parent sidecars first, so a copied episode is self-contained.
    if not any((path/name).is_file() for name in ('episode.json','recording.json','collection_state.json')):
        raise FileNotFoundError(f'Missing collection_state.json or DAgger lifecycle evidence: {path}')
    return validate(path)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bag',type=Path)
    p.add_argument('--run-directory',type=Path);p.add_argument('--write',action='store_true')
    a=p.parse_args();state=(write_state if a.write else validate)(a.bag,run_directory=a.run_directory)
    print(json.dumps(state,ensure_ascii=False,indent=2));raise SystemExit(0 if state['finalized'] else 1)


if __name__=='__main__':main()
