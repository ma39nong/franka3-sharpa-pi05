"""Real CDR/sqlite postflight fixtures, no ROS nodes or robot connections."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3
import numpy as np
import pytest
import yaml
from rosbags.typesys import Stores,get_typestore,get_types_from_msg
from . import rosbag_lifecycle as life


def fixture(path,layout='compact',frames=12):
    path.mkdir(parents=True)
    store=get_typestore(Stores.ROS2_HUMBLE);store.register(get_types_from_msg(life.STATUS_DEF,'teleop_interfaces/msg/ArmCommandStatus'))
    T=store.types;times=[10**9+i*10**9//30 for i in range(frames)]
    db=sqlite3.connect(path/'data.db3')
    db.executescript('CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT,type TEXT,serialization_format TEXT,offered_qos_profiles TEXT); CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER,timestamp INTEGER,data BLOB); CREATE INDEX timestamp_idx ON messages(timestamp);')
    specs=dict(life.CORE);counts={}
    for tid,(topic,kind) in enumerate(specs.items(),1):
        db.execute('INSERT INTO topics VALUES(?,?,?,?,?)',(tid,topic,kind,'cdr',''))
        for i,t in enumerate(times):
            header=T['std_msgs/msg/Header'](T['builtin_interfaces/msg/Time'](*divmod(t,10**9)),'fixture')
            if kind.endswith('/Image'):
                msg=T[kind](header,8,8,'rgb8',0,24,np.arange(192,dtype=np.uint8))
            elif kind.endswith('/ArmCommandStatus'):msg=T[kind](header,'policy','session',i,['left','right'],[])
            else:
                if topic==life.VALIDATED:names=[f'{s}_fr3v2_joint{j}' for s in ('left','right') for j in range(1,8)]
                elif '/franka/' in topic:names=[f'{topic.split("/")[1]}_fr3_joint{j}' for j in range(1,8)]
                elif topic.endswith('/command'):names=list(life.HAND)
                else:names=[topic.split('/')[2]+'_'+n for n in life.HAND]
                msg=T[kind](header,names,np.arange(len(names),dtype=np.float64)/100,np.zeros(len(names)),np.zeros(0))
            db.execute('INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)',(tid,t+100,bytes(store.serialize_cdr(msg,kind))))
        counts[topic]=frames
    db.commit();db.close()
    meta=dict(version=5,storage_identifier='sqlite3',relative_file_paths=['data.db3'],duration=dict(nanoseconds=times[-1]-times[0]),
        starting_time=dict(nanoseconds_since_epoch=times[0]+100),message_count=sum(counts.values()),compression_format='',
        topics_with_message_count=[dict(topic_metadata=dict(name=t,type=k,serialization_format='cdr'),message_count=frames) for t,k in specs.items()])
    (path/'metadata.yaml').write_text(yaml.safe_dump(dict(rosbag2_bagfile_information=meta)))
    report=dict(status='COMPLETE',started_unix_ns=times[0]-10**7,ended_unix_ns=times[-1]+10**7,counts=counts,topics=specs)
    quality=dict(run_id='stable-recording',grade='B',execution=dict(outcome='FINISHED',returncode=0,recorder_closed=True))
    if layout=='compact':(path/'episode.json').write_text(json.dumps(dict(episode_uid='stable-uid',quality=quality,run_summary={'recording.json':report})))
    else:
        (path/'recording.json').write_text(json.dumps(report));(path/'data_quality.json').write_text(json.dumps(quality))
    return path,store


def change_report(p,**changes):
    doc=json.loads((p/'episode.json').read_text());doc['run_summary']['recording.json'].update(changes)
    (p/'episode.json').write_text(json.dumps(doc))


def state(p):return life.validate(p)


@pytest.mark.parametrize('layout',['compact','standalone'])
def test_real_sqlite_window_is_computed_and_source_remains_readonly(tmp_path,layout):
    p,_=fixture(tmp_path/'episode1',layout)
    before=life._snapshot(p);r=state(p)
    assert r['finalized'] and not r['failures'],r
    assert r['validation_report']['source_effective_start_time_ns']==10**9
    assert r['validation_report']['source_effective_end_time_ns']==10**9+11*10**9//30
    assert r['validation_report']['source_effective_start_time_ns']>r['original_evidence']['recording']['started_unix_ns']
    assert before==life._snapshot(p) and not (p/'collection_state.json').exists()


@pytest.mark.parametrize('status',['RECORDING','FAILED','INCOMPLETE','NOT_STARTED'])
def test_complete_is_not_a_rename_and_unclosed_states_fail(tmp_path,status):
    p,_=fixture(tmp_path/'episode1');change_report(p,status=status)
    r=state(p);assert not r['finalized'] and r['failures']


@pytest.mark.parametrize('defect',['count','duration','missing_command','nan','joint_name','zero_stamp','source_gap','fault','corrupt','wal'])
def test_actual_data_and_lifecycle_are_both_checked(tmp_path,defect):
    p,store=fixture(tmp_path/'episode1')
    if defect in ('count','duration'):
        meta=yaml.safe_load((p/'metadata.yaml').read_text());m=meta['rosbag2_bagfile_information']
        if defect=='count':m['message_count']+=1
        else:m['duration']['nanoseconds']+=1000
        (p/'metadata.yaml').write_text(yaml.safe_dump(meta))
    elif defect=='wal':(p/'data.db3-wal').touch()
    elif defect=='corrupt':(p/'data.db3').write_bytes(b'broken sqlite')
    else:
        with sqlite3.connect(p/'data.db3') as db:
            topic=life.STATUS if defect=='fault' else '/sharpa/left/command'
            tid,kind=db.execute('SELECT id,type FROM topics WHERE name=?',(topic,)).fetchone()
            rows=db.execute('SELECT id,data FROM messages WHERE topic_id=? ORDER BY timestamp',(tid,)).fetchall()
            if defect=='missing_command':db.execute('DELETE FROM messages WHERE topic_id=?',(tid,))
            else:
                index=6 if defect=='source_gap' else 0;mid,raw=rows[index];msg=store.deserialize_cdr(raw,kind)
                if defect=='nan':msg.position=msg.position.copy();msg.position[0]=np.nan
                elif defect=='joint_name':msg.name[0]='wrong_joint'
                elif defect=='zero_stamp':msg.header.stamp.sec=msg.header.stamp.nanosec=0
                elif defect=='source_gap':msg.header.stamp.sec+=1
                elif defect=='fault':msg.faults=['rejected']
                db.execute('UPDATE messages SET data=? WHERE id=?',(bytes(store.serialize_cdr(msg,kind)),mid))
    r=state(p);assert not r['finalized'] and r['failures'],defect


def test_failed_execution_and_conflicting_failed_report_are_not_laundered(tmp_path):
    p,_=fixture(tmp_path/'episode1');doc=json.loads((p/'episode.json').read_text())
    doc['quality']['execution']['outcome']='FAILED';(p/'episode.json').write_text(json.dumps(doc))
    assert not state(p)['finalized']
    doc['quality']['execution']['outcome']='FINISHED';(p/'episode.json').write_text(json.dumps(doc))
    (p/'recording.json').write_text(json.dumps(dict(doc['run_summary']['recording.json'],status='FAILED')))
    assert not state(p)['finalized']


@pytest.mark.parametrize('reason',['operator stop','execution exit code: 130'])
def test_normal_operator_stop_and_rating_are_independent(tmp_path,reason):
    p,_=fixture(tmp_path/'episode1');doc=json.loads((p/'episode.json').read_text())
    doc['quality']['grade']='D';doc['quality']['execution'].update(outcome='STOPPED',reason=reason,returncode=130)
    (p/'episode.json').write_text(json.dumps(doc))
    r=state(p);assert r['finalized'],r
    assert r['original_evidence']['quality']['grade']=='D'


def test_explicit_legacy_sidecar_materialization_is_self_contained(tmp_path):
    p,_=fixture(tmp_path/'run'/'rosbag','standalone')
    for name in ('recording.json','data_quality.json'):(p/name).rename(p.parent/name)
    assert not state(p)['finalized']
    original=life.sha(p/'data.db3');r=life.write_state(p,run_directory=p.parent)
    assert r['finalized'] and life.sha(p/'data.db3')==original
    copied=tmp_path/'uploaded'/'episode1';shutil.copytree(p,copied)
    assert life.load_dagger_state(copied)['finalized']


def test_persisted_pass_does_not_bypass_payload_recheck(tmp_path):
    p,store=fixture(tmp_path/'episode1');assert life.write_state(p)['finalized']
    with sqlite3.connect(p/'data.db3') as db:
        mid,raw=db.execute("SELECT m.id,m.data FROM messages m JOIN topics t ON t.id=m.topic_id WHERE t.name='/sharpa/left/command' LIMIT 1").fetchone()
        msg=store.deserialize_cdr(raw,'sensor_msgs/msg/JointState');msg.position=msg.position.copy();msg.position[0]+=.001
        db.execute('UPDATE messages SET data=? WHERE id=?',(bytes(store.serialize_cdr(msg,'sensor_msgs/msg/JointState')),mid))
    assert not life.load_dagger_state(p)['finalized']


def test_mcap_storage_is_outside_adapter_scope(tmp_path):
    p,_=fixture(tmp_path/'episode1');meta=yaml.safe_load((p/'metadata.yaml').read_text())
    meta['rosbag2_bagfile_information']['storage_identifier']='mcap';(p/'metadata.yaml').write_text(yaml.safe_dump(meta))
    r=state(p);assert not r['finalized'] and 'MCAP is not handled' in r['failures'][0]


def test_compact_rosbag_produces_real_validation_after_cleanup(tmp_path):
    from .quality import begin,finish
    from .recording import compact_finalize,COMPACT_HEADER,write_json
    run=tmp_path/'run';run.mkdir();(run/'run.log').write_text(COMPACT_HEADER+'\n')
    begin(run,recording_format='rosbag')
    bag,_=fixture(run/'rosbag')
    write_json(run/'run.json',{'settings':{'dagger':True}})
    finish(run,outcome='FINISHED',reason='operator stop',returncode=130,recorder_closed=True)
    compact_finalize(run)
    result=json.loads((bag/'collection_state.json').read_text())
    assert result['finalized'],result
    episode=json.loads((bag/'episode.json').read_text())
    assert episode['run_summary']['recording.json']['status']=='COMPLETE'
    assert episode['run_summary']['rosbag_validation.json']['validation_report']['checks']


def test_compact_mcap_never_invokes_rosbag_validation(tmp_path,monkeypatch):
    from .quality import begin,finish
    from .recording import compact_finalize,COMPACT_HEADER,write_json
    run=tmp_path/'run';run.mkdir();(run/'run.log').write_text(COMPACT_HEADER+'\n')
    begin(run,recording_format='mcap');bag=run/'mcap';bag.mkdir()
    write_json(bag/'episode.json',{'episode_uid':'mcap-id'})
    (bag/'data.mcap').write_bytes(b'original-mcap-bytes')
    (bag/'metadata.yaml').write_text('rosbag2_bagfile_information: {storage_identifier: mcap}')
    write_json(run/'run.json',{'settings':{'dagger':True}})
    monkeypatch.setattr(life,'write_state',lambda *a,**k:pytest.fail('MCAP entered rosbag validator'))
    finish(run,outcome='FINISHED',reason='operator stop',returncode=130,recorder_closed=True)
    compact_finalize(run)
    assert (bag/'data.mcap').read_bytes()==b'original-mcap-bytes'
    assert not (bag/'collection_state.json').exists()


@pytest.mark.parametrize('inactive',[True,False])
def test_arm_hold_uses_real_gateway_status_not_interpolated_targets(tmp_path,inactive):
    p,store=fixture(tmp_path/'episode1',frames=30)
    with sqlite3.connect(p/'data.db3') as db:
        for topic in (life.VALIDATED,life.STATUS):
            tid,kind=db.execute('SELECT id,type FROM topics WHERE name=?',(topic,)).fetchone()
            for index,(mid,data) in enumerate(db.execute('SELECT id,data FROM messages WHERE topic_id=? ORDER BY timestamp',(tid,)).fetchall()):
                if not 4<=index<=25:continue
                msg=store.deserialize_cdr(data,kind)
                if topic==life.VALIDATED:
                    msg.name=list(msg.name[:7]);msg.position=msg.position[:7].copy();msg.velocity=msg.velocity[:7].copy()
                elif inactive:msg.accepted_sides=['left']
                db.execute('UPDATE messages SET data=? WHERE id=?',(bytes(store.serialize_cdr(msg,kind)),mid))
    r=state(p)
    assert r['finalized']==inactive,r
    if inactive:assert r['validation_report']['source_effective_end_time_ns']==10**9+29*10**9//30


def test_revalidation_preserves_failed_payload_baseline(tmp_path):
    p,store=fixture(tmp_path/'episode1');assert life.write_state(p)['finalized']
    with sqlite3.connect(p/'data.db3') as db:
        db.execute("UPDATE messages SET timestamp=timestamp+1 WHERE id=1")
    first=life.write_state(p);assert not first['finalized']
    assert first['previous_validation_report']['volumes']
    assert not life.validate(p)['finalized']


def legacy_hands(path,store,filename='data.db3'):
    """Keep actual SDK hand targets in legacy 58D; poison its nonaccepted arms."""
    with sqlite3.connect(path/filename) as db:
        sides={}
        for side in ('left','right'):
            tid=db.execute('SELECT id FROM topics WHERE name=?',(f'/sharpa/{side}/command',)).fetchone()[0]
            sides[side]=db.execute('SELECT timestamp,data FROM messages WHERE topic_id=? ORDER BY timestamp',(tid,)).fetchall()
            db.execute('DELETE FROM messages WHERE topic_id=?',(tid,));db.execute('DELETE FROM topics WHERE id=?',(tid,))
        tid=db.execute('SELECT max(id)+1 FROM topics').fetchone()[0]
        db.execute('INSERT INTO topics VALUES(?,?,?,?,?)',(tid,life.LEGACY_HANDS,'sensor_msgs/msg/JointState','cdr',''))
        for (rx,left),(_,right) in zip(sides['left'],sides['right']):
            l=store.deserialize_cdr(left,'sensor_msgs/msg/JointState');r=store.deserialize_cdr(right,'sensor_msgs/msg/JointState')
            names=[];positions=[]
            for side,msg in [('left',l),('right',r)]:
                names.extend([f'{side}_fr3_joint{i}' for i in range(1,8)]+[side+'_'+n for n in msg.name])
                positions.extend([-999.]*7+list(msg.position))
            msg=store.types['sensor_msgs/msg/JointState'](l.header,names,np.array(positions),np.zeros(0),np.zeros(0))
            db.execute('INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)',(tid,rx,bytes(store.serialize_cdr(msg,'sensor_msgs/msg/JointState'))))
        meta=yaml.safe_load((path/'metadata.yaml').read_text());m=meta['rosbag2_bagfile_information'];rows=[]
        for ident,name,kind in db.execute('SELECT id,name,type FROM topics').fetchall():
            n=db.execute('SELECT count(*) FROM messages WHERE topic_id=?',(ident,)).fetchone()[0]
            rows.append(dict(topic_metadata=dict(name=name,type=kind,serialization_format='cdr'),message_count=n))
        m['topics_with_message_count']=rows;m['message_count']=sum(e['message_count'] for e in rows)
    (path/'metadata.yaml').write_text(yaml.safe_dump(meta))
    doc=json.loads((path/'episode.json').read_text());report=doc['run_summary']['recording.json']
    report['topics']={e['topic_metadata']['name']:e['topic_metadata']['type'] for e in rows}
    report['counts']={e['topic_metadata']['name']:e['message_count'] for e in rows}
    (path/'episode.json').write_text(json.dumps(doc))


def test_legacy_hand_only_adapter_does_not_promote_unvalidated_arm_targets(tmp_path):
    p,store=fixture(tmp_path/'episode1');legacy_hands(p,store)
    r=state(p);assert r['finalized'],r
    assert r['validation_report']['action_sources']=={'left_arm':life.VALIDATED,'right_arm':life.VALIDATED,'left_hand':life.LEGACY_HANDS,'right_hand':life.LEGACY_HANDS}


def test_status_before_first_command_is_excluded_at_common_window_boundary(tmp_path):
    p,store=fixture(tmp_path/'episode1')
    with sqlite3.connect(p/'data.db3') as db:
        rows=db.execute('SELECT m.id,m.data FROM messages m JOIN topics t ON t.id=m.topic_id WHERE t.name=?',(life.STATUS,)).fetchall()
        for mid,data in rows:
            msg=store.deserialize_cdr(data,'teleop_interfaces/msg/ArmCommandStatus')
            ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec-1000
            msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(ns,10**9)
            db.execute('UPDATE messages SET data=? WHERE id=?',(bytes(store.serialize_cdr(msg,life.CORE[life.STATUS])),mid))
    assert state(p)['finalized']


def test_grading_move_during_postflight_retries_stable_run_alias(tmp_path,monkeypatch):
    pending,store=fixture(tmp_path/'pending'/'episode1')
    alias=tmp_path/'run'/'rosbag';alias.parent.mkdir();alias.symlink_to(pending,target_is_directory=True)
    dest=tmp_path/'B'/'episode1';dest.parent.mkdir()
    original=life._validate;calls=[]
    def relocating(path,**kwargs):
        calls.append(path)
        if len(calls)==1:
            pending.rename(dest);alias.unlink();alias.symlink_to(dest,target_is_directory=True)
            return dict(finalized=False,state='incomplete',failures=['File moved while validating'],validation_report={})
        return original(path,**kwargs)
    monkeypatch.setattr(life,'_validate',relocating)
    result=life.write_state(alias)
    assert result['finalized'],result
    assert len(calls)==2 and (dest/'collection_state.json').is_file()
