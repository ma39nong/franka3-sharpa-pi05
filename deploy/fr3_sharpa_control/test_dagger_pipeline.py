"""Real MCAP/Parquet/RGB regression fixtures; no ROS or robot SDK imports."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from .dagger_metadata import policy_identity, validate_annotation
from .dagger_segments import classify, horizon_lengths
from .check_dagger import inspect, pair_interventions
from .export_dagger_mcap import write_package, load_action_chunk
from .mcap_storage import McapEpisode, seal
from .recording import write_json
from . import quality


def annotation(result='success',end='completed'):
    return dict(task_result=result,end_reason=end,dagger=dict(round=1,scenario_tag='ID',
        operator_id='fixture',task_card_ref='tomato@1',end_failure_code='F99_other' if result=='failure' else None,
        segments=[dict(intervention_id=i,failure_code='F01_offset') for i in (1,2)]))


CARD=dict(task_card_ref='tomato@1',max_duration_s=30,failure_codes={'F01_offset':'offset','F99_other':'other'})


@pytest.fixture
def episode(tmp_path):
    from .mcap_actions import GROUPS,output_topic
    root=tmp_path/'archive'
    model=tmp_path/'model';model.mkdir();(model/'robot.xml').write_text('<robot/>')
    calibration=tmp_path/'calibration';calibration.mkdir();(calibration/'cal.yaml').write_text('test: true')
    profile=dict(model_root=str(model),calibration_root=str(calibration),devices=[],
        clock_mapping=dict(source_clock_id='test',method='ntp',valid_from_ns=1,
                           raw_reference=1,unix_reference_ns=1,scale_ns_per_tick=1.,sync_state='locked',uncertainty_ns=1))
    origin=1_700_000_000_000_000_000
    identity=dict(episode_id='episode0',episode_uid='test-episode',session_id='test',recording_id='run-1',
        source_type='hg_dagger',source_id='/checkpoints/test/20000',task_id='tomato',task_description='pick',
        end_reason='completed',action_storage_layout='four-joint-state-command-streams-v2',
        action_semantics={'arms':'gateway_validated_target','hands':'sdk_submitted_target'},intervention_ids=[1,2])
    writer=McapEpisode(root/'A/episode0',root=root,profile=profile,identity=identity,start_time_ns=origin)
    for group in GROUPS:
        writer.register(output_topic(group),'sensor_msgs/msg/JointState')
        writer.register(output_topic(group).replace('/action/command','/state/joints'),'sensor_msgs/msg/JointState')
    writer.register('/devices/rig/action/ownership','std_msgs/msg/UInt8MultiArray')
    writer.register('/recording/events','std_msgs/msg/String')
    writer.register('/recording/control_context','std_msgs/msg/String')
    from .mcap_video import VideoEncoder
    from .mcap_storage import VIDEO_TYPE
    video=VideoEncoder(dict(width=64,height=48,fps=10,crf=18))
    video_topics=['/cameras/'+str(c)+'/rgb' for c in range(3)]
    for topic in video_topics:writer.register(topic,VIDEO_TYPE)
    # Native 100Hz, two interventions; the second resumes before the run ends.
    modes={0:('POLICY',None,[1]*4),60:('HOLD',1,[0]*4),65:('HUMAN_LEFT',1,[2,2,0,0]),
           115:('RESUMING',1,[0]*4),130:('POLICY',None,[1]*4),
           200:('HOLD',2,[0]*4),205:('HUMAN_BOTH',2,[2]*4),
           270:('RESUMING',2,[0]*4),280:('POLICY',None,[1]*4)}
    mode,segment,owners=modes[0]
    for i in range(330):
        stamp=origin+i*10_000_000
        header=dict(stamp=dict(sec=stamp//10**9,nanosec=stamp%10**9),frame_id='fixture')
        for group,(_,names) in GROUPS.items():
            values=dict(header=header,name=list(names),position=[i*.0001]*len(names),velocity=[],effort=[])
            for topic in (output_topic(group),output_topic(group).replace('/action/command','/state/joints')):
                writer.write(topic,values,log_time=stamp,publish_time=stamp)
        if i in modes:
            mode,segment,owners=modes[i]
            context=dict(mode=mode,intervention_id=segment,stage='pick',prompt='pick',model_version='test-checkpoint',generation=i)
            ev=dict(event_type='control_context',phase='instant',stamp_ns=stamp,context=context)
            writer.write('/recording/control_context',{'data':json.dumps(ev)},log_time=stamp,publish_time=stamp)
        if i in (60,130,200,280):
            kind='human_start' if i in (60,200) else 'human_end'
            identifier=1 if i<200 else 2
            ev=dict(event_type=kind,phase='instant',source_timestamp_ns=stamp,intervention_id=identifier,sides=['left','right'])
            writer.write('/recording/events',{'data':json.dumps(ev)},log_time=stamp,publish_time=stamp)
        writer.write('/devices/rig/action/ownership',dict(layout=dict(dim=[],data_offset=0),data=owners),log_time=stamp,publish_time=stamp)
        if i%10==0:
            payload=video.encode(SimpleNamespace(width=64,height=48,encoding='rgb8',step=64*3,data=bytes([i%255])*64*48*3),stamp)
            for topic in video_topics:
                writer.write(topic,dict(timestamp=header['stamp'],frame_id='fixture',format='h264',data=payload),log_time=stamp,publish_time=stamp)
    video.close();writer.close()
    path=writer.target
    info=json.loads((path/'episode.json').read_text());info.update(annotation());info['quality']={'grade':'A','execution':{'outcome':'FINISHED'}}
    import yaml
    from .mcap_storage import digest
    card_path=root/'_shared/task-cards/test/configs/task_card.yaml';card_path.parent.mkdir(parents=True)
    card_path.write_text(yaml.safe_dump(CARD))
    import os
    info['assets']['task_card_ref']={'path':os.path.relpath(card_path,path),'sha256':digest(card_path)}
    write_json(path/'episode.json',info);seal(path,'complete')
    return path


def test_real_mcap_two_interventions_and_gate_failure_codes(episode):
    result=inspect(episode,CARD)
    assert result['status']=='PASSED',result
    assert [s['intervention_id'] for s in result['interventions']]==[1,2]
    assert inspect(episode,dict(CARD,failure_codes={'F99_other':'other'}))['status']=='FAILED'


def test_real_rgb_export_checks_format_certificate_and_decoded_counts(episode,tmp_path):
    from .mcap_storage import digest
    cameras={f'camera{i}':f'/cameras/{i}/rgb' for i in range(3)}
    with pytest.raises(ValueError,match='format report'):
        write_package(episode,tmp_path/'blocked',CARD,purpose='bc',cameras=cameras)
    certificate=dict(status='PASSED',episode_uid='test-episode',manifest_sha256=digest(episode/'manifest.json'))
    output=tmp_path/'rgb';result=write_package(episode,output,CARD,purpose='bc',cameras=cameras,format_report=certificate)
    assert result['status']=='COMPLETE' and not result['numeric_only']
    import av
    for path in output.glob('videos/chunk-000/*/*.mp4'):
        with av.open(str(path)) as video:assert sum(1 for _ in video.decode(video=0))==result['frames']
    assert len(list(output.glob('videos/chunk-000/*/*.mp4')))==3


def test_reusing_format_certificate_after_annotation_edit_is_rejected(episode,tmp_path):
    from .mcap_storage import digest
    certificate=dict(status='PASSED',episode_uid='test-episode',manifest_sha256=digest(episode/'manifest.json'))
    info=json.loads((episode/'episode.json').read_text());info['dagger']['operator_id']='other'
    write_json(episode/'episode.json',info);seal(episode,'complete')
    with pytest.raises(ValueError,match='format report'):
        write_package(episode,tmp_path/'blocked',CARD,purpose='bc',cameras={'camera0':'/cameras/0/rgb'},format_report=certificate)


def test_checksum_edit_never_silently_passes(episode):
    path=episode/'episode.json';info=json.loads(path.read_text());info['task_result']='failure';write_json(path,info)
    result=inspect(episode,CARD)
    assert result['status']=='FAILED' and any('校验' in f for f in result['failures'])


@pytest.mark.parametrize('purpose',['bc','recap'])
def test_real_export_and_masked_horizon_preserve_right_hold(episode,tmp_path,purpose):
    output=tmp_path/purpose
    result=write_package(episode,output,CARD,purpose=purpose,cameras={},numeric_only=True)
    assert result['eligible_frames']>0
    import pyarrow.parquet as pq
    rows=pq.read_table(output/'data/chunk-000/episode_000000.parquet').to_pydict()
    times=(np.asarray(rows['source_timestamp_ns'])-rows['source_timestamp_ns'][0])/1e9
    human=int(np.flatnonzero((times>=1.)&(times<1.1))[0])
    chunk=load_action_chunk(output,human,50)
    assert chunk['action_mask'][0,:29].all() and not chunk['action_mask'][0,29:].any()
    # The first correction ends at 1.15s; never cross into RESUMING or POLICY.
    assert not chunk['action_mask'][6:].any()
    drift=int(np.flatnonzero(times<.6)[-1])
    assert bool(rows['dagger.excluded'][drift]) == (purpose=='bc')
    if purpose=='recap':
        keep=~np.asarray(rows['dagger.excluded'])
        expected=np.cumsum(keep[::-1])[::-1]-keep
        np.testing.assert_array_equal(rows['dagger.steps_to_end'],expected)
    assert len(rows['action'])==result['frames']


def test_recap_unknown_result_rejected_but_bc_corrections_survive(episode,tmp_path):
    path=episode/'episode.json';info=json.loads(path.read_text());info.update(annotation('unknown','operator_stop'))
    write_json(path,info);seal(episode,'complete')
    with pytest.raises(ValueError,match='known episode result'):
        write_package(episode,tmp_path/'recap',CARD,purpose='recap',cameras={},numeric_only=True)
    write_package(episode,tmp_path/'bc',CARD,purpose='bc',cameras={},numeric_only=True)


@pytest.mark.parametrize('change',[
    {'task_result':'success','end_reason':'timeout'},
    {'task_result':'unknown','end_reason':'abort_safety'},
    {'task_result':'failure','end_reason':'invalid'},
])
def test_annotation_result_consistency(change):
    data=annotation();data.update(change)
    with pytest.raises(ValueError):validate_annotation(data,[1,2])


def test_annotation_exact_ids_and_no_guessed_failure():
    data=annotation();data['dagger']['segments'].pop()
    with pytest.raises(ValueError,match='一一对应'):validate_annotation(data,[1,2])
    data=annotation('failure','abort_unrecoverable');data['dagger']['end_failure_code']=None
    with pytest.raises(ValueError,match='必须填写'):validate_annotation(data,[1,2])
    data=annotation();data['dagger'].pop('operator_id')
    validate_annotation(data,[1,2])  # recommended, not mandatory


def test_only_final_interrupted_intervention_can_be_unpaired():
    event=lambda kind,i:dict(event_type=kind,intervention_id=i,sides=['left'])
    events=[(1,event('human_start',1)),(2,event('human_end',1)),(3,event('human_start',2))]
    assert pair_interventions(events,interrupted=True)[0]==[1,2]
    with pytest.raises(ValueError):pair_interventions(events,interrupted=False)
    with pytest.raises(ValueError):pair_interventions([(1,event('human_start',2))],interrupted=True)


def test_checkpoint_is_model_source_not_recording_id():
    result=policy_identity({'settings':{'checkpoint':'/models/20000','model_type':'full-delta'}})
    assert result['source_id']=='/models/20000'
    with pytest.raises(ValueError):policy_identity({'run_id':'recording'})


@pytest.mark.parametrize('takeovers',[1,3,4,5,12])
def test_capture_writes_checkpoint_source_and_real_intervention_index(episode,tmp_path,takeovers):
    import yaml
    from .mcap_capture import Capture
    info=json.loads((episode/'episode.json').read_text())
    profile=yaml.safe_load((episode/info['assets']['config_ref']['path']/'recorder.yaml').read_text())
    profile['session_id']='fixture'
    directory=tmp_path/'capture';directory.mkdir();quality.begin(directory,recording_format='mcap')
    write_json(directory/'run.json',{'settings':{'checkpoint':'/models/20000','dagger':True}})
    channel=dict(source_topic='/dagger/events',topic='/recording/events',type='std_msgs/msg/String',presence_policy='conditional')
    capture=Capture(directory,profile,[channel]);capture.prepare_resources()
    capture.active=True
    assert capture.writer.identity['source_id']=='/models/20000'
    assert capture.writer.identity['recording_id']==quality.read(directory)['run_id']
    for i in range(1,takeovers+1):
        event=json.dumps(dict(event='human_start',intervention_id=i,sides=['left','right']))
        capture.accept(channel,SimpleNamespace(data=event),i)
    capture.queue.put(None);capture.work()
    capture.started=1;capture.writer.start=1;capture.close()
    assert not capture.error
    result=json.loads((directory/'mcap/episode.json').read_text())
    assert result['intervention_ids']==list(range(1,takeovers+1))


def test_quality_version_history_and_fault_are_independent(tmp_path):
    directory=tmp_path/'2026-12-01/14.00';directory.mkdir(parents=True)
    quality.begin(directory,recording_format='mcap')
    bag=directory/'mcap';bag.mkdir()
    write_json(bag/'episode.json',{'task_result':'unknown','end_reason':'operator_stop'})
    write_json(directory/'recording.json',dict(status='COMPLETE',started_unix_ns=1,ended_unix_ns=2,intervention_ids=[1,2]))
    quality.finish(directory,outcome='FAILED',reason='SDK overload',returncode=1,recorder_closed=True)
    assert json.loads((bag/'episode.json').read_text())['task_result']=='unknown'
    value=quality.read(directory)
    import yaml
    card_path=tmp_path/'card.yaml';card_path.write_text(yaml.safe_dump(CARD))
    saved=quality.rate(tmp_path,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=0,
                       grade='A',annotation=annotation('failure','abort_safety'),task_card_path=str(card_path))
    assert saved['grade']=='A' and saved['execution']['reason']=='SDK overload'
    info=json.loads((bag/'episode.json').read_text())
    assert info['task_result']=='failure' and info['end_reason']=='abort_safety'
    assert info['execution_stop_reason']=='SDK overload'
    with pytest.raises(ValueError,match='无效录制'):
        quality.rate(tmp_path,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=1,grade='D')
    with pytest.raises(ValueError,match='版本'):
        quality.annotate(tmp_path,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=0,annotation=annotation())


def test_required_annotation_and_registry_reject_before_classification(tmp_path):
    import yaml
    directory=tmp_path/'2026-12-01/14.00';directory.mkdir(parents=True)
    quality.begin(directory,archive_parent=tmp_path/'Dagger')
    bag=quality.payload(directory);bag.resolve().mkdir(parents=True)
    write_json(bag/'episode.json',{'task_result':'unknown'})
    write_json(directory/'recording.json',dict(status='COMPLETE',started_unix_ns=1,ended_unix_ns=2,intervention_ids=[1,2]))
    quality.finish(directory,outcome='FINISHED',reason='done',returncode=0,recorder_closed=True)
    value=quality.read(directory)
    args=dict(run_id=value['run_id'],expected_revision=0,grade='A')
    with pytest.raises(ValueError,match='填写任务结果'):
        quality.rate(tmp_path,'2026-12-01/14.00',**args)
    card_path=tmp_path/'card.yaml';card_path.write_text(yaml.safe_dump(CARD))
    data=annotation();data['dagger']['segments'][0]['failure_code']='F03_typo'
    with pytest.raises(ValueError,match='登记表'):
        quality.rate(tmp_path,'2026-12-01/14.00',**args,annotation=data,task_card_path=str(card_path))
    assert quality.read(directory)['revision']==0


def test_round_numbering_and_invalid_operator_warnings(tmp_path):
    from .check_dagger import round_warnings
    for index in (0,2):
        path=tmp_path/f'A/episode{index}';path.mkdir(parents=True)
        write_json(path/'episode.json',dict(episode_id=f'episode{index}',
            end_reason='completed' if index==0 else 'invalid',
            dagger={'round':1,'operator_id':'one' if index==0 else 'two'}))
    result=round_warnings(tmp_path)
    assert any('缺号' in r for r in result) and any('超过5%' in r for r in result)
    assert any('操作员' in r for r in result)


def test_native_follow_reentry_and_hidden_gap_cut_horizons():
    stamps=np.arange(0,1_000_000_000,10_000_000,dtype=np.int64)
    owners=np.full((len(stamps),4),2)
    owners[60]=0  # a hold shorter than a single 30Hz period must still reset trim
    contexts=[(0,dict(mode='HUMAN_BOTH',intervention_id=1,stage='pick',generation=1))]
    result=classify(stamps,owners,contexts,[],annotation(),purpose='bc')
    assert not result['group_mask'][61:91].any() and result['group_mask'][91].all()
    lengths=horizon_lengths(stamps,result['group_mask'],result['segment_id'],result['stage_tokens'])
    assert lengths[59,0]==1 and lengths[60,0]==0
