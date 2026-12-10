"""Direct MCAP capture. Profile is explicit so missing calibration never becomes invented data."""
import json
import os
from pathlib import Path
import queue
import signal
import socketserver
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import uuid
import yaml

from .recording import write_json
from deploy.fr3_sharpa_runtime.joint_timing import JOINT_FEEDBACK_TOPICS, JOINT_MAX_AGE_S
from .mcap_storage import McapEpisode, VIDEO_TYPE
from .mcap_video import VideoEncoder
from .camera_recording_quality import CameraRecordingQuality, is_camera_image
from .recorder_receive import receive_batch
from .recording_backlog import BufferLimits, RecordingBacklog, BacklogFull, reservation_bytes


def channel_role(channel):
    """Presence requirements are independent of storage or message frequency."""
    source = channel['source_topic']
    if channel.get('adapter')=='dagger_context' or channel.get('presence_policy')=='conditional':return 'event'
    if channel.get('snapshot') or source == '/tf_static' or channel['type'] == 'sensor_msgs/msg/CameraInfo':
        return 'snapshot'
    if source in ('/dagger/frame', '/openpi/executed_joint_targets',
                  '/teleop/arm_commands', '/teleop/validated_arm_commands'):
        return 'action'
    if source == '/tf' or channel['type'] == 'std_msgs/msg/String' or source == '/teleop/arm_command_status':
        return 'event'
    return 'sensor'


def load_profile():
    path = Path(os.environ.get('SHARPA_MCAP_PROFILE', str(Path(__file__).resolve().parents[2]/'.deployment/mcap-recording.yaml')))
    if not path.is_file():
        raise ValueError(f'MCAP配置缺失：{path}；请参考 deploy/fr3_sharpa_control/mcap-profile.example.yaml')
    profile = yaml.safe_load(path.read_text())
    profile['recording_buffer']=dict(vars(BufferLimits.parse(profile.get('recording_buffer', {}))))
    for key in ('model_root','calibration_root'):
        source = Path(profile[key]).expanduser()
        if not source.is_absolute(): source = path.parent/source
        source=source.resolve()
        if not source.is_dir() or not any(p.is_file() for p in source.rglob('*')):
            raise ValueError(f'MCAP真实资产缺失：{key}={source}')
        profile[key]=str(source)
    import xml.etree.ElementTree as ET
    for model in Path(profile['model_root']).rglob('*'):
        if model.suffix in ('.urdf', '.xml', '.sdf'):
            for element in ET.parse(model).iter():
                reference=element.attrib.get('filename') or (element.text.strip() if element.tag=='uri' and element.text else None)
                if reference and (Path(reference).is_absolute() or '://' in reference or not (model.parent/reference).is_file()):
                    raise ValueError(f'MCAP模型依赖未物化为有效相对路径：{model}: {reference}')
    if not profile.get('clock_mapping') or profile['clock_mapping'].get('valid_from_ns',0)<=0 or profile['clock_mapping'].get('sync_state') not in ('locked', 'sdk_mapped'):
        raise ValueError('MCAP requires measured clock_mapping configuration')
    from .recording_options import optional_channels
    profile['devices'].append(dict(device_id='optional_sensors', channels=optional_channels()))
    if os.environ.get('SHARPA_DAGGER_ENABLED')=='0':
        for device in profile['devices']:
            device['channels']=[ch for ch in device['channels'] if not ch['source_topic'].startswith('/dagger/')]
    from .mcap_actions import gateway_command_profile
    profile=gateway_command_profile(profile)
    channels=[ch for d in profile['devices'] for ch in d['channels'] if ch.get('recording') in ('enabled','event_driven')]
    sources=[ch['source_topic'] for ch in channels]
    from collections import Counter
    for source,count in Counter(sources).items():
        matches=[ch for ch in channels if ch['source_topic']==source]
        if source=='/dagger/frame' and all(ch.get('adapter') in ('dagger_ownership','dagger_dispatch','dagger_snapshot','dagger_context') for ch in matches):continue
        split_groups={ch.get('command_group') for ch in matches}
        valid_split=(source=='/openpi/executed_joint_targets' and count in (2,4)
                     and all(ch.get('adapter')=='split_joint_command' for ch in matches)
                     and split_groups in ({'left_hand','right_hand'},{'left_arm','left_hand','right_arm','right_hand'}))
        valid_gateway=(source=='/teleop/validated_arm_commands' and count==2
                       and all(ch.get('adapter')=='split_gateway_command' for ch in matches)
                       and split_groups=={'left_arm','right_arm'})
        if count>1 and not (valid_split or valid_gateway):
            raise ValueError('Duplicate MCAP source topic')
    if len({ch['topic'] for ch in channels})!=len(channels):raise ValueError('Duplicate MCAP output topic')
    from .recorder_ros import TOPICS
    missing=set(TOPICS)-set(sources)
    if missing: raise ValueError(f'MCAP profile missing current channels: {sorted(missing)}')
    if not profile.get('session_id') or str(profile['session_id']).startswith('REQUIRED'):
        raise ValueError('MCAP requires a real session_id')
    for ch in channels:
        if ch['type']==VIDEO_TYPE:
            expected=18 if ch['role']=='head' else 16
            if ch['crf']!=expected or ch['width']%2 or ch['height']%2:
                raise ValueError('MCAP camera CRF/native dimensions invalid')
            if ch.get('color') != dict(range='limited',matrix='bt709',primaries='bt709',transfer='iec61966-2-1') or not ch.get('color_source') or ch['color_source'].startswith('REQUIRED'):
                raise ValueError('MCAP camera requires an explicit full-range sRGB input interpretation/source and declared output color')
    from .calibrated_tf import validate_specs
    validate_specs(profile.get('static_extrinsics', []))
    return profile, channels


def native(message):
    if hasattr(message,'get_fields_and_field_types'):
        return {k:native(getattr(message,k)) for k in message.get_fields_and_field_types()}
    if isinstance(message,(str,int,float,bool,bytes)): return message
    return [native(v) for v in message]


def stamp_ns(message):
    stamp=message.header.stamp
    return stamp.sec*1_000_000_000+stamp.nanosec


def recording_event(data, receipt_ns):
    """Adapt legacy DAgger events without confusing control and event phases."""
    event=json.loads(data)
    if not isinstance(event,dict):
        raise ValueError('MCAP recording event must be a JSON object')
    legacy=not event.get('event_type')
    if legacy:
        if not isinstance(event.get('event'),str) or not event['event'].strip():
            raise ValueError('MCAP recording event missing event_type/event')
        event['event_type']=event['event']
        # Legacy phase describes the controller, not an event lifecycle.
        if 'phase' in event:
            context=dict(event.get('context') or {})
            context['phase']=event['phase']
            event['context']=context
        event['phase']='instant'
    event.setdefault('phase','instant')
    event.setdefault('severity','info')
    event.setdefault('event_id',uuid.uuid4().hex)
    event.setdefault('stamp_ns',event.get('source_timestamp_ns',receipt_ns))
    if not isinstance(event['event_type'],str) or not event['event_type'].strip():
        raise ValueError('MCAP recording event_type must be a nonempty string')
    if event['phase'] not in ('start','end','instant'):
        raise ValueError('MCAP recording event has invalid lifecycle phase')
    if event['severity'] not in ('info','warning','error','fatal'):
        raise ValueError('MCAP recording event has invalid severity')
    return dict(data=json.dumps(event,ensure_ascii=False))


class Capture:
    def __init__(self, directory, profile, channels, *, serialize=None):
        from copy import deepcopy
        self.directory=Path(directory);self.profile=deepcopy(profile);self.channels=channels;self.serialize=serialize
        # Archive sparse channels as conditional, so zero events are not declared
        # to be missing enabled sensors by downstream conformance checks either.
        for device in self.profile['devices']:
            for channel in device['channels']:
                if channel.get('recording') in ('enabled','event_driven') and channel_role(channel) == 'event':
                    channel.update(recording='event_driven', presence_policy='conditional')
        self.finished=threading.Event();self.lock=threading.RLock();self.active=False
        self.error=None;self.writer=None;self.receipts={};self.static={};self.encoders={};self.static_tf_edges={};self.video_workers={}
        self.backlog=RecordingBacklog(BufferLimits.parse(profile.get('recording_buffer', {})))
        self.queue=queue.Queue(maxsize=self.backlog.limits.max_messages);self.worker=None;self.started=None;self.close_lock=threading.Lock();self.last_context=None;self.last_enqueued_context=None;self.compact=os.environ.get('SHARPA_COMPACT_RECORDS')=='1'
        self.depth_workers=None
        self.camera_info_keys={};self.camera_info_repeats_omitted={}
        self.accepted_counts={ch['topic']:0 for ch in channels};self.queue_high_watermark=0
        self.camera_quality=CameraRecordingQuality(ch['source_topic'] for ch in channels if is_camera_image(ch['source_topic']))
        self.report={'status':'PREPARED','recording_format':'mcap','started_unix_ns':None,'intervention_ids':[]}
        from deploy.fr3_sharpa_runtime.policy_candidate import CandidateCoverage, TOPIC
        self.candidate_coverage = CandidateCoverage() if any(ch['topic']==TOPIC for ch in channels) else None
        self.persist()

    def persist(self):
        if self.candidate_coverage is not None:
            self.report['policy_candidate']=self.candidate_coverage.report(final=self.finished.is_set())
        if self.writer is not None:
            self.report['payload_directory']=str(self.writer.target if self.writer.target.exists() else self.writer.directory)
        write_json(self.directory/'recording.json',dict(self.report,error=self.error,
            camera_quality=self.camera_quality.report(),
            camera_info_repeats_omitted=dict(self.camera_info_repeats_omitted),
            accepted_counts=dict(self.accepted_counts),queue_high_watermark=self.queue_high_watermark,
            recording_buffer=self.backlog.snapshot(),
            counts={} if self.writer is None else {k:v['message_count'] for k,v in self.writer.stats.items()}))

    def fail(self,error):
        with self.lock:
            if self.error is None:
                self.error=str(error) or type(error).__name__
                self.report['failure_buffer']=self.backlog.snapshot()
            self.report['status']='FAILED'
            self.active=False;self.finished.set();self.persist()

    def enqueue(self, ch, message, rx):
        """Reserve before submitting: executor queues share the same hard budget."""
        ticket=None
        try:
            ticket=self.backlog.reserve(ch['topic'], reservation_bytes(ch,message))
            executor=(self.video_workers[ch['topic']] if ch['type']==VIDEO_TYPE else
                      self.depth_workers if ch.get('adapter')=='depth_rvl' else None)
            prepared=executor.submit(self.prepare_message,ch,message,ticket) if executor else None
            self.queue.put_nowait((ch,message,rx,prepared,ticket))
            self.accepted_counts[ch['topic']]+=1
            self.queue_high_watermark=max(self.queue_high_watermark,self.queue.qsize())
            return True
        except Exception as error:
            self.fail(error)
            if ticket is not None:self.backlog.release(ticket)
            return False

    def accept(self,ch,message,rx):
        with self.lock:
            received=time.monotonic()
            previous=self.receipts.get(ch['source_topic'])
            self.receipts[ch['source_topic']]=(received,1+(previous[1] if previous else 0))
            if is_camera_image(ch['source_topic']) and (self.started is None or self.active):
                self.camera_quality.observe(ch['source_topic'],message,stamp_ns(message),received)
            if channel_role(ch) == 'snapshot':
                if ch['type']=='tf2_msgs/msg/TFMessage':
                    for transform in message.transforms:
                        self.static_tf_edges[transform.child_frame_id]=transform
                    combined=type(message)();combined.transforms=list(self.static_tf_edges.values())
                    message=combined
                self.static[ch['source_topic']]=(message,rx)
            if not self.active:return
            if ch['type']=='sensor_msgs/msg/CameraInfo':
                from .recording_slim import camera_info_signature
                key=camera_info_signature(message)
                if self.camera_info_keys.get(ch['topic'])==key:
                    self.camera_info_repeats_omitted[ch['topic']]=self.camera_info_repeats_omitted.get(ch['topic'],0)+1
                    return
                self.camera_info_keys[ch['topic']]=key
            if ch.get('adapter')=='dagger_context':
                frame=json.loads(message.data)
                context={key:frame.get(key) for key in ('mode','phase','generation','intervention_id','stage','prompt','model_version')}
                if context==self.last_enqueued_context:return
                self.last_enqueued_context=context
            self.enqueue(ch,message,rx)

    def health(self):
        now=time.monotonic()
        missing, stale, insufficient = [], [], []
        with self.lock:
            for ch in self.channels:
                source = ch['source_topic']; role = channel_role(ch)
                if role == 'snapshot':
                    if source not in self.static: missing.append(source)
                elif role == 'sensor':
                    if is_camera_image(source):
                        continue  # Original rosbag grid/watermark policy handles cameras below.
                    receipt = self.receipts.get(source)
                    if receipt is None: missing.append(source)
                    else:
                        limit = JOINT_MAX_AGE_S if source in JOINT_FEEDBACK_TOPICS else .2
                        if not 0 <= now-receipt[0] <= limit: stale.append(source)
                        if receipt[1] < 2: insufficient.append(source)
            camera_failure=self.camera_quality.check(now) if self.started is not None else None
            camera_readiness=self.camera_quality.readiness(now) if self.started is None else dict(ready=True)
        return dict(ready=not (missing or stale or insufficient or camera_failure) and camera_readiness['ready'], missing=missing,
                    stale=stale, insufficient_progress=insufficient, camera_readiness=camera_readiness, camera_quality_failure=camera_failure)

    def readiness(self):
        return self.health()['ready']

    def prepare_resources(self):
        """Warm schemas, assets and encoders only; accept no data before the start gate."""
        if self.writer is not None:
            return
        quality=json.loads((self.directory/'data_quality.json').read_text())
        storage=quality.get('archive')
        target=(self.directory/'mcap').resolve()
        root=Path(storage['root']) if storage else self.directory
        run=json.loads((self.directory/'run.json').read_text())
        identity=dict(episode_id=storage['episode'] if storage else self.directory.name,
            episode_uid=uuid.uuid4().hex,session_id=self.profile['session_id'],recording_id=quality['run_id'],
            task_id=run.get('settings',{}).get('task_mode','deployment'),
            task_description=run.get('settings',{}).get('prompt') or 'Robot deployment',
            source_type='hg_dagger' if run.get('settings',{}).get('dagger') else 'eval',end_reason='operator_stop')
        from .dagger_metadata import policy_identity
        metadata_path=self.directory/'model_metadata.json'
        identity.update(policy_identity(run,json.loads(metadata_path.read_text()) if metadata_path.exists() else None))
        identity['intervention_ids']=self.report['intervention_ids']
        if self.candidate_coverage is not None:
            from deploy.fr3_sharpa_runtime.policy_candidate import contract
            identity['policy_candidate_contract']=contract()
        if any(ch.get('adapter')=='split_gateway_command' for ch in self.channels):
            identity['action_storage_layout']='four-joint-state-command-streams-v2'
            identity['action_semantics']={'arms':'gateway_validated_target','hands':'sdk_submitted_target'}
        elif any(ch.get('adapter')=='split_joint_command' for ch in self.channels):
            identity['action_storage_layout']='four-joint-state-command-streams-v1'
        self.writer=McapEpisode(target,root=root,profile=self.profile,identity=identity,start_time_ns=0)
        if any(ch.get('adapter')=='depth_rvl' for ch in self.channels):
            from .recording_options import rvl_encoder
            rvl_encoder()  # Resolve the native function before accepting sensor data.
            self.depth_workers=ThreadPoolExecutor(max_workers=2,thread_name_prefix='mcap-depth')
        for ch in self.channels:
            self.writer.register(ch['topic'],ch['type'])
            if ch['type']==VIDEO_TYPE:
                self.encoders[ch['topic']]=VideoEncoder(ch)
                self.video_workers[ch['topic']]=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mcap-'+str(len(self.video_workers)))

    def request(self,operation):
        if self.error:raise RuntimeError(self.error)
        if operation=='status': return dict(status='PASS',active=self.active,sensor_readiness=self.health(),
                                           recording_buffer=self.backlog.snapshot())
        if operation=='start':
            with self.lock:
                if self.finished.is_set():raise RuntimeError('Cannot reuse stopped MCAP recorder')
                if self.active:return dict(status='PASS',active=True)
                health = self.health()
                if not health['ready']:raise RuntimeError('MCAP channels/CameraInfo/TF snapshot not ready: '+json.dumps(health))
                if self.writer is None:self.prepare_resources()
                # Recheck after preparation, as rosbag does before activation.
                if not self.readiness():raise RuntimeError('MCAP sensors changed during preparation')
                self.started=time.time_ns();self.writer.start=self.started
                for ch in self.channels:
                    if channel_role(ch) == 'snapshot':
                        message,rx=self.static[ch['source_topic']]
                        if not self.enqueue(ch,message,self.started):raise RuntimeError(self.error)
                        if ch['type']=='sensor_msgs/msg/CameraInfo':
                            from .recording_slim import camera_info_signature
                            self.camera_info_keys[ch['topic']]=camera_info_signature(message)
                self.camera_quality.start()
                self.active=True
                self.report.update(status='RECORDING',started_unix_ns=self.started)
                self.worker=threading.Thread(target=self.work,daemon=True);self.worker.start();self.persist()
                return dict(status='PASS',active=True)
        if operation=='stop':self.close();return dict(status='PASS',active=False)
        raise ValueError(operation)

    def encode_video(self, channel, message):
        """One FIFO encoder worker per camera; MCAP writes still follow receipt order."""
        stamp=stamp_ns(message)
        return dict(timestamp=dict(sec=stamp//10**9,nanosec=stamp%10**9),
                    frame_id=message.header.frame_id,format='h264',
                    data=self.encoders[channel['topic']].encode(message,stamp))

    def prepare_message(self, channel, message, ticket):
        """Encode off the writer; per-camera RGB workers retain codec order."""
        self.backlog.stage(ticket,'encoding_depth' if channel.get('adapter')=='depth_rvl' else 'encoding_rgb')
        started=time.monotonic()
        try:
            if channel.get('adapter')=='depth_rvl':
                from .recording_options import depth_payload
                return dict(header=native(message.header),format='16UC1; compressedDepth rvl',data=depth_payload(message))
            return self.encode_video(channel,message)
        finally:
            self.backlog.prepared(ticket,time.monotonic()-started)

    def work(self):
        ticket=None
        try:
            while True:
                item=self.queue.get()
                if item is None:break
                ch,msg,rx,prepared,ticket=item
                self.backlog.check_age()
                if prepared is not None:
                    remaining=self.backlog.limits.max_age_s-(time.monotonic()-ticket.enqueued)
                    try:
                        prepared=prepared.result(timeout=max(0.,remaining))
                    except TimeoutError:
                        if item[3].done():raise
                        raise BacklogFull('MCAP preparation deadline exceeded: '+json.dumps(self.backlog.snapshot()))
                self.backlog.writing(ticket)
                started=time.monotonic()
                written=self.write_message(ch,msg,rx,prepared)
                self.backlog.release(ticket,write_s=time.monotonic()-started if written is not False else None)
                ticket=None
                item=ch=msg=prepared=None  # Do not retain the last payload while waiting for the next item.
        except Exception as error:self.fail(error)
        finally:
            if ticket is not None:self.backlog.release(ticket)

    def write_message(self,ch,msg,rx,prepared):
        # Commit in original receipt order; source/publish timestamps never change.
        topic=ch['topic'];kind=ch['type']
        if ch.get('adapter')=='split_gateway_command':
            from .mcap_actions import split_gateway_message
            parts=split_gateway_message(msg,native(msg.header))
            if ch['command_group'] not in parts:return False
            stamp=stamp_ns(msg)
            value=parts[ch['command_group']]
        elif ch.get('adapter')=='split_joint_command':
            from .mcap_actions import split_message
            stamp=stamp_ns(msg)
            value=split_message(msg,native(msg.header))[ch['command_group']]
        elif ch.get('adapter')=='depth_rvl':
            stamp=stamp_ns(msg)
            value=prepared
        elif ch.get('adapter') in ('dagger_dispatch','dagger_snapshot','dagger_context'):
            frame=json.loads(msg.data);stamp=int(frame['source_timestamp_ns']);adapter=ch['adapter']
            if adapter=='dagger_dispatch':
                fields=['sequence','frame_index','monotonic_ns','gateway_sequence','gateway_valid']
                values=[frame['sequence'],frame['frame_index'],frame['monotonic_ns'],frame.get('gateway_sequence') or 0,int(frame.get('gateway_sequence') is not None)]
                value=dict(layout=dict(dim=[dict(label=','.join(fields),size=5,stride=5)],data_offset=0),data=values)
            elif adapter=='dagger_snapshot':
                from .mcap_actions import GROUPS
                names=[name for _,group in GROUPS.values() for name in group]
                value=dict(header=dict(stamp=dict(sec=stamp//10**9,nanosec=stamp%10**9),frame_id=''),name=names,position=frame['state'],velocity=[],effort=[])
            else:
                context={key:frame.get(key) for key in ('mode','phase','generation','intervention_id','stage','prompt','model_version')}
                value=dict(data=json.dumps(dict(event_id=uuid.uuid4().hex,event_type='control_context',phase='instant',severity='info',stamp_ns=stamp,context=context)))
        elif ch.get('adapter')=='dagger_ownership':
            frame=json.loads(msg.data);stamp=int(frame['source_timestamp_ns'])
            value=dict(layout=dict(dim=[],data_offset=0),data=[{'hold':0,'policy':1,'human':2}[owner] for owner in frame['action_owner']])
            context={key:frame.get(key) for key in ('mode','phase','generation','intervention_id','stage','prompt','model_version')}
            if context!=self.last_context and not self.compact:
                event=dict(event_id=uuid.uuid4().hex,event_type='control_context',phase='instant',severity='info',
                    stamp_ns=stamp,device_id='rig',topic=topic,error_code='',description='DAgger control context changed',context=context)
                with (self.writer.directory/'events.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
                self.last_context=context
        elif ch.get('adapter')=='policy_candidate':
            value=native(msg); candidate=json.loads(msg.data); stamp=candidate['stamp_ns']
            if self.candidate_coverage is not None:self.candidate_coverage.add(candidate)
        elif kind==VIDEO_TYPE:
            stamp=stamp_ns(msg)
            value=prepared
        elif ch.get('adapter')=='tactile_sample_info':
            if len(msg.data)!=3:raise ValueError('Invalid tactile sample metadata')
            stamp=int(msg.data[1]);value=native(msg)
        elif ch.get('adapter')=='arm_command':
            value=dict(header=native(msg.header),name=list(msg.joint_names),position=list(msg.positions),velocity=[],effort=[])
            stamp=stamp_ns(msg)
        elif kind=='std_msgs/msg/String':
            value=(recording_event(msg.data,rx) if topic=='/recording/events' else
                   {'data':json.dumps(native(msg))} if ch.get('adapter')=='diagnostic_event' else
                   None if self.serialize is not None else native(msg));stamp=rx
            if topic=='/recording/events':
                event=json.loads(value['data'])
                from deploy.fr3_sharpa_runtime.intervention_review import record_event
                record_event(self.report,event)
                if getattr(self,'candidate_coverage',None) is not None:self.candidate_coverage.event(event)
        elif kind=='tf2_msgs/msg/TFMessage':
            stamp=rx
            if topic=='/tf_static' and self.profile.get('static_extrinsics'):
                from .calibrated_tf import merge_static
                value=merge_static(native(msg),self.profile['static_extrinsics'],stamp)
            else:value=None if self.serialize is not None else native(msg)
        else:value=None;stamp=stamp_ns(msg)
        if self.serialize is not None and (not ch.get('adapter') or ch.get('adapter')=='tactile_sample_info') and kind!=VIDEO_TYPE and topic!='/recording/events' and not (topic=='/tf_static' and self.profile.get('static_extrinsics')):
            self.writer.write_serialized(topic,self.serialize(msg),log_time=rx,publish_time=stamp)
        else:
            if value is None:value=native(msg)
            self.writer.write(topic,value,log_time=rx,publish_time=stamp)
        return True

    def close(self):
        with self.close_lock:
            return self._close()

    def _close(self):
        with self.lock:self.active=False;self.finished.set()
        if self.worker and self.worker.is_alive():
            try:self.queue.put(None,timeout=5)
            except queue.Full:
                self.fail('MCAP writer close queue deadline exceeded: '+json.dumps(self.backlog.snapshot()))
                raise RuntimeError(self.error) from None
            self.worker.join(timeout=30)
            if self.worker.is_alive():
                self.fail('MCAP writer failed to close: '+json.dumps(self.backlog.snapshot()))
                raise RuntimeError(self.error)
        for worker in self.video_workers.values():worker.shutdown(wait=True,cancel_futures=bool(self.error))
        if self.depth_workers:self.depth_workers.shutdown(wait=True,cancel_futures=bool(self.error))
        # On failure the writer may have stopped with pending work. Release
        # retained payloads only after encoder workers have stopped using them.
        while not self.queue.empty():
            item=self.queue.get_nowait()
            if item is not None:self.backlog.release(item[4])
        if self.writer and not self.writer.closed and self.started is None:
            for encoder in self.encoders.values():encoder.close()
            self.writer.cancel_prepared()
        if self.writer and not self.writer.closed:
            try:
                for encoder in self.encoders.values():encoder.close()
                missing = [ch['source_topic'] for ch in self.channels if channel_role(ch) != 'event'
                           and not self.writer.stats[ch['topic']]['message_count']]
                if not self.error and missing:
                    self.error='MCAP required channel contains no samples: '+', '.join(missing)
                mismatch={topic:(count,self.writer.stats[topic]['message_count'])
                          for topic,count in self.accepted_counts.items() if count!=self.writer.stats[topic]['message_count']}
                if not self.error and mismatch:self.error='MCAP accepted/written message count mismatch: '+str(mismatch)
                camera_failure=self.camera_quality.check(time.monotonic(),final=True)
                if not self.error and camera_failure:
                    self.error='MCAP camera quality failed: '+json.dumps(camera_failure)
                annotations={key:self.report[key] for key in
                    ('intervention_reviews','control_intervention_ids') if key in self.report}
                if self.candidate_coverage is not None:
                    annotations['policy_candidate']=self.candidate_coverage.report(final=True)
                if annotations:self.writer.identity.update(annotations)
                self.writer.intervention_report = self.report
                self.writer.close(self.error)
                self.report['status']='FAILED' if self.error else 'COMPLETE'
            except Exception as error:
                if not self.error:self.error=str(error)
                self.report['status']='FAILED'
        elif not self.started:self.report['status']='FAILED' if self.error else 'NOT_STARTED'
        self.report['ended_unix_ns']=time.time_ns();self.persist()


def main(args):
    profile,channels=load_profile()
    if args.check:
        from mcap_ros2._dynamic import serialize_dynamic
        from rosbags.typesys import Stores,get_typestore
        for ch in channels:
            if ch.get('adapter')=='depth_rvl':
                import ctypes
                ctypes.CDLL(str(Path(__file__).resolve().parents[2]/'.deployment/mcap-rvl.so'))
            if ch['type']==VIDEO_TYPE:
                encoder=VideoEncoder(ch);encoder.close()
            else:get_typestore(Stores.ROS2_HUMBLE).generate_msgdef(ch['type'],ros_version=2)
        print('MCAP dependencies/profile checked; no ROS node/hardware started');return
    import rclpy
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from rosidl_runtime_py.utilities import get_message
    rclpy.init();node=rclpy.create_node('sharpa_mcap_recorder')
    from rclpy.serialization import serialize_message
    capture=Capture(args.directory,profile,channels,serialize=serialize_message)
    try:capture.prepare_resources()
    except BaseException:
        capture.close();node.destroy_node();rclpy.shutdown();raise
    subscriptions=[]
    from collections import defaultdict
    inputs=defaultdict(list)
    for ch in channels:inputs[ch['source_topic']].append(ch)
    received_callbacks=0
    def receive(group,message):
        nonlocal received_callbacks
        receipt=node.get_clock().now().nanoseconds
        for channel in group:capture.accept(channel,message,receipt)
        received_callbacks+=1
    for group in inputs.values():
        ch=group[0]
        qos=QoSProfile(depth=30,reliability=ReliabilityPolicy.BEST_EFFORT)
        if ch.get('snapshot'):qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        subscriptions.append(node.create_subscription(get_message(ch.get('source_type',ch['type'])),ch['source_topic'],
            lambda msg,group=group:receive(group,msg),qos))
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:reply=capture.request(json.loads(self.rfile.readline(65536))['operation'])
            except Exception as error:reply=dict(status='FAIL',error=str(error))
            try:
                self.wfile.write(json.dumps(reply).encode()+b'\n')
            except (BrokenPipeError, ConnectionResetError):
                pass  # A timed-out caller may leave while finalization continues.
    server=socketserver.ThreadingUnixStreamServer(str(args.socket),Handler);server.daemon_threads=True
    args.socket.chmod(0o600);threading.Thread(target=server.serve_forever,daemon=True).start()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:capture.finished.set())
    try:
        while rclpy.ok() and not capture.finished.is_set():
            capture.report['receive_batch']=receive_batch(
                lambda timeout: rclpy.spin_once(node,timeout_sec=timeout),
                lambda: received_callbacks, capture.finished.is_set)
            if (args.socket.parent/'stop-recording').exists():break
            if capture.active:
                try:capture.backlog.check_age()
                except BacklogFull as error:
                    capture.fail(error)
                    continue
                health = capture.health()
                if not health['ready']:capture.fail('MCAP enabled channel disconnected/stale: '+json.dumps(health))
    finally:
        capture.close();server.shutdown();server.server_close();args.socket.unlink(missing_ok=True)
        node.destroy_node();rclpy.shutdown()
