"""Bounded recorder bursts, slow preparation and failure evidence; no hardware."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from .mcap_capture import Capture
from .mcap_storage import VIDEO_TYPE
from .recording_backlog import BufferLimits, RecordingBacklog, BacklogFull, reservation_bytes


class Message(SimpleNamespace):
    def get_fields_and_field_types(self):
        return vars(self)


def image(index=0, *, depth=False, size=64):
    stamp=Message(sec=1, nanosec=index)
    return Message(header=Message(stamp=stamp,frame_id='fixture'),width=size,height=size,
        encoding='16UC1' if depth else 'rgb8',step=size*(2 if depth else 3),
        is_bigendian=False,data=bytes(size*size*(2 if depth else 3)))


def channel(name, *, kind='sensor_msgs/msg/Image', adapter=None):
    result=dict(source_topic='/test/'+name,topic='/test/'+name,type=kind,recording='enabled')
    if adapter:result['adapter']=adapter
    return result


class Writer:
    def __init__(self, directory, channels):
        self.directory=self.target=directory
        self.stats={ch['topic']:dict(message_count=0) for ch in channels}
        self.closed=False;self.error=None;self.rows=[];self.block=None

    def write(self, topic, value, **times):
        if self.block:self.block()
        assert not self.rows or times['log_time']>=self.rows[-1][2]['log_time']
        self.rows.append((topic,value,times))
        self.stats[topic]['message_count']+=1

    write_serialized=write

    def close(self, error):
        self.error=error;self.closed=True


@pytest.fixture
def make_capture(tmp_path):
    captures=[];releases=[]
    def make(channels, limits=None):
        directory=tmp_path/str(len(captures));directory.mkdir()
        profile=dict(devices=[dict(channels=channels)])
        if limits is not None:profile['recording_buffer']=limits
        capture=Capture(directory,profile,channels,serialize=lambda msg:bytes(msg.data))
        capture.writer=Writer(directory,channels)
        capture.started=time.time_ns();capture.active=True
        captures.append(capture)
        return capture
    yield make,releases
    for release in releases:release.set()
    for capture in captures:capture.close()


def start_writer(capture):
    capture.worker=threading.Thread(target=capture.work,daemon=True)
    capture.worker.start()


def test_writer_pause_absorbs_more_than_old_256_messages_without_loss(make_capture):
    make,releases=make_capture;ch=channel('joints');capture=make([ch])
    entered=threading.Event();release=threading.Event();releases.append(release)
    def pause():
        if not entered.is_set():entered.set();assert release.wait(1.)
    capture.writer.block=pause
    capture.accept(ch,image(),1_000_000_000);start_writer(capture)
    assert entered.wait(1.)
    for index in range(1,801):capture.accept(ch,image(index,size=4),1_000_000_000+index)
    assert capture.queue_high_watermark>256 and not capture.error
    assert capture.backlog.snapshot()['pending_messages']==801  # Includes the active write.
    release.set();capture.close()
    assert capture.report['status']=='COMPLETE'
    assert len(capture.writer.rows)==801
    assert [r[2]['publish_time'] for r in capture.writer.rows]==list(range(1_000_000_000,1_000_000_801))
    assert capture.backlog.snapshot()['reserved_bytes']==0
    assert capture.backlog.snapshot()['topics'][ch['topic']]['max_write_ms']>0


@pytest.mark.parametrize('reason', ['message','byte'])
def test_budget_failure_precedes_submission_and_preserves_first_cause(make_capture,reason):
    make,_=make_capture;ch=channel('rgb',kind=VIDEO_TYPE);msg=image()
    size=reservation_bytes(ch,msg)
    capture=make([ch],dict(max_messages=1 if reason=='message' else 10,max_bytes=size if reason=='byte' else size*10))
    class Executor:
        calls=0
        def submit(self,*args):
            from concurrent.futures import Future
            self.calls+=1
            return Future()
        def shutdown(self,**unused):pass
    executor=Executor();capture.video_workers[ch['topic']]=executor
    capture.accept(ch,msg,1_000_000_000)
    capture.accept(ch,image(1),1_000_000_001)
    assert executor.calls==1 and capture.accepted_counts[ch['topic']]==1
    assert reason+' limit exceeded' in capture.error
    first=capture.error;capture.fail('later cleanup error')
    assert capture.error==first and capture.finished.is_set() and not capture.active
    assert capture.report['failure_buffer']['pending_by_topic']=={ch['topic']:1}
    capture.close()
    assert capture.report['status']=='FAILED' and capture.writer.error==first


def test_pending_futures_and_active_write_remain_inside_memory_budget():
    clock=SimpleNamespace(now=10.)
    backlog=RecordingBacklog(BufferLimits(max_messages=2,max_bytes=100),clock=lambda:clock.now)
    first=backlog.reserve('rgb',60);backlog.stage(first,'encoding_rgb')
    with pytest.raises(BacklogFull,match='byte limit'):backlog.reserve('depth',41)
    backlog.writing(first)
    assert backlog.snapshot()['reserved_bytes']==60
    backlog.release(first,write_s=.1)
    second=backlog.reserve('depth',100)
    assert backlog.snapshot()['peak_reserved_bytes']==100
    backlog.release(second)


def test_sustained_backlog_fails_with_oldest_topic_and_stage():
    clock=SimpleNamespace(now=10.)
    backlog=RecordingBacklog(BufferLimits(max_age_s=2.),clock=lambda:clock.now)
    ticket=backlog.reserve('wrist_rgb',100);backlog.stage(ticket,'encoding_rgb')
    clock.now=12.001
    with pytest.raises(BacklogFull,match='age limit exceeded') as caught:backlog.check_age()
    assert 'wrist_rgb' in str(caught.value) and 'encoding_rgb' in str(caught.value)


def test_depth_preparation_runs_in_parallel_and_commits_original_order(make_capture,monkeypatch):
    from . import recording_options
    make,releases=make_capture
    depth=channel('depth',kind='sensor_msgs/msg/CompressedImage',adapter='depth_rvl')
    raw=channel('joint');capture=make([depth,raw])
    capture.depth_workers=ThreadPoolExecutor(max_workers=2)
    entered=threading.Event();release=threading.Event();second_done=threading.Event();releases.append(release)
    threads=[]
    def encode(msg):
        threads.append(threading.get_ident())
        if msg.header.stamp.nanosec==0:entered.set();assert release.wait(1.)
        else:second_done.set()
        return b'lossless-depth'
    monkeypatch.setattr(recording_options,'depth_payload',encode)
    capture.accept(depth,image(0,depth=True),1_000_000_000);start_writer(capture)
    assert entered.wait(1.)
    capture.accept(raw,image(1),1_000_000_001)
    capture.accept(depth,image(2,depth=True),1_000_000_002)
    assert second_done.wait(1.)  # No dependency on the stalled writer/first depth frame.
    assert not capture.writer.rows
    release.set();capture.close()
    assert capture.report['status']=='COMPLETE'
    assert all(t!=capture.worker.ident for t in threads)
    assert [row[0] for row in capture.writer.rows]==[depth['topic'],raw['topic'],depth['topic']]
    assert [row[2]['publish_time'] for row in capture.writer.rows]==[1_000_000_000+i for i in range(3)]
    assert capture.writer.rows[0][1]['data']==b'lossless-depth'
    assert capture.backlog.snapshot()['topics'][depth['topic']]['max_prepare_ms']>0


def test_rgb_workers_keep_camera_fifo_without_blocking_other_camera(make_capture):
    make,releases=make_capture
    streams=[channel('cam'+str(i),kind=VIDEO_TYPE) for i in range(2)];capture=make(streams)
    entered=threading.Event();release=threading.Event();other_done=threading.Event();releases.append(release)
    encoded={ch['topic']:[] for ch in streams}
    class Encoder:
        def __init__(self,topic):self.topic=topic
        def encode(self,msg,stamp):
            if self.topic==streams[0]['topic'] and not encoded[self.topic]:entered.set();assert release.wait(1.)
            encoded[self.topic].append(stamp)
            if self.topic==streams[1]['topic']:other_done.set()
            return b'video'
        def close(self):pass
    for ch in streams:
        capture.encoders[ch['topic']]=Encoder(ch['topic'])
        capture.video_workers[ch['topic']]=ThreadPoolExecutor(max_workers=1)
    capture.accept(streams[0],image(0),1_000_000_000);start_writer(capture)
    assert entered.wait(1.)
    for i in range(1,40):capture.accept(streams[i%2],image(i),1_000_000_000+i)
    assert other_done.wait(1.) and not capture.error
    release.set();capture.close()
    assert capture.report['status']=='COMPLETE' and len(capture.writer.rows)==40
    for topic,stamps in encoded.items():assert stamps==sorted(stamps)
    assert [r[2]['log_time'] for r in capture.writer.rows]==list(range(1_000_000_000,1_000_000_040))


@pytest.mark.parametrize('error', ['encoder failed','disk write failed'])
def test_worker_errors_fail_recording_and_release_reservations(make_capture,error):
    make,_=make_capture
    ch=channel('rgb',kind=VIDEO_TYPE) if error=='encoder failed' else channel('raw')
    capture=make([ch])
    def fail(*args):raise RuntimeError(error)
    if error=='encoder failed':
        capture.video_workers[ch['topic']]=ThreadPoolExecutor(max_workers=1)
        capture.encode_video=fail
    else:capture.writer.block=fail
    capture.accept(ch,image(),1_000_000_000);start_writer(capture)
    capture.worker.join(timeout=1.)
    assert capture.error==error and not capture.worker.is_alive()
    capture.close()
    assert capture.report['status']=='FAILED' and capture.backlog.snapshot()['reserved_bytes']==0
    assert capture.report['failure_buffer']['oldest']['stage'] in ('ready','writing')


def test_encoder_stall_has_deadline_and_persistent_diagnostics(make_capture):
    make,releases=make_capture;ch=channel('rgb',kind=VIDEO_TYPE)
    capture=make([ch],dict(max_age_s=.05))
    entered=threading.Event();release=threading.Event();releases.append(release)
    def encode(*args):entered.set();release.wait(1.);return {}
    capture.encode_video=encode;capture.video_workers[ch['topic']]=ThreadPoolExecutor(max_workers=1)
    capture.accept(ch,image(),1_000_000_000);start_writer(capture)
    assert entered.wait(1.)
    capture.worker.join(timeout=.5)
    assert not capture.worker.is_alive() and 'preparation deadline exceeded' in capture.error
    report=json.loads((capture.directory/'recording.json').read_text())
    assert report['failure_buffer']['oldest']['topic']==ch['topic']
    release.set()


@pytest.mark.parametrize('values', [{'max_messages':0},{'max_bytes':True},{'max_age_s':float('inf')},{'other':1}])
def test_invalid_buffer_configuration_fails_before_recording(values):
    with pytest.raises(ValueError):BufferLimits.parse(values)


def test_depth_copy_optimization_preserves_native_encoder_payload():
    import ctypes
    import struct
    from .recording_options import depth_payload,rvl_encoder
    msg=image(depth=True)
    pixels=np.random.default_rng(210).integers(0,5000,(64,64),dtype=np.uint16)
    pixels[::3]=0;msg.data=pixels.tobytes()
    library,encode=rvl_encoder()
    output=np.empty(pixels.size*2+32,dtype='<u4')
    length=encode(pixels.ctypes.data,pixels.size,output.ctypes.data)
    original=struct.pack('<iffII',0,0.,0.,64,64)+output.tobytes()[:length]
    assert depth_payload(msg)==original
    assert rvl_encoder()[0] is library
