"""ROS-free standard MCAP numeric streams, shared by validation and export."""
import numpy as np
from pathlib import Path
from .mcap_actions import GROUPS, output_topic
from deploy.fr3_sharpa_runtime.protocol import FR3_POLICY_TO_COMMAND


def messages(episode, topics):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    # MCAP archive splitting is topic-based; merge files by source time below
    # for numeric streams. Each video topic must occur in exactly one file.
    for path in sorted(Path(episode).glob('*.mcap')):
        with path.open('rb') as stream:
            reader=make_reader(stream,validate_crcs=True,decoder_factories=[DecoderFactory()])
            for _,channel,msg,value in reader.iter_decoded_messages(topics=topics):
                yield channel.topic,msg.publish_time,value


def joint_values(value, group):
    expected=GROUPS[group][1]
    aliases={FR3_POLICY_TO_COMMAND.get(name,name):name for name in expected}
    names=[aliases.get(name,name) for name in value.name]
    if len(set(names))!=len(names) or len(value.position)!=len(names) or not set(expected).issubset(names):
        raise ValueError(f'{group}: missing/duplicate/misaligned joint names')
    positions=np.asarray(value.position,dtype=np.float32)
    result=positions[[names.index(n) for n in expected]]
    if not np.all(np.isfinite(result)):raise ValueError('Nonfinite joint sample')
    return result


def numeric_streams(episode):
    topics={}
    for group in GROUPS:
        topics[output_topic(group)]=(group,'action')
        topics[output_topic(group).replace('/action/command','/state/joints')]=(group,'state')
    result={topic:[] for topic in topics}
    for topic,stamp,value in messages(episode,list(topics)):
        result[topic].append((stamp,joint_values(value,topics[topic][0])))
    for topic,rows in result.items():
        rows.sort(key=lambda r:r[0])
        if not rows or any(b[0]<=a[0] for a,b in zip(rows,rows[1:])):
            raise ValueError('Missing or nonmonotonic joint stream: '+topic)
    return result


