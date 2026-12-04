"""Finalize discarded intervention labels without changing sensor/action payloads.

Runs outside all robot loops. Raw provenance remains in events/JSON fields;
effective ownership is policy, and discarded starts cannot become supervision.
"""
import json
import os
from pathlib import Path
import sqlite3
import uuid

from deploy.fr3_sharpa_runtime.intervention_review import discarded_ids, effective_frame


def effective_event(event, discarded):
    if event.get('event_type', event.get('event')) == 'intervention_review':
        return event
    result = effective_frame(event, discarded)
    if isinstance(result.get('context'), dict):
        context = effective_frame(result['context'], discarded)
        if context is not result['context']:
            result = {**result, 'context': context}
    return result


def apply_mcap_reviews(path, report):
    discarded = discarded_ids(report.get('intervention_reviews', []))
    if not discarded:
        return
    from mcap.reader import make_reader
    from mcap.writer import Writer, CompressionType, IndexType
    from mcap_ros2.decoder import DecoderFactory
    from mcap_ros2._dynamic import serialize_dynamic
    ranges = []
    for identifier in discarded:
        interval = report.get('intervention_intervals', {}).get(str(identifier), {})
        start, end = interval.get('start_ns'), interval.get('end_ns')
        if type(start) is not int or start <= 0 or end is not None and (type(end) is not int or end < start):
            raise ValueError('丢弃接管缺少可靠时间边界：' + str(identifier))
        ranges.append((start, end))
    path = Path(path)
    temporary = path.with_name('.' + path.name + '-' + uuid.uuid4().hex + '.review')
    try:
        with path.open('rb') as source, temporary.open('xb') as target:
            reader = make_reader(source, validate_crcs=True)
            summary = reader.get_summary()
            if summary is None:
                raise ValueError('MCAP 缺少 summary，不能安全修改接管标注')
            writer = Writer(target, compression=CompressionType.ZSTD, index_types=IndexType.ALL,
                            enable_crcs=True, use_statistics=True, chunk_size=1_048_576)
            header = reader.get_header()
            writer.start(profile=header.profile, library=header.library)
            schemas = {key: writer.register_schema(s.name, s.encoding, s.data) for key, s in summary.schemas.items()}
            channels = {key: writer.register_channel(c.topic, c.message_encoding, schemas.get(c.schema_id, 0), c.metadata)
                        for key, c in summary.channels.items()}
            decoder, codecs, counts = DecoderFactory(), {}, {}
            for schema, channel, message in reader.iter_messages(log_time_order=False):
                data = message.data
                ownership = channel.topic.endswith('/action/ownership') and schema.name in ('std_msgs/msg/Int8MultiArray', 'std_msgs/msg/UInt8MultiArray')
                event = channel.topic in ('/recording/events', '/recording/control_context', '/dagger/events') and schema.name == 'std_msgs/msg/String'
                if event or ownership and any(start <= message.publish_time and (end is None or message.publish_time < end) for start, end in ranges):
                    if schema.id not in codecs:
                        codecs[schema.id] = (decoder.decoder_for(channel.message_encoding, schema),
                            serialize_dynamic(schema.name, schema.data.decode())[schema.name])
                    decode, encode = codecs[schema.id]
                    value = decode(data)
                    if ownership:
                        # One discard event retains original source history; do not duplicate it per frame.
                        value.data = [1] * len(value.data)
                        data = encode(value)
                    else:
                        original = json.loads(value.data)
                        effective = effective_event(original, discarded)
                        if effective != original:
                            value.data = json.dumps(effective, ensure_ascii=False)
                            data = encode(value)
                writer.add_message(channels[channel.id], message.log_time, data,
                                   publish_time=message.publish_time, sequence=message.sequence)
                counts[channel.topic] = counts.get(channel.topic, 0) + 1
            for attachment in reader.iter_attachments():
                writer.add_attachment(attachment.create_time, attachment.log_time, attachment.name, attachment.media_type, attachment.data)
            for metadata in reader.iter_metadata():
                writer.add_metadata(metadata.name, metadata.metadata)
            writer.finish()
            target.flush(); os.fsync(target.fileno())
        with temporary.open('rb') as stream:
            actual = {}
            for _, channel, _ in make_reader(stream, validate_crcs=True).iter_messages(log_time_order=False):
                actual[channel.topic] = actual.get(channel.topic, 0) + 1
            if actual != counts:
                raise ValueError('MCAP 接管标注更新后消息计数不一致')
        os.replace(temporary, path)
        companion = path.parent / 'events.jsonl'
        if companion.is_file():
            transformed = [effective_event(json.loads(line), discarded) for line in companion.read_text().splitlines() if line.strip()]
            staging = companion.with_suffix('.review')
            staging.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in transformed))
            os.replace(staging, companion)
    finally:
        temporary.unlink(missing_ok=True)


def apply_rosbag_reviews(directory, report, *, decode=None, encode=None):
    discarded = discarded_ids(report.get('intervention_reviews', []))
    if not discarded:
        return
    if decode is None:
        from rclpy.serialization import deserialize_message, serialize_message
        from std_msgs.msg import String
        decode = lambda data: deserialize_message(data, String)
        encode = serialize_message
    for path in sorted(Path(directory).glob('*.db3')):
        # One transaction per sqlite file; timestamps, topic counts and sensors stay untouched.
        with sqlite3.connect(path) as db:
            topics = {row[0]: row[1] for row in db.execute('SELECT id,name FROM topics')
                      if row[1] in ('/dagger/frame', '/dagger/events')}
            for topic_id, topic in topics.items():
                for identifier, data in db.execute('SELECT id,data FROM messages WHERE topic_id=?', (topic_id,)):
                    message = decode(bytes(data)); original = json.loads(message.data)
                    effective = (effective_event if topic.endswith('/events') else effective_frame)(original, discarded)
                    if effective != original:
                        message.data = json.dumps(effective, ensure_ascii=False)
                        db.execute('UPDATE messages SET data=? WHERE id=?', (bytes(encode(message)), identifier))
