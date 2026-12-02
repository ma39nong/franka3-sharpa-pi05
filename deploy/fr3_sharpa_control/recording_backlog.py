"""Bound pending recorder work, including encoding futures and the active write."""
from collections import Counter
from dataclasses import dataclass
import json
import math
import sys
import threading
import time


class BacklogFull(RuntimeError):
    pass


@dataclass(frozen=True)
class BufferLimits:
    max_messages: int = 4096
    max_bytes: int = 512 * 1024 * 1024
    max_age_s: float = 2.0

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or set(values) - {'max_messages', 'max_bytes', 'max_age_s'}:
            raise ValueError('Invalid MCAP recording_buffer settings')
        limits = cls(**values)
        for value in (limits.max_messages, limits.max_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError('MCAP buffer count and byte limits must be positive integers')
        if (isinstance(limits.max_age_s, bool) or not isinstance(limits.max_age_s, (int, float))
                or not math.isfinite(limits.max_age_s) or limits.max_age_s <= 0):
            raise ValueError('MCAP buffer age limit must be positive and finite')
        return limits


def message_bytes(value, seen=None):
    """Conservative retained Python payload estimate; never iterate image pixels."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, (str, bytes, bytearray, int, float, bool, type(None))):
        return size
    try:
        view = memoryview(value)
    except TypeError:
        pass
    else:
        return size + view.nbytes  # Also covers views retaining an external buffer.
    if isinstance(value, dict):
        return size + sum(message_bytes(k, seen) + message_bytes(v, seen) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return size + sum(message_bytes(v, seen) for v in value)
    fields = getattr(value, 'get_fields_and_field_types', None)
    if fields is not None:
        return size + sum(message_bytes(getattr(value, key), seen) for key in fields())
    if hasattr(value, '__dict__'):
        return size + message_bytes(vars(value), seen)
    return size


def reservation_bytes(channel, message):
    size = message_bytes(message) + 512  # Ticket/future/queue bookkeeping.
    data = getattr(message, 'data', None)
    if channel.get('adapter') == 'depth_rvl':
        # Include RVL's worst-case output allocation and prepared payload.
        size += 6 * len(data) + 256
    elif channel.get('type') == 'foxglove_msgs/msg/CompressedVideo':
        size += 2 * len(data) + 256
    return size


@dataclass
class WorkTicket:
    number: int
    topic: str
    reserved_bytes: int
    enqueued: float
    stage: str = 'queued'


class RecordingBacklog:
    def __init__(self, limits, *, clock=time.monotonic):
        self.limits, self.clock = limits, clock
        self.lock = threading.RLock()
        self.pending = {}
        self.bytes = self.sequence = self.peak_messages = self.peak_bytes = 0
        self.topics = {}
        self.rejected = 0

    def _topic(self, topic):
        return self.topics.setdefault(topic, dict(accepted=0, written=0, max_wait_ms=0.,
            max_prepare_ms=0., prepare_total_ms=0., max_write_ms=0., write_total_ms=0.))

    def _fail(self, reason, topic=None):
        self.rejected += 1
        detail = self.snapshot()
        detail.pop('topics')
        raise BacklogFull('MCAP recording backlog '+reason+': '+json.dumps(dict(topic=topic, **detail)))

    def check_age(self):
        with self.lock:
            if self.pending:
                oldest = next(iter(self.pending.values()))
                if self.clock()-oldest.enqueued > self.limits.max_age_s:
                    self._fail('age limit exceeded', oldest.topic)

    def reserve(self, topic, size):
        with self.lock:
            self.check_age()
            if len(self.pending) >= self.limits.max_messages:
                self._fail('message limit exceeded', topic)
            if self.bytes + size > self.limits.max_bytes:
                self._fail(f'byte limit exceeded (requested_bytes={size})', topic)
            self.sequence += 1
            ticket = WorkTicket(self.sequence, topic, size, self.clock())
            self.pending[ticket.number] = ticket
            self.bytes += size
            self.peak_messages = max(self.peak_messages, len(self.pending))
            self.peak_bytes = max(self.peak_bytes, self.bytes)
            self._topic(topic)['accepted'] += 1
            return ticket

    def stage(self, ticket, stage):
        with self.lock:
            ticket.stage = stage

    def prepared(self, ticket, elapsed):
        with self.lock:
            row = self._topic(ticket.topic)
            row['max_prepare_ms'] = max(row['max_prepare_ms'], elapsed*1000)
            row['prepare_total_ms'] += elapsed*1000
            ticket.stage = 'ready'

    def writing(self, ticket):
        with self.lock:
            row = self._topic(ticket.topic)
            row['max_wait_ms'] = max(row['max_wait_ms'], (self.clock()-ticket.enqueued)*1000)
            ticket.stage = 'writing'

    def release(self, ticket, *, write_s=None):
        with self.lock:
            if self.pending.pop(ticket.number, None) is None:
                return
            self.bytes -= ticket.reserved_bytes
            if write_s is not None:
                row = self._topic(ticket.topic)
                row['written'] += 1
                row['max_write_ms'] = max(row['max_write_ms'], write_s*1000)
                row['write_total_ms'] += write_s*1000

    def snapshot(self):
        with self.lock:
            oldest = next(iter(self.pending.values()), None)
            return dict(limits=vars(self.limits), pending_messages=len(self.pending),
                reserved_bytes=self.bytes, peak_messages=self.peak_messages, peak_reserved_bytes=self.peak_bytes,
                oldest=None if oldest is None else dict(topic=oldest.topic, stage=oldest.stage,
                    age_ms=max(0., (self.clock()-oldest.enqueued)*1000)),
                pending_by_topic=dict(Counter(t.topic for t in self.pending.values())),
                rejected_messages=self.rejected, topics={k:dict(v) for k,v in self.topics.items()},
                memory_accounting='pending payload + conservative preparation reserve; excludes DDS/codec fixed buffers')
