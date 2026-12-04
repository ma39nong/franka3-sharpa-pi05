"""Explicit operator decisions, separate from the historical control source."""
REASONS = {'F01_early': 'early', 'F02_retry': 'retry',
           'F03_roll': 'roll', 'F04_other': 'other'}


def validate_review(value):
    if (not isinstance(value, dict) or set(value) != {'intervention_id', 'failure_code', 'discard'}
            or type(value['intervention_id']) is not int or value['intervention_id'] < 1
            or type(value['discard']) is not bool):
        raise ValueError('接管评价须包含有效编号、原因和丢弃选择')
    if value['discard']:
        if value['failure_code'] is not None:
            raise ValueError('丢弃接管不能同时指定原因')
    elif not isinstance(value['failure_code'], str) or value['failure_code'] not in REASONS:
        raise ValueError('请选择 early、retry、roll 或 other')
    return dict(value)


def record_event(report, event):
    """Update recorder evidence in event order, never infer reasons from notes."""
    kind = event.get('event_type', event.get('event'))
    if kind == 'human_start':
        identifier = event.get('intervention_id')
        ids = report.setdefault('control_intervention_ids', list(report.get('intervention_ids', [])))
        if type(identifier) is not int or identifier < 1 or identifier in ids:
            raise ValueError('Invalid/duplicate human_start intervention_id')
        ids.append(identifier)
        report.setdefault('intervention_ids', []).append(identifier)
        report.setdefault('intervention_intervals', {})[str(identifier)] = dict(
            start_ns=event.get('source_timestamp_ns', event.get('stamp_ns')))
    elif kind == 'human_end':
        interval = report.setdefault('intervention_intervals', {}).get(str(event.get('intervention_id')))
        if interval is not None:
            interval['end_ns'] = event.get('source_timestamp_ns', event.get('stamp_ns'))
    elif kind == 'intervention_review':
        row = validate_review(event['review'])
        if row['intervention_id'] not in report.get('control_intervention_ids', []):
            raise ValueError('接管评价缺少对应的 human_start')
        rows = report.setdefault('intervention_reviews', [])
        if any(r['intervention_id'] == row['intervention_id'] for r in rows):
            raise ValueError('Duplicate intervention review')
        rows.append(row)
        if row['discard']:
            report['intervention_ids'].remove(row['intervention_id'])


def discarded_ids(reviews):
    return {r['intervention_id'] for r in reviews if r['discard']}


def effective_frame(frame, discarded):
    """Relabel training ownership while retaining actual control provenance."""
    if frame.get('intervention_id') not in discarded:
        return frame
    frame = dict(frame)
    frame['control_intervention_id'] = frame.pop('intervention_id')
    frame['intervention_id'] = None
    frame['intervention_discarded'] = True
    fields = [('action_owner', ['policy'] * 4), ('mode', 'POLICY')]
    if 'event_type' not in frame:
        fields.append(('phase', 'policy'))
    for field, effective in fields:
        if field in frame:
            frame['control_' + field] = frame[field]
            frame[field] = effective
    kind = frame.get('event_type', frame.get('event'))
    if kind in ('human_start', 'human_end'):
        frame['original_event_type'] = kind
        if 'event_type' in frame:
            frame['event_type'] = 'discarded_' + kind
        if 'event' in frame:
            frame['event'] = 'discarded_' + kind
    return frame
