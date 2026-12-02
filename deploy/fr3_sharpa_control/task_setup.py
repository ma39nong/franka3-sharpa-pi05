"""Explicit batch facts for new DAgger recordings; never enrich older episodes."""
from copy import deepcopy
import hashlib
import json
import math

from .dagger_metadata import task_registry

FIELDS = ('dagger_round', 'dagger_scenario_tag', 'dagger_max_duration_s',
          'dagger_success_criteria')


def validate_values(values, *, complete=False):
    """Require batch identity; duration and completion criteria are optional."""
    number = values.get('dagger_round')
    scene = values.get('dagger_scenario_tag', '')
    duration = values.get('dagger_max_duration_s')
    criteria = values.get('dagger_success_criteria', '')
    if number is not None and (type(number) is not int or number < 0):
        raise ValueError('采集轮次必须为非负整数，不是接管次数')
    if scene not in ('', 'ID', 'OOD', 'replay'):
        raise ValueError('采集场景请选择 ID、OOD 或 replay')
    if duration is not None and (type(duration) not in (int, float)
                                 or not math.isfinite(duration) or duration <= 0):
        raise ValueError('任务约定时限必须为有限正数（秒）')
    if criteria is not None and (not isinstance(criteria, str) or len(criteria) > 2000):
        raise ValueError('任务完成条件须为不超过2000字的文字')
    if complete:
        missing = [label for absent, label in (
            (number is None, '采集轮次'), (not scene, '采集场景')) if absent]
        if missing:
            raise ValueError('DAgger 新采集缺少' + '、'.join(missing) +
                             '；请展开“DAgger 数据保存设置”填写后重新核对，尚未启动设备')
    return {key: values[key] for key in FIELDS if key in values}


def validate_context(context):
    """Check the frozen facts, including a real task definition, without I/O."""
    card = context['task_card']
    validate_values(dict(dagger_round=context.get('round'),
                        dagger_scenario_tag=context.get('scenario_tag') or '',
                        dagger_max_duration_s=card.get('max_duration_s'),
                        dagger_success_criteria=card.get('success_criteria', '')), complete=True)
    task_registry(card)
    return deepcopy(context)


def resolve_context(settings, repository):
    """Bind the operator's explicit GUI values, or an existing formal config."""
    from .operator_review import BUILTIN, configured_context
    if not any(settings.get(key) not in (None, '') for key in FIELDS):
        return validate_context(configured_context(repository))
    validate_values(settings, complete=True)
    card = deepcopy(BUILTIN)
    card.pop('definition_status', None)
    card.update(max_duration_s=settings.get('dagger_max_duration_s'),
                success_criteria=(settings.get('dagger_success_criteria') or '').strip() or None,
                task_profile=settings.get('task_mode', 'none'))
    # A changed definition receives a changed reference; round/scene do not
    # change a shared task definition. quality.store_task_card seals the asset.
    identity = hashlib.sha256(json.dumps(card, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    card['task_card_ref'] = 'operator_task@' + identity[:24]
    return validate_context(dict(round=settings['dagger_round'],
        scenario_tag=settings['dagger_scenario_tag'], operator_id='', task_card=card))
