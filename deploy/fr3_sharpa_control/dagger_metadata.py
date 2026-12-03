"""Operator annotations are separate from execution faults and data quality."""
import hashlib
import json
import math
import re
from pathlib import Path

RESULTS = ('unknown', 'success', 'failure')
END_REASONS = ('completed', 'abort_unrecoverable', 'abort_safety', 'timeout', 'invalid', 'operator_stop')
SCENES = ('ID', 'OOD', 'replay')
FAILURE = re.compile(r'F\d{2}_[A-Za-z0-9_]{1,100}')


def task_registry(card, *, require_duration=False):
    if not isinstance(card, dict) or not isinstance(card.get('task_card_ref'), str):
        raise ValueError('任务卡须含 task_card_ref、max_duration_s、failure_codes')
    duration=card.get('max_duration_s')
    if (duration is not None or require_duration) and (isinstance(duration,bool) or not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<=0):
        raise ValueError('任务卡 max_duration_s 须为有限正数或 null')
    codes=card.get('failure_codes')
    if not isinstance(codes,dict) or not codes or any(not isinstance(c,str) or not FAILURE.fullmatch(c) for c in codes):
        raise ValueError('任务卡 failure_codes 应为合法编码到说明的对象')
    return set(codes)


def validate_codes(annotation, card):
    registry=task_registry(card)
    dagger=annotation.get('dagger')
    if not isinstance(dagger,dict):raise ValueError('缺少 dagger 结构化标注，无法核对失败登记表')
    if dagger['task_card_ref']!=card['task_card_ref']:
        raise ValueError('任务卡引用版本与标注不一致')
    codes=[row['failure_code'] for row in dagger['segments']]
    if dagger['end_failure_code']:codes.append(dagger['end_failure_code'])
    if not set(codes).issubset(registry):raise ValueError('失败编码不在任务卡登记表中：'+', '.join(sorted(set(codes)-registry)))


def policy_identity(run, metadata=None):
    settings = run.get('settings', {})
    checkpoint = settings.get('checkpoint')
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError('录制缺少策略 checkpoint，不能用 run_id 代替模型来源')
    checkpoint = str(Path(checkpoint).expanduser().resolve())
    return dict(source_id=checkpoint, policy_identity=dict(checkpoint=checkpoint,
        model_type=settings.get('model_type'),
        metadata_sha256=hashlib.sha256(json.dumps(metadata or {}, sort_keys=True).encode()).hexdigest(),
        identity_basis='checkpoint_path_and_metadata_not_weight_digest'))


def intervention_ids(events):
    result = []
    for event in events:
        if event.get('event_type', event.get('event')) != 'human_start':
            continue
        identifier = event.get('intervention_id')
        if type(identifier) is not int or identifier < 1 or identifier in result:
            raise ValueError('human_start 接管编号无效或重复')
        result.append(identifier)
    return result


def validate_annotation(value, identifiers):
    """Require a complete explicit annotation, never parse free-form notes."""
    if not isinstance(value, dict) or set(value) != {'task_result', 'end_reason', 'dagger'}:
        raise ValueError('标注必须含 task_result、end_reason 和 dagger')
    nullable = value['task_result'] is None and value['end_reason'] is None
    if not nullable and (value['task_result'] not in RESULTS or value['end_reason'] not in END_REASONS):
        raise ValueError('任务结果或结束类型无效')
    dagger = value['dagger']
    required={'round', 'scenario_tag', 'task_card_ref', 'segments', 'end_failure_code'}
    if not isinstance(dagger, dict) or not required.issubset(dagger) or set(dagger)-required-{'operator_id'}:
        raise ValueError('DAgger 标注字段须符合 v0.5 规范')
    failure = dagger['end_failure_code']
    if failure is not None and (not isinstance(failure, str) or not FAILURE.fullmatch(failure)):
        raise ValueError('接管原因编码格式应为 F01_early 等登记表中的编码')
    if value['task_result'] == 'failure' and not failure:
        raise ValueError('任务失败必须填写失败编码，不明原因可填 F99_other')
    if value['task_result'] != 'failure' and failure is not None:
        raise ValueError('非失败任务的整段失败编码应留空')
    if value['task_result'] == 'success' and value['end_reason'] != 'completed':
        raise ValueError('成功任务的结束类型应为 completed')
    if type(dagger['round']) is not int or dagger['round'] < 0 or dagger['scenario_tag'] not in SCENES:
        raise ValueError('轮次必须为非负整数；场景须为 ID、OOD 或 replay')
    for field in ('task_card_ref',):
        if not isinstance(dagger[field], str) or not dagger[field].strip() or len(dagger[field]) > 200:
            raise ValueError('任务卡必须填写，最多200字')
    if not isinstance(dagger.get('operator_id',''), str) or len(dagger.get('operator_id','')) > 200:
        raise ValueError('操作员标识最多200字')
    if value['end_reason'] in ('abort_unrecoverable','abort_safety','timeout') and value['task_result'] != 'failure':
        raise ValueError('abort_* 或 timeout 必须对应 failure')
    if value['end_reason'] == 'invalid' and value['task_result'] != 'unknown':
        raise ValueError('invalid 必须对应 unknown')
    if not isinstance(dagger['segments'], list):
        raise ValueError('每次接管标注必须是列表')
    actual = []
    for row in dagger['segments']:
        if not isinstance(row, dict) or set(row) != {'intervention_id', 'failure_code'}:
            raise ValueError('每次接管须含 intervention_id 和 failure_code')
        if type(row['intervention_id']) is not int:
            raise ValueError('接管编号必须为整数')
        if not isinstance(row['failure_code'], str) or not FAILURE.fullmatch(row['failure_code']):
            raise ValueError('每次接管必须填写原因编码；不明原因可填 F04_other')
        actual.append(row['intervention_id'])
    if len(set(actual)) != len(actual) or set(actual) != set(identifiers):
        raise ValueError('接管标注必须与实际 human_start 编号一一对应')
    return json.loads(json.dumps(value))
