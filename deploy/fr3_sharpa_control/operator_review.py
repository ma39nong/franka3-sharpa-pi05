"""Per-intervention operator choices; task outcomes are intentionally nullable."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import yaml

from .dagger_metadata import task_registry, validate_annotation, validate_codes

# Decode historical reviews only; the current form never submits these choices.
OUTCOMES = {
    'success': ('任务完成', 'success', 'completed'),
    'failure': ('任务失败，无法继续', 'failure', 'abort_unrecoverable'),
    'unfinished': ('未完成／无法判断', 'unknown', 'operator_stop'),
    'safety': ('因安全风险停止', 'failure', 'abort_safety'),
    'timeout': ('超时停止', 'failure', 'timeout'),
    'invalid': ('无效采集（误触、外部干扰等）', 'unknown', 'invalid'),
}
REASONS = {'F01_early': 'early', 'F02_retry': 'retry',
           'F03_roll': 'roll', 'F04_other': 'other'}
BUILTIN = dict(task_card_ref='sharpa_operator_review@2', max_duration_s=None,
    definition_status='review_taxonomy_only',
    failure_codes=REASONS.copy())


def current_task_card(card):
    """Version new reviews without rewriting an archived card or guessing old codes."""
    task_registry(card)
    card = deepcopy(card)
    if card['failure_codes'] != REASONS:
        card['failure_codes'] = REASONS.copy()
        identity = hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()
        card['task_card_ref'] = card['task_card_ref'].split('@', 1)[0] + '@' + identity[:24]
    return card


def capture_context(directory):
    """Snapshot optional engineering configuration at run creation, not at review."""
    from .recording import run_report
    try:
        run=run_report(directory,'run.json')
    except FileNotFoundError:
        run={}
    if run.get('dagger_task_context') is not None:
        from .task_setup import validate_context
        ctx = validate_context(run['dagger_task_context'])
        ctx['task_card'] = current_task_card(ctx['task_card'])
        return ctx
    root=Path(run.get('settings',{}).get('repository') or Path(__file__).resolve().parents[2])
    return configured_context(root)


def configured_context(root):
    """Legacy engineering file; unknown historical facts remain unknown."""
    root=Path(root)
    config_path=root/'.deployment/dagger_review.json'
    config=json.loads(config_path.read_text()) if config_path.exists() else {}
    if not isinstance(config,dict) or set(config)-{'round','scenario_tag','operator_id','task_card_path'}:
        raise ValueError('后台采集配置格式无效，请由工程人员检查')
    if config.get('round') is not None and (type(config['round']) is not int or config['round']<0):
        raise ValueError('后台采集轮次无效，请由工程人员检查')
    if config.get('scenario_tag') is not None and config['scenario_tag'] not in ('ID','OOD','replay'):
        raise ValueError('后台场景配置无效，请由工程人员检查')
    if not isinstance(config.get('operator_id',''),str):
        raise ValueError('后台操作员配置无效，请由工程人员检查')
    card=deepcopy(BUILTIN)
    if config.get('task_card_path'):
        path=Path(config['task_card_path']).expanduser()
        if not path.is_absolute():path=root/path
        card=yaml.safe_load(path.read_text());task_registry(card)
    return dict(round=config.get('round'),scenario_tag=config.get('scenario_tag'),
                operator_id=config.get('operator_id',''),task_card=current_task_card(card))


def context(directory, value):
    if value.get('review_context') is not None and not (value.get('annotation') and value.get('task_card_asset')):
        return deepcopy(value['review_context'])
    # Preserve the facts on older already-annotated recordings. Never apply
    # today's batch settings to a historical unannotated run.
    old=(value.get('annotation') or {}).get('dagger') or {}
    card=deepcopy(BUILTIN)
    if value.get('task_card_asset'):
        from .quality import payload
        from .mcap_storage import digest
        asset=value['task_card_asset'];path=payload(directory,value)/asset['path']
        if digest(path)!=asset['sha256']:raise ValueError('归档的原因选项被修改，请联系工程人员')
        card=yaml.safe_load(path.read_text())
    return dict(round=old.get('round'),scenario_tag=old.get('scenario_tag'),
                operator_id=old.get('operator_id',''),task_card=card)


def choices(directory, value):
    ctx=context(directory,value);card=ctx['task_card'];task_registry(card,require_duration=False)
    return dict(reasons=[dict(value=k,label=v) for k,v in REASONS.items()])


def outcome(annotation):
    if not annotation:return ''
    if annotation.get('task_result') is None:return None
    pair=(annotation.get('task_result'),annotation.get('end_reason'))
    return next((key for key,(_,result,end) in OUTCOMES.items() if (result,end)==pair),'unfinished')


def prepare(directory, value, identifiers, review):
    if (not isinstance(review,dict) or 'segments' not in review
            or set(review)-{'outcome','failure_code','segments'}):
        raise ValueError('请完整选择逐次接管原因')
    if review.get('outcome') is not None or review.get('failure_code') is not None:
        raise ValueError('任务结果已取消填写，请刷新页面后重试')
    ctx=context(directory,value);card=current_task_card(ctx['task_card'])
    codes=task_registry(card,require_duration=False)
    rows=review['segments']
    if not isinstance(rows,list):raise ValueError('接管原因列表无效')
    actual=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)!={'intervention_id','failure_code'} or type(row['intervention_id']) is not int:
            raise ValueError('接管记录已变化，请刷新后重试')
        actual.append(row['intervention_id'])
        if not isinstance(row['failure_code'],str) or row['failure_code'] not in codes:
            raise ValueError('请为每次接管选择一个原因')
    if len(actual)!=len(set(actual)) or set(actual)!=set(identifiers or []):
        raise ValueError('请为界面列出的每次接管选择原因，不要遗漏或重复')
    annotation=dict(task_result=None,end_reason=None,dagger=dict(round=ctx['round'],
        scenario_tag=ctx['scenario_tag'],operator_id=ctx['operator_id'],task_card_ref=card['task_card_ref'],
        segments=deepcopy(rows) if identifiers is not None else None,end_failure_code=None))
    # Operator review can always be saved. Missing batch/task facts remain
    # explicit nulls and cannot pass the strict training export gates.
    complete=True
    try:
        validate_annotation(annotation,identifiers if identifiers is not None else [])
        validate_codes(annotation,card)
    except ValueError:
        complete=False
    return annotation,card,complete
