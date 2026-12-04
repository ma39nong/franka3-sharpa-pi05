"""Read-only v0.5 DAgger gates; format certification remains a separate prerequisite.

Run with the MCAP dependency environment. No ROS runtime or device access.
"""
import argparse
import json
import math
from pathlib import Path
import re

import yaml

from .dagger_metadata import validate_annotation, task_registry, validate_codes
from .mcap_storage import digest
from .recording import write_json

CONTROL_TOPICS = ('/recording/events', '/recording/control_context', '/devices/rig/action/ownership')


def motion_warnings(streams, owners, intervals, *, speed_limit=3., acceleration_limit=50., low_speed=.01):
    """Diagnostic thresholds only; these never change robot safety settings."""
    import numpy as np
    from .mcap_actions import GROUPS, output_topic
    warnings=[]
    for group_index,group in enumerate(GROUPS):
        rows=streams[output_topic(group)]
        stamps=np.asarray([t for t,_ in rows],dtype=np.int64)
        values=np.asarray([v for _,v in rows]);dt=np.diff(stamps)/1e9
        velocity=np.diff(values,axis=0)/dt[:,None]
        acceleration=(np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])*.5)[:,None] if len(dt)>1 else np.empty((0,values.shape[1])))
        for interval in intervals:
            near=(stamps[1:]>=interval['start_ns'])&(stamps[1:]<=interval['start_ns']+500_000_000)
            if np.any(np.abs(velocity[near])>speed_limit):warnings.append(group+': 接管后目标速度尖峰，请复核')
            near_acc=(stamps[2:]>=interval['start_ns'])&(stamps[2:]<=interval['start_ns']+500_000_000)
            if np.any(np.abs(acceleration[near_acc])>acceleration_limit):warnings.append(group+': 接管后目标加速度尖峰，请复核')
        owner_stamps=np.asarray([t for t,_ in owners],dtype=np.int64)
        indices=np.searchsorted(owner_stamps,stamps[1:],side='right')-1
        active=np.asarray([v[group_index] for _,v in owners])[np.maximum(indices,0)]==2
        active&=indices>=0
        if active.any() and np.mean(np.max(np.abs(velocity[active]),axis=1)<low_speed)>.25:
            warnings.append(group+': 人工跟随低速帧超过25%，请复核停顿')
    return warnings


def round_warnings(root):
    """Read all grades including pending; no policy failures are deleted."""
    groups={};warnings=[]
    for path in Path(root).glob('*/episode*/episode.json'):
        info=json.loads(path.read_text());annotation=info.get('dagger') or {}
        if 'round' not in annotation:continue
        key=annotation['round'];groups.setdefault(key,[]).append(info)
    for number,episodes in groups.items():
        identifiers=[];operators={}
        for info in episodes:
            match=re.fullmatch(r'episode(\d+)',info.get('episode_id',''))
            if match:identifiers.append(int(match[1]))
            operator=(info.get('dagger') or {}).get('operator_id') or 'unknown'
            invalid=info.get('end_reason')=='invalid'
            operators.setdefault(operator,[]).append(invalid)
        if identifiers and sorted(set(identifiers))!=list(range(min(identifiers),max(identifiers)+1)):
            warnings.append(f'round {number}: episode 编号有缺号')
        invalids=sum(info.get('end_reason')=='invalid' for info in episodes)
        ratio=invalids/len(episodes)
        if ratio>.05:warnings.append(f'round {number}: 无效录制占比 {ratio:.1%} 超过5%')
        for operator,values in operators.items():
            operator_ratio=sum(values)/len(values)
            if operator_ratio>.05 and operator_ratio>ratio:
                warnings.append(f'round {number}: 操作员 {operator} 无效占比偏高 {operator_ratio:.1%}')
    return warnings


def control_records(episode):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    events, contexts, owners = [], [], []
    for path in sorted(Path(episode).glob('*.mcap')):
        with path.open('rb') as stream:
            reader = make_reader(stream, validate_crcs=True, decoder_factories=[DecoderFactory()])
            for _, channel, message, decoded in reader.iter_decoded_messages(topics=CONTROL_TOPICS):
                if channel.topic.endswith('/ownership'):
                    values = list(decoded.data)
                    if len(values) != 4 or any(v not in (0, 1, 2) for v in values):
                        raise ValueError('控制归属须为左臂、左手、右臂、右手四项 0/1/2')
                    owners.append((message.publish_time, values))
                else:
                    event = json.loads(decoded.data)
                    stamp = event.get('source_timestamp_ns', event.get('stamp_ns', message.publish_time))
                    if type(stamp) is not int:
                        raise ValueError('事件时间戳必须为整数纳秒')
                    kind = event.get('event_type', event.get('event'))
                    if kind == 'control_context':
                        contexts.append((stamp, event['context']))
                    else:
                        events.append((stamp, event))
    # Pre-compact recordings used the hashed standard events.jsonl companion
    # for mode changes. Never invent modes from ownership alone.
    legacy=Path(episode)/'events.jsonl'
    if not contexts and legacy.is_file():
        for line in legacy.read_text().splitlines():
            event=json.loads(line)
            if event.get('event_type')=='control_context':
                contexts.append((event['stamp_ns'],event['context']))
    return sorted(events, key=lambda r: r[0]), sorted(contexts, key=lambda r: r[0]), sorted(owners, key=lambda r: r[0])


def pair_interventions(events, *, interrupted):
    from deploy.fr3_sharpa_runtime.intervention_review import validate_review
    reviews = [validate_review(event['review']) for _,event in events
               if event.get('event_type',event.get('event')) == 'intervention_review']
    discarded = {r['intervention_id'] for r in reviews if r['discard']}
    discarded_starts = {event.get('control_intervention_id') for _,event in events
                        if event.get('event_type',event.get('event')) == 'discarded_human_start'}
    if discarded or discarded_starts:
        if discarded != discarded_starts:
            raise ValueError('丢弃的接管标注缺少对应的明确操作员决策或原始开始记录')
        original = []
        for stamp,event in events:
            kind = event.get('event_type',event.get('event'))
            if kind in ('discarded_human_start','discarded_human_end'):
                kind = kind.removeprefix('discarded_')
                event = {**event, 'event_type':kind, 'event':kind,
                         'intervention_id':event.get('control_intervention_id')}
            if kind in ('human_start','human_end'):
                original.append((stamp,event))
        # Retain strict contiguous IDs/pairing for the actual control history.
        # Effective IDs may have holes only where an explicit discard proves it.
        identifiers, intervals = pair_interventions(original, interrupted=interrupted)
        return ([i for i in identifiers if i not in discarded],
                [row for row in intervals if row['intervention_id'] not in discarded])
    starts, intervals, active = [], [], None
    for stamp, event in events:
        kind = event.get('event_type', event.get('event'))
        if kind not in ('human_start', 'human_end'):
            continue
        identifier = event.get('intervention_id')
        if type(identifier) is not int or identifier < 1:
            raise ValueError('接管编号必须为正整数')
        if kind == 'human_start':
            if active is not None or identifier != len(starts) + 1:
                raise ValueError('接管编号须从1连续递增，且不能嵌套或重复开始')
            if not event.get('sides'):
                raise ValueError('human_start 缺少接管部位')
            if not isinstance(event['sides'],list) or not set(event['sides']).issubset({'left','right'}):
                raise ValueError('human_start 接管部位无效')
            starts.append(identifier)
            active = dict(intervention_id=identifier, start_ns=stamp, sides=event['sides'])
        else:
            if active is None or identifier != active['intervention_id'] or stamp < active['start_ns']:
                raise ValueError('human_end 未与开始正确配对')
            if set(event.get('sides',[])) != set(active['sides']):
                raise ValueError('human_end 接管部位与开始不一致')
            active.update(end_ns=stamp, incomplete=bool(event.get('incomplete')))
            if active['incomplete'] and not interrupted:
                raise ValueError('completed 轨迹不能有未完成接管段')
            intervals.append(active); active = None
    if active is not None:
        if not interrupted:
            raise ValueError('仅中途停止允许最后接管段缺少结束事件')
        active.update(end_ns=None, incomplete=True)
        intervals.append(active)
    return starts, intervals


def inspect(episode, task_card):
    episode = Path(episode).resolve()
    failures, warnings, checks = [], [], {}
    info = json.loads((episode/'episode.json').read_text())
    def gate(name, action):
        try:
            result = action(); checks[name] = 'PASSED'; return result
        except Exception as error:
            failures.append(f'{name}: {error}'); checks[name] = 'FAILED'
    def integrity():
        manifest = json.loads((episode/'manifest.json').read_text())
        if manifest.get('status') != 'complete':
            raise ValueError('MCAP manifest 状态不是 complete')
        entries = (episode/'checksums.sha256').read_text().splitlines()
        verified = set()
        for line in entries:
            checksum, name = line.split('  ', 1)
            path = (episode/name).resolve()
            if not path.is_relative_to(episode) or not path.is_file() or digest(path) != checksum:
                raise ValueError('校验和不匹配或路径越界: '+name)
            verified.add(name)
        for row in manifest['files']:
            path=(episode/row['path']).resolve()
            if (not path.is_relative_to(episode) or not path.is_file() or
                    path.stat().st_size != row['size'] or digest(path) != row['sha256'] or row['path'] not in verified):
                raise ValueError('manifest 文件不匹配: '+row['path'])
        if not {'manifest.json','episode.json'}.issubset(verified) or not any(n.endswith('.mcap') for n in verified):
            raise ValueError('校验和清单缺少 manifest、episode 或 MCAP')
        quality=info.get('quality')
        if quality is None and (episode/'data_quality.json').exists():
            quality=json.loads((episode/'data_quality.json').read_text())
        if not quality or quality.get('grade') not in ('A','B'):
            raise ValueError('质量等级须为 A/B，C/D 或未评级不能训练导出')
        if info.get('recording_error') or quality.get('execution',{}).get('outcome') == 'FAILED':
            raise ValueError('运行或录制报错，修复确认前不能训练导出')
    gate('integrity_and_quality', integrity)
    data = gate('control_streams', lambda: control_records(episode))
    intervals = []
    if data is not None:
        events, contexts, owners = data
        def controls():
            if not owners or not contexts:
                raise ValueError('缺少控制归属或模式变化记录')
            if any(b[0] <= a[0] for a,b in zip(owners,owners[1:])):
                raise ValueError('归属样本时间戳重复或倒退')
            allowed={'POLICY','HOLD','HOLDING','HUMAN_LEFT','HUMAN_RIGHT','HUMAN_BOTH','HUMAN','RESUMING','IDLE','STOPPED'}
            for _, context in contexts:
                if context.get('mode') not in allowed or (info.get('source_type')!='initial_demo' and not context.get('model_version')):
                    raise ValueError('控制模式无效或缺少策略版本')
                if 'intervention_id' not in context or 'stage' not in context:
                    raise ValueError('模式变化缺少 intervention_id 或 stage')
            ci=0;current=None
            for stamp,values in owners:
                while ci<len(contexts) and contexts[ci][0]<=stamp:current=contexts[ci][1];ci+=1
                if current is None:raise ValueError('归属样本早于首条控制模式记录')
                if 2 in values and info.get('source_type')!='initial_demo' and (not current['mode'].startswith('HUMAN') or type(current.get('intervention_id')) is not int):
                    raise ValueError('人工动作缺少对应 HUMAN 模式或接管编号')
        gate('ownership_and_mode', controls)
        paired=gate('intervention_pairs',lambda:pair_interventions(events,interrupted=info.get('end_reason')!='completed'))
        if paired is not None:
            ids,intervals=paired
            gate('annotation',lambda:validate_annotation({k:info.get(k) for k in ('task_result','end_reason','dagger')},ids))
            if info.get('source_type')!='initial_demo' and any(2 in values for _,values in owners) and not ids:
                failures.append('intervention_pairs: 人工动作没有对应 human_start')
            if info.get('intervention_ids') is not None and info['intervention_ids'] != ids:
                failures.append('intervention_index: metadata 与 MCAP human_start 不一致')
        card = gate('task_card',lambda:task_registry(task_card))
        if card is not None:
            def registered():
                validate_codes({k:info.get(k) for k in ('task_result','end_reason','dagger')},task_card)
                asset=info.get('assets',{}).get('task_card_ref')
                if not asset:raise ValueError('缺少归档的任务卡 YAML 引用')
                path=(episode/asset['path']).resolve()
                if digest(path)!=asset['sha256'] or yaml.safe_load(path.read_text())!=task_card:
                    raise ValueError('归档任务卡校验和或内容与验收任务卡不一致')
            gate('registered_failure_codes',registered)
            duration=(info['end_time_ns']-info['start_time_ns'])/1e9
            if task_card.get('max_duration_s') is not None and duration > task_card['max_duration_s'] and info.get('end_reason')!='timeout':
                warnings.append('轨迹超过 max_duration_s 但未标 timeout')
        if not (info.get('dagger') or {}).get('operator_id'):warnings.append('缺少建议字段 operator_id')
        invalidations=[e for _,e in events if e.get('event_type',e.get('event')) in ('dagger_invalidated','obsolete_prediction_discarded')]
        if intervals and not invalidations:warnings.append('缺少接管旧动作作废记录')
        for i,(stamp,context) in enumerate(contexts):
            end=contexts[i+1][0] if i+1<len(contexts) else info['end_time_ns']
            if context.get('mode')=='RESUMING' and end-stamp>5_000_000_000:
                warnings.append('单次 RESUMING 超过5秒')
        from .dagger_mcap_io import numeric_streams
        streams=gate('action_and_state_streams',lambda:numeric_streams(episode))
        if streams is not None and owners:
            warnings.extend(motion_warnings(streams,owners,intervals))
    def source():
        if info.get('source_type') not in ('hg_dagger','rg_dagger','dagger','initial_demo','eval','deployment'):
            raise ValueError('source_type 未声明映射')
        if not info.get('source_id') or info['source_id'] == info.get('recording_id'):
            raise ValueError('source_id 缺失或错误使用运行编号')
    gate('policy_source',source)
    return dict(schema='sharpa.dagger.validation.v1',specification='DAgger v0.5',
        status='FAILED' if failures else 'PASSED',episode_uid=info.get('episode_uid'),checks=checks,
        failures=failures,warnings=warnings,interventions=intervals,
        format_certification='SEPARATE_REQUIRED',
        diagnostic_thresholds={'speed_rad_s':3.,'acceleration_rad_s2':50.,'low_speed_rad_s':.01},
        not_checked=['round_statistics_require_round_root','manual_replay_review'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path);parser.add_argument('--task-card',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--round-root',type=Path,help='A/B/C/D/pending 父目录，用于本轮缺号及无效占比告警')
    args=parser.parse_args()
    if args.out.resolve().is_relative_to(args.episode.resolve()):
        parser.error('验收报告须保存在 episode 外部，不修改原始数据')
    try:
        report=inspect(args.episode,yaml.safe_load(args.task_card.read_text()))
    except Exception as error:
        report=dict(schema='sharpa.dagger.validation.v1',status='FAILED',failures=[str(error)],warnings=[],not_checked=['round_statistics_require_round_root'])
    if args.round_root:
        report['warnings'].extend(round_warnings(args.round_root))
        report['not_checked'].remove('round_statistics_require_round_root')
    write_json(args.out,report);print(json.dumps(report,ensure_ascii=False,indent=2))
    raise SystemExit(0 if report['status']=='PASSED' else 1)


if __name__=='__main__':main()
