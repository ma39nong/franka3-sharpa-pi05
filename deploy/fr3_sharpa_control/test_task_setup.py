"""New acquisition facts must be explicit, persistent and frozen per episode."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

from .controller import DeploymentController, validate_ui_preferences
from .operator_review import BUILTIN, capture_context, prepare
from .plan import DeploymentSettings
from .recording import write_json
from .task_setup import FIELDS, resolve_context, validate_values
from .test_dagger_pipeline import episode  # Real, small MCAP fixture, no hardware.


def setup_values():
    return dict(dagger_round=2, dagger_scenario_tag='OOD', dagger_max_duration_s=150,
                dagger_success_criteria='目标番茄完整摘下并放入左侧收集篮，枝条完好。')


@pytest.mark.parametrize('key', ['dagger_round', 'dagger_scenario_tag'])
def test_new_acquisition_rejects_each_missing_fact_before_checkpoint_or_devices(tmp_path, key):
    values = setup_values()
    values[key] = None if key in ('dagger_round', 'dagger_max_duration_s') else ''
    settings = DeploymentSettings(str(tmp_path), 'not-a-checkpoint', dagger=True, record=True, **values)
    with pytest.raises(ValueError, match='DAgger 新采集缺少'):
        settings.plan()


@pytest.mark.parametrize('values', [dict(dagger_round=True), dict(dagger_round=1.5),
    dict(dagger_scenario_tag='guessed'), dict(dagger_max_duration_s=float('nan')),
    dict(dagger_max_duration_s=float('inf')), dict(dagger_max_duration_s=True),
    dict(dagger_max_duration_s=0), dict(dagger_success_criteria='x'*2001)])
def test_invalid_preferences_never_become_remembered_facts(values):
    with pytest.raises(ValueError):
        validate_ui_preferences(values)


@pytest.mark.parametrize('criteria', ['', '  ', None])
def test_optional_facts_are_null_in_the_task_card(tmp_path, criteria):
    values = dict(dagger_round=1, dagger_scenario_tag='ID',
                  dagger_max_duration_s=None, dagger_success_criteria=criteria)
    validate_ui_preferences(values)
    context = resolve_context(values, tmp_path)
    assert context['task_card']['max_duration_s'] is None
    assert context['task_card']['success_criteria'] is None
    annotation, card, complete = prepare(tmp_path, dict(review_context=context), [],
        dict(outcome='success', failure_code=None, segments=[]))
    assert complete and annotation['dagger']['round'] == 1


@pytest.mark.parametrize('duration', [0, -1, True, float('nan'), float('inf'), '120'])
def test_optional_task_card_duration_still_rejects_invalid_supplied_values(duration):
    from .dagger_metadata import task_registry
    with pytest.raises(ValueError, match='max_duration_s'):
        task_registry({**BUILTIN, 'max_duration_s': duration})


def test_preferences_survive_restart_and_can_be_explicitly_cleared(tmp_path):
    first = DeploymentController(tmp_path)
    first.save_ui_preferences(setup_values())
    second = DeploymentController(tmp_path)
    assert {key: second.ui_preferences[key] for key in FIELDS} == setup_values()
    second.save_ui_preferences(dict(dagger_round=None, dagger_success_criteria=''))
    third = DeploymentController(tmp_path)
    assert third.ui_preferences['dagger_round'] is None
    assert third.ui_preferences['dagger_success_criteria'] == ''
    assert third.ui_preferences['dagger_scenario_tag'] == 'OOD'


def test_task_definition_has_stable_identity_but_changes_with_real_definition(tmp_path):
    values = setup_values()
    original = resolve_context(values, tmp_path)
    same = resolve_context({**values, 'dagger_round': 3, 'dagger_scenario_tag': 'ID'}, tmp_path)
    changed = resolve_context({**values, 'dagger_max_duration_s': 180}, tmp_path)
    assert same['task_card'] == original['task_card']
    assert changed['task_card']['task_card_ref'] != original['task_card']['task_card_ref']
    assert 'definition_status' not in original['task_card']
    assert original['task_card']['failure_codes'] == BUILTIN['failure_codes']


def test_legacy_formal_config_still_works_for_new_capture_and_is_checked(tmp_path):
    (tmp_path/'.deployment').mkdir()
    card = {**BUILTIN, 'success_criteria': '放入左篮且完整', 'max_duration_s': 150}
    (tmp_path/'task.yaml').write_text(yaml.safe_dump(card))
    write_json(tmp_path/'.deployment/dagger_review.json',
               dict(round=4, scenario_tag='replay', operator_id='op1', task_card_path='task.yaml'))
    value = resolve_context({}, tmp_path)
    assert value['round'] == 4 and value['operator_id'] == 'op1'
    explicit = resolve_context(setup_values(), tmp_path)
    assert explicit['round'] == 2 and explicit['scenario_tag'] == 'OOD'


@pytest.mark.parametrize('recording_format', ['mcap', 'rosbag'])
def test_snapshot_survives_preference_edits_rating_move_and_note(tmp_path, recording_format):
    from . import quality
    directory = tmp_path/'2026-12-02/10.00'
    directory.mkdir(parents=True)
    snapshot = resolve_context(setup_values(), tmp_path)
    write_json(directory/'run.json', dict(dagger_task_context=snapshot,
        settings=dict(repository=str(tmp_path), dagger=True)))
    quality.begin(directory, archive_parent=tmp_path/'archive', recording_format=recording_format)
    bag = quality.payload(directory)
    bag.resolve().mkdir(parents=True)
    write_json(bag/'episode.json', {'task_result': 'unknown'})
    write_json(directory/'recording.json', dict(status='COMPLETE', intervention_ids=[1]))
    quality.finish(directory, outcome='FINISHED', reason='operator stop', returncode=0, recorder_closed=True)
    (tmp_path/'.deployment').mkdir()
    write_json(tmp_path/'.deployment/control_preferences.json', {**setup_values(), 'dagger_round': 99})
    assert capture_context(directory) == snapshot
    value = quality.read(directory)
    result = quality.rate(tmp_path, '2026-12-02/10.00', run_id=value['run_id'],
        expected_revision=0, grade='A', note='已确认任务完成',
        review=dict(outcome='success', failure_code=None,
                    segments=[dict(intervention_id=1, failure_code='F01_pick_offset')]))
    saved = json.loads((quality.payload(directory)/'episode.json').read_text())
    assert saved['annotation_status'] == 'COMPLETE'
    assert saved['dagger']['round'] == 2 and saved['dagger']['scenario_tag'] == 'OOD'
    asset = saved['assets']['task_card_ref']
    card = yaml.safe_load((quality.payload(directory)/asset['path']).read_text())
    assert card['max_duration_s'] == 150 and card['success_criteria'] == setup_values()['dagger_success_criteria']
    assert saved['quality']['note'] == '已确认任务完成'


def test_old_unconfigured_capture_is_not_retroactively_enriched(tmp_path):
    directory = tmp_path/'old'
    directory.mkdir()
    write_json(directory/'run.json', dict(settings=dict(repository=str(tmp_path), dagger=True)))
    old = capture_context(directory)
    assert old['round'] is None and old['task_card']['max_duration_s'] is None
    annotation, _, complete = prepare(directory, dict(review_context=old), [],
        dict(outcome='success', failure_code=None, segments=[]))
    assert not complete and annotation['dagger']['scenario_tag'] is None


def test_execution_plan_binds_snapshot_to_approval_and_keeps_pure_deployment(tmp_path, monkeypatch):
    from . import plan
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setattr(plan, 'inspect_checkpoint', lambda *args, **kwargs:
        dict(profile='full-delta', supported_modes=['rtc'], input_views=3, tomato_model=None,
             paper_algorithm=None, identity='test', evidence='test', checkpoint='test', norm_stats='test'))
    settings = DeploymentSettings(str(repo), 'test', mode='rtc', speed='fast', record=True,
                                  dagger=True, **setup_values())
    approved = settings.plan(machine_root=tmp_path)
    changed = replace(settings, dagger_max_duration_s=160).plan(machine_root=tmp_path)
    assert approved['approval'] != changed['approval']
    assert approved['dagger_task_context']['task_card']['max_duration_s'] == 150
    optional = replace(settings, dagger_max_duration_s=None, dagger_success_criteria=None).plan(machine_root=tmp_path)
    assert optional['dagger_task_context']['task_card']['max_duration_s'] is None
    assert optional['dagger_task_context']['task_card']['success_criteria'] is None
    ordinary = replace(settings, dagger=False, **dict.fromkeys(FIELDS, None))
    assert 'dagger_task_context' not in ordinary.plan(machine_root=tmp_path)


@pytest.mark.parametrize('optional', [False, True])
def test_real_mcap_moves_and_note_keep_task_facts_and_valid_hashes(episode, tmp_path, optional):
    from . import quality
    from .check_dagger import inspect
    from .mcap_storage import digest, seal
    archive = episode.parents[1]
    directory = tmp_path/'2026-12-02/11.00'
    directory.mkdir(parents=True)
    values = setup_values()
    if optional:
        values.update(dagger_max_duration_s=None, dagger_success_criteria='')
    context = resolve_context(values, tmp_path)
    write_json(directory/'run.json', dict(dagger_task_context=context,
               settings=dict(repository=str(tmp_path), dagger=True)))
    quality.begin(directory, archive_parent=archive, recording_format='mcap')
    bag = quality.payload(directory)
    episode.rename(bag.resolve())
    info = json.loads((bag/'episode.json').read_text())
    info['episode_id'] = bag.resolve().name
    write_json(bag/'episode.json', info)
    seal(bag, 'complete')
    data_hash = digest(bag/'data.mcap')
    write_json(directory/'recording.json', dict(status='COMPLETE', intervention_ids=[1, 2]))
    quality.finish(directory, outcome='FINISHED', reason='operator stop', returncode=0, recorder_closed=True)
    value = quality.read(directory)
    quality.rate(tmp_path, '2026-12-02/11.00', run_id=value['run_id'], expected_revision=0,
        grade='A', review=dict(outcome='success', failure_code=None, segments=[
            dict(intervention_id=i, failure_code='F01_pick_offset') for i in (1, 2)]))
    quality.update_note(tmp_path, '2026-12-02/11.00', run_id=value['run_id'], expected_revision=1,
                        note='归档后的批注')
    final = quality.payload(directory)
    assert final.resolve().parent.name == 'A'
    assert digest(final/'data.mcap') == data_hash
    report = inspect(final, context['task_card'])
    assert report['status'] == 'PASSED', report
    saved = json.loads((final/'episode.json').read_text())
    asset = saved['assets']['task_card_ref']
    card = yaml.safe_load((final/asset['path']).read_text())
    if optional:
        assert card['max_duration_s'] is None and card['success_criteria'] is None
        assert saved['annotation_status'] == 'COMPLETE'
    assert saved['quality']['note'] == '归档后的批注'
    assert saved['dagger']['round'] == 2 and saved['dagger']['scenario_tag'] == 'OOD'
    for line in (final/'checksums.sha256').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        assert digest(final/name) == checksum


def test_real_gui_reads_remembers_and_reports_the_four_facts():
    from .ui import HTML
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for actual GUI functions')
    fields_code = HTML.split("const fields=", 1)[1].split('\n', 1)[0]
    config_code = HTML.split('function config(){', 1)[1].split('\n', 1)[0]
    handlers = HTML.split('const taskSetupFields=', 1)[1].split('function invalidate(){', 1)[0]
    script = """
const assert=require('node:assert/strict'),nodes=new Map();
const $=id=>{if(!nodes.has(id))nodes.set(id,{_value:'',get value(){return this._value},set value(v){this._value=String(v)},checked:false,textContent:''});return nodes.get(id)};
let saved;
const api=async(_path,values)=>{saved=values};
const failure=e=>{throw e};
let preferenceSaves=Promise.resolve();
function saveControlPreferences(v){saved=v;return Promise.resolve(v)}
function invalidate(){renderDaggerTaskSetup()}
""" + 'const fields=' + fields_code + '\nfunction config(){' + config_code + '\nconst taskSetupFields=' + handlers + """
assert.equal(config().dagger_round,null);
assert.equal(config().dagger_max_duration_s,null);
assert.equal(renderDaggerTaskSetup(),false);
restoreControlPreferences({dagger_round:2,dagger_scenario_tag:'OOD',dagger_max_duration_s:150,dagger_success_criteria:'放入左篮'});
assert.equal(renderDaggerTaskSetup(),true);
saveDaggerTaskSetup();assert.equal(saved.dagger_round,2);assert.equal(saved.dagger_max_duration_s,150);
$('dagger_max_duration_s').value='';$('dagger_success_criteria').value='';
saveDaggerTaskSetup();assert.equal(saved.dagger_max_duration_s,null);
assert.equal(renderDaggerTaskSetup(),true);
$('dagger_max_duration_s').value='0';assert.equal(renderDaggerTaskSetup(),false);
$('dagger_max_duration_s').value='';
$('dagger_round').value='';saveDaggerTaskSetup();assert.equal(saved.dagger_round,null);
assert.equal(renderDaggerTaskSetup(),false);
"""
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
