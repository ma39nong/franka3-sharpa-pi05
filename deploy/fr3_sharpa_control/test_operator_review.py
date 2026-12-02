"""Operator-facing choices must not require technical metadata or invent facts."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

from . import quality
from .operator_review import capture_context, choices, outcome, prepare, BUILTIN
from .dagger_metadata import validate_annotation, task_registry
from .recording import write_json


@pytest.fixture
def run(tmp_path):
    directory=tmp_path/'2026-12-01/14.00';directory.mkdir(parents=True)
    repo=tmp_path/'repo';repo.mkdir()
    write_json(directory/'run.json',{'settings':{'repository':str(repo),'dagger':True}})
    quality.begin(directory,archive_parent=tmp_path/'Dagger')
    bag=quality.payload(directory);bag.resolve().mkdir(parents=True)
    write_json(bag/'episode.json',{'task_result':'unknown'})
    write_json(directory/'recording.json',dict(status='COMPLETE',started_unix_ns=1,ended_unix_ns=2,intervention_ids=[1,2]))
    quality.finish(directory,outcome='FINISHED',reason='operator stop',returncode=0,recorder_closed=True)
    return tmp_path,directory,repo


def review(outcome='failure'):
    return dict(outcome=outcome,failure_code='F05_damage',segments=[
        dict(intervention_id=1,failure_code='F01_pick_offset'),
        dict(intervention_id=2,failure_code='F03_no_progress')])


def test_no_config_can_save_chinese_choices_without_fabricating_round_or_scene(run):
    root,directory,_=run;value=quality.read(directory)
    result=quality.rate(root,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=0,grade='A',review=review())
    assert result['annotation']['task_result']=='failure' and result['grade']=='A'
    assert result['annotation_status']=='NEEDS_TASK_SETUP'
    assert result['annotation']['dagger']['round'] is None
    assert result['annotation']['dagger']['scenario_tag'] is None
    assert result['review_outcome']=='failure'
    assert result['review_choices']['reasons'][0]['label']=='抓偏／没对准／空抓'
    saved=json.loads((quality.payload(directory)/'episode.json').read_text())
    assert saved['annotation_status']=='NEEDS_TASK_SETUP'
    assert len(saved['dagger']['segments'])==2
    assert quality.previous_unclassified(root) is None
    with pytest.raises(ValueError):validate_annotation(result['annotation'],[1,2])
    assert task_registry(BUILTIN) == set(BUILTIN['failure_codes'])
    with pytest.raises(ValueError):task_registry(BUILTIN, require_duration=True)


@pytest.mark.parametrize('change',[
    {'outcome':''}, {'failure_code':''}, {'segments':[]},
    {'segments':[{'intervention_id':1,'failure_code':'F99_typo'},{'intervention_id':2,'failure_code':'F99_other'}]},
])
def test_missing_or_unknown_choices_never_save(run,change):
    root,directory,_=run;value=quality.read(directory);data=review();data.update(change)
    with pytest.raises(ValueError):
        quality.rate(root,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=0,grade='A',review=data)
    assert quality.read(directory)['revision']==0


def test_success_ignores_hidden_failure_reason_and_preserves_version_history(run):
    root,directory,_=run;value=quality.read(directory)
    result=quality.rate(root,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=0,grade='A',review=review('success'))
    assert result['annotation']['end_reason']=='completed'
    assert result['annotation']['dagger']['end_failure_code'] is None
    with pytest.raises(ValueError,match='版本'):
        quality.rate(root,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=0,grade='A',review=review())
    again=quality.rate(root,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=1,grade='B',review=review())
    assert len(again['history'])==2 and again['annotation']['task_result']=='failure'


def test_no_intervention_and_missing_legacy_index_are_distinct(run):
    _,directory,_=run;value=quality.read(directory)
    data=dict(outcome='unfinished',failure_code=None,segments=[])
    known,_,_=prepare(directory,value,[],data)
    missing,_,complete=prepare(directory,value,None,data)
    assert known['dagger']['segments']==[]
    assert missing['dagger']['segments'] is None and not complete


@pytest.mark.parametrize('count',[0,1,3,4,5,12,100])
def test_actual_takeover_count_is_preserved_without_a_fixed_slot_limit(run,count):
    root,directory,_=run
    identifiers=list(range(1,count+1))
    write_json(directory/'recording.json',dict(status='COMPLETE',started_unix_ns=1,ended_unix_ns=2,intervention_ids=identifiers))
    value=quality.read(directory)
    data=dict(outcome='success',failure_code=None,segments=[
        dict(intervention_id=i,failure_code='F99_other') for i in identifiers])
    result=quality.rate(root,'2026-12-01/14.00',run_id=value['run_id'],expected_revision=0,grade='A',review=data)
    assert result['intervention_ids']==identifiers
    assert [row['intervention_id'] for row in result['annotation']['dagger']['segments']]==identifiers
    saved=json.loads((quality.payload(directory)/'episode.json').read_text())
    assert len(saved['dagger']['segments'])==count


def test_engineering_configuration_is_snapshotted_not_inferred_at_review(run):
    _,directory,repo=run
    card=dict(BUILTIN,task_card_ref='actual_task@2',max_duration_s=150)
    card_path=repo/'task.yaml';card_path.write_text(yaml.safe_dump(card))
    (repo/'.deployment').mkdir()
    write_json(repo/'.deployment/dagger_review.json',dict(round=3,scenario_tag='OOD',operator_id='op1',task_card_path='task.yaml'))
    config=capture_context(directory)
    value=quality.read(directory)
    assert value['review_context']['round'] is None  # original run remains unknown
    value['review_context']=config
    write_json(repo/'.deployment/dagger_review.json',{'round':99})
    annotation,_,complete=prepare(directory,value,[1,2],review())
    assert complete and annotation['dagger']['round']==3 and annotation['dagger']['scenario_tag']=='OOD'


@pytest.mark.parametrize('choice,result,end',[
    ('success','success','completed'),('failure','failure','abort_unrecoverable'),
    ('unfinished','unknown','operator_stop'),('safety','failure','abort_safety'),
    ('timeout','failure','timeout'),('invalid','unknown','invalid')])
def test_result_choices_map_to_consistent_machine_fields(run,choice,result,end):
    _,directory,_=run;annotation,_,_=prepare(directory,quality.read(directory),[1,2],review(choice))
    assert (annotation['task_result'],annotation['end_reason'])==(result,end)
    assert outcome(annotation)==choice


def test_real_ui_uses_selects_hides_failure_for_success_and_keeps_choices():
    from .ui import HTML
    node=shutil.which('node')
    if not node:pytest.skip('Node required for real UI handler test')
    code=HTML.split('function reviewSelect(',1)[1].split('function renderRecordingQuality(){',1)[0]
    script="""
const assert=require('node:assert/strict'),nodes=new Map();
function element(){return {value:'',disabled:false,hidden:false,dataset:{},children:[],
 replaceChildren(){this.children=[]},append(child){this.children.push(child)},
 querySelectorAll(){return this.children.map(x=>x.children[0])}}}
const $=id=>{if(!nodes.has(id))nodes.set(id,element());return nodes.get(id)};
const document={createElement:element};
"""+'function reviewSelect('+code+"""
const choices={outcomes:[{value:'success',label:'任务完成'},{value:'failure',label:'任务失败'}],
 reasons:[{value:'F01_pick_offset',label:'抓偏／没对准／空抓'}]};
renderDaggerAnnotation({archive:{},intervention_ids:[1,2],review_choices:choices,note:''});
assert.equal($('annotationResult').value,'');
assert.equal($('annotationFailureLabel').hidden,true);
assert.equal($('annotationInterventions').children.length,2);
$('annotationResult').value='failure';reviewOutcomeChanged();
assert.equal($('annotationFailureLabel').hidden,false);
$('annotationFailure').value='F01_pick_offset';
for(const child of $('annotationInterventions').children)child.children[0].value='F01_pick_offset';
assert.equal(daggerAnnotationValue().segments[1].intervention_id,2);
$('annotationResult').value='success';reviewOutcomeChanged();
assert.equal(daggerAnnotationValue().failure_code,null);
renderDaggerAnnotation({archive:{},intervention_ids:[],review_choices:choices});
assert.equal($('annotationInterventions').children.length,0);
// Build the real controls for each actual count, then round-trip every value.
for(const count of [1,3,4,5,12,100]){
 const ids=Array.from({length:count},(_,i)=>i+1);
 renderDaggerAnnotation({archive:{},intervention_ids:ids,review_choices:choices});
 assert.equal($('annotationInterventions').children.length,count);
 assert.ok($('annotationHint').textContent.includes('共接管 '+count+' 次'));
 for(const child of $('annotationInterventions').children)child.children[0].value='F01_pick_offset';
 assert.deepEqual(daggerAnnotationValue().segments.map(x=>x.intervention_id),ids);
}
"""
    result=subprocess.run([node,'-e',script],text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    for technical in ('annotationRound','annotationTaskCard','annotationCardPath','annotationOperator','annotationEnd'):
        assert technical not in HTML
