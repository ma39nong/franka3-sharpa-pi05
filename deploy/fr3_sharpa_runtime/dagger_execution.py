"""Inference/stage coordinator for the opt-in persistent DAgger SDK owner."""
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid

from .dagger import fresh_prediction_budget_s, HUMAN_MODES
from .dagger_io import AuditWriter, rpc as dagger_rpc
from .motion_worker import MotionWorker
from .rtc_stream import RTCSettings, require_capabilities
from .runtime import SharpaRuntime
from .task_control import TaskControl, TaskLease, TaskServer
from .task_stages import stage
from .stage_handoff import (HandoffObservationExpired, handoff_prediction_budget,
                            handoff_retry_budget)
from .resume_handoff import prediction_snapshot
from .shadow_archive import ShadowArchive
from .shadow_stream import ShadowStream


def record_shadow_prediction(emit, candidate, *, generation, intervention_id, stage, prompt, prediction, epoch):
    """Log raw shadow prediction first, then install and record actual install outcome."""
    shadow_actions = prediction['result'][1].tolist()
    query = prediction['query']
    query_id = query.get('query_id')
    emit(event='shadow_prediction_completed', generation=generation,
         intervention_id=intervention_id, stage=stage, prompt=prompt,
         query_id=query_id,
         captured_monotonic_ns=prediction['captured'],
         completed_monotonic_ns=prediction['completed_monotonic_ns'],
         query=query,
         observation_state=prediction['observation_state'],
         actions=shadow_actions)
    response = candidate.request('install', actions=shadow_actions,
        receipt=prediction['receipt'], state=prediction['observation_state'],
        query=query, epoch=epoch)
    if response is not None and response.get('installed') is True:
        emit(event='shadow_prediction_installed', generation=generation,
             intervention_id=intervention_id, stage=stage, prompt=prompt,
             query_id=query_id, installed_monotonic_ns=time.monotonic_ns())
    else:
        reason = ((response or {}).get('reason')
                  or ('candidate worker IPC failed or timed out' if response is None else 'candidate install rejected'))
        emit(event='shadow_prediction_install_failed', generation=generation,
             intervention_id=intervention_id, stage=stage, prompt=prompt,
             query_id=query_id, reason=reason)
    return response


def execute_dagger(args):
    required=('SHARPA_RECORD_SOCKET','SHARPA_DAGGER_SOCKET','SHARPA_DAGGER_RUN_ID','SHARPA_DAGGER_DIRECTORY')
    if not all(os.environ.get(key) for key in required) or getattr(args,'sharpa_backend','sdk_direct') != 'sdk_direct':
        raise ValueError('DAgger需要控制台创建独立运行身份、录制器和SDK执行器')
    archive = ShadowArchive(Path(os.environ['SHARPA_DAGGER_DIRECTORY']), os.environ['SHARPA_DAGGER_RUN_ID'])
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dagger-prediction')
    try:
        return _execute_dagger(args, pool, archive)
    finally:
        # Hardware cleanup runs first. Drain even if the last future was never consumed.
        pool.shutdown(wait=True, cancel_futures=True)
        archive.close()


def _execute_dagger(args, pool, archive):
    from . import run
    from .shutdown import protect_disable_confirmation
    root = Path(__file__).resolve().parents[2]
    directory = Path(args.execution_trace_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    staged = args.task_mode != 'none'
    task = task_server = lease = worker = inputs = candidate = None
    future = None
    stream = None
    audit = AuditWriter(directory/'dagger-inference')
    failure = None
    accepted = 0
    def emit(**event):
        audit.put({'monotonic_ns':time.monotonic_ns(), **event})
    try:
        if staged:
            task = TaskControl(os.environ['SHARPA_TASK_RUN_ID'], args.initial_stage,
                               profile=args.task_mode, emit=emit)
            task.dagger_mode = True
            if args.broker_mode == 'serial':
                task.data['rtc_mode'] = 'serial'
            task_server = TaskServer(os.environ['SHARPA_TASK_SOCKET'], task)
            lease = TaskLease(task, lambda: os.kill(os.getpid(), signal.SIGINT))
            lease.start()
        setup = args.ros_overlay/'setup.bash'
        if not setup.is_file():
            raise FileNotFoundError(setup)
        env_prefix = (f'source {shlex.quote(str(setup))}; '
            f'export PYTHONPATH={shlex.quote(str(root))}:{shlex.quote(str(run.GELLO_REPO))}:'
            f'{shlex.quote(str(run.GELLO_REPO/"ros_ws/src/teleop_core"))}:"${{PYTHONPATH:-}}"; ')
        input_log = Path(os.environ.get('SHARPA_MERGED_LOG',str(directory/'dagger-inputs.log'))).open('ab', buffering=0)
        try:
            inputs = subprocess.Popen(['pixi','run','--locked','-e','ros2','bash','-lc', env_prefix+
                f'exec ros2 launch {shlex.quote(str(root/"deploy/fr3_sharpa_runtime/dagger_inputs.launch.py"))}'],
                cwd=run.ROS_PROJECT, stdout=input_log, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            input_log.close()
        worker = MotionWorker(['pixi','run','--locked','-e','ros2','bash','-lc',env_prefix+
            'exec python -m deploy.fr3_sharpa_runtime.sdk_direct_motion_ros --enable-hardware'],
            cwd=run.ROS_PROJECT, protocol_fd=True)
        worker.request({'operation':'ready'}, timeout=30)
        run._start_observation_worker(args.ros_overlay)
        if args.initialization == 'home':
            from .home_pose import home_target, load_home
            from .policy_prepare import HOME_TOLERANCE_RAD
            arms, metadata = load_home(args.home_poses, args.home_task, hand_path=args.hand_home)
            feedback = worker.request({'operation':'feedback'},timeout=6)
            report = worker.request(dict(operation='prepare', target=home_target(arms, feedback['state']).tolist(),
                speed_rad_s=args.prepare_speed_rad_s, tolerance_rad=HOME_TOLERANCE_RAD, home_recovery=True),timeout=180)
            emit(event='home_complete', report=report, home=metadata)
        from .startup_gate import wait_for_cameras
        wait_for_cameras()
        runtime = SharpaRuntime(args.policy_url, **{k:True for k in ('train_rtc','paper_rtc') if getattr(args,k,False)})
        metadata = runtime.inspect_metadata(require_rtc=args.broker_mode=='rtc')
        settings = RTCSettings(args.rtc_initial_delay_steps,args.rtc_delay_buffer_size,
                               args.rtc_prefix_attention_schedule,args.rtc_max_guidance_weight)
        delays = settings.history()
        trained = getattr(args,'train_rtc',False)
        if args.broker_mode == 'rtc' and not trained:
            if getattr(args, 'paper_rtc', False):
                from .rtc_stream import require_paper_capabilities
                require_paper_capabilities(metadata)
            else:
                require_capabilities(metadata)
        if trained:
            from .train_rtc_contract import require_train_capabilities
            require_train_capabilities(metadata)
            if getattr(args, 'train_paper_rtc', False):
                from .train_rtc_contract import require_train_paper_capabilities
                require_train_paper_capabilities(metadata)
            if not 1 <= settings.initial_delay_steps <= min(25, metadata['train_rtc']['max_delay']):
                raise ValueError('DAgger Train RTC delay exceeds trained contract')
        emit(event='model_identity', metadata=metadata)
        from deploy.fr3_sharpa_control.recording import write_json
        write_json(Path(os.environ['SHARPA_DAGGER_DIRECTORY'])/'dagger_manifest.json', dict(
            model=metadata, model_version=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest(),
            task_mode=args.task_mode, action_order=['left_arm_7','left_hand_22','right_arm_7','right_hand_22'],
            action_basis='absolute_software_dispatched_target',fps=30,
            dagger_hand_control=os.environ.get('SHARPA_DAGGER_HAND_CONTROL', 'absolute'),
            policy_control_hz=30,human_control_hz=100,
            shadow_predictions=dict(file=archive.filename, schema=archive.schema,
                                    shape=[50, 58], unit='rad', basis='absolute'),
            policy_candidate=dict(enabled=True,topic='/recording/policy_candidate',
                schema='sharpa.policy_candidate.v1',sample_rate_hz=30,unit='rad',basis='absolute',
                executed=False,semantics='software_target_before_hardware_output',
                shadow_use_rtc_prefix=False,records_action_chunk_on_new_prediction=True),
            policy_resume=dict(candidate_online_handoff=True,max_observation_age_ms=240,
                bridge_steps=[6,12],fallback='fresh_prediction_then_original_entry'),
            gello_config_sha256=hashlib.sha256((run.GELLO_REPO/'config/modes/gello.yaml').read_bytes()).hexdigest()))
        initial_owner = worker.request(dict(operation='dagger_start',broker_mode=args.broker_mode,
            execute_steps=args.execute_steps,speed_scale=args.execute_speed_scale,
            approach_speed_rad_s=args.prepare_speed_rad_s,online_task_handoff=staged,
            policy_candidate=True),timeout=20)
        from .candidate_client import CandidateClient
        candidate_config = dict(mode=args.broker_mode, execute_steps=args.execute_steps, speed_scale=args.execute_speed_scale,
                 approach_speed_rad_s=args.prepare_speed_rad_s, prediction_clip_rad=args.prediction_clip_rad,
                 model_version=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest(),
                 **initial_owner['candidate_config'])
        candidate = CandidateClient(['pixi','run','--locked','-e','ros2','bash','-lc',env_prefix+
            'exec python -m deploy.fr3_sharpa_runtime.candidate_worker'], run.ROS_PROJECT, candidate_config,
            Path(os.environ['SHARPA_DAGGER_DIRECTORY'])/'policy_candidate_status.json')
        if task:
            task.ready()
        else:
            worker.request({'operation':'dagger_request_policy','generation':initial_owner['dagger']['generation']},timeout=2)
        last_generation = None
        requested_task_version = None
        switch_boundary = switch_ticket = None
        resume_cache_attempt = None
        resume_refresh_identity, resume_refresh_count = None, 0
        def refresh_resume(authority, reason):
            nonlocal resume_refresh_identity, resume_refresh_count
            identity = (authority['generation'],authority.get('resume_token'))
            if identity != resume_refresh_identity:
                resume_refresh_identity, resume_refresh_count = identity, 0
            if resume_refresh_count:
                raise TimeoutError('DAgger restoration prediction repeatedly exceeded 240ms admission: '+reason)
            resume_refresh_count += 1
            emit(event='resume_prediction_refresh',reason=reason,generation=authority['generation'])
        def resume_request(snapshot, ticket, authority):
            return dict(operation='dagger_resume_candidate', snapshot=snapshot,
                generation=authority['generation'],resume_token=authority.get('resume_token'),
                stage=ticket['stage_id'] if ticket else None, prompt=ticket['prompt'] if ticket else args.prompt,
                task_epoch=ticket['stage_version'] if ticket else 0,
                prediction_clip_rad=args.prediction_clip_rad)
        def predict(ticket, generation, context, boundary=None, shadow=False):
            query_id = uuid.uuid4().hex
            prompt = ticket['prompt'] if ticket else args.prompt
            timeout = context['prefix_attention_horizon']/30 if context else 5.
            if boundary is not None:
                timeout = min(timeout, handoff_retry_budget(boundary, time.monotonic()))
            if shadow:
                # A timed-out read-only observation process must not poison all
                # later shadow retries (nor a subsequent explicit restoration).
                previous = run._observation_worker
                if previous is not None and previous.process.poll() is not None:
                    previous.close(); run._observation_worker = None
            observation = run.live_observation(args.ros_overlay,prompt,timeout_s=timeout)
            budget = (handoff_prediction_budget(boundary, observation['_captured_monotonic_ns']/1e9, time.monotonic())
                      if boundary is not None else timeout if context else fresh_prediction_budget_s(
                          observation['_captured_monotonic_ns'], time.monotonic_ns()))
            if budget <= 0:
                raise ValueError('DAgger observation expired before inference')
            infer = getattr(runtime, 'infer_task_chunk', runtime.infer_chunk)
            inference_started = time.monotonic_ns()
            result = infer(observation, rtc_context=context, response_timeout=budget)
            completed = time.monotonic_ns()
            return dict(result=result, receipt=runtime.last_receipt if context else None,
                        captured=observation['_captured_monotonic_ns'],ticket=ticket,
                        generation=generation, prompt=prompt,
                        completed_monotonic_ns=completed, observation_state=observation['observation/state'].tolist(),
                        query=dict(query_id=query_id,captured_monotonic_ns=observation['_captured_monotonic_ns'],
                            topic_stamp_ns=observation['_topic_stamp_ns'],
                            inference_started_monotonic_ns=inference_started,inference_completed_monotonic_ns=completed,
                            rtc_token=context.get('token') if context else None,
                            rtc_source_sha256=context.get('source_sha256') if context else None),
                        inference_timing=dict(getattr(runtime, 'last_timing', {})))
        candidate_status_at = 0.
        while True:
            if inputs.poll() is not None:
                raise RuntimeError('DAgger input-only launcher exited; see dagger-inputs.log')
            audit.check()
            if future is not None and future.ticket[2] is None:
                # A fresh prediction has a strict age budget. Read authority
                # without queuing a status request behind the 30 Hz dispatch.
                status = {'dagger': dagger_rpc(os.environ['SHARPA_DAGGER_SOCKET'],
                    os.environ['SHARPA_DAGGER_RUN_ID'], renew_contact=False)}
            else:
                status = worker.request({'operation':'dagger_status'},timeout=2)
            authority = status['dagger']
            generation, mode = authority['generation'], authority['mode']
            if task:
                with task.lock:
                    stage_state = task.data['execution_state']
            continuous = (mode in ('HOLD', 'HOLDING', *HUMAN_MODES)
                          and authority.get('intervention_id') is not None
                          and not authority.get('resume_preparing', False)
                          and not candidate_config.get('shadow_use_rtc_prefix', False))
            if stream is not None and not continuous:
                stream.stop()
                stream = None
            if task and stage_state == 'STOPPING':
                break
            if task and args.num_chunks and accepted >= args.num_chunks and mode in ('POLICY', 'RESUMING'):
                # Let the last prefix finish without accepting another chunk on
                # a simultaneous stage change or return from takeover.
                finished = (status.get('policy_done', False) if args.broker_mode == 'serial'
                            else status.get('consumed_since_install', 0) >= args.execute_steps)
                if finished or mode == 'RESUMING':
                    with task.lock:
                        if task.data['execution_state'] != 'STOPPING':
                            task.data['finish_requested'] = True
                            task.transition('STOPPING', 'configured chunk count reached')
                    break
                time.sleep(.01)
                continue
            if (task and args.broker_mode == 'serial' and mode == 'POLICY'
                    and stage_state in ('SWITCH_REQUESTED', 'SWITCHING')
                    and status.get('policy_done') is False):
                time.sleep(.01)
                continue
            if task:
                with task.lock:
                    task.data['dagger_suspended'] = mode not in ('POLICY','RESUMING','IDLE') or (authority.get('intervention_id') is not None and mode != 'POLICY')
                    task.dagger_suspended = task.data['dagger_suspended']
                    task.data['inference_status'] = 'dagger_'+mode.lower()
                    if generation != last_generation and mode in ('HOLDING','HOLD',*HUMAN_MODES):
                        switch_boundary = switch_ticket = None
                        task.data['stage_version'] += 1
                        if task.data['active_stage']:
                            task.data.update(requested_stage=task.data.get('manual_selected_stage') or task.data['active_stage'], pending_request_id=None)
                        if task.data['execution_state'] in ('SWITCH_REQUESTED','SWITCHING'):
                            task.transition('RUNNING','DAgger takeover cancels pending stage change')
                        requested_task_version = task.data['stage_version']
                        task.event('dagger_invalidated',generation=generation)
                    state = task.data['execution_state']
                    if state == 'STOPPING':
                        break
                    if state == 'SWITCH_REQUESTED' and not task.dagger_suspended:
                        task.transition('SWITCHING','DAgger stage boundary; fresh prediction required')
                        state = 'SWITCHING'
                    if state in ('RESUMING','SWITCHING') and not task.dagger_suspended and requested_task_version != task.data['stage_version']:
                        switch_boundary = switch_ticket = None
                        if state == 'SWITCHING' and mode == 'POLICY' and args.broker_mode == 'rtc':
                            response = worker.request(dict(operation='dagger_stage_switch', generation=generation,
                                task_epoch=task.data['stage_version'], request_id=task.data['pending_request_id'],
                                finish_chunk=args.task_mode == 'tomato-in-hand119'), timeout=2)
                            if response.get('rejected'):
                                continue
                            switch_boundary = response.get('boundary')
                            if switch_boundary:
                                delays = settings.history()
                                emit(event='online_switch_boundary', boundary=switch_boundary,
                                     stage_version=task.data['stage_version'])
                        if switch_boundary is None:
                            # First start and unfinished task entries retain their original admission.
                            response = worker.request({'operation':'dagger_request_policy','generation':generation},timeout=2)
                        if response.get('rejected'):
                            continue
                        requested_task_version = task.data['stage_version']
                        last_generation = generation
                        continue
                    if switch_ticket is not None and status.get('applied_token') == switch_boundary['token']:
                        with task.installation(switch_ticket) as admitted:
                            if admitted:
                                task.activate(switch_ticket, f'dagger-handoff:{generation}:{accepted}')
                                accepted += 1
                                emit(event='online_switch_applied', token=switch_boundary['token'],
                                     stage_version=switch_ticket['stage_version'])
                        switch_boundary = switch_ticket = None
            keep_candidate = authority.get('intervention_id') is not None and mode in ('RESUMING','HOLD','HOLDING',*HUMAN_MODES)
            shadow_ticket = None
            if keep_candidate:
                if task:
                    with task.lock:
                        stage_id = task.data.get('manual_selected_stage') or task.data['requested_stage']
                        shadow_ticket = dict(stage_id=stage_id, prompt=task.stage(stage_id).prompt)
                else:
                    shadow_ticket = dict(stage_id=None, prompt=args.prompt)
                key = (authority['intervention_id'], shadow_ticket['stage_id'], shadow_ticket['prompt'])
                if candidate.key != key and time.monotonic() >= candidate.retry_at:
                    # Stop issuing old-stage observations before the seed/enter IPC.
                    if stream is not None:
                        stream.stop()
                        stream = None
                    source = worker.request({'operation':'dagger_candidate_seed'},timeout=2)
                    seed = source['seed']
                    # A manually selected different Prompt must start from a
                    # fresh observation, not continue the previous stage curve.
                    if shadow_ticket['stage_id'] != authority.get('stage') or (candidate.key and candidate.key != key):
                        seed = {**seed, 'curve':None, 'serial':None, 'query':{}}
                    entered = candidate.request('enter', authority={**authority,
                        'stage':shadow_ticket['stage_id'], 'prompt':shadow_ticket['prompt']}, seed=seed)
                    if entered is not None:
                        candidate.key = key
                # Takeover inference has its own clock. Candidate tickets below
                # only pace virtual playback, never observation acquisition.
                if stream is not None and stream.identity != (key, generation, candidate.epoch, candidate.worker):
                    stream.stop()
                    stream = None
                if continuous and stream is None:
                    stream = ShadowStream(key, generation, candidate.epoch, candidate.worker)
                    pool.submit(stream.run, archive, predict, shadow_ticket, candidate_config['model_version'])
                if candidate.key is not None and time.monotonic() >= candidate_status_at:
                    candidate.request('status'); candidate_status_at=time.monotonic()+.5
            elif candidate.key is not None:
                candidate.request('leave'); candidate.key = None
            last_generation = generation
            if future is not None and future.done():
                if getattr(future, 'shadow', False):
                    pending_shadow, future = future, None
                    usable = (keep_candidate and candidate.key == pending_shadow.candidate_key
                              and candidate.worker is pending_shadow.candidate_worker
                              and candidate.epoch == pending_shadow.candidate_epoch)
                    try:
                        prediction = pending_shadow.result()
                        if usable:
                            record_shadow_prediction(
                                emit, candidate, generation=generation,
                                intervention_id=pending_shadow.candidate_key[0],
                                stage=pending_shadow.candidate_key[1],
                                prompt=pending_shadow.candidate_key[2],
                                prediction=prediction, epoch=pending_shadow.candidate_epoch)
                            if mode=='RESUMING':
                                # Promote this same completed query. A virtual RTC
                                # receipt is never passed to the physical timeline.
                                ticket = task.ticket() if task else None
                                matching = ticket is None or (ticket['stage_id'],ticket['prompt'])==pending_shadow.candidate_key[1:]
                                if matching:
                                    pending_shadow.ticket = (ticket,generation,None)
                                    pending_shadow.shadow = False
                                    pending_shadow.resume_source = prediction_snapshot(
                                        prediction['result'][1],prediction['query'],
                                        {**authority,'stage':shadow_ticket['stage_id'],'prompt':shadow_ticket['prompt']},
                                        candidate_config,context=pending_shadow.ticket_context,
                                        anchor=pending_shadow.candidate_anchor,epoch=pending_shadow.candidate_epoch)
                                    future = pending_shadow
                    except Exception as error:
                        if usable:
                            candidate.request('failure',reason=str(error),epoch=pending_shadow.candidate_epoch)
                    if future is None:
                        continue
                completed_future = future
                ticket, prediction_generation, context = future.ticket
                valid = prediction_generation == generation and mode in ('POLICY','RESUMING')
                if task:
                    valid = valid and task.valid(ticket)
                try:
                    result = future.result()
                except (HandoffObservationExpired, TimeoutError) as error:
                    if valid and switch_boundary is not None and switch_ticket is None:
                        handoff_retry_budget(switch_boundary, time.monotonic())
                        emit(event='online_switch_prediction_retry', reason=str(error),
                             token=switch_boundary['token'], deadline=switch_boundary['deadline'])
                        future = None
                        continue
                    if valid:
                        raise
                    result = None
                except BaseException:
                    if valid:
                        raise
                    result = None
                future = None
                if not valid:
                    emit(event='obsolete_prediction_discarded',generation=prediction_generation)
                    continue
                restoring = mode=='RESUMING' and authority.get('intervention_id') is not None
                if restoring:
                    resume_cache_attempt = (generation,authority.get('resume_token'))
                    try:
                        fresh_prediction_budget_s(result['captured'],time.monotonic_ns())
                    except ValueError as error:
                        refresh_resume(authority,str(error))
                        continue
                if switch_boundary is not None:
                    try:
                        handoff_prediction_budget(switch_boundary, result['captured']/1e9, time.monotonic())
                    except HandoffObservationExpired as error:
                        emit(event='online_switch_prediction_retry', reason=str(error),
                             token=switch_boundary['token'], deadline=switch_boundary['deadline'])
                        continue
                metadata, actions, _ = result['result']
                install_request_ns = time.monotonic_ns()
                emit(event='prediction_install_requested', generation=generation,
                     captured_monotonic_ns=result['captured'],
                     prediction_completed_monotonic_ns=result['completed_monotonic_ns'],
                     install_request_monotonic_ns=install_request_ns,
                     coordinator_wait_ms=(install_request_ns-result['completed_monotonic_ns'])/1e6,
                     inference_timing=result['inference_timing'])
                request = dict(operation='dagger_install',actions=actions.tolist(),generation=generation,
                    captured_monotonic_ns=result['captured'], receipt=result['receipt'],
                    install_request_monotonic_ns=install_request_ns,
                    prediction_clip_rad=args.prediction_clip_rad, prompt=result['prompt'],
                    stage=ticket['stage_id'] if ticket else None, query=result['query'])
                def install_result():
                    if restoring:
                        source = getattr(completed_future,'resume_source',None) or prediction_snapshot(
                            actions,result['query'],{**authority,'stage':request['stage'],'prompt':request['prompt']},candidate_config)
                        online = worker.request(resume_request(source,ticket,authority),timeout=2)
                        if not online.get('rejected'):
                            return online
                        request.update(receipt=None,resume_fallback=online.get('reason','online entry unavailable'))
                        # Reuse the already computed fresh prediction for the
                        # original entry rather than waiting for another query.
                    return worker.request(request,timeout=2)
                if switch_boundary is not None:
                    request.update(operation='dagger_stage_handoff', ticket={**switch_boundary,
                        'captured_monotonic_s':result['captured']/1e9})
                if task:
                    with task.installation(ticket) as admitted:
                        installed = install_result() if admitted else {'rejected':True}
                        if not installed.get('rejected') and switch_boundary is None:
                            task.activate(ticket, f'dagger:{generation}:{accepted}')
                else:
                    installed = install_result()
                if installed.get('refresh_prediction'):
                    refresh_resume(authority,installed.get('reason','restoration observation expired'))
                if installed.get('rejected') and switch_boundary is not None:
                    handoff_retry_budget(switch_boundary, time.monotonic())
                    emit(event='online_switch_prediction_retry', reason=installed.get('reason','handover rejected'),
                         token=switch_boundary['token'], deadline=switch_boundary['deadline'])
                if not installed.get('rejected'):
                    if switch_boundary is not None:
                        switch_ticket = ticket
                        emit(event='online_switch_armed', generation=generation, stage=request['stage'],
                             installation=installed, captured_monotonic_ns=result['captured'], actions=actions.tolist())
                        continue
                    accepted += 1
                    delays.append(installed['skipped'])
                    emit(event='prediction_installed',generation=generation,stage=request['stage'],
                         prompt=request['prompt'],receipt=result['receipt'],installation=installed,
                         captured_monotonic_ns=result['captured'],actions=actions.tolist())
                continue
            if mode in ('HOLD','HOLDING',*HUMAN_MODES) and keep_candidate and future is None and candidate.key is not None:
                response = candidate.request('predict',priority=authority.get('resume_preparing',False),settings=dict(
                    delay_steps=settings.initial_delay_steps if trained else max(delays),
                    schedule=settings.prefix_attention_schedule,weight=settings.max_guidance_weight,hard_prefix=trained))
                if response is not None and response.get('ticket') is not None:
                    ticket = response['ticket']
                    if stream is not None:
                        future = stream.take()
                    else:
                        future = pool.submit(archive.predict, predict, shadow_ticket, generation,
                                             ticket['context'], candidate.key, ticket['epoch'],
                                             candidate_config['model_version'])
                    future.ticket = (shadow_ticket,generation,ticket['context'])
                    future.shadow = True
                    future.candidate_key = candidate.key
                    future.candidate_worker = candidate.worker
                    future.candidate_epoch = ticket['epoch']
                    future.ticket_context = ticket['context']
                    future.candidate_anchor = ticket.get('anchor_monotonic_s')
            eligible = mode in ('RESUMING','POLICY')
            if task:
                eligible = eligible and task.data['execution_state'] in ('RESUMING','SWITCHING','RUNNING')
            if eligible and future is None:
                attempt = (generation,authority.get('resume_token'))
                if keep_candidate and mode=='RESUMING' and resume_cache_attempt != attempt:
                    resume_cache_attempt = attempt
                    response = candidate.request('resume_snapshot') if candidate.key else None
                    snapshot = (response or {}).get('snapshot')
                    if snapshot is not None:
                        ticket = task.ticket() if task else None
                        identity = (snapshot.get('stage'),snapshot.get('prompt'))
                        matching = identity == ((ticket['stage_id'],ticket['prompt']) if ticket else (None,args.prompt))
                        installed = {'rejected':True}
                        if matching:
                            if task:
                                with task.installation(ticket) as admitted:
                                    if admitted:
                                        installed = worker.request(resume_request(snapshot,ticket,authority),timeout=2)
                                        if not installed.get('rejected'):
                                            task.activate(ticket,f'dagger-resume:{generation}:{accepted}')
                            else:
                                installed = worker.request(resume_request(snapshot,ticket,authority),timeout=2)
                        if not installed.get('rejected'):
                            accepted += 1
                            delays.append(installed['skipped'])
                            emit(event='resume_cached_candidate_installed',generation=generation,installation=installed)
                            continue
                    emit(event='resume_candidate_refresh_requested',generation=generation,
                         reason=(response or {}).get('reason','cached entry unavailable or rejected'))
                due = mode == 'RESUMING' or (status.get('policy_done',False) if args.broker_mode=='serial'
                    else status['consumed_since_install'] >= args.execute_steps)
                if switch_boundary is not None:
                    handoff = status.get('handoff') or {}
                    due = switch_ticket is None and (
                        'finish_chunk_at' not in switch_boundary or handoff.get('tail_finished') is True)
                if due:
                    if args.num_chunks and accepted >= args.num_chunks and mode=='POLICY':
                        if task and task.data['execution_state']=='RUNNING':
                            task.transition('STOPPING','configured chunk count reached')
                        break
                    context = None
                    if args.broker_mode=='rtc' and mode=='POLICY' and switch_boundary is None:
                        response = worker.request(dict(operation='dagger_snapshot',generation=generation,
                            delay_steps=settings.initial_delay_steps if trained else max(delays),
                            schedule=settings.prefix_attention_schedule,weight=settings.max_guidance_weight,
                            hard_prefix=trained),timeout=2)
                        if response.get('rejected'):
                            continue
                        context = response['context']
                    ticket = task.ticket() if task else None
                    if switch_boundary is not None:
                        handoff_retry_budget(switch_boundary, time.monotonic())
                    future = pool.submit(predict,ticket,generation,context,
                                         dict(switch_boundary) if switch_boundary else None)
                    future.ticket = (ticket,generation,context)
            time.sleep(.01)
        return dict(status='COMPLETE',accepted_chunks=accepted,dagger_directory=str(directory/'dagger'))
    except BaseException as error:
        failure = str(error) or type(error).__name__
        if task:
            task.fault(error)
        raise
    finally:
        if stream is not None:
            stream.stop()
        with protect_disable_confirmation():
            if lease:
                lease.close()
            if candidate:
                try:
                    candidate.interrupt()
                except Exception as error:
                    print('Candidate publisher interrupt: '+str(error),file=sys.stderr)
            try:
                if worker:
                    worker.close()
            finally:
                if candidate:
                    try:
                        candidate.close()
                    except Exception as error:
                        print('Candidate publisher cleanup: '+str(error),file=sys.stderr)
                if inputs and inputs.poll() is None:
                    os.killpg(inputs.pid,signal.SIGINT)
                    try:
                        inputs.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(inputs.pid,signal.SIGTERM)  # Input-only process group.
                if task:
                    if task.data['execution_state'] == 'STOPPING' and failure is None:
                        task.transition('COMPLETED' if task.data.get('finish_requested') else 'STOPPED','DAgger execution ended; hardware session cleanup follows')
                    (directory/'task-final.json').write_text(json.dumps(task.snapshot(),ensure_ascii=False,indent=2))
                if task_server:
                    task_server.close()
                audit.close()
