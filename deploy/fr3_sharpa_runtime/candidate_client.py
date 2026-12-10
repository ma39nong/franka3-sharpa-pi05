"""Fail-open coordinator IPC for the software-only candidate worker."""
import time
import os
import signal

from .motion_worker import MotionWorker


class CandidateClient:
    def __init__(self, command, cwd, config, status_path):
        self.command, self.cwd, self.config = command, cwd, config
        self.status_path = status_path
        self.worker = None
        self.key = None
        self.epoch = 0
        self.retry_at = 0.
        self.last_status = dict(enabled=True, trajectory_phase='idle', valid=False)
        self.saved_at = 0.

    def save(self, error=None):
        from deploy.fr3_sharpa_control.recording import write_json
        now = time.monotonic()
        if error is not None:
            self.last_status = dict(enabled=True, valid=False, trajectory_phase='unavailable', error=str(error))
        if error is not None or now-self.saved_at >= 1:
            write_json(self.status_path, {**self.last_status, 'updated_monotonic_ns':time.monotonic_ns()})
            self.saved_at = now

    def request(self, operation, **fields):
        if self.worker is None:
            if time.monotonic() < self.retry_at:
                return None
            try:
                self.worker = MotionWorker(self.command, cwd=self.cwd, process_group=True)
                self.worker.request(dict(operation='configure', config=self.config), timeout=2)
            except Exception as error:
                self.failed(error)
                return None
        try:
            result = self.worker.request(dict(operation=operation, **fields), timeout=.3)
            self.epoch = result['epoch']
            if result.get('candidate_status'):
                self.last_status = dict(enabled=True, **result['candidate_status'])
            if operation == 'leave':
                self.saved_at = 0.
            self.save()
            return result
        except Exception as error:
            self.failed(error)
            return None

    def failed(self, error):
        worker, self.worker = self.worker, None
        self.key = None
        self.retry_at = time.monotonic()+1
        self.save(error)
        if worker is not None:
            # Candidate-only process: no device disable/cleanup contract here.
            if worker.process.poll() is None:
                try:
                    os.killpg(worker.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except AttributeError:  # Hardware-free injected process handles.
                    worker.process.terminate()
            try:
                worker.close()
            except Exception as cleanup_error:
                self.save(str(error)+'; candidate cleanup: '+str(cleanup_error))

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def interrupt(self):
        """Stop publishing immediately, without delaying actual device cleanup."""
        if self.worker is not None:
            try:
                os.killpg(self.worker.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
