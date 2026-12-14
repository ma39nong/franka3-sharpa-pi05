"""Continuous, single-flight observation/prediction during a human intervention."""

from concurrent.futures import Future
from threading import Event
from threading import Lock


class ShadowStream:
    """Archive every result, but only offer the newest one to the virtual trajectory.

    The producer runs on the existing single prediction worker. Neither candidate
    IPC nor the virtual playback clock participates in its successful path.
    """

    def __init__(self, key, generation, epoch, worker):
        self.identity = (key, generation, epoch, worker)
        self._stop = Event()
        self._lock = Lock()
        self._latest = None
        self._requested = None

    def take(self):
        """Give the coordinator a completed result or the next in-flight one."""
        with self._lock:
            if self._latest is not None:
                result, self._latest = self._latest, None
                return result
            if self._requested is None:
                self._requested = Future()
            return self._requested

    def stop(self):
        # Never wait on the coordinator. An in-flight call still reaches the archive.
        self._stop.set()

    def run(self, archive, predict, ticket, model_version):
        key, generation, epoch, _ = self.identity
        try:
            while not self._stop.is_set():
                try:
                    prediction = archive.predict(predict, ticket, generation, None, key, epoch, model_version)
                    error = None
                except Exception as exc:
                    error = exc
                with self._lock:
                    result, self._requested = self._requested, None
                    if result is None:
                        result = self._latest = Future()
                    if error is None:
                        result.set_result(prediction)
                    else:
                        result.set_exception(error)
                if error is not None:
                    # Same retry interval as CandidatePlan.fail; interruptible on handoff.
                    self._stop.wait(1.0)
        finally:
            with self._lock:
                if self._requested is not None:
                    self._requested.cancel()
