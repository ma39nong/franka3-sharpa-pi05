"""Per-episode shadow outputs, independent of candidate admission and compact logs."""

from copy import deepcopy
import json
import queue
import threading

from .shutdown import stderr


class ShadowArchive:
    filename = "shadow_predictions.jsonl"
    schema = "sharpa.shadow_prediction.v1"

    def __init__(self, directory, run_id):
        self.path = directory / self.filename
        self.run_id = run_id
        self.completions = []
        self.queue = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._write, name="dagger-shadow-archive", daemon=True)
        self.thread.start()

    def predict(self, infer, ticket, generation, context, key, epoch, model_version):
        """Runs on the prediction thread. Snapshot before the future becomes usable."""
        prediction = infer(ticket, generation, context, shadow=True)
        intervention_id, stage, prompt = key
        # Independent of writer success. Only the prediction worker appends.
        query = prediction["query"]
        self.completions.append((intervention_id, query["query_id"],
                                 query.get("inference_started_monotonic_ns"),
                                 prediction["completed_monotonic_ns"]))
        self.queue.put(
            {
                "schema": self.schema,
                "event": "shadow_prediction_completed",
                "run_id": self.run_id,
                "intervention_id": intervention_id,
                "stage": stage,
                "prompt": prompt,
                "generation": generation,
                "candidate_epoch": epoch,
                "model_version": model_version,
                "query_id": prediction["query"]["query_id"],
                "query": deepcopy(prediction["query"]),
                "captured_monotonic_ns": prediction["captured"],
                "completed_monotonic_ns": prediction["completed_monotonic_ns"],
                "observation_state": prediction["observation_state"].copy(),
                "actions": prediction["result"][1].copy(),
            }
        )
        return prediction

    def _write(self):
        # MCAP publishes its final episode directory only after the recorder closes.
        stream = None
        saved = failed = 0
        try:
            while (item := self.queue.get()) is not None:
                try:
                    item["actions"] = item["actions"].tolist()
                    line = json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    if stream is None:
                        stream = self.path.open("x", encoding="utf-8")
                    stream.write(line + "\n")
                    stream.flush()
                    saved += 1
                except Exception as error:
                    # Never propagate archive I/O errors to prediction or control.
                    failed += 1
                    stderr(f"Shadow archive failed query_id={item['query_id']}: {error}")
        finally:
            if stream is not None:
                try:
                    stream.close()
                except OSError as error:
                    stderr(f"Shadow archive close failed: {error}")
            stderr(f"Shadow archive {self.path}: saved={saved} failed={failed}")

    def close(self):
        """Only called after the prediction worker has finished submitting results."""
        self.queue.put(None)
        self.thread.join()
        try:
            from deploy.fr3_sharpa_control.recording import write_json
            write_json(self.path.with_name("shadow_completions.json"),
                       dict(run_id=self.run_id, completions=self.completions))
        except Exception as error:
            stderr(f"Shadow completion statistics unavailable: {error}")
