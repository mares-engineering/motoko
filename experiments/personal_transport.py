"""Serial synthetic-only evaluator transport using the approved local catalog.

No route stopping, residency eviction, private source discovery, response-body
error logging, or hidden reasoning persistence. The shared residency lock is
coordination metadata, not a separate evaluation-only lock.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import pathlib
import re
import subprocess
import threading
import time

from motoko_core.model_io import chat_completion_payload, open_model_response
from motoko_core.model_routes import local_model_route_summary
from motoko_core.state import local_models_path, state_root


class EvaluationUnavailable(RuntimeError):
    def __init__(self, message, *, category="evaluation-unavailable"):
        super().__init__(message)
        self.evaluation_category = category


class LocalModel:
    def __init__(self, *, catalog=None, route=None, timeout=90, max_tokens=1000,
                 reasoning="off", lease_directory=None, seed=None, approved_resident_routes=None,
                 operator_gpu_ready=False):
        self.catalog = json.loads(pathlib.Path(catalog or local_models_path()).read_text())
        self.route_id = route or self.catalog["task_routes"]["chat"][0]
        self.raw = self.catalog["routes"][self.route_id]
        self.route = local_model_route_summary(self.route_id, self.raw, self.catalog)
        if not self.route["endpoint"].startswith("unix://"):
            raise EvaluationUnavailable("live evaluator currently requires a catalog-approved local Unix route")
        if self.route.get("kind") != "chat":
            raise EvaluationUnavailable("selected approved route is not a chat route")
        self.timeout, self.max_tokens, self.reasoning = timeout, max_tokens, reasoning
        self.seed = seed
        self.operator_gpu_ready = operator_gpu_ready
        self.approved_resident_routes = set(approved_resident_routes or [self.route_id])
        self.lease_directory = pathlib.Path(lease_directory or state_root() / "model-residency-locks")
        self.calls = []
        self.fd = None

    def metadata(self):
        return {"route": self.route_id, "model": self.route["model"],
                "context_tokens": self.route["context_tokens"],
                "model_sha256": self.raw.get("sha256") or self.route.get("download_hash"), "reasoning_preset": self.reasoning,
                "temperature": 0.1, "max_output_tokens": self.max_tokens,
                "request_timeout_seconds": self.timeout, "serial": True,
                "hidden_reasoning": "discarded", "persistent_client_slot_cache": "unused",
                "operator_gpu_ready": self.operator_gpu_ready,
                **({"sampling_seed": self.seed} if self.seed is not None else {})}

    @contextlib.contextmanager
    def lease(self):
        self.lease_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.lease_directory / "large-chat.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise EvaluationUnavailable("approved model residency is busy; evaluation did not interrupt it") from exc
            self.fd = fd
            self.check_idle()
            yield self
        finally:
            self.fd = None
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def check_idle(self):
        # Query only service state. Do not read process arguments or model slots,
        # which can include private prompts in some server versions.
        units = {r["backend_unit"]: key for key, r in self.catalog["routes"].items()
                 if isinstance(r, dict) and r.get("backend_unit")}
        if units:
            result = subprocess.run(["systemctl", "show", *units, "-p", "Id", "-p", "ActiveState"],
                                    capture_output=True, text=True, timeout=10)
            if result.returncode:
                raise EvaluationUnavailable("cannot establish model service idle state")
            active = []
            for block in result.stdout.strip().split("\n\n"):
                fields = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
                if fields.get("ActiveState") in {"active", "activating"}:
                    active.append(units.get(fields.get("Id")))
            if any(key not in self.approved_resident_routes for key in active):
                raise EvaluationUnavailable("another approved model backend is resident; evaluation will not evict it")
            for route_id in active:
                # Some approved runtimes declare no metrics endpoint. Only an
                # explicit operator-ready session may use the production shared
                # lease alone; absent/failed metrics never imply idleness.
                raw = self.catalog["routes"][route_id]
                if self.operator_gpu_ready and raw.get("cache", {}).get("metrics") is False:
                    if self.fd is None:
                        raise EvaluationUnavailable("unmetered evaluation requires the shared residency lease")
                    continue
                result = subprocess.run(["motoko-model", "metrics", route_id],
                                        capture_output=True, text=True, timeout=10)
                if result.returncode:
                    raise EvaluationUnavailable("cannot establish approved model request idle state")
                metrics = []
                for line in result.stdout.splitlines():
                    if line.startswith("#"):
                        continue
                    if re.search(r"requests_processing|requests_deferred", line):
                        try:
                            metrics.append(float(line.rsplit(" ", 1)[-1]))
                        except ValueError:
                            pass
                if not metrics or any(value > 0 for value in metrics):
                    raise EvaluationUnavailable("approved model has active/unknown requests; evaluation did not interrupt it")

    def __call__(self, *, messages, json_schema, budget=None, temperature=0.1, reasoning=None):
        if self.fd is None:
            raise EvaluationUnavailable("synthetic model calls require the shared residency lease")
        self.check_idle()
        if budget is not None:
            budget.check()
        cancelled = threading.Event()
        started = time.monotonic()
        timeout = self.timeout
        if budget is not None and hasattr(budget, "remaining_seconds"):
            timeout = min(timeout, budget.remaining_seconds())
        timer = threading.Timer(timeout, cancelled.set)
        external = getattr(budget, "cancel_event", None)
        class CombinedCancellation:
            def is_set(self):
                return cancelled.is_set() or (external is not None and external.is_set())
        output_limit = min(self.max_tokens, getattr(budget, "model_max_tokens", self.max_tokens))
        reasoning = self.reasoning if reasoning is None else reasoning
        record = {"prompt_tokens_estimate": sum((len(m["content"]) + 3) // 4 + 8 for m in messages),
                  "max_output_tokens": output_limit, "temperature": temperature,
                  "reasoning_preset": reasoning}
        timer.start()
        try:
            payload = chat_completion_payload(self.route, messages, temperature=temperature, stream=False,
                                              json_schema=json_schema, reasoning_preset=reasoning,
                                              max_tokens=output_limit, sampling_preset="deterministic",
                                              cancel_event=CombinedCancellation())
            if self.seed is not None:
                payload["seed"] = self.seed
            with open_model_response(self.route, payload, timeout=timeout,
                                     unix_request_path="/v1/chat/completions",
                                     socket_activation_min_timeout=0, model_loading_retry_seconds=0.2,
                                     cancel_event=CombinedCancellation()) as response:
                raw = response.read(512000)
                if len(raw) >= 512000:
                    raise EvaluationUnavailable("model response exceeded evaluator byte budget", category="response-byte-budget")
                event = json.loads(raw)
            # Never save event or reasoning_content. The only persisted model
            # text is visible answer/action JSON over public synthetic fixtures.
            usage = event.get("usage", {})
            record.update({k: int(usage.get(k, 0)) for k in ("prompt_tokens", "completion_tokens", "total_tokens")})
            choices = event.get("choices", [])
            choice = choices[0] if choices else {}
            record["finish_reason"] = choice.get("finish_reason", "")
            content = (choice.get("message") or {}).get("content") or ""
            if record["finish_reason"] == "length":
                raise EvaluationUnavailable("model exhausted its output budget before complete structured output", category="output-token-budget")
            if json_schema is None:
                if not isinstance(content, str) or not content.strip():
                    raise EvaluationUnavailable("model returned no visible answer", category="empty-visible-answer")
                return content
            try:
                value = json.loads(content)
            except (ValueError, TypeError) as exc:
                raise EvaluationUnavailable("model did not return valid structured visible content", category="invalid-structured-output") from exc
            if not isinstance(value, dict):
                raise EvaluationUnavailable("model returned a non-object structured response", category="invalid-structured-output")
            return value
        except Exception as exc:
            record["error_type"] = type(exc).__name__
            if cancelled.is_set():
                record["deadline_exceeded"] = True
                raise EvaluationUnavailable("evaluation request deadline exceeded", category="timeout") from exc
            raise
        finally:
            timer.cancel()
            record["latency_ms"] = round((time.monotonic() - started) * 1000, 3)
            self.calls.append(record)
