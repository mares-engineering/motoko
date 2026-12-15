"""Reuse the existing approved Unix-route transport with cumulative reservations."""
from __future__ import annotations

import json
import pathlib
import time


class BudgetExceeded(RuntimeError):
    pass


def error_metadata(exc):
    """Code-owned categories only: never stringify an endpoint exception/body."""
    from motoko_core.model_io import ModelHTTPError
    import urllib.error
    result = {"category": "infrastructure-error"}
    if isinstance(exc, (ModelHTTPError, urllib.error.HTTPError)):
        status = exc.status if isinstance(exc, ModelHTTPError) else exc.code
        if isinstance(status, int) and 100 <= status <= 599:
            result["http_status"] = status
        result["category"] = "context-overflow" if getattr(exc, "context_overflow", False) else "http-error"
    elif isinstance(exc, TimeoutError):
        result["category"] = "timeout"
    elif isinstance(exc, BudgetExceeded):
        result["category"] = "evaluation-budget"
    else:
        category = getattr(exc, "evaluation_category", None)
        if category in {"response-byte-budget", "output-token-budget", "empty-visible-answer",
                        "invalid-structured-output", "evaluation-unavailable", "timeout"}:
            result["category"] = category
    return result


class Reader:
    def __init__(self, *, catalog, route, coordination_dir, calls, input_tokens, output_tokens,
                 seconds, timeout=90, max_output=768, seed=731):
        # Explicit catalog only. No discovery of config/profile/production prompts.
        from experiments.personal_transport import LocalModel
        self.model = LocalModel(catalog=catalog, route=route, timeout=timeout, max_tokens=max_output,
            reasoning="off", lease_directory=coordination_dir, seed=seed, operator_gpu_ready=True)
        self.max_calls, self.max_input, self.max_output = calls, input_tokens, output_tokens
        self.deadline = time.monotonic()+seconds
        self.reserved_input = self.reserved_output = 0
        self.used_calls = 0
        self.records = []

    def metadata(self):
        result = self.model.metadata()
        from motoko_core.model_io import chat_completion_payload, request_policy_metadata
        # Metadata inspection must never activate a socket or probe /props
        # outside the shared lease. The actual request negotiates capabilities.
        route = dict(self.model.route)
        route["request_policy"] = {k: v for k, v in route.get("request_policy", {}).items()
                                   if k != "expert_profiles"}
        payload = chat_completion_payload(route, [], temperature=.1, stream=False,
            reasoning_preset=self.model.reasoning, max_tokens=self.model.max_tokens, sampling_preset="deterministic")
        result["effective_request_settings"] = {k: payload[k] for k in (
            "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty",
            "frequency_penalty", "max_tokens", "reasoning_effort") if k in payload}
        result["request_policy"] = request_policy_metadata(self.model.route, payload,
            sampling_preset="deterministic", reasoning_preset=self.model.reasoning)
        result.update(endpoint_class="operator-approved-local-unix", quantization=self.model.raw.get("quantization"),
                      evaluator_concurrency=1, response_cache="disabled", server_cache="uncontrolled; never reset or inspected")
        return result

    def __call__(self, frame):
        generation = {}
        if frame.get("purpose") in {"working-state", "dossier", "shared-formation"}:
            temperature = frame.get("temperature", .1)
            reasoning = frame.get("reasoning_preset", "off")
            if temperature not in (.1, .2) or reasoning not in {"off", "low"}:
                raise ValueError("unsupported evaluation helper settings")
            generation = {"temperature": temperature, "reasoning": reasoning}
        remaining = self.deadline-time.monotonic()
        cap = min(frame.get("max_tokens") or self.model.max_tokens, self.model.max_tokens)
        # UTF-8 bytes + generous message overhead is a conservative reservation,
        # not a tokenizer count. Actual server usage is recorded separately.
        upper = sum(len(str(m["content"]).encode())+128 for m in frame["messages"])
        if (self.used_calls >= self.max_calls or self.reserved_input+upper > self.max_input or
                self.reserved_output+cap > self.max_output or remaining <= 0):
            raise BudgetExceeded("cumulative evaluation model budget exhausted")
        self.used_calls += 1
        self.reserved_input += upper
        self.reserved_output += cap
        previous_timeout, previous_cap = self.model.timeout, self.model.max_tokens
        self.model.timeout, self.model.max_tokens = min(previous_timeout, remaining), cap
        started = time.monotonic()
        before = len(self.model.calls)
        record = {"purpose": frame.get("purpose", "reader"), "input_token_reservation": upper,
                  "output_token_reservation": cap, "reservation_method": "utf8 bytes plus message overhead"}
        try:
            with self.model.lease():
                return self.model(messages=frame["messages"], json_schema=frame.get("json_schema"), **generation)
        except Exception as exc:
            record["error"] = type(exc).__name__
            record["error_metadata"] = error_metadata(exc)
            raise
        finally:
            record.update(latency_seconds=time.monotonic()-started,
                          transport=self.model.calls[before:])
            self.records.append(record)
            self.model.timeout, self.model.max_tokens = previous_timeout, previous_cap
