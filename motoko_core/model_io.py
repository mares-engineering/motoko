"""Model transport and response helpers for Motoko."""

from __future__ import annotations

import contextlib
import errno
import http.client
import json
import math
import re
import select
import socket
import threading
import time
import urllib.parse
import urllib.request


class ModelRouteUnavailable(OSError):
    """A managed listener has failed and needs operator recovery."""

    def __init__(self):
        super().__init__("managed model route has failed; check /models and recover the route before retrying")


class ModelHTTPError(OSError):
    """Preserve safe response metadata across the model-call error boundary."""
    def __init__(self, status, body, suffix=""):
        super().__init__(f"model endpoint returned HTTP {status}{suffix}: {body}")
        self.status = int(status)
        lowered = body.lower()
        from .observability import strata_context_budget_summary
        self.context_overflow = self.status == 400 and (bool(strata_context_budget_summary(body)) or any(marker in lowered for marker in (
            "exceed_context_size", "exceeds the model context", "exceeds the available context",
            "exceeds context", "too large for the context")))


class UnixSocketHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, *, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


class RequestCancellation:
    """Own the socket interrupt; only the request worker closes buffered I/O.

    HTTPResponse.close() can wait on a reader's buffered-file lock. Socket
    shutdown unblocks that reader without acquiring the lock. Retain the socket
    even when HTTPConnection detaches it for a connection-close response.
    """

    def __init__(self, cancel_event):
        self.cancel_event = cancel_event
        self.requested = threading.Event()
        self.finished = threading.Event()
        self.lock = threading.Lock()
        self.sock = None
        self.watcher = threading.Thread(target=self._watch, name="model-cancellation", daemon=True)

    def cancelled(self):
        return self.requested.is_set() or (self.cancel_event is not None and self.cancel_event.is_set())

    def request_cancel(self):
        # The terminal owner only sets an event, never closes an I/O object.
        self.requested.set()

    def attach(self, sock):
        with self.lock:
            self.sock = sock
            if self.cancelled():
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
        self.check()

    def check(self):
        if self.cancelled():
            raise RuntimeError("__motoko_stopped__")

    def _watch(self):
        while not self.finished.wait(0.025):
            if self.cancelled():
                with self.lock:
                    if self.sock is not None:
                        with contextlib.suppress(OSError):
                            self.sock.shutdown(socket.SHUT_RDWR)
                return

    def __enter__(self):
        self.check()
        self.watcher.start()
        return self

    def __exit__(self, *args):
        self.finished.set()
        self.watcher.join()


class CancelableHTTPConnection(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        self.cancellation.attach(self.sock)


class CancelableHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        # Publish the raw socket before TLS can block waiting for the peer.
        http.client.HTTPConnection.connect(self)
        self.cancellation.attach(self.sock)
        self.sock = self._context.wrap_socket(self.sock, server_hostname=self.host, do_handshake_on_connect=False)
        self.cancellation.attach(self.sock)
        self.sock.do_handshake()


class CancelableUnixSocketHTTPConnection(UnixSocketHTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        _connect_socket(self.sock, self.socket_path, self.timeout, self.cancellation)


def _connect_socket(sock, address, timeout, cancellation):
    cancellation.attach(sock)
    sock.setblocking(False)
    error = sock.connect_ex(address)
    deadline = time.monotonic() + timeout
    while error in {errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EALREADY, errno.EINTR}:
        cancellation.check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("model connection timed out")
        _, writable, exceptional = select.select([], [sock], [sock], min(0.025, remaining))
        if writable or exceptional:
            error = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
    cancellation.check()
    if error:
        raise OSError(error, "model connection failed")
    sock.settimeout(timeout)


def _create_cancelable_connection(address, timeout, source_address=None, *, cancellation, **_kwargs):
    last_error = None
    for family, socktype, proto, _, target in socket.getaddrinfo(*address, type=socket.SOCK_STREAM):
        cancellation.check()
        sock = socket.socket(family, socktype, proto)
        try:
            if source_address:
                sock.bind(source_address)
            _connect_socket(sock, target, timeout, cancellation)
            return sock
        except BaseException as exc:
            sock.close()
            if not isinstance(exc, OSError):
                raise
            last_error = exc
    raise last_error or OSError("model endpoint resolved to no addresses")


def endpoint_is_unix(endpoint_text: str) -> bool:
    return str(endpoint_text).startswith("unix://")


def cancelable_route_connection(endpoint_text, *, timeout, cancel_event=None):
    """Construct the shared direct-route transport for chat and cache I/O."""
    parsed = urllib.parse.urlsplit(endpoint_text)
    unix = endpoint_is_unix(endpoint_text)
    if unix:
        socket_path = urllib.parse.unquote(parsed.path)
        if not socket_path:
            raise OSError("empty Unix socket model endpoint")
        conn = CancelableUnixSocketHTTPConnection(socket_path, timeout=timeout)
    else:
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise OSError("unsupported model endpoint")
        connection_type = CancelableHTTPSConnection if parsed.scheme == "https" else CancelableHTTPConnection
        conn = connection_type(parsed.hostname, parsed.port, timeout=timeout)
    cancellation = RequestCancellation(cancel_event)
    conn.cancellation = cancellation
    conn.request_cancel = cancellation.request_cancel
    if not unix:
        conn._create_connection = lambda *args, **kwargs: _create_cancelable_connection(
            *args, cancellation=cancellation, **kwargs
        )
    return conn, cancellation


def model_loading_response(status: int, body: str) -> bool:
    if status != 503:
        return False
    lowered = body.lower()
    return "loading model" in lowered or "model loading" in lowered


def transient_model_connection_error(exc: BaseException) -> bool:
    if isinstance(exc, ModelHTTPError):
        # Response text can echo user content. An HTTP rejection is not a
        # broken connection, even if its body contains transport-like wording.
        return False
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
        return True
    text = str(exc).lower()
    return (
        "connection reset by peer" in text
        or "remote end closed connection" in text
        or "broken pipe" in text
        or "connection aborted" in text
    )


def raise_if_cancelled(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("__motoko_stopped__")


def sleep_with_cancel(seconds: float, cancel_event) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        raise_if_cancelled(cancel_event)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.1, remaining))


def iter_cancelable_response_lines(resp, cancel_event):
    while True:
        raise_if_cancelled(cancel_event)
        raw = resp.readline()
        if not raw:
            return
        yield raw


def model_request_timeout(endpoint_text: str, timeout: float, socket_activation_min_timeout: float) -> float:
    if endpoint_is_unix(endpoint_text):
        return max(float(timeout), socket_activation_min_timeout)
    return timeout


def route_request_policy(route_info: dict) -> dict:
    policy = route_info.get("request_policy")
    return policy if isinstance(policy, dict) else {}


def policy_section(policy: dict, *keys: str) -> dict:
    for key in keys:
        value = policy.get(key)
        if isinstance(value, dict):
            return value
    return {}


def payload_path_set(payload: dict, path: str, value) -> None:
    parts = [part for part in str(path).split(".") if part]
    if not parts:
        return
    target = payload
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            child = {}
            target[part] = child
        target = child
    target[parts[-1]] = value


def payload_path_get(payload: dict, path: str):
    target = payload
    for part in [part for part in str(path).split(".") if part]:
        if not isinstance(target, dict) or part not in target:
            return None
        target = target[part]
    return target


SAFE_SAMPLING_FIELDS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repeat_penalty",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
}


def apply_sampling_preset(payload: dict, policy: dict, sampling_preset: str | None) -> str:
    preset_name = str(sampling_preset or "").strip()
    if not preset_name:
        return ""
    presets = policy_section(policy, "sampling_presets", "samplingPresets")
    preset = presets.get(preset_name)
    if not isinstance(preset, dict):
        return ""
    for key, value in preset.items():
        if key in SAFE_SAMPLING_FIELDS and isinstance(value, (int, float, bool, str)):
            payload[key] = value
    return preset_name


def apply_model_card_temperature(payload: dict, route_info: dict) -> None:
    """Apply Flash Next's mode-specific temperature on every request path.

    This is public model guidance, not a host/endpoint/quantization policy.
    Generic chat and deterministic-helper temperatures must not replace it.
    https://huggingface.co/Qwen/Qwen3.8-Flash-Next#api-usage
    """
    card = route_request_policy(route_info).get("model_card_sampling")
    if card is not None:
        if not isinstance(card, dict) or set(card) != {"thinking", "instruct"}:
            raise ValueError("invalid declared model-card sampling modes")
        for values in card.values():
            if (not isinstance(values, dict) or not values
                    or any(key not in SAFE_SAMPLING_FIELDS
                           or type(value) not in (int, float) or not math.isfinite(value)
                           for key, value in values.items())):
                raise ValueError("invalid declared model-card sampling fields")
        reasoning = policy_section(route_request_policy(route_info), "reasoning")
        enable = payload_path_get(payload, str(reasoning.get("per_request_enable_field")
            or reasoning.get("perRequestEnableField") or "chat_template_kwargs.enable_thinking"))
        effort = str(payload_path_get(payload, str(reasoning.get("per_request_effort_field")
            or reasoning.get("perRequestEffortField") or "reasoning_effort")) or "").lower()
        off = enable is False or (enable is None and effort in {"off", "none"})
        payload.update(card["instruct" if off else "thinking"])
        payload.pop("repeat_penalty", None)
        return
    model = str(route_info.get("model") or "").rsplit("/", 1)[-1].lower()
    if not re.fullmatch(
        r"qwen3[._-]?8[-_ ]flash[-_ ]next"
        r"(?:[-_. ](?:gsq|gguf|iq\d|q\d|ud[-_]q\d|ud[-_]iq\d|bf16|fp16|f16)(?:[-_. ].*)?)?",
        model,
    ):
        return
    reasoning = policy_section(route_request_policy(route_info), "reasoning")
    enable_field = str(reasoning.get("per_request_enable_field")
                       or reasoning.get("perRequestEnableField")
                       or "chat_template_kwargs.enable_thinking")
    effort_field = str(reasoning.get("per_request_effort_field")
                       or reasoning.get("perRequestEffortField") or "reasoning_effort")
    enabled = payload_path_get(payload, enable_field)
    effort = str(payload_path_get(payload, effort_field) or "").lower()
    off = enabled is False or (enabled is None and effort in {"off", "none"})
    # Low/medium/xhigh all use thinking. Only explicitly disabled thinking uses
    # the card's nonthinking temperature; unspecified mode defaults to thinking.
    payload["temperature"] = 0.7 if off else 1.0


def apply_structured_output(
    payload: dict,
    policy: dict,
    *,
    json_schema=None,
    grammar: str | None = None,
) -> dict:
    structured = policy_section(policy, "structured_output", "structuredOutput")
    if structured and not structured.get("supported"):
        return {"json_schema": False, "grammar": False}
    used = {"json_schema": False, "grammar": False}
    if json_schema is not None:
        field = str(structured.get("json_schema_field") or structured.get("jsonSchemaField") or "json_schema")
        payload[field] = json_schema
        used["json_schema"] = True
    if grammar:
        field = str(structured.get("grammar_field") or structured.get("grammarField") or "grammar")
        payload[field] = grammar
        used["grammar"] = True
    return used


def apply_reasoning_policy(
    payload: dict,
    policy: dict,
    *,
    reasoning_preset: str | None = None,
    thinking_budget_tokens: int | None = None,
    enable_thinking: bool | None = None,
) -> dict:
    reasoning = policy_section(policy, "reasoning")
    if not reasoning or not reasoning.get("supported"):
        return {}
    selected_name = str(reasoning_preset or reasoning.get("default_preset") or reasoning.get("defaultPreset") or "").strip()
    presets = reasoning.get("presets") if isinstance(reasoning.get("presets"), dict) else {}
    selected = presets.get(selected_name) if selected_name else {}
    if not isinstance(selected, dict):
        selected = {}
    effort_presets = reasoning.get("effort_presets")
    if not isinstance(effort_presets, dict):
        effort_presets = reasoning.get("effortPresets")
    if not isinstance(effort_presets, dict):
        effort_presets = {}
    reasoning_effort = selected.get("reasoning_effort")
    if reasoning_effort is None and selected_name:
        reasoning_effort = effort_presets.get(selected_name)
    if enable_thinking is None and isinstance(selected.get("enable_thinking"), bool):
        enable_thinking = selected.get("enable_thinking")
    if thinking_budget_tokens is None and selected.get("thinking_budget_tokens") is not None:
        try:
            thinking_budget_tokens = int(selected.get("thinking_budget_tokens"))
        except (TypeError, ValueError):
            thinking_budget_tokens = None
    enable_field = str(
        reasoning.get("per_request_enable_field")
        or reasoning.get("perRequestEnableField")
        or "chat_template_kwargs.enable_thinking"
    )
    budget_field = str(
        reasoning.get("per_request_budget_field")
        or reasoning.get("perRequestBudgetField")
        or "thinking_budget_tokens"
    )
    effort_field = str(
        reasoning.get("per_request_effort_field")
        or reasoning.get("perRequestEffortField")
        or "reasoning_effort"
    )
    if enable_thinking is not None:
        payload_path_set(payload, enable_field, bool(enable_thinking))
    if thinking_budget_tokens is not None and thinking_budget_tokens >= -1:
        payload_path_set(payload, budget_field, int(thinking_budget_tokens))
    if reasoning_effort is not None and enable_thinking is not False:
        payload_path_set(payload, effort_field, str(reasoning_effort))
    return {
        "reasoning_preset": selected_name,
        "enable_field": enable_field,
        "budget_field": budget_field,
        "effort_field": effort_field,
        "thinking_budget_tokens": payload_path_get(payload, budget_field),
        "enable_thinking": payload_path_get(payload, enable_field),
        "reasoning_effort": payload_path_get(payload, effort_field),
        "format": str(reasoning.get("format") or ""),
    }


def chat_completion_payload(
    route_info: dict,
    messages: list[dict],
    *,
    temperature: float,
    stream: bool,
    sampling_preset: str | None = None,
    json_schema=None,
    grammar: str | None = None,
    reasoning_preset: str | None = None,
    thinking_budget_tokens: int | None = None,
    enable_thinking: bool | None = None,
    max_tokens: int | None = None,
    workload_profile: str | None = None,
    cancel_event=None,
) -> dict:
    payload = {
        "model": route_info["model"],
        # Conversation records carry dates, provenance and attachment metadata.
        # Only API message fields belong on the wire. Temporal context is
        # rendered as ordinary prompt text; keep durable records untouched.
        "messages": [{key: value for key, value in row.items() if key in {
            "role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content",
        }} for row in messages],
        "temperature": temperature,
        "stream": stream,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max(1, int(max_tokens))
    policy = route_request_policy(route_info)
    if max_tokens is None and "max_output_tokens" in policy:
        allowance = policy["max_output_tokens"]
        if type(allowance) is not int or allowance <= 0:
            raise ValueError("invalid declared output allowance")
        payload["max_tokens"] = allowance
    apply_sampling_preset(payload, policy, sampling_preset)
    apply_structured_output(payload, policy, json_schema=json_schema, grammar=grammar)
    apply_reasoning_policy(
        payload,
        policy,
        reasoning_preset=reasoning_preset,
        thinking_budget_tokens=thinking_budget_tokens,
        enable_thinking=enable_thinking,
    )
    apply_model_card_temperature(payload, route_info)
    from .expert_profiles import attach
    attach(payload, route_info, workload_profile, cancel_event)
    return payload


def request_policy_metadata(
    route_info: dict,
    payload: dict,
    *,
    sampling_preset: str | None = None,
    json_schema=None,
    grammar: str | None = None,
    reasoning_preset: str | None = None,
) -> dict:
    policy = route_request_policy(route_info)
    reasoning = policy_section(policy, "reasoning")
    structured = policy_section(policy, "structured_output", "structuredOutput")
    json_schema_field = str(structured.get("json_schema_field") or structured.get("jsonSchemaField") or "json_schema")
    grammar_field = str(structured.get("grammar_field") or structured.get("grammarField") or "grammar")
    budget_field = str(
        reasoning.get("per_request_budget_field")
        or reasoning.get("perRequestBudgetField")
        or "thinking_budget_tokens"
    )
    enable_field = str(
        reasoning.get("per_request_enable_field")
        or reasoning.get("perRequestEnableField")
        or "chat_template_kwargs.enable_thinking"
    )
    effort_field = str(
        reasoning.get("per_request_effort_field")
        or reasoning.get("perRequestEffortField")
        or "reasoning_effort"
    )
    return {
        "sampling_preset": str(sampling_preset or ""),
        "structured_json_schema": json_schema_field in payload,
        "structured_grammar": grammar_field in payload,
        "reasoning_preset": str(reasoning_preset or ""),
        "reasoning_format": str(reasoning.get("format") or "") if isinstance(reasoning, dict) else "",
        "thinking_budget_tokens": payload_path_get(payload, budget_field),
        "enable_thinking": payload_path_get(payload, enable_field),
        "reasoning_effort": payload_path_get(payload, effort_field),
        "cache_measurement_supported": bool(
            policy_section(policy, "cache_measurement", "cacheMeasurement").get("supported")
        ),
    }


def model_request_failure_detail(prefix: str, exc: BaseException, hint: str = "") -> str:
    detail = f"{prefix}: {exc}"
    if hint:
        detail += "\n" + hint
    return detail


def parse_openai_stream_line_parts(raw: bytes) -> tuple[bool, str, str]:
    line = raw.decode("utf-8", errors="replace").strip()
    if not line or not line.startswith("data:"):
        return False, "", ""
    data = line[5:].strip()
    if data == "[DONE]":
        return True, "", ""
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return False, "", ""
    choices = event.get("choices") or []
    if not choices:
        return False, "", ""
    delta = choices[0].get("delta") or {}
    reasoning = (
        delta.get("reasoning_content")
        or delta.get("reasoning")
        or delta.get("reasoningContent")
        or ""
    )
    return False, delta.get("content") or "", reasoning


def parse_openai_stream_line(raw: bytes) -> tuple[bool, str]:
    done, content, _reasoning = parse_openai_stream_line_parts(raw)
    return done, content


def single_post_route(route_info: dict) -> bool:
    """The catalog, not a model name, decides whether requests may be replayed."""
    value = route_request_policy(route_info).get("single_attempt", False)
    if type(value) is not bool:
        raise ValueError("invalid declared single-attempt policy")
    return value


def route_socket_activation_timeout(route_info: dict, default: float) -> float:
    value = route_request_policy(route_info).get("socket_activation_min_timeout_seconds", default)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid declared socket activation timeout")
    return float(value)


@contextlib.contextmanager
def open_model_response(
    route_info: dict,
    payload: dict,
    *,
    timeout: float,
    unix_request_path: str,
    socket_activation_min_timeout: float,
    model_loading_retry_seconds: float,
    cancel_event=None,
    on_connection=None,
    on_response=None,
    check_route_available=None,
):
    single_post = single_post_route(route_info)
    endpoint_text = str(route_info["endpoint"])
    request_timeout = model_request_timeout(endpoint_text, timeout, socket_activation_min_timeout)
    data = json.dumps(payload).encode("utf-8")
    unix = endpoint_is_unix(endpoint_text)
    parsed = urllib.parse.urlsplit(endpoint_text)
    if unix:
        socket_path = urllib.parse.unquote(parsed.path)
        if not socket_path:
            raise OSError("empty Unix socket model endpoint")
        request_path = str(route_info.get("request_path") or unix_request_path)
    else:
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise OSError("unsupported model endpoint")
        request_path = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
    deadline = time.monotonic() + request_timeout
    loading_attempts = 0
    transient_attempts = 0
    while True:
        raise_if_cancelled(cancel_event)
        remaining = max(0.001, deadline - time.monotonic())
        conn, cancellation = cancelable_route_connection(endpoint_text, timeout=remaining, cancel_event=cancel_event)
        resp = None
        yielded = False
        try:
            with cancellation:
                if on_connection is not None:
                    on_connection(conn)
                conn.request("POST", request_path, body=data, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                cancellation.check()
                if on_response is not None:
                    on_response(resp)
                if resp.status >= 300:
                    body = resp.read(1200).decode("utf-8", errors="replace")
                    cancellation.check()
                    if unix and not single_post and model_loading_response(resp.status, body) and time.monotonic() < deadline:
                        loading_attempts += 1
                        sleep_with_cancel(min(model_loading_retry_seconds, max(0.001, deadline - time.monotonic())), cancel_event)
                        continue
                    suffix = f" after {loading_attempts} loading retries" if loading_attempts else ""
                    raise ModelHTTPError(resp.status, body, suffix)
                yielded = True
                yield resp
                cancellation.check()
            return
        except (OSError, http.client.HTTPException) as exc:
            cancellation.check()
            # Once yielded, replay would duplicate tokens and violate the
            # context-manager protocol. Only retry connection establishment.
            if unix and not single_post and not yielded and not isinstance(exc, ModelHTTPError) and check_route_available is not None:
                # A failed socket unit removes its listener. Reconnecting cannot
                # recover it, and may compound a backend's activation storm.
                check_route_available()
            if unix and not single_post and not yielded and transient_model_connection_error(exc) and time.monotonic() < deadline:
                transient_attempts += 1
                sleep_with_cancel(min(model_loading_retry_seconds, max(0.001, deadline - time.monotonic())), cancel_event)
                continue
            if transient_attempts:
                suffix = f" after {transient_attempts} transient {'retry' if transient_attempts == 1 else 'retries'}"
                if isinstance(exc, ModelHTTPError):
                    # Keep the final HTTP category after a successful reconnect.
                    exc.args = (f"{exc}{suffix}",)
                    raise
                raise OSError(f"{exc}{suffix}") from exc
            raise
        except BaseException:
            cancellation.check()
            raise
        finally:
            if on_response is not None:
                on_response(None)
            if on_connection is not None:
                on_connection(None)
            # The worker owns response close, after the watcher has joined.
            try:
                if resp is not None:
                    resp.close()
            finally:
                conn.close()


def route_json_request(
    route_info: dict,
    request_path: str,
    *,
    method: str = "POST",
    payload: dict | None = None,
    timeout: float,
    socket_activation_min_timeout: float,
    cancel_event=None,
) -> dict:
    """Call a declared non-chat route directly, without redirects or proxies.

    Cache operations share transport cancellation but never reserve a model
    inference call. The owning request's deadline token remains authoritative.
    """
    endpoint_text = str(route_info["endpoint"])
    request_timeout = model_request_timeout(endpoint_text, timeout, socket_activation_min_timeout)
    request_path = request_path if request_path.startswith("/") else "/" + request_path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Host": "localhost"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    conn, cancellation = cancelable_route_connection(endpoint_text, timeout=request_timeout, cancel_event=cancel_event)
    resp = None
    try:
        with cancellation:
            conn.request(method.upper(), request_path, body=data, headers=headers)
            resp = conn.getresponse()
            cancellation.check()
            body = resp.read(64000).decode("utf-8", errors="replace")
            cancellation.check()
            if resp.status >= 300:
                raise OSError(f"route endpoint returned HTTP {resp.status}: {body[:1200]}")
    except BaseException:
        cancellation.check()
        raise
    finally:
        try:
            if resp is not None:
                resp.close()
        finally:
            conn.close()
    if not body.strip():
        return {}
    try:
        value = json.loads(body)
    except json.JSONDecodeError:
        return {"text": body[:4000]}
    return value if isinstance(value, dict) else {"value": value}


def completion_metadata(event: dict) -> dict:
    """Only bounded counters and a fixed finish category, never model text."""
    if not isinstance(event, dict):
        return {}
    result = {}
    choices = event.get("choices") or []
    if choices and isinstance(choices[0], dict):
        finish = choices[0].get("finish_reason")
        if finish in ("stop", "length", "tool_calls", "function_call", "content_filter", "error"):
            result["finish_reason"] = finish
    usage = event.get("usage") or {}
    count = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if type(count) is int and 0 <= count <= 2**31:
        result["completion_tokens"] = count
    return result


def final_answer_or_error(text: str, reasoning_seen: bool, metadata: dict) -> str:
    if (not text.strip() and reasoning_seen
            and metadata.get("finish_reason") not in ("tool_calls", "function_call")):
        finish = metadata.get("finish_reason", "unknown")
        count = metadata.get("completion_tokens", "unknown")
        raise RuntimeError("Model produced reasoning but no final answer "
            f"(finish_reason={finish}, completion_tokens={count}). No automatic retry was made.")
    return text


def read_json_response(resp) -> str:
    event = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = event.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return final_answer_or_error(message.get("content") or "",
        bool(message.get("reasoning_content") or message.get("reasoning") or message.get("reasoningContent")),
        completion_metadata(event))
