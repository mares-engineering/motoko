"""Portable route policies, actual request cleanup and private diagnostics."""
import contextlib
import http.client
import importlib.machinery
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from motoko_core import model_io, observability
loader = importlib.machinery.SourceFileLoader("motoko_policy_test", str(root / "motoko"))
spec = importlib.util.spec_from_loader(loader.name, loader)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
loader.exec_module(m)

def check_cold_start_transport():
    """Actual outer/core request path with fake connections; no waits or model."""
    from motoko_core import model_io as io

    class Response:
        def __init__(self, status=200): self.status, self.closed = status, False
        def read(self, *_): return b'model loading' if self.status == 503 else b'healthy'
        def close(self): self.closed = True

    class Cancellation(contextlib.AbstractContextManager):
        def __init__(self, event): self.event, self.finished = event, False
        def __enter__(self): self.check(); return self
        def __exit__(self, *_): self.finished = True
        def check(self): io.raise_if_cancelled(self.event)

    deepseek = {'model':'single-attempt-model',
                'endpoint':'unix:///synthetic/model.sock',
                'request_policy': {'single_attempt': True, 'socket_activation_min_timeout_seconds': 4560}}
    qwen = dict(deepseek, model='ordinary-model', request_policy={})

    def exercise(route, outcome='success', *, expected_posts=1, expected_timeout=4560,
                 expected_error=None, timeout=600, cancel_event=None, **options):
        posts, connections, responses, cancellations, timeouts = [], [], [], [], []
        connection_callbacks, response_callbacks = [], []

        class Connection:
            closed = False
            def request(self, method, path, **kwargs):
                assert method == 'POST'
                posts.append((path, kwargs['body']))
                if outcome == 'request_error' and len(posts) == 1:
                    raise BrokenPipeError('synthetic partial POST')
                if outcome == 'cancel_during': cancel_event.set()
            def getresponse(self):
                if outcome == 'disconnect' and len(posts) == 1:
                    raise http.client.RemoteDisconnected('Remote end closed connection without response')
                response = Response(503 if outcome == 'loading' and len(posts) == 1 else 200)
                responses.append(response)
                return response
            def close(self): self.closed = True

        def connect(_endpoint, *, timeout, cancel_event):
            timeouts.append(timeout)
            connection, cancellation = Connection(), Cancellation(cancel_event)
            connections.append(connection); cancellations.append(cancellation)
            return connection, cancellation

        error = None
        with patch.object(io, 'cancelable_route_connection', side_effect=connect), \
             patch.object(io, 'sleep_with_cancel') as sleep:
            try:
                with m.open_model_response(route, {'messages':[]}, timeout=timeout,
                        prepare_residency=False, cancel_event=cancel_event,
                        on_connection=connection_callbacks.append,
                        on_response=response_callbacks.append, **options):
                    if outcome == 'consumer_error':
                        raise http.client.RemoteDisconnected('synthetic response read failed')
            except (OSError, http.client.HTTPException, RuntimeError) as exc:
                error = exc
            assert sleep.call_count == max(0, expected_posts - 1)
        assert len(posts) == expected_posts, (route, outcome, len(posts))
        if posts: assert all(post == posts[0] for post in posts)
        if expected_error is None: assert error is None, error
        else: assert isinstance(error, expected_error), (outcome, error)
        if timeouts: assert expected_timeout - 1 < timeouts[0] <= expected_timeout
        assert all(connection.closed for connection in connections)
        assert all(response.closed for response in responses)
        assert all(cancellation.finished for cancellation in cancellations)
        if connections:
            assert connection_callbacks[-1] is None and response_callbacks[-1] is None
        return error

    exercise(deepseek)
    for model in ('another-model', 'renamed-model'):
        legacy = dict(deepseek, model=model)
        exercise(legacy)
        exercise(legacy, 'loading', expected_error=io.ModelHTTPError)
    exercise(deepseek, socket_activation_min_timeout=0, expected_timeout=600)
    exercise(deepseek, timeout=2, socket_activation_min_timeout=0, expected_timeout=2)
    exercise(deepseek, socket_activation_min_timeout=1200, expected_timeout=1200)
    exercise(deepseek, timeout=5000, expected_timeout=5000)
    exercise(dict(deepseek, endpoint='https://synthetic.invalid/v1/chat/completions'), expected_timeout=600)
    exercise(qwen, expected_timeout=900)
    for outcome, error_type in [('loading',io.ModelHTTPError),
                                ('disconnect',http.client.RemoteDisconnected),
                                ('request_error',BrokenPipeError)]:
        error = exercise(deepseek, outcome, expected_error=error_type)
        if outcome == 'loading': assert error.status == 503
        exercise(qwen, outcome, expected_posts=2, expected_timeout=900)
    for route, timeout in [(deepseek,4560),(qwen,900)]:
        exercise(route, 'consumer_error', expected_timeout=timeout,
                 expected_error=http.client.RemoteDisconnected)
    event = threading.Event(); event.set()
    error = exercise(deepseek, cancel_event=event, expected_posts=0, expected_error=RuntimeError)
    assert str(error) == '__motoko_stopped__'
    event = threading.Event()
    error = exercise(deepseek, 'cancel_during', cancel_event=event, expected_error=RuntimeError)
    assert str(error) == '__motoko_stopped__'
    # Keep the existing GoalBudget API and reservation; its deadline wins over
    # the single-attempt route activation floor, including an explicit custom minimum.
    budget = object.__new__(m.GoalBudget)
    with patch.object(m.GoalBudget, 'model_request') as reserve, \
         patch.object(m.GoalBudget, 'remaining_seconds', return_value=7), \
         patch.object(m.GoalBudget, 'is_set', return_value=False):
        exercise(deepseek, cancel_event=budget, expected_timeout=7)
        exercise(deepseek, cancel_event=budget, socket_activation_min_timeout=1200, expected_timeout=7)
        exercise(deepseek, cancel_event=budget, timeout=2, socket_activation_min_timeout=0, expected_timeout=2)
        assert reserve.call_count == 3
    print('single-attempt route cold deadline, single-POST errors, cleanup/cancellation/budget and default route retries passed')


class Policy(unittest.TestCase):
    def test_transport_contract(self):
        check_cold_start_transport()

    def payload(self, policy, **kwargs):
        return model_io.chat_completion_payload(
            {"model": "synthetic-model", "request_policy": policy},
            [{"role": "user", "content": "synthetic"}],
            temperature=.2, stream=False, **kwargs)

    def test_output_allowance_is_a_default_not_an_override(self):
        self.assertNotIn("max_tokens", self.payload({}))
        self.assertEqual(self.payload({"max_output_tokens": 256})["max_tokens"], 256)
        self.assertEqual(self.payload({"max_output_tokens": 256}, max_tokens=12)["max_tokens"], 12)
        for value in (True, 0, -1, "256"):
            with self.assertRaises(ValueError): self.payload({"max_output_tokens": value})

    def test_sampling_follows_declared_modes_without_model_name_matching(self):
        policy = {"model_card_sampling": {
            "thinking": {"temperature": 1.0, "top_p": .95, "repetition_penalty": 1.0},
            "instruct": {"temperature": .7, "top_p": .8}},
            "reasoning": {"supported": True,
                "per_request_enable_field": "custom.think",
                "per_request_effort_field": "custom.effort",
                "presets": {"off": {"enable_thinking": False}, "high": {"reasoning_effort": "high"}}}}
        for preset, temp, top_p in (("off", .7, .8), ("high", 1., .95)):
            payload = self.payload(policy, reasoning_preset=preset)
            self.assertEqual((payload["temperature"], payload["top_p"]), (temp, top_p))
        self.assertEqual(self.payload({})["temperature"], .2)

    def test_invalid_sampling_cannot_inject_non_sampling_fields(self):
        for value in ({}, {"thinking": {}},
                      {"thinking": {"messages": 1}, "instruct": {"temperature": 1}},
                      {"thinking": {"temperature": math.inf}, "instruct": {"temperature": 1}},
                      {"thinking": {"temperature": True}, "instruct": {"temperature": 1}}):
            with self.assertRaises(ValueError): self.payload({"model_card_sampling": value})

    def test_invalid_transport_policy_is_rejected(self):
        for value in (1, "true", None):
            with self.assertRaises(ValueError):
                model_io.single_post_route({"request_policy": {"single_attempt": value}})
        for value in (True, -1, "900", math.nan, math.inf):
            with self.assertRaises(ValueError):
                model_io.route_socket_activation_timeout(
                    {"request_policy": {"socket_activation_min_timeout_seconds": value}}, 900)

    def test_reasoning_only_json_and_stream_fail_without_text_leak(self):
        event = {"choices": [{"message": {"reasoning_content": "PRIVATE_CANARY"},
                              "delta": {"reasoning_content": "PRIVATE_CANARY"},
                              "finish_reason": "length"}], "usage": {"completion_tokens": 10}}
        for stream in (False, True):
            response = io.BytesIO((b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n")
                                  if stream else json.dumps(event).encode())
            with self.assertRaisesRegex(RuntimeError, "reasoning but no final answer") as error:
                if stream: m.read_streaming_response(response, echo=False)
                else: model_io.read_json_response(response)
            self.assertNotIn("PRIVATE_CANARY", str(error.exception))
            self.assertIn("completion_tokens=10", str(error.exception))
        self.assertEqual(model_io.final_answer_or_error("healthy", True, {}), "healthy")
        self.assertEqual(model_io.final_answer_or_error("", True, {"finish_reason": "tool_calls"}), "")

    def test_context_diagnostic_extracts_only_numbers(self):
        body = json.dumps({"error": {"message":
            "request exceeds the context window: prompt (100 tokens) + max tokens (20) exceeds the context (110); PRIVATE_CANARY"}})
        error = model_io.ModelHTTPError(400, body)
        self.assertTrue(error.context_overflow)
        summary = observability.concise_error(str(error))
        self.assertNotIn("PRIVATE_CANARY", summary)
        self.assertIn("100", summary)
        self.assertIn("110", summary)

    def test_managed_transport_never_invokes_local_residency_helpers(self):
        for transport in ("fixed-ssh-stdio-relay", "socket-activated-worker"):
            route = {"model": "synthetic", "endpoint": "unix:///synthetic.sock", "transport": transport}
            with patch.object(m, "run_local_model_helper", side_effect=AssertionError("local helper called")):
                self.assertEqual(m.local_model_status_text(route), "")
                self.assertEqual(m.local_model_verify_hint(route), "")
                self.assertEqual(m.prepare_route_residency_for_request(route), [])
                self.assertEqual(m.model_residency_lock_specs(route), [])


if __name__ == "__main__":
    unittest.main()
