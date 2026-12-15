"""Workload capability negotiation over a real private Unix socket."""
import http.server
import json
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motoko_core import expert_profiles as profiles, model_io


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.requests.append((self.command, self.path, dict(self.headers)))
        assert self.path == '/props'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(self.server.props).encode())

    def log_message(self, *args):
        pass


class Clients(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.socket = str(Path(self.temp.name) / 'model.sock')
        self.server = Server(self.socket, Handler)
        self.server.requests = []
        self.server.props = {}
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.route = {'model': 'test', 'endpoint': 'unix://' + self.socket,
                      'request_policy': {'expert_profiles': {'protocol_version': 1}}}

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.temp.cleanup()

    def payload(self, **kwargs):
        return model_io.chat_completion_payload(self.route, [{'role': 'user', 'content': 'test'}],
                                                temperature=.7, stream=False, **kwargs)

    def test_new_catalog_old_server_omits_workload_and_new_server_attaches_it(self):
        self.assertNotIn('expert_workload', self.payload(workload_profile='legacy'))
        self.server.props = {'strata_expert_profiles': {'protocol_version': 1}}
        self.assertEqual(self.payload(workload_profile='general-v1')['expert_workload'],
                         {'app': 'motoko', 'profile': 'general-v1'})
        self.assertEqual(self.payload(workload_profile='legacy')['expert_workload']['profile'], 'legacy')
        self.assertEqual(self.payload()['expert_workload']['profile'], 'default')
        self.assertTrue(all(x[0:2] == ('GET', '/props') for x in self.server.requests))
        self.assertTrue(all('Authorization' not in x[2] for x in self.server.requests))

    def test_old_catalog_never_probes_or_labels(self):
        self.route['request_policy'] = {}
        self.assertNotIn('expert_workload', self.payload())
        self.assertEqual(self.server.requests, [])

    def test_per_request_scope_restores_and_threads_do_not_share_profile(self):
        barrier = threading.Barrier(2)
        seen = []
        def run(profile):
            with profiles.profile_scope(profile):
                barrier.wait(timeout=3)
                seen.append(profiles.active_profile())
        threads = [threading.Thread(target=run, args=(p,)) for p in ('legacy', 'general-v1')]
        for thread in threads: thread.start()
        for thread in threads: thread.join(5)
        self.assertCountEqual(seen, ['legacy', 'general-v1'])
        self.assertEqual(profiles.active_profile(), 'default')
        with self.assertRaises(RuntimeError):
            with profiles.profile_scope('legacy'):
                raise RuntimeError('synthetic')
        self.assertEqual(profiles.active_profile(), 'default')

    def test_invalid_profile_capability_and_hosted_route_refused_before_transport(self):
        for profile in ('../legacy', 'general', '/private/path'):
            with self.assertRaises(ValueError): self.payload(workload_profile=profile)
        self.route['request_policy']['expert_profiles'] = {'protocol_version': True}
        with self.assertRaises(ValueError): self.payload()
        self.route['request_policy']['expert_profiles'] = {'protocol_version': 1}
        self.route['endpoint'] = 'https://example.invalid'
        with self.assertRaises(ValueError): self.payload()
        self.assertEqual(self.server.requests, [])

    def test_probe_cancellation_never_sends_generation(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(BaseException): self.payload(cancel_event=cancel)
        self.assertEqual(self.server.requests, [])


if __name__ == '__main__':
    unittest.main()
