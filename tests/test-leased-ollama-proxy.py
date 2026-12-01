#!/usr/bin/env python3
"""Exercise the dedicated proxy over HTTP without loading CUDA."""

from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading
import unittest


PROXY = Path(__file__).resolve().parents[1] / 'scripts' / 'leased-ollama-proxy.py'
spec = importlib.util.spec_from_file_location('leased_ollama_proxy', PROXY)
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


class Backend(BaseHTTPRequestHandler):
    def do_GET(self):
        data = json.dumps({'models': self.server.models}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.server.events.append(('relay', self.path))
        self.rfile.read(int(self.headers['Content-Length']))
        self.server.models = [{'name': 'fixture:latest', 'size_vram': 1}]
        self.send_response(200)
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        self.wfile.write(b'2\r\nok\r\n')
        self.wfile.flush()
        # A cold request must open the lease while its response is streaming.
        if self.server.ready.wait(3):
            self.wfile.write(b'3\r\nend\r\n0\r\n\r\n')

    def log_message(self, *_):
        pass


class FixtureLease:
    wait_seconds = 1800

    def __init__(self, backend):
        self.backend = backend
        self.state = 'idle'
        self.refused = False

    def call(self, action, **fields):
        self.backend.events.append((action, fields))
        if action == 'prepare':
            if self.refused:
                raise proxy.LeaseUnavailable('fixture lease is blocked')
            self.state = 'pending'
        if action == 'ready':
            self.state = 'active'
            self.backend.ready.set()
        return {'state': self.state}


@contextmanager
def running(handler):
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as service:
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        try:
            yield service
        finally:
            service.shutdown()
            thread.join()


def send(service, method, path):
    connection = http.client.HTTPConnection(*service.server_address, timeout=5)
    try:
        kwargs = {'body': json.dumps({'model': 'fixture'})} if method == 'POST' else {}
        connection.request(method, path, **kwargs)
        with connection.getresponse() as response:
            return response.status, response.read()
    finally:
        connection.close()


class ProxyTests(unittest.TestCase):
    @contextmanager
    def setup_proxy(self):
        with running(Backend) as backend, running(proxy.Proxy) as front:
            backend.events, backend.models = [], []
            backend.ready = threading.Event()
            front.gate = proxy.Gate(FixtureLease(backend), backend.server_address, 1234)
            yield backend, front

    def test_cold_load_queues_and_registers_actual_backend_before_stream_finishes(self):
        with self.setup_proxy() as (backend, front):
            self.assertEqual(send(front, 'POST', '/api/chat'), (200, b'okend'))
            self.assertEqual(backend.events, [('heartbeat', {}), ('prepare', {'wait_seconds': 1800}),
                                             ('relay', '/api/chat'), ('ready', {'workload_pid': 1234})])
            self.assertEqual(front.gate.lease.state, 'active')
            backend.events.clear()
            self.assertEqual(send(front, 'POST', '/api/chat'), (200, b'okend'))
            self.assertEqual(backend.events, [('heartbeat', {}), ('ready', {'workload_pid': 1234}),
                                             ('relay', '/api/chat')])

    def test_refused_prepare_never_reaches_backend_and_metadata_stays_available(self):
        with self.setup_proxy() as (backend, front):
            front.gate.lease.refused = True
            self.assertEqual(send(front, 'POST', '/api/chat')[0], 503)
            self.assertEqual(send(front, 'GET', '/api/ps'), (200, b'{"models": []}'))
            self.assertEqual(backend.events, [('heartbeat', {}), ('prepare', {'wait_seconds': 1800})])

    def test_startup_pending_grant_is_reserved_for_the_supervisor(self):
        with self.setup_proxy() as (backend, front):
            front.gate.lease.state = 'pending'
            self.assertEqual(send(front, 'POST', '/api/chat')[0], 503)
            self.assertEqual(backend.events, [('heartbeat', {})])


if __name__ == '__main__':
    unittest.main()
