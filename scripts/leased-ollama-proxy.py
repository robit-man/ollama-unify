#!/usr/bin/env python3
"""Put a dedicated Ollama server's public listener behind its shared GPU lease."""

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
from urllib.parse import urlsplit


LOG = logging.getLogger('leased-ollama')
MAX_BODY = 128 * 1024 * 1024
HOP_HEADERS = {'connection', 'keep-alive', 'proxy-connection', 'te', 'trailer',
               'transfer-encoding', 'upgrade', 'proxy-authenticate', 'proxy-authorization'}
READ_METHODS = {'GET', 'HEAD', 'OPTIONS'}
METADATA_PATHS = {'/api/show', '/api/tags', '/api/ps', '/api/version', '/v1/models'}


class LeaseUnavailable(RuntimeError):
    pass


class Lease:
    def __init__(self, control_socket, token, wait_seconds):
        self.control_socket = control_socket
        self.token = token
        self.wait_seconds = wait_seconds

    def call(self, action, **fields):
        try:
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(20 + fields.get('wait_seconds', 0))
                sock.connect(self.control_socket)
                request = {'action': action, 'token': self.token, **fields}
                sock.sendall(json.dumps(request).encode() + b'\n')
                with sock.makefile('rb') as reply:
                    result = json.loads(reply.readline(1024 * 1024))
        except (OSError, ValueError) as exc:
            raise LeaseUnavailable('GPU broker did not acknowledge the lease') from exc
        if not result.get('ok'):
            raise LeaseUnavailable(str(result.get('error') or 'GPU broker refused the lease'))
        return result['lease']


def model_name(body):
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    model = payload.get('model') if isinstance(payload, dict) else None
    return model if isinstance(model, str) else None


def canonical_model(tag):
    return tag.removesuffix(':latest')


class Gate:
    def __init__(self, lease, upstream, worker_pid):
        self.lease = lease
        self.upstream = upstream
        self.worker_pid = worker_pid
        self.lock = threading.Lock()
        self.rearm_pending = False

    def resident(self, model):
        if not model:
            return False
        conn = http.client.HTTPConnection(*self.upstream, timeout=3)
        try:
            conn.request('GET', '/api/ps')
            with conn.getresponse() as response:
                if response.status != 200:
                    return False
                return any(canonical_model(model) == canonical_model(row.get('name') or row.get('model') or '')
                           and row.get('size_vram', 0) > 0 for row in json.load(response)['models'])
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            return False
        finally:
            conn.close()

    def ready(self):
        self.lease.call('ready', workload_pid=self.worker_pid)
        self.rearm_pending = False

    def acknowledge_when_loaded(self, model, done):
        while not done.wait(0.5):
            if self.resident(model):
                try:
                    self.ready()
                    return
                except LeaseUnavailable:
                    LOG.warning('GPU readiness acknowledgement will be retried')

    def forward(self, model, relay):
        with self.lock:
            state = self.lease.call('heartbeat')['state']
            if state == 'pending' and self.rearm_pending:
                # A prepare acknowledgement can be lost after its grant was persisted.
                self.ready()
                state = 'active'
            if state not in ('active', 'idle'):
                raise LeaseUnavailable('GPU lease is finishing startup')
            if state == 'active' and self.resident(model):
                self.ready()
                return relay()
            self.rearm_pending = True
            options = {'wait_seconds': self.lease.wait_seconds} if state == 'idle' else {}
            if self.lease.call('prepare', **options)['state'] != 'pending':
                raise LeaseUnavailable('GPU broker did not grant a pending load')
            LOG.info('GPU lease granted for a cold request from state %s', state)
            done = threading.Event()
            worker = threading.Thread(target=self.acknowledge_when_loaded, args=(model, done), daemon=True)
            worker.start()
            try:
                return relay()
            finally:
                done.set()
                worker.join()
                if self.rearm_pending:
                    try:
                        self.ready()
                    except LeaseUnavailable:
                        LOG.warning('GPU readiness acknowledgement is pending reconciliation')


class Proxy(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def read_body(self):
        length = int(self.headers.get('Content-Length', 0))
        transfer = self.headers.get('Transfer-Encoding', '').lower()
        if length < 0 or length > MAX_BODY:
            raise ValueError('request body exceeds the proxy limit')
        if not transfer:
            return self.rfile.read(length)
        if transfer != 'chunked' or 'Content-Length' in self.headers:
            raise ValueError('invalid request body framing')
        body = bytearray()
        while True:
            raw = self.rfile.readline(1024).split(b';', 1)[0]
            size = int(raw, 16)
            if size < 0 or len(body) + size > MAX_BODY:
                raise ValueError('request body exceeds the proxy limit')
            if size == 0:
                for _ in range(64):
                    if self.rfile.readline(8192) == b'\r\n':
                        return bytes(body)
                raise ValueError('invalid request trailers')
            body.extend(self.rfile.read(size))
            if self.rfile.read(2) != b'\r\n':
                raise ValueError('invalid request chunk')

    def relay(self, body):
        omit = HOP_HEADERS | {field.strip().lower() for field in self.headers.get('Connection', '').split(',')}
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in omit | {'host', 'content-length', 'expect'}}
        conn = http.client.HTTPConnection(*self.server.gate.upstream, timeout=3600)
        try:
            conn.request(self.command, self.path, body=body, headers=headers)
            with conn.getresponse() as reply:
                self.send_response_only(reply.status, reply.reason)
                omit = HOP_HEADERS | {field.strip().lower() for field in reply.headers.get('Connection', '').split(',')}
                for key, value in reply.getheaders():
                    if key.lower() not in omit:
                        self.send_header(key, value)
                self.send_header('Connection', 'close')
                self.end_headers()
                self.response_started = True
                while chunk := reply.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
        finally:
            conn.close()

    def handle_request(self):
        self.close_connection = True
        self.response_started = False
        try:
            body = self.read_body()
            path = urlsplit(self.path).path
        except (ValueError, OSError):
            self.send_error(400, 'Invalid or oversized request')
            return
        try:
            if self.command in READ_METHODS or path in METADATA_PATHS:
                self.relay(body)
            else:
                self.server.gate.forward(model_name(body), lambda: self.relay(body))
        except LeaseUnavailable:
            if not self.response_started:
                self.send_error(503, 'GPU lease unavailable')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, http.client.HTTPException):
            if not self.response_started:
                self.send_error(502, 'Ollama backend is unavailable')

    do_GET = do_HEAD = do_POST = do_DELETE = do_PUT = do_PATCH = do_OPTIONS = handle_request

    def log_message(self, fmt, *args):
        return


def loopback(value):
    address = urlsplit(value if '://' in value else f'http://{value}')
    if address.hostname not in ('localhost', '127.0.0.1') or not address.port:
        raise argparse.ArgumentTypeError('expected a loopback HTTP host and port')
    return '127.0.0.1', address.port


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--listen', type=loopback, default=os.environ.get('OLLAMA_HOST', '127.0.0.1:11434'))
    parser.add_argument('--upstream', type=loopback, required=True)
    parser.add_argument('--control-socket', default='/run/ollama-unify/gpu-negotiator.sock')
    parser.add_argument('--wait', type=int, choices=range(3601), default=1800, metavar='SECONDS')
    args = parser.parse_args()
    token = os.environ.pop('OLLAMA_UNIFY_GPU_LEASE', '')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if not token or len(devices) != 1 or not devices[0].startswith('GPU-'):
        parser.error('start this proxy under a scoped single-GPU docker gpu run lease')
    if args.listen == args.upstream:
        parser.error('listen and backend ports must differ')
    env = {**os.environ, 'OLLAMA_HOST': f'{args.upstream[0]}:{args.upstream[1]}'}
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    with ThreadingHTTPServer(args.listen, Proxy) as server:
        backend = subprocess.Popen([str(args.binary), 'serve'], env=env)
        try:
            server.gate = Gate(Lease(args.control_socket, token, args.wait), args.upstream, backend.pid)
            server.timeout = 0.25
            while not stop.is_set() and backend.poll() is None:
                server.handle_request()
            return backend.returncode or 0
        finally:
            if backend.poll() is None:
                backend.terminate()
                try:
                    backend.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    backend.kill()
                    backend.wait()


if __name__ == '__main__':
    raise SystemExit(main())
