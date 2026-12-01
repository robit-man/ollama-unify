#!/usr/bin/env python3
"""CPU-only shared VRAM admission, accounting, lifecycle and HTTP regressions."""
import concurrent.futures
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

HELPER = sys.argv.pop(1)
FIXTURE_BIN = sys.argv.pop(1)


def load(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


with mock.patch.dict(os.environ, {'OLLAMA_UNIFY_CONFIG':'/nonexistent/shared-lease-fixture'}):
    m = load('shared_lease_broker', HELPER)
p = load('shared_lease_pool', Path(__file__).with_name('test-negotiator-pool.py'))
GPUS = ['GPU-large-0', 'GPU-large-1', 'GPU-large-2']


class SharedBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.usage, self.managed = {}, {}
        self.overhead = 0
        self.patch = mock.patch.multiple(m, SELECTED_GPUS=GPUS, BACKEND_TYPE='cuda',
            LEASE_STATE_PATH=root/'leases.json', MODEL_POLICY_PATH=root/'policy.json',
            CACHE_STATE_PATH=root/'cache.json', ANON_MAX_DRAIN=0.01, ANON_POLL=0.001)
        self.patch.start()
        self.mocks = [mock.patch.object(m, 'gpu_snapshot', side_effect=self.devices),
            mock.patch.object(m, 'foreign_gpu_usage', side_effect=lambda **_:dict(self.usage)),
            mock.patch.object(m, 'exclusive_cuda_contexts', side_effect=lambda:{**self.usage,**self.managed}),
            mock.patch.object(m, 'running_models', return_value=[]),
            mock.patch.object(m, 'host_memory_snapshot', return_value={}),
            mock.patch.object(m, 'require_gpu_health')]
        for patch in self.mocks:patch.start()
        self.broker = m.Broker()

    def tearDown(self):
        for patch in reversed(self.mocks):patch.stop()
        self.patch.stop()
        self.temp.cleanup()

    def devices(self):
        return [dict(uuid=gpu, total_mib=100,
            used_mib=self.overhead+sum(v for k,v in {**self.usage,**self.managed}.items() if k.endswith('@'+gpu)),
            free_mib=100-self.overhead-sum(v for k,v in {**self.usage,**self.managed}.items() if k.endswith('@'+gpu)))
            for gpu in GPUS]

    def test_process_identity_scan_ignores_an_unrelated_exiting_process(self):
        fields=['S','1','222']+['0']*17
        fields[19]='123'
        def stat_file(path, **_):
            if path=='/proc/111/stat':raise ProcessLookupError('exited during read')
            return io.StringIO('222 (server) '+' '.join(fields))
        with mock.patch.object(m.os,'scandir',return_value=[types.SimpleNamespace(name='111'),
                types.SimpleNamespace(name='222')]),mock.patch('builtins.open',side_effect=stat_file):
            identity=m.process_group_identity(types.SimpleNamespace(pid=222,poll=lambda:None))
        self.assertEqual(identity,[{'pid':222,'start_time_ticks':123}])

    def acquire(self, amount, gpu=GPUS[0], **kwargs):
        return self.broker.acquire('fixture', amount, 60, [gpu], **kwargs)['lease']['token']

    def idle(self, amount, gpu=GPUS[0]):
        token = self.acquire(amount, gpu)
        self.broker.ready(token)
        self.broker._expire_empty_shared_leases(1)
        self.broker._expire_empty_shared_leases(1 + m.SHARED_LEASE_IDLE_TIMEOUT)
        self.assertEqual(self.broker.leases[token].state, 'idle')
        return token

    def test_empty_shared_lease_times_out_even_with_heartbeat_and_retains_identity(self):
        self.assertEqual(m.SHARED_LEASE_IDLE_TIMEOUT, 1800)
        resident = self.acquire(15)
        self.usage['111@' + GPUS[0]] = 10
        self.broker.ready(resident)
        unused = self.acquire(75)
        self.broker.ready(unused)
        self.broker._expire_empty_shared_leases(1)
        self.broker.heartbeat(unused)
        self.broker._expire_empty_shared_leases(1800)
        with self.assertRaisesRegex(RuntimeError, 'insufficient VRAM'):
            self.acquire(80)
        self.broker._expire_empty_shared_leases(1801)
        summary = m.lease_public_summary(self.broker.leases[unused])
        self.assertEqual((summary['state'], summary['committed_mib']), ('idle', 0))
        self.assertEqual(summary['requested_mib'], 75)
        self.assertEqual(self.broker.leases[resident].state, 'active')
        self.assertEqual(m.Broker().heartbeat(unused)['lease']['state'], 'idle')
        active = self.acquire(80)
        with self.assertRaisesRegex(RuntimeError, 'lease is not pending'):
            self.broker.ready(unused)
        with self.assertRaisesRegex(m.LeaseCapacityWait, 'does not fit'):
            self.broker.prepare(unused)
        self.assertEqual(self.broker.leases[unused].state, 'idle')
        self.broker.release(active)
        pending = self.broker.prepare(unused)['lease']
        self.assertEqual((pending['token'], pending['state'], pending['requested_mib']),
                         (unused, 'pending', 75))
        self.assertEqual(pending['gpu_uuids'], [GPUS[0]])

    def test_context_even_at_zero_mib_or_bad_telemetry_restarts_idle_clock(self):
        token = self.acquire(30)
        owned = '111@' + GPUS[0]
        self.usage[owned] = 0
        self.broker.ready(token)
        self.broker._expire_empty_shared_leases(1)
        self.broker._expire_empty_shared_leases(1801)
        self.assertEqual(self.broker.leases[token].state, 'active')
        self.usage.clear()
        self.broker._expire_empty_shared_leases(1802)
        with mock.patch.object(m, 'foreign_gpu_usage', side_effect=RuntimeError('bad telemetry')):
            self.broker._expire_empty_shared_leases(3602)
        self.broker._expire_empty_shared_leases(3603)
        self.assertEqual(self.broker.leases[token].state, 'active')
        self.broker._expire_empty_shared_leases(5403)
        self.assertEqual(self.broker.leases[token].state, 'idle')

    def test_unclaimed_activity_blocks_idle_and_is_quarantined_after_idle(self):
        resident = self.acquire(15)
        self.usage['111@' + GPUS[0]] = 10
        self.broker.ready(resident)
        unused = self.acquire(75)
        self.broker.ready(unused)
        unknown = '222@' + GPUS[0]
        self.usage[unknown] = 0
        self.broker._expire_empty_shared_leases(1)
        self.broker._expire_empty_shared_leases(1801)
        self.assertEqual(self.broker.leases[unused].state, 'active')
        self.usage.pop(unknown)
        self.broker._expire_empty_shared_leases(1802)
        self.broker._expire_empty_shared_leases(3602)
        self.assertEqual(self.broker.leases[unused].state, 'idle')
        self.assertNotIn(GPUS[0], self.broker._unregistered_gpus_locked(refresh=True))
        self.usage[unknown] = 0
        self.assertIn(GPUS[0], self.broker._unregistered_gpus_locked(refresh=True))
        with self.assertRaisesRegex(m.LeaseCapacityWait, 'ownership.*unverified'):
            self.broker.prepare(unused)

    def test_pending_exclusive_and_ambiguous_allocations_do_not_expire_as_idle(self):
        pending = self.acquire(50)
        exclusive = self.acquire(50, GPUS[1], exclusive=True)
        self.broker.ready(exclusive)
        ambiguous = self.acquire(50, GPUS[2])
        self.broker.ready(ambiguous)
        self.broker.leases[ambiguous].cuda_processes = None
        self.broker._expire_empty_shared_leases(1)
        self.broker._expire_empty_shared_leases(1801)
        self.assertEqual([self.broker.leases[token].state for token in
                          (pending, exclusive, ambiguous)], ['pending', 'active', 'active'])

    def test_prepare_queue_admits_oldest_on_release_and_disjoint_scopes_continue(self):
        first = self.idle(75)
        second = self.idle(75)
        disjoint = self.idle(75, GPUS[1])
        borrower = self.acquire(30)

        def queued_count(expected):
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with self.broker.cv:
                    if len(self.broker._lease_resume_queue_locked()) == expected:
                        return
                time.sleep(0.01)
            self.fail(f'expected {expected} queued prepares')

        with (mock.patch.object(m, 'ANON_SETTLE', 0),
              concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor):
            older = executor.submit(self.broker.prepare, first, wait_seconds=6)
            queued_count(1)
            younger = executor.submit(self.broker.prepare, second, wait_seconds=6)
            queued_count(2)
            self.assertEqual(self.broker.prepare(disjoint)['lease']['state'], 'pending')
            self.assertFalse(older.done())
            self.assertFalse(younger.done())
            self.broker.release(borrower)
            self.assertEqual(older.result(timeout=2)['lease']['token'], first)
            self.assertFalse(younger.done())
            self.broker.release(first)
            self.assertEqual(younger.result(timeout=2)['lease']['token'], second)
            queued_count(0)

    def test_prepare_wait_timeout_does_not_reserve_unavailable_vram(self):
        token = self.idle(75)
        blocker = self.acquire(30)
        with self.assertRaisesRegex(TimeoutError, 'prepare timed out'):
            self.broker.prepare(token, wait_seconds=1)
        self.assertEqual(self.broker.leases[token].state, 'idle')
        self.assertEqual(self.broker.lease_resume_waiters, {})
        self.assertEqual(self.broker.leases[blocker].state, 'pending')

    def test_disconnected_queued_prepare_leaves_idle_registration(self):
        token = self.idle(75)
        self.acquire(30)
        connected = threading.Event()
        connected.set()
        with concurrent.futures.ThreadPoolExecutor() as executor:
            queued = executor.submit(self.broker.prepare, token, wait_seconds=3,
                                     request_alive=connected.is_set)
            connected.clear()
            with self.assertRaisesRegex(RuntimeError, 'prepare cancelled'):
                queued.result(timeout=2)
        self.assertEqual(self.broker.leases[token].state, 'idle')
        self.assertEqual(self.broker.lease_resume_waiters, {})

    def test_concurrent_pending_reservations_have_no_count_limit_and_no_overspend(self):
        def attempt(_):
            try:return self.acquire(10)
            except RuntimeError:return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
            granted = list(executor.map(attempt, range(20)))
        self.assertEqual(sum(token is not None for token in granted), 10)
        self.assertEqual(sum(x.requested_mib for x in self.broker.leases.values()), 100)
        self.assertTrue(all(x.state=='pending' for x in self.broker.leases.values()))
        self.assertEqual(len(m.Broker().leases), 10)
        self.acquire(10, GPUS[1])  # Pending loaders do not lock unrelated cards.

    def test_driver_and_unattributed_usage_are_not_available_memory(self):
        self.overhead = 10
        self.acquire(45); self.acquire(45)
        with self.assertRaises(RuntimeError):self.acquire(1)

    def test_capacity_ceiling_survives_a_free_between_telemetry_samples(self):
        self.overhead=10
        first=self.acquire(40)
        self.usage['111@'+GPUS[0]]=20;self.broker.ready(first)
        # A later free does not let a stale process sample widen promises.
        stale=[dict(uuid=GPUS[0],total_mib=100,free_mib=100,used_mib=0)]
        self.assertEqual(self.broker._lease_capacity_devices(stale)[0]['free_mib'],50)
        self.assertEqual(m.Broker().leases[first].capacity_mib,90)

    def test_anonymous_bytes_do_not_hide_inside_a_promised_budget(self):
        self.usage['777@'+GPUS[0]]=20
        first=self.acquire(30);self.broker.ready(first)
        self.acquire(50)
        with self.assertRaises(RuntimeError):self.acquire(1)

    def test_resident_allocations_are_not_double_counted(self):
        first=self.acquire(40)
        self.usage['111@'+GPUS[0]]=40
        self.broker.ready(first)
        second=self.acquire(60)
        self.assertEqual(self.broker.leases[first].cuda_processes, ['111@'+GPUS[0]])
        self.assertIn(second,self.broker.leases)
        with self.assertRaises(RuntimeError):self.acquire(1)

    def test_only_unmaterialized_lane_and_external_promises_are_subtracted(self):
        first=self.acquire(40)
        self.usage['111@'+GPUS[0]]=10;self.broker.ready(first)
        self.managed['222@'+GPUS[0]]=10
        self.broker.lanes['managed']=types.SimpleNamespace(kind='managed',
            scope=(GPUS[0],), protected_scope=(GPUS[0],), cpu_offload=False,
            reserved_mib_by_gpu={GPUS[0]:20},reserved_mib=20)
        available=self.broker._lease_capacity_devices(self.devices())[0]
        self.assertEqual(available['free_mib'],40)
        self.acquire(40)
        self.assertEqual(self.broker._lease_capacity_devices(self.devices())[0]['free_mib'],0)

    def test_fit_does_not_drain_or_interrupt_an_unrelated_active_request(self):
        self.broker.active_requests=1
        self.acquire(20)
        self.assertEqual(self.broker.active_requests,1)
        self.assertFalse(self.broker.draining)

    def test_exclusive_multigpu_unknown_budgets_and_revocations_keep_their_scope(self):
        self.acquire(20)
        for kwargs in ({'exclusive':True},{'requested_gpu_uuids':GPUS[:2]}):
            with self.subTest(kwargs=kwargs),self.assertRaises(RuntimeError):
                if 'requested_gpu_uuids' in kwargs:self.broker.acquire('peer',20,60,GPUS[:2])
                else:self.acquire(20,**kwargs)
        self.acquire(0,GPUS[1])
        with self.assertRaises(RuntimeError):self.acquire(1,GPUS[1])
        private=self.acquire(10,GPUS[2],exclusive=True)
        with self.assertRaises(RuntimeError):self.acquire(1,GPUS[2])
        self.broker.leases[private].state='revoking'
        with self.assertRaises(RuntimeError):self.acquire(1,GPUS[2])

    def test_growth_reserves_new_total_and_preserves_other_owners(self):
        first=self.acquire(20);second=self.acquire(30)
        self.broker.ready(first);self.broker.ready(second)
        self.broker.prepare(first,requested_mib=60)
        self.assertEqual(self.broker.leases[first].requested_mib,60)
        self.assertEqual(self.broker.leases[second].state,'active')
        self.broker.ready(first)
        with self.assertRaises(RuntimeError):self.broker.prepare(first,requested_mib=80)
        self.assertEqual(self.broker.leases[first].requested_mib,60)
        self.assertEqual(self.broker.leases[first].state,'active')
        self.acquire(10)
        with self.assertRaises(RuntimeError):self.acquire(1)

    def test_failed_budget_save_rolls_back_without_losing_other_reservations(self):
        first=self.acquire(20);second=self.acquire(30)
        self.broker.ready(first);self.broker.ready(second)
        with mock.patch.object(self.broker,'_persist_leases_locked',side_effect=OSError('full')):
            with self.assertRaises(OSError):self.broker.prepare(first,requested_mib=40)
        self.assertEqual(self.broker.leases[first].requested_mib,20)
        self.assertEqual(self.broker.leases[first].state,'active')
        self.assertEqual(m.Broker().leases[second].requested_mib,30)

    def test_own_release_does_not_wait_for_a_later_peers_allocation(self):
        first=self.acquire(40)
        self.usage['111@'+GPUS[0]]=20;self.broker.ready(first)
        second=self.acquire(40)
        self.usage['222@'+GPUS[0]]=20;self.broker.ready(second)
        with self.assertRaises(TimeoutError):self.broker.release(first)
        del self.usage['111@'+GPUS[0]]
        self.broker.release(first)
        self.assertIn(second,self.broker.leases)
        self.assertEqual(self.usage,{'222@'+GPUS[0]:20})

    def test_pid_registration_disambiguates_parallel_loaders_without_new_allocation(self):
        first=self.acquire(30);second=self.acquire(30)
        self.usage={'111@'+GPUS[0]:20,'222@'+GPUS[0]:20}
        self.broker.ready(first)
        self.assertIsNone(self.broker.leases[first].cuda_processes)
        with mock.patch.object(m,'workload_contains_pid',side_effect=lambda root,pid:pid==111):
            self.broker.ready(first,workload_pid=os.getpid())
        with mock.patch.object(m,'workload_contains_pid',side_effect=lambda root,pid:pid==222):
            self.broker.ready(second,workload_pid=os.getpid())
        self.assertEqual(self.broker.leases[first].cuda_processes,['111@'+GPUS[0]])
        self.assertEqual(self.broker.leases[second].cuda_processes,['222@'+GPUS[0]])
        self.assertEqual(m.Broker().leases[first].cuda_processes,['111@'+GPUS[0]])

    def test_ambiguous_release_cannot_credit_peer_bytes_or_ignore_tiny_contexts(self):
        peer=self.acquire(30)
        self.usage={'222@'+GPUS[0]:20};self.broker.ready(peer)
        first=self.acquire(30);other=self.acquire(30)
        self.usage['111@'+GPUS[0]]=10
        self.broker.ready(first)
        self.assertIsNone(self.broker.leases[first].cuda_processes)
        for size in (10, 1, 0):
            self.usage['111@'+GPUS[0]]=size
            with self.assertRaises(TimeoutError):self.broker.release(first)
            self.assertIn(first,self.broker.leases)
        del self.usage['111@'+GPUS[0]]
        self.broker.release(first)
        self.assertIn(peer,self.broker.leases)
        self.assertIn(other,self.broker.leases)
        self.assertEqual(self.usage,{'222@'+GPUS[0]:20})

    def test_release_checks_contexts_created_after_readiness(self):
        first=self.acquire(30);self.broker.ready(first)
        peer=self.acquire(30);self.broker.ready(peer)
        self.assertEqual(self.broker.leases[first].cuda_processes,[])
        self.usage['111@'+GPUS[0]]=0
        with self.assertRaises(TimeoutError):self.broker.release(first)
        self.assertIn(first,self.broker.leases)
        self.usage.clear()
        self.broker.release(first)

    def test_legacy_owner_with_multiple_process_roots_counts_resident_memory_once(self):
        first=self.acquire(60);self.broker.ready(first)
        peer=self.acquire(20)
        self.usage={'333@'+GPUS[0]:5};self.broker.ready(peer)
        legacy=self.broker.leases[first];legacy.cuda_processes=None;legacy.capacity_mib=0
        self.usage.update({'111@'+GPUS[0]:20,'222@'+GPUS[0]:20})
        roots=[os.getpid(),os.getppid()]
        with mock.patch.object(m,'workload_contains_pid',side_effect=lambda root,pid:
                (root==roots[0] and pid==111) or (root==roots[1] and pid==222)):
            self.broker.ready(first,workload_pids=roots)
        self.assertEqual(set(legacy.cuda_processes),{'111@'+GPUS[0],'222@'+GPUS[0]})
        self.assertEqual(self.broker.leases[peer].cuda_processes,['333@'+GPUS[0]])
        self.acquire(20)
        with self.assertRaises(RuntimeError):self.acquire(1)

    def test_invalid_workload_root_lists_do_not_change_a_lease(self):
        first=self.acquire(20)
        for roots in ([],[True],[-1],['1'],[os.getpid()]*257):
            with self.subTest(roots=roots[:2]),self.assertRaises(ValueError):
                self.broker.ready(first,workload_pids=roots)
        self.assertEqual(self.broker.leases[first].state,'pending')

    def test_malformed_or_missing_memory_telemetry_cannot_admit_new_work(self):
        with mock.patch.object(m,'foreign_gpu_usage',side_effect=RuntimeError('unavailable')):
            with self.assertRaises(RuntimeError):self.acquire(10)
        self.assertFalse(self.broker.leases)


class SharedHTTPTests(unittest.TestCase):
    def test_daemon_resumes_parked_lease_after_managed_weights_unload(self):
        with (mock.patch.dict(os.environ, {'OLLAMA_UNIFY_SHARED_LEASE_IDLE_TIMEOUT': '5'}),
              p.PoolHarness(HELPER, FIXTURE_BIN, idle_timeout=3) as case):
            token = p.control(case.socket_path, {'action': 'acquire', 'owner': 'reloadable',
                'requested_mib': 80000, 'ttl': 60, 'gpu_uuids': [GPUS[0]]})['lease']['token']
            p.control(case.socket_path, {'action': 'ready', 'token': token})

            def public():
                return p.http_json(case.proxy_port, 'GET', '/.well-known/ollama-unify-gpu-negotiator')[1]

            p.wait_until(lambda: any(lease['state'] == 'idle' and lease['committed_mib'] == 0
                                      for lease in public()['idle_leases']),
                         'daemon parks empty lease', timeout=13)
            self.assertFalse(public()['active_leases'])
            code, capacity, _ = case.capacity(p.MODEL, gpu_uuids=[GPUS[0]])
            self.assertEqual(code, 200, capacity)
            lane_id = capacity['lanes'][0]['id']
            with concurrent.futures.ThreadPoolExecutor() as executor:
                queued = executor.submit(p.control, case.socket_path,
                    {'action': 'prepare', 'token': token, 'wait_seconds': 10})
                queue = p.wait_until(lambda: public()['lease_resume_queue'],
                                     'owner visible in resume queue', timeout=2)
                self.assertEqual(queue[0]['owner'], 'reloadable')
                self.assertNotIn(token, json.dumps(queue))
                outcome = queued.result(timeout=10)
            self.assertEqual(outcome['lease']['state'], 'pending')
            self.assertNotIn(lane_id, [lane['id'] for lane in case.status()['parallel_pool']['lanes']])
            lifecycle = p.events(case.event_log)
            unload = next(i for i, event in enumerate(lifecycle)
                          if event['kind'] == 'request' and event.get('keep_alive') == 0)
            stop = next(i for i, event in enumerate(lifecycle) if event['kind'] == 'stop')
            self.assertLess(unload, stop)
            p.control(case.socket_path, {'action': 'release', 'token': token})

    def test_shared_owners_resize_and_release_without_evicting_fitting_lane(self):
        with p.PoolHarness(HELPER,FIXTURE_BIN) as case:
            tokens=[]
            for i in range(6):
                response=p.control(case.socket_path,{'action':'acquire','owner':f'service-{i}',
                    'requested_mib':4096,'ttl':60,'gpu_uuids':[GPUS[0]]})
                tokens.append(response['lease']['token'])
            for token in tokens:p.control(case.socket_path,{'action':'ready','token':token})
            response,capacity,_=case.capacity(p.MODEL,gpu_uuids=[GPUS[0]])
            self.assertEqual(response,200,capacity)
            lane_id=capacity['lanes'][0]['id']
            prepared=p.control(case.socket_path,{'action':'prepare','token':tokens[0],'requested_mib':8192})
            self.assertEqual(prepared['stopped_lanes'],[])
            p.control(case.socket_path,{'action':'ready','token':tokens[0]})
            p.control(case.socket_path,{'action':'release','token':tokens[0]})
            self.assertEqual(len(case.status()['leases']),5)
            self.assertIn(lane_id,[lane['id'] for lane in case.status()['parallel_pool']['lanes']])
            public=p.http_json(case.proxy_port,'GET','/.well-known/ollama-unify-gpu-negotiator')[1]
            self.assertTrue(all(lease['sharing']=='shared' for lease in public['active_leases']))
            self.assertNotIn(tokens[1],json.dumps(public))


if __name__=='__main__':unittest.main()
