#!/usr/bin/env python3
"""CPU-only model-maximum context, identity, and KV admission regressions."""
import copy
import http.client
import importlib.machinery
import importlib.util
import json
import math
import os
import pathlib
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ['OLLAMA_UNIFY_CONFIG'] = '/nonexistent/context-negotiator-config'
os.environ['OLLAMA_UNIFY_LEASE_STATE'] = '/nonexistent/context-negotiator-leases'
os.environ['OLLAMA_UNIFY_MODEL_POLICY_STATE'] = '/nonexistent/context-negotiator-policy'
HELPER = sys.argv.pop(1)
FIXTURE_BIN = sys.argv.pop(1) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else None
loader = importlib.machinery.SourceFileLoader('model_context_negotiator', HELPER)
spec = importlib.util.spec_from_loader(loader.name, loader)
n = importlib.util.module_from_spec(spec)
sys.modules[loader.name] = n
loader.exec_module(n)

MODEL = 'fixture-context:exact'
DIGEST = 'c' * 64
MAXIMUM = 262144
TAG = {'name': MODEL, 'model': MODEL, 'digest': DIGEST,
       'size': 1024**3, 'capabilities': ['completion']}
INFO = {
    'general.architecture': 'llama',
    'llama.context_length': MAXIMUM,
    'llama.block_count': 32,
    'llama.embedding_length': 4096,
    'llama.attention.head_count': 32,
    'llama.attention.head_count_kv': 8,
    'llama.attention.key_length': 128,
    'llama.attention.value_length': 128,
}
INKLING_INFO = {
    'general.architecture': 'inkling2_loop',
    'inkling2_loop.context_length': 1048576,
    'inkling2_loop.block_count': 24,
    'inkling2_loop.embedding_length': 2304,
    'inkling2_loop.attention.head_count': [24] * 24,
    'inkling2_loop.attention.head_count_kv': [8] * 24,
    'inkling2_loop.attention.key_length': 128,
    'inkling2_loop.attention.value_length': 128,
    'inkling2_loop.attention.key_length_swa': 128,
    'inkling2_loop.attention.value_length_swa': 128,
    'inkling2_loop.attention.sliding_window': 1024,
    'inkling2_loop.attention.sliding_window_pattern': ([True] * 5 + [False]) * 4,
    'inkling2_loop.attn_res.block_size': 6,
    'inkling2_loop.loop.start': 6,
    'inkling2_loop.loop.end': 18,
    'inkling2_loop.loop.count': 3,
    'inkling2_loop.loop.gate_rank': 64,
    'inkling2_loop.loop.varying': False,
    'inkling2_loop.shortconv.l_cache': 4,
}
QWEN4_INFO = {'general.architecture': 'qwen4exp', **{
    f'qwen4exp.{name}': value for name, value in {
        'context_length': 1048576,
        'block_count': 41,
        'full_attention_interval': 4,
        'nextn_predict_layers': 1,
        'embedding_length': 2048,
        'attention.head_count': 16,
        'attention.head_count_kv': 2,
        'attention.key_length': 256,
        'attention.value_length': 256,
        'attention.recurrent_layers': [True, True, True, False] * 10 + [False],
        'attention.compress_ratios': [0, 0, 0, 4] * 10 + [4],
        'attention.indexer.head_count': 4,
        'attention.indexer.key_length': 128,
        'attention.indexer.top_k': 2048,
        'ssm.inner_size': 4096,
        'ssm.state_size': 128,
        'ssm.group_count': 16,
        'ssm.conv_kernel': 4,
        'ple.layers': [1],
        'ple.conv_kernel': 4,
        'ple.ngram_size': 3,
        'hyper_connection.count': 4,
    }.items()
}}


class ModelContextTests(unittest.TestCase):
    def setUp(self):
        self.tag = copy.deepcopy(TAG)
        self.info = copy.deepcopy(INFO)
        self.show_capabilities = ['completion']
        self.show_parameters = ''
        self.calls = []
        for name, value in (
            ('MAX_CONTEXT', 8192), ('MODEL_CONTEXT_PROFILES', {}),
            ('AUTO_MODEL_CONTEXT', True), ('HARD_MAX_CONTEXT', 0),
            ('RESOLVED_MODEL_CONTEXT_PROFILES', {}), ('MODEL_CONTEXT_RESOLUTIONS', {}),
            ('CAPACITY_FIT_CONTEXTS', {}),
            ('POOL_ENABLED', True), ('POOL_INSTANCE_PARALLEL', 2),
            ('POOL_MODEL_OVERHEAD_PERCENT', 100), ('POOL_VRAM_RESERVE_MIB', 1024),
            ('SELECTED_GPUS', ['GPU-context']),
        ):
            patch = mock.patch.object(n, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(n, 'backend_json', side_effect=self.backend)
        patch.start()
        self.addCleanup(patch.stop)
        self.broker = n.Broker()

    def backend(self, method, path, payload=None, **kwargs):
        self.calls.append((method, path, payload))
        if method == 'GET' and path == '/api/tags':
            return {'models': [copy.deepcopy(self.tag)]}
        if method == 'POST' and path == '/api/show':
            self.assertEqual(payload['model'], MODEL)
            return {'model_info': copy.deepcopy(self.info),
                    'capabilities': list(self.show_capabilities),
                    'parameters': self.show_parameters}
        self.fail(f'unexpected backend call: {method} {path}')

    def profile(self, context=131072):
        return {'context_length': context, 'extra_vram_mib': 8192,
                'model_digest': DIGEST}

    def test_automatic_verified_maximum_replaces_legacy_global_8192_default(self):
        self.broker._model_profile(MODEL)
        path, payload = self.broker._warm_request(MODEL, {'completion'}, '/api/chat')
        self.assertEqual(path, '/api/generate')
        self.assertEqual(payload['options']['num_ctx'], MAXIMUM)
        self.assertIn(('POST', '/api/show', {'model': MODEL}), self.calls)

    def test_service_startup_self_test_requires_no_installed_synthetic_model(self):
        with mock.patch.object(n, 'discovery_document', return_value={
            'schema': 'io.ollama-unify.gpu-negotiator.discovery.v1',
            'commands': {'discover': 'docker gpu discover'},
            'heartbeat_reconnect_grace_seconds': 90,
        }):
            self.assertEqual(n.self_test(), 0)
        self.assertEqual(self.calls, [])

    def test_automatic_kv_reservation_covers_q8_cache_for_every_parallel_slot(self):
        required, capabilities = self.broker._model_profile(MODEL)
        # q8_0 stores 32 values plus a two-byte scale per block. K and V
        # each have eight 128-dimensional heads in every attention layer.
        bytes_per_token = 32 * 8 * (128 + 128) * (34 / 32)
        minimum_kv = math.ceil(MAXIMUM * bytes_per_token * 2 / 1024**2)
        self.assertGreaterEqual(required, 1024 + 1024 + minimum_kv)
        self.assertIn('completion', capabilities)

    def test_show_capabilities_resolve_models_whose_tag_metadata_omits_them(self):
        # /api/tags capabilities is optional; /api/show is the metadata source.
        self.tag.pop('capabilities')
        self.broker._model_profile(MODEL)
        _, payload = self.broker._warm_request(MODEL, {'completion'}, '/api/generate')
        self.assertEqual(payload['options']['num_ctx'], MAXIMUM)

    def test_show_embedding_capability_selects_embedding_warmup_when_tags_omit_it(self):
        self.tag.pop('capabilities')
        self.show_capabilities = ['embedding']
        _, capabilities = self.broker._model_profile(MODEL)
        path, _ = self.broker._warm_request(MODEL, capabilities, '')
        self.assertEqual(path, '/api/embed')
        self.assertNotIn(MODEL, n.RESOLVED_MODEL_CONTEXT_PROFILES)

    def test_qwen_hybrid_cache_counts_full_attention_and_recurrent_state(self):
        info = {key.replace('llama.', 'qwen35.'): value for key, value in INFO.items()}
        info['general.architecture'] = 'qwen35'
        info.update({
            'qwen35.full_attention_interval': 4,
            'qwen35.ssm.inner_size': 8192,
            'qwen35.ssm.state_size': 128,
            'qwen35.ssm.group_count': 16,
            'qwen35.ssm.conv_kernel': 4,
        })
        memory = n.estimate_model_context_memory(info, MAXIMUM)
        dense = n.estimate_model_context_memory(INFO, MAXIMUM)
        self.assertEqual(memory['attention_blocks'], 8)
        self.assertEqual(memory['kv_cache_mib'], dense['kv_cache_mib'] // 4)
        self.assertGreater(memory['recurrent_state_mib'], 0)
        self.assertGreaterEqual(memory['extra_vram_mib'],
                                memory['kv_cache_mib'] + memory['recurrent_state_mib'] + 1024)
        info.pop('qwen35.ssm.state_size')
        with self.assertRaises(n.PermanentCapacityError) as raised:
            n.estimate_model_context_memory(info, MAXIMUM)
        self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')

    def test_q8_quantization_rounds_key_and_value_dimensions_independently(self):
        self.info['llama.attention.key_length'] = 33
        self.info['llama.attention.value_length'] = 33
        memory = n.estimate_model_context_memory(self.info, MAXIMUM)
        expected = math.ceil(MAXIMUM * 32 * 8 * (2 + 2) * 34 / 1024**2)
        self.assertEqual(memory['kv_cache_mib'], expected)

    def test_qwen4_budgets_attention_indexer_ple_and_graph_without_dormant_nextn(self):
        memory = n.estimate_model_context_memory(QWEN4_INFO, 131072)
        self.assertEqual(memory['attention_blocks'], 10)
        self.assertEqual(memory['kv_cache_mib'], 2560)
        self.assertEqual(memory['indexer_cache_mib'], 1280)
        self.assertEqual(memory['recurrent_state_mib'], 64)
        self.assertGreater(memory['graph_workspace_mib'], 4096)
        self.assertEqual(memory['graph_batch_tokens'], 128)
        self.assertEqual(memory['draft_prediction_tokens'], 0)
        self.assertGreaterEqual(memory['extra_vram_mib'], sum(memory[field] for field in (
            'kv_cache_mib', 'indexer_cache_mib', 'recurrent_state_mib', 'graph_workspace_mib')) + 1024)
        padded = n.estimate_model_context_memory(QWEN4_INFO, 131073)
        self.assertEqual(padded['kv_cache_mib'], 2565)
        self.assertEqual(padded['indexer_cache_mib'], 1283)

    def test_qwen4_infers_an_omitted_recurrent_mask_and_validates_explicit_geometry(self):
        info = copy.deepcopy(QWEN4_INFO)
        info.pop('qwen4exp.attention.recurrent_layers')
        self.assertEqual(n.estimate_model_context_memory(info, MAXIMUM),
                         n.estimate_model_context_memory(QWEN4_INFO, MAXIMUM))
        info['qwen4exp.attention.compress_ratios'] = 4
        self.assertEqual(n.estimate_model_context_memory(info, MAXIMUM),
                         n.estimate_model_context_memory(QWEN4_INFO, MAXIMUM))
        for key, value in (
            ('attention.indexer.key_length', None),
            ('attention.recurrent_layers', [True] * 41),
            ('attention.compress_ratios', [0, 0, 0, 2] + [4] * 37),
            ('attention.head_count_kv', [2] * 39 + [0, 2]),
            ('nextn_predict_layers', 2),
            ('ple.layers', [3]),
        ):
            with self.subTest(key=key):
                self.info = {**QWEN4_INFO, 'qwen4exp.' + key: value}
                n.AUTO_MODEL_CONTEXT = False
                n.MODEL_CONTEXT_PROFILES[MODEL] = self.profile()
                with self.assertRaises(n.PermanentCapacityError) as raised:
                    self.broker._model_profile(MODEL)
                self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')
                self.assertNotIn(MODEL, n.RESOLVED_MODEL_CONTEXT_PROFILES)

    def test_qwen4_warm_and_native_options_bind_batch_and_disable_draft(self):
        self.info = copy.deepcopy(QWEN4_INFO)
        n.HARD_MAX_CONTEXT = MAXIMUM
        self.broker._model_profile(MODEL)
        path, warm = self.broker._warm_request(MODEL, {'completion'}, '/api/chat')
        self.assertEqual(path, '/api/generate')
        self.assertEqual(warm['options'], {
            'num_predict': 0, 'num_ctx': MAXIMUM, 'num_batch': 128, 'draft_num_predict': 0,
        })
        body = n.clamp_request('/api/chat', 'application/json', json.dumps({'model': MODEL}).encode())
        self.assertEqual(json.loads(body)['options'], {
            'num_gpu': -1, 'num_ctx': MAXIMUM, 'num_batch': 128, 'draft_num_predict': 0,
        })
        for options in ({'num_batch': 256}, {'draft_num_predict': 4}, {'draft_num_predict': False}):
            with self.subTest(options=options), self.assertRaises(n.PermanentCapacityError) as raised:
                n.clamp_request('/api/chat', 'application/json',
                                json.dumps({'model': MODEL, 'options': options}).encode())
            self.assertEqual(raised.exception.reason_code, 'invalid_model_options')

    def test_inkling_reserves_unrolled_cache_and_bounded_attention_graph(self):
        context = INKLING_INFO['inkling2_loop.context_length']
        memory = n.estimate_model_context_memory(INKLING_INFO, context)
        # The 12 physical layers in the loop execute three times. Budget
        # f16 at full context for every slot, including sliding attention.
        self.assertEqual(memory['attention_blocks'], 48)
        self.assertEqual(memory['kv_cache_type'], 'f16')
        self.assertEqual(memory['kv_cache_mib'], 196608)
        self.assertEqual(memory['recurrent_state_mib'], 4)
        self.assertEqual(memory['graph_batch_tokens'], 128)
        self.assertEqual(memory['graph_workspace_mib'], 49152)
        self.assertEqual(memory['extra_vram_mib'], 247040)

    def test_inkling_rounds_cache_cells_up_to_runtime_alignment(self):
        # 32,769 cells are padded to 33,024. Each cell takes 192 KiB
        # across all 48 logical layers of this exact checkpoint.
        memory = n.estimate_model_context_memory(INKLING_INFO, 32769)
        self.assertEqual(memory['kv_cache_mib'], 6192)
        self.assertEqual(memory['graph_workspace_mib'], 1548)
        self.assertEqual(memory['extra_vram_mib'], 8960)

    def test_inkling_reserves_widest_value_row_with_per_mode_key_dimensions(self):
        info = copy.deepcopy(INKLING_INFO)
        info['inkling2_loop.attention.key_length_swa'] = 64
        info['inkling2_loop.attention.value_length_swa'] = 64
        memory = n.estimate_model_context_memory(info, MAXIMUM)
        # Eight full slots and 40 local slots keep 128- or 64-wide keys.
        # A transposed V cache can allocate the widest row for either mode.
        self.assertEqual(memory['kv_cache_mib'], 38912)
        self.assertEqual(memory['recurrent_state_mib'], 4)

    def test_inkling_graph_reserves_the_largest_query_head_count(self):
        info = copy.deepcopy(INKLING_INFO)
        info['inkling2_loop.attention.head_count'][11] = 48
        memory = n.estimate_model_context_memory(info, 32768)
        self.assertEqual(memory['graph_workspace_mib'], 3072)
        self.assertEqual(memory['kv_cache_mib'], 6144)

    def test_inkling_scalar_head_counts_have_the_same_geometry(self):
        info = copy.deepcopy(INKLING_INFO)
        info['inkling2_loop.attention.head_count'] = 24
        info['inkling2_loop.attention.head_count_kv'] = 8
        self.assertEqual(n.estimate_model_context_memory(info, MAXIMUM),
                         n.estimate_model_context_memory(INKLING_INFO, MAXIMUM))

    def test_inkling_reserve_participates_in_capacity_before_any_model_start(self):
        self.info = copy.deepcopy(INKLING_INFO)
        device = {'uuid': 'GPU-context', 'total_mib': 4096, 'free_mib': 4096}
        with mock.patch.object(n, 'gpu_snapshot', return_value=[device]), mock.patch.object(
            n, 'require_gpu_health'
        ), mock.patch.object(n, 'foreign_gpu_usage', return_value={}), mock.patch.object(
            self.broker, '_spawn_lane'
        ) as start:
            with self.assertRaises(n.PermanentCapacityError) as raised:
                self.broker.ensure_capacity(MODEL, 1, gpu_uuids=('GPU-context',))
        self.assertEqual(raised.exception.reason_code, 'model_exceeds_gpu_capacity')
        self.assertEqual(n.MODEL_CONTEXT_RESOLUTIONS[MODEL]['model_max_context'], 1048576)
        self.assertEqual(n.MODEL_CONTEXT_RESOLUTIONS[MODEL]['kv_cache_mib'], 196608)
        start.assert_not_called()

    def test_inkling_fit_respects_coordinated_headroom_and_the_allowed_gpu_scope(self):
        self.info = copy.deepcopy(INKLING_INFO)
        required, _ = self.broker._model_profile(MODEL)
        devices = [
            {'uuid': 'GPU-first', 'free_mib': 10000},
            {'uuid': 'GPU-second', 'free_mib': 64000},
            {'uuid': 'GPU-outside', 'free_mib': 81920},
        ]
        with mock.patch.object(self.broker, '_placement_devices', return_value=devices):
            chosen = self.broker._fit_cold_graph_singleton(
                MODEL, required, ('GPU-first', 'GPU-second'), 4096)
        self.assertEqual(chosen, 'GPU-second')
        fitted, _ = self.broker._model_profile(MODEL)
        self.assertLessEqual(fitted, 64000 - 4096)
        self.assertGreater(n.CAPACITY_FIT_CONTEXTS[MODEL], 32768)

    def test_inkling_rejects_unverified_loop_attention_and_convolution_geometry(self):
        for key, invalid in (
            ('attn_res.block_size', 0),
            ('loop.start', 0),
            ('loop.start', 18),
            ('loop.end', 17),
            ('loop.end', 25),
            ('loop.count', True),
            ('loop.count', 1),
            ('loop.count', 43),
            ('loop.count', None),
            ('loop.gate_rank', 0),
            ('loop.varying', True),
            ('attention.head_count', [24] * 23),
            ('attention.head_count_kv', [8] * 23),
            ('attention.head_count_kv', [8] * 23 + [0]),
            ('attention.head_count_kv', [8] * 23 + [5]),
            ('attention.head_count_kv', [8] * 23 + [25]),
            ('attention.sliding_window', 0),
            ('attention.sliding_window_pattern', [True] * 23),
            ('attention.sliding_window_pattern', [True] * 23 + [1]),
            ('attention.value_length_swa', None),
            ('attention.value_length_swa', 64),
            ('nextn_predict_layers', 1),
            ('decision.block_count', 1),
            ('ssm.inner_size', 1),
            ('shortconv.l_cache', 0),
            ('shortconv.l_cache', 65),
        ):
            with self.subTest(key=key, invalid=invalid):
                info = copy.deepcopy(INKLING_INFO)
                name = f'inkling2_loop.{key}'
                if invalid is None:
                    info.pop(name)
                else:
                    info[name] = invalid
                with self.assertRaises(n.PermanentCapacityError) as raised:
                    n.estimate_model_context_memory(info, MAXIMUM)
                self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')

    def test_unrecognized_per_layer_geometry_remains_unverified(self):
        info = {key.replace('inkling2_loop.', 'llama.'): value
                for key, value in INKLING_INFO.items()}
        info['general.architecture'] = 'llama'
        with self.assertRaises(n.PermanentCapacityError) as raised:
            n.estimate_model_context_memory(info, MAXIMUM)
        self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')

    def test_inkling_invalid_geometry_cannot_use_the_legacy_operator_reserve(self):
        self.info = copy.deepcopy(INKLING_INFO)
        self.info.pop('inkling2_loop.loop.count')
        n.HARD_MAX_CONTEXT = 32768
        n.MODEL_CONTEXT_PROFILES[MODEL] = self.profile(32768)
        with self.assertRaises(n.PermanentCapacityError) as raised:
            self.broker._model_profile(MODEL)
        self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')
        self.assertNotIn(MODEL, n.RESOLVED_MODEL_CONTEXT_PROFILES)

    def test_unequal_head_dimensions_reserve_actual_f16_fallback_cache(self):
        self.info['llama.attention.key_length'] = 33
        self.info['llama.attention.value_length'] = 31
        memory = n.estimate_model_context_memory(self.info, MAXIMUM)
        expected = math.ceil(MAXIMUM * 32 * 8 * (33 + 31) * 2 / 1024**2)
        self.assertEqual(memory['kv_cache_type'], 'f16')
        self.assertEqual(memory['kv_cache_mib'], expected)

    def test_gemma2_reserves_f16_when_flash_attention_is_disabled(self):
        info = {key.replace('llama.', 'gemma2.'): value for key, value in INFO.items()}
        info['general.architecture'] = 'gemma2'
        memory = n.estimate_model_context_memory(info, MAXIMUM)
        expected = math.ceil(MAXIMUM * 32 * 8 * (128 + 128) * 2 / 1024**2)
        self.assertEqual(memory['kv_cache_type'], 'f16')
        self.assertEqual(memory['kv_cache_mib'], expected)

    def test_pooling_metadata_reserves_f16_even_with_equal_head_dimensions(self):
        self.info['llama.pooling_type'] = 1
        memory = n.estimate_model_context_memory(self.info, MAXIMUM)
        expected = math.ceil(MAXIMUM * 32 * 8 * (128 + 128) * 2 / 1024**2)
        self.assertEqual(memory['kv_cache_type'], 'f16')
        self.assertEqual(memory['kv_cache_mib'], expected)

    def test_manual_context_mode_preserves_an_explicit_digest_bound_profile(self):
        n.AUTO_MODEL_CONTEXT = False
        profile = self.profile()
        n.MODEL_CONTEXT_PROFILES[MODEL] = profile
        required, _ = self.broker._model_profile(MODEL)
        _, payload = self.broker._warm_request(MODEL, {'completion'}, '/api/generate')
        self.assertEqual(payload['options']['num_ctx'], profile['context_length'])
        memory = n.estimate_model_context_memory(INFO, profile['context_length'])
        self.assertEqual(required, 1024 + 1024 +
                         max(profile['extra_vram_mib'], memory['extra_vram_mib']) * 2)

    def test_exact_operator_profile_cannot_understate_known_context_memory(self):
        profile = self.profile(MAXIMUM)
        profile['extra_vram_mib'] = 1
        n.MODEL_CONTEXT_PROFILES[MODEL] = profile
        required, _ = self.broker._model_profile(MODEL)
        minimum = n.estimate_model_context_memory(INFO, MAXIMUM)['extra_vram_mib']
        self.assertEqual(required, 1024 + 1024 + minimum * 2)

    def test_unknown_geometry_accepts_only_unchanged_exact_profile_with_conservative_reserve(self):
        self.info.pop('llama.block_count')
        profile = self.profile(MAXIMUM)
        profile['extra_vram_mib'] = math.ceil(MAXIMUM / 16)
        n.MODEL_CONTEXT_PROFILES[MODEL] = profile
        self.broker._model_profile(MODEL)
        self.assertEqual(n.effective_model_context_profile(MODEL), profile)
        n.RESOLVED_MODEL_CONTEXT_PROFILES.clear()
        n.MODEL_CONTEXT_RESOLUTIONS.clear()
        profile['extra_vram_mib'] = 1
        with self.assertRaises(n.PermanentCapacityError) as raised:
            self.broker._model_profile(MODEL)
        self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')

    def test_unknown_geometry_cannot_upgrade_an_operator_profile(self):
        self.info.pop('llama.block_count')
        profile = self.profile()
        profile['extra_vram_mib'] = 65536
        n.MODEL_CONTEXT_PROFILES[MODEL] = profile
        with self.assertRaises(n.PermanentCapacityError) as raised:
            self.broker._model_profile(MODEL)
        self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')

    def test_automatic_mode_upgrades_a_legacy_profile_and_keeps_its_memory_floor(self):
        profile = self.profile()
        n.MODEL_CONTEXT_PROFILES[MODEL] = profile
        required, _ = self.broker._model_profile(MODEL)
        _, payload = self.broker._warm_request(MODEL, {'completion'}, '/api/generate')
        self.assertEqual(payload['options']['num_ctx'], MAXIMUM)
        self.assertTrue(n.MODEL_CONTEXT_RESOLUTIONS[MODEL]['legacy_profile_upgraded'])
        self.assertGreaterEqual(required, 1024 + 1024 + profile['extra_vram_mib'] * 2)
        # A larger verified operator reserve also remains an admission floor.
        profile['extra_vram_mib'] = 65536
        n.RESOLVED_MODEL_CONTEXT_PROFILES.clear()
        n.MODEL_CONTEXT_RESOLUTIONS.clear()
        required, _ = self.broker._model_profile(MODEL)
        self.assertEqual(required, 1024 + 1024 + 65536 * 2)

    def test_explicit_profile_rejects_a_replaced_artifact_digest(self):
        n.MODEL_CONTEXT_PROFILES[MODEL] = self.profile()
        self.tag['digest'] = 'd' * 64
        with self.assertRaises(n.PermanentCapacityError) as raised:
            self.broker._model_profile(MODEL)
        self.assertEqual(raised.exception.reason_code, 'model_context_identity_mismatch')

    def test_profile_above_model_metadata_limit_is_rejected(self):
        n.MODEL_CONTEXT_PROFILES[MODEL] = self.profile()
        self.info['llama.context_length'] = 65536
        with self.assertRaises(n.PermanentCapacityError) as raised:
            self.broker._model_profile(MODEL)
        self.assertEqual(raised.exception.reason_code, 'model_context_limit_unverified')

    def test_runtime_context_attestation_rejects_a_smaller_resident_context(self):
        n.MODEL_CONTEXT_PROFILES[MODEL] = self.profile()
        self.broker._model_profile(MODEL)
        with self.assertRaises(n.PermanentCapacityError) as raised:
            n.verified_model_context(MODEL, [{'name': MODEL, 'digest': DIGEST, 'context_length': 8192}])
        self.assertEqual(raised.exception.reason_code, 'model_context_runtime_mismatch')

    def test_automatic_resolution_exposes_verified_artifact_maximum_and_memory(self):
        self.broker._model_profile(MODEL)
        resolution = n.MODEL_CONTEXT_RESOLUTIONS[MODEL]
        self.assertEqual(resolution['model_digest'], DIGEST)
        self.assertEqual(resolution['model_max_context'], MAXIMUM)
        self.assertEqual(resolution['context_length'], MAXIMUM)
        self.assertEqual(resolution['kv_cache_type'], 'q8_0')
        self.assertGreater(resolution['kv_cache_mib'], 0)
        self.assertTrue(resolution['source'])
        self.assertFalse(resolution['limit_reason'])

    def test_operator_hard_limit_retains_the_model_maximum_and_constraint_visibility(self):
        n.HARD_MAX_CONTEXT = 65536
        self.broker._model_profile(MODEL)
        resolution = n.MODEL_CONTEXT_RESOLUTIONS[MODEL]
        self.assertEqual(resolution['model_max_context'], MAXIMUM)
        self.assertEqual(resolution['context_length'], 65536)
        self.assertTrue(resolution['limit_reason'])
        _, payload = self.broker._warm_request(MODEL, {'completion'}, '/api/generate')
        self.assertEqual(payload['options']['num_ctx'], 65536)

    def test_native_and_openai_requests_pin_the_same_verified_maximum(self):
        self.broker._model_profile(MODEL)
        for path in ('/api/chat', '/api/generate', '/v1/chat/completions', '/v1/completions', '/v1/responses'):
            with self.subTest(path=path):
                body = json.dumps({'model': MODEL, 'options': {'num_ctx': 8192}}).encode()
                prepared = json.loads(n.clamp_request(path, 'application/json', body))
                self.assertEqual(prepared['options']['num_ctx'], MAXIMUM)
                self.assertNotIn('num_batch', prepared['options'])

    def test_inkling_zero_token_and_native_requests_pin_the_same_reserved_batch(self):
        self.info = copy.deepcopy(INKLING_INFO)
        n.HARD_MAX_CONTEXT = 32768
        self.broker._model_profile(MODEL)
        for endpoint in ('/api/chat', '/api/generate', '/api/embed', '/api/rerank'):
            with self.subTest(endpoint=endpoint):
                warm_path, warm = self.broker._warm_request(MODEL, {'completion'}, endpoint)
                self.assertEqual(warm_path, '/api/generate')
                self.assertEqual(warm['prompt'], '')
                self.assertEqual(warm['options'], {'num_predict': 0, 'num_ctx': 32768, 'num_batch': 128})
        for path in ('/api/chat', '/api/generate'):
            for options in ({}, {'num_batch': 128}):
                with self.subTest(path=path, options=options):
                    body = json.dumps({'model': MODEL, 'options': options}).encode()
                    prepared = json.loads(n.clamp_request(path, 'application/json', body))
                    self.assertEqual(prepared['options']['num_batch'], 128)
                    self.assertEqual(prepared['options']['num_ctx'], 32768)

    def test_inkling_rejects_native_batch_overrides_before_admission(self):
        self.info = copy.deepcopy(INKLING_INFO)
        for path in ('/api/chat', '/api/generate'):
            for batch in (64, 2048, True, '128', None):
                with self.subTest(path=path, batch=batch), self.assertRaises(n.PermanentCapacityError) as raised:
                    body = json.dumps({'model': MODEL, 'options': {'num_batch': batch}}).encode()
                    n.clamp_request(path, 'application/json', body)
                self.assertEqual(raised.exception.status, 400)
                self.assertEqual(raised.exception.reason_code, 'invalid_model_options')

    def test_inkling_requires_the_native_api_even_with_matching_model_defaults(self):
        self.info = copy.deepcopy(INKLING_INFO)
        n.HARD_MAX_CONTEXT = 32768
        self.show_parameters = 'num_ctx 32768\nnum_batch 128\n'
        self.broker._model_profile(MODEL)
        body = json.dumps({'model': MODEL, 'options': {'num_batch': 128}}).encode()
        for path in ('/v1/chat/completions', '/v1/completions', '/v1/responses'):
            with self.subTest(path=path), self.assertRaises(n.PermanentCapacityError) as raised:
                n.clamp_request(path, 'application/json', body)
            self.assertEqual(raised.exception.status, 422)
            self.assertEqual(raised.exception.reason_code, 'model_context_openai_mismatch')

    def test_inkling_warm_validation_requires_the_exact_batch_after_preparation(self):
        self.info = copy.deepcopy(INKLING_INFO)
        self.broker._model_profile(MODEL)
        proof = json.dumps({'model': MODEL, 'context_length': 1048576})
        body = json.dumps({'model': MODEL}).encode()
        self.broker.validate_warm_body(proof, MODEL, '/api/chat', body)
        with self.assertRaises(n.PermanentCapacityError) as missing:
            self.broker.validate_warm_body(proof, MODEL, '/api/chat', body, prepared=True)
        self.assertEqual(missing.exception.reason_code, 'invalid_warm_admission')
        prepared = n.clamp_request('/api/chat', 'application/json', body)
        self.broker.validate_warm_body(proof, MODEL, '/api/chat', prepared, prepared=True)
        spoofed = json.dumps({'model': MODEL, 'options': {'num_batch': 2048}}).encode()
        with self.assertRaises(n.PermanentCapacityError) as conflicting:
            self.broker.validate_warm_body(proof, MODEL, '/api/chat', spoofed)
        self.assertEqual(conflicting.exception.reason_code, 'invalid_warm_admission')

    def test_openai_rejects_model_parameter_that_prevents_the_admitted_context(self):
        self.show_parameters = 'temperature 0.2\nnum_ctx 8192\n'
        self.broker._model_profile(MODEL)
        body = json.dumps({'model': MODEL}).encode()
        native = json.loads(n.clamp_request('/api/chat', 'application/json', body))
        self.assertEqual(native['options']['num_ctx'], MAXIMUM)
        for path in ('/v1/chat/completions', '/v1/completions', '/v1/responses'):
            with self.subTest(path=path), self.assertRaises(n.PermanentCapacityError) as raised:
                n.clamp_request(path, 'application/json', body)
            self.assertEqual(raised.exception.reason_code, 'model_context_openai_mismatch')

    def test_non_object_options_cannot_bypass_context_validation(self):
        self.show_parameters = 'num_ctx 8192\n'
        for path in ('/api/chat', '/api/generate', '/v1/chat/completions', '/v1/completions', '/v1/responses'):
            for options in ([], 'ignored-by-openai', 17, True):
                with self.subTest(path=path, options=options), self.assertRaises(n.PermanentCapacityError) as raised:
                    n.clamp_request(path, 'application/json',
                                    json.dumps({'model': MODEL, 'options': options}).encode())
                self.assertEqual(raised.exception.status, 400)
                self.assertEqual(raised.exception.reason_code, 'invalid_model_options')

    def test_metadata_resolution_rejects_a_tag_replaced_during_show(self):
        backend = self.backend

        def replace_after_show(method, path, payload=None, **kwargs):
            result = backend(method, path, payload, **kwargs)
            if path == '/api/show':
                self.tag['digest'] = 'd' * 64
            return result

        with mock.patch.object(n, 'backend_json', side_effect=replace_after_show):
            with self.assertRaises(n.CapacityError) as raised:
                self.broker._model_profile(MODEL)
        self.assertEqual(raised.exception.reason_code, 'model_context_identity_changed')
        self.assertNotIn(MODEL, n.RESOLVED_MODEL_CONTEXT_PROFILES)

    def test_automatic_runtime_attestation_rejects_a_silently_reduced_context(self):
        self.broker._model_profile(MODEL)
        for context in (8192, MAXIMUM * 2):
            with self.subTest(context=context), self.assertRaises(n.PermanentCapacityError) as raised:
                n.verified_model_context(MODEL, [{'name': MODEL, 'digest': DIGEST, 'context_length': context}])
            self.assertEqual(raised.exception.reason_code, 'model_context_runtime_mismatch')
        self.assertEqual(n.verified_model_context(MODEL, [{'name': MODEL, 'digest': DIGEST, 'context_length': MAXIMUM}]), MAXIMUM)

    def test_runtime_artifact_must_match_the_digest_used_for_memory_admission(self):
        self.broker._model_profile(MODEL)
        for digest in (None, 'd' * 64):
            with self.subTest(digest=digest), self.assertRaises(n.PermanentCapacityError):
                n.verified_model_context(MODEL, [{
                    'name': MODEL, 'digest': digest, 'context_length': MAXIMUM,
                }])

    def test_automatic_replacement_rebinds_maximum_to_the_new_exact_digest(self):
        n.resolve_model_context_profile(MODEL, self.tag)
        self.tag['digest'] = 'd' * 64
        self.info['llama.context_length'] = 65536
        n.resolve_model_context_profile(MODEL, self.tag)
        resolution = n.MODEL_CONTEXT_RESOLUTIONS[MODEL]
        self.assertEqual(resolution['model_digest'], self.tag['digest'])
        self.assertEqual(resolution['context_length'], 65536)

    def resident_lane(self):
        self.broker._model_profile(MODEL)
        now = n.time.time()
        profile = copy.deepcopy(n.effective_model_context_profile(MODEL))
        lane = n.Lane('old-artifact', 'managed', '127.0.0.1', 1, 'GPU-context',
                      MODEL, 2, 40000, now, now, process=mock.Mock(pid=999999),
                      resolved_context_length=MAXIMUM, context_profile=profile)
        self.broker.lanes[lane.lane_id] = lane
        return lane, profile

    def replace_artifact(self):
        self.tag['digest'] = 'd' * 64
        self.info['llama.context_length'] = 65536
        n.resolve_model_context_profile(MODEL, self.tag)

    def test_resident_lane_keeps_its_admitted_profile_and_cannot_route_after_retag(self):
        lane, profile = self.resident_lane()
        with mock.patch.object(n, 'process_group_alive', return_value=True), mock.patch.object(
            n, 'foreign_gpu_usage', return_value={}
        ):
            self.assertIs(self.broker._select_lane_locked(MODEL, True), lane)
            self.replace_artifact()
            self.assertIsNone(self.broker._select_lane_locked(MODEL, True))
            self.assertEqual(lane.public_summary()['context_profile'], profile)
        self.assertEqual(lane.reserved_mib, 40000)

    def test_retained_body_uses_selected_lane_context_instead_of_stale_body_context(self):
        lane, _ = self.resident_lane()
        for path in ('/api/chat', '/api/generate'):
            for stale_context in (8192, MAXIMUM * 2):
                with self.subTest(path=path, stale_context=stale_context):
                    prepared = json.loads(self.broker.prepare_managed_body(lane, path,
                        json.dumps({'model': MODEL, 'options': {'num_ctx': stale_context}}).encode()))
                    self.assertEqual(prepared['options']['num_ctx'], MAXIMUM)
                    self.assertEqual(prepared['keep_alive'], -1)

    def test_body_is_not_forwarded_if_selected_lane_identity_changes_after_admission(self):
        lane, _ = self.resident_lane()
        self.replace_artifact()
        body = json.dumps({'model': MODEL, 'options': {'num_ctx': MAXIMUM}}).encode()
        for path in ('/api/chat', '/api/generate', '/v1/chat/completions', '/v1/responses'):
            with self.subTest(path=path), self.assertRaises(n.CapacityError) as raised:
                self.broker.prepare_managed_body(lane, path, body)
            self.assertEqual(raised.exception.reason_code, 'model_context_identity_changed')
            self.assertTrue(raised.exception.retryable)

    def test_retained_openai_body_rechecks_captured_model_context_compatibility(self):
        lane, _ = self.resident_lane()
        lane.openai_context_compatible = False
        body = json.dumps({'model': MODEL}).encode()
        for path in ('/v1/chat/completions', '/v1/completions', '/v1/responses'):
            with self.subTest(path=path), self.assertRaises(n.PermanentCapacityError) as raised:
                self.broker.prepare_managed_body(lane, path, body)
            self.assertEqual(raised.exception.reason_code, 'model_context_openai_mismatch')

    def test_busy_retagged_lane_retains_reservation_and_is_never_stopped_or_reused(self):
        lane, profile = self.resident_lane()
        lane.in_flight = 1
        self.replace_artifact()
        with mock.patch.object(n, 'process_group_alive', return_value=True), mock.patch.object(
            n, 'require_gpu_health'
        ), mock.patch.object(n, 'foreign_gpu_usage', return_value={}), mock.patch.object(
            self.broker, '_stop_lanes'
        ) as stop, mock.patch.object(self.broker, '_spawn_lane') as spawn:
            with self.assertRaises(n.CapacityError) as raised:
                self.broker.ensure_capacity(MODEL, 1, gpu_uuids=('GPU-context',))
        self.assertEqual(raised.exception.reason_code, 'model_context_identity_changed')
        self.assertTrue(raised.exception.retryable)
        self.assertIs(self.broker.lanes[lane.lane_id], lane)
        self.assertEqual(lane.context_profile, profile)
        self.assertEqual(lane.in_flight, 1)
        self.assertEqual(lane.reserved_mib, 40000)
        stop.assert_not_called()
        spawn.assert_not_called()

    def test_profile_change_after_admission_blocks_spawn_before_any_process_starts(self):
        required, capabilities = self.broker._model_profile(MODEL)
        admitted = copy.deepcopy(n.effective_model_context_profile(MODEL))
        self.replace_artifact()
        with mock.patch.object(n, 'require_gpu_health'), mock.patch.object(
            self.broker, '_require_safe_gpu_transition'
        ), mock.patch.object(n.os, 'access', return_value=True), mock.patch.object(
            self.broker, '_available_port_locked', return_value=12345
        ), mock.patch.object(n.subprocess, 'Popen') as start:
            with self.assertRaises(n.CapacityError) as raised:
                self.broker._spawn_lane(MODEL, 'GPU-context', required, capabilities, '',
                                        expected_profile=admitted)
        self.assertEqual(raised.exception.reason_code, 'model_context_identity_changed')
        self.assertTrue(raised.exception.retryable)
        start.assert_not_called()

    def test_idle_retagged_lane_must_stop_before_replacement_starts(self):
        lane, _ = self.resident_lane()
        self.replace_artifact()
        order = []

        def stop_old(lanes, reason):
            self.assertEqual(lanes, [lane])
            order.append('stop-old')
            self.broker.lanes.pop(lane.lane_id)
            return []

        def spawn_new(*args, **kwargs):
            self.assertEqual(order, ['stop-old'])
            order.append('start-new')
            now = n.time.time()
            replacement = n.Lane('new-artifact', 'managed', '127.0.0.1', 2, 'GPU-context',
                MODEL, 2, args[2], now, now, process=mock.Mock(pid=999998),
                resolved_context_length=65536,
                context_profile=copy.deepcopy(n.effective_model_context_profile(MODEL)))
            self.broker.lanes[replacement.lane_id] = replacement
            return replacement

        devices = [{'uuid': 'GPU-context', 'total_mib': 65536, 'free_mib': 65536}]
        with mock.patch.object(n, 'process_group_alive', return_value=True), mock.patch.object(
            n, 'require_gpu_health'
        ), mock.patch.object(n, 'foreign_gpu_usage', return_value={}), mock.patch.object(
            n, 'gpu_snapshot', return_value=devices
        ), mock.patch.object(n, 'host_memory_snapshot', return_value={}), mock.patch.object(
            self.broker, '_placement_devices', return_value=devices
        ), mock.patch.object(self.broker, '_stop_lanes', side_effect=stop_old), mock.patch.object(
            self.broker, '_spawn_lane', side_effect=spawn_new
        ):
            result = self.broker.ensure_capacity(MODEL, 1, gpu_uuids=('GPU-context',))
        self.assertEqual(order, ['stop-old', 'start-new'])
        self.assertEqual(result['admitted_parallel'], 2)
        self.assertEqual(result['lanes'][0]['context_profile']['model_digest'], 'd' * 64)

    def test_missing_kv_geometry_cannot_authorize_unbounded_maximum(self):
        self.info.pop('llama.block_count')
        with self.assertRaises(n.PermanentCapacityError) as raised:
            self.broker._model_profile(MODEL)
        self.assertEqual(raised.exception.reason_code, 'model_context_memory_unverified')
        self.assertNotIn(MODEL, n.RESOLVED_MODEL_CONTEXT_PROFILES)

    def test_missing_artifact_digest_cannot_bind_automatic_context(self):
        self.tag.pop('digest')
        with self.assertRaises(n.PermanentCapacityError):
            self.broker._model_profile(MODEL)
        self.assertNotIn(MODEL, n.RESOLVED_MODEL_CONTEXT_PROFILES)

    def test_cold_inkling_distinguishes_reserved_vram_from_physical_limits(self):
        self.info = copy.deepcopy(INKLING_INFO)
        self.tag['size'] = 21 * 1024**3
        gpus = ['GPU-large-0', 'GPU-large-1', 'GPU-large-2']
        for total_mib, expected in ((81920, 'reclaimable_placement_wait'),
                                    (16384, 'model_exceeds_gpu_capacity')):
            with self.subTest(total_mib=total_mib):
                devices = [{'uuid': gpu, 'total_mib': total_mib, 'free_mib': 2048} for gpu in gpus]
                with mock.patch.multiple(n, SELECTED_GPUS=gpus, POOL_INSTANCE_PARALLEL=1), \
                        mock.patch.object(n, 'gpu_snapshot', return_value=devices), \
                        mock.patch.object(n, 'require_gpu_health'), \
                        mock.patch.object(n, 'foreign_gpu_usage', return_value={}), \
                        mock.patch.object(self.broker, '_placement_devices', return_value=devices), \
                        mock.patch.object(self.broker, '_spawn_lane') as start:
                    with self.assertRaises(n.CapacityError) as raised:
                        self.broker.ensure_capacity(MODEL, 1, request_path='/api/chat')
                self.assertEqual(raised.exception.reason_code, expected)
                self.assertEqual(raised.exception.retryable, total_mib == 81920)
                self.assertEqual(raised.exception.status, 503 if total_mib == 81920 else 422)
                self.assertNotIn(MODEL, n.CAPACITY_FIT_CONTEXTS)
                start.assert_not_called()

    def test_kv_memory_requirement_blocks_placement_before_any_model_start(self):
        device = {'uuid': 'GPU-context', 'total_mib': 16384, 'free_mib': 16384}
        with mock.patch.object(n, 'gpu_snapshot', return_value=[device]), mock.patch.object(
            n, 'require_gpu_health'
        ), mock.patch.object(n, 'foreign_gpu_usage', return_value={}), mock.patch.object(
            self.broker, '_spawn_lane'
        ) as start:
            with self.assertRaises(n.PermanentCapacityError) as raised:
                self.broker.ensure_capacity(MODEL, 1, gpu_uuids=('GPU-context',))
        self.assertEqual(raised.exception.reason_code, 'model_exceeds_gpu_capacity')
        self.assertIn('requires', str(raised.exception))
        self.assertEqual(n.MODEL_CONTEXT_RESOLUTIONS[MODEL]['model_max_context'], MAXIMUM)
        start.assert_not_called()


@unittest.skipUnless(FIXTURE_BIN, 'requires CPU fixture binary directory')
class OpenAIChatBridgeTests(unittest.TestCase):
    def test_request_translation_preserves_conversation_tools_and_sampling(self):
        tools = [{'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}}]
        native, meta = n.openai_chat_to_native({
            'model': 'm', 'stream': True, 'stream_options': {'include_usage': True},
            'temperature': 0.2, 'max_completion_tokens': 9, 'stop': 'END', 'seed': 4,
            'response_format': {'type': 'json_object'}, 'reasoning_effort': 'none', 'tools': tools,
            'options': {'num_batch': 4096, 'num_gpu': 99}, 'keep_alive': 0,
            'messages': [
                {'role': 'developer', 'content': 'sys'},
                {'role': 'user', 'content': [{'type': 'text', 'text': 'look '},
                                             {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QUJD'}}]},
                {'role': 'assistant', 'content': None, 'reasoning_content': 'hmm', 'tool_calls': [
                    {'id': 'call_1', 'type': 'function', 'function': {'name': 'read', 'arguments': '{"p":1}'}}]},
                {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'data'},
            ],
        })
        self.assertEqual(meta, {'model': 'm', 'stream': True, 'include_usage': True, 'return_progress': False})
        self.assertEqual(native['options'], {'temperature': 0.2, 'seed': 4, 'num_predict': 9, 'stop': ['END']})
        self.assertNotIn('keep_alive', native)
        self.assertEqual(native['format'], 'json')
        self.assertIs(native['think'], False)
        self.assertEqual(native['tools'], tools)
        self.assertEqual(native['messages'], [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': 'look ', 'images': ['QUJD']},
            {'role': 'assistant', 'content': '', 'thinking': 'hmm',
             'tool_calls': [{'function': {'name': 'read', 'arguments': {'p': 1}}}]},
            {'role': 'tool', 'content': 'data', 'tool_name': 'read'},
        ])

    def test_invalid_requests_are_client_errors(self):
        for payload in ({'messages': 'x'}, {'messages': [], 'n': 2},
                        {'messages': [{'role': 'wizard', 'content': ''}]},
                        {'messages': [{'role': 'user', 'content': [
                            {'type': 'image_url', 'image_url': {'url': 'https://example.invalid/a.png'}}]}]},
                        {'messages': [{'role': 'assistant', 'tool_calls': [
                            {'function': {'name': 'f', 'arguments': '{bad'}}]}]}):
            with self.subTest(payload=payload), self.assertRaises(n.PermanentCapacityError) as raised:
                n.openai_chat_to_native(payload)
            self.assertEqual(raised.exception.status, 400)
            self.assertEqual(raised.exception.reason_code, 'invalid_openai_request')

    def test_stream_translation_emits_tool_calls_finish_and_done(self):
        bridge = n.OpenAIChatBridge({'model': 'm', 'stream': True})
        first = bridge.stream_events(b'{"message":{"role":"assistant","thinking":"t"},"done":false}')
        second = bridge.stream_events(json.dumps({'message': {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': 'f', 'arguments': {'a': 1}}}]}, 'done': True, 'done_reason': 'stop'}).encode())
        events = [line[6:] for line in (first + second).decode().splitlines() if line.startswith('data: ')]
        self.assertEqual(events[-1], '[DONE]')
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual(chunks[0]['choices'][0]['delta'], {'role': 'assistant', 'reasoning': 't'})
        self.assertEqual(chunks[1]['choices'][0]['delta']['tool_calls'][0]['function'],
                         {'name': 'f', 'arguments': '{"a":1}'})
        self.assertEqual(chunks[-1]['choices'][0]['finish_reason'], 'tool_calls')
        self.assertEqual(bridge.stream_end(), b'')

    def test_default_num_predict_preserves_explicit_budgets(self):
        lane = mock.Mock(kind="managed", model="m:latest", context_profile=None)
        lane.context_profile_matches.return_value = True
        with mock.patch.dict(n.MODEL_DEFAULT_NUM_PREDICT, {"m:latest": 1024}):
            for options, expected in (({}, 1024), ({"num_predict": -1}, -1), ({"num_predict": 8}, 8)):
                result = n.Broker.prepare_managed_body(None, lane, "/api/chat", json.dumps({
                    "model": "m:latest", "options": options,
                }).encode())
                self.assertEqual(json.loads(result)["options"]["num_predict"], expected)

    def test_native_eof_cannot_complete_a_partial_answer(self):
        bridge = n.OpenAIChatBridge({"model": "m", "stream": True})
        partial = bridge.stream_events(b'{"message":{"content":"The final answer is only"},"done":false}')
        self.assertIn(b"The final answer is only", partial)
        end = bridge.stream_end()
        self.assertIn(b'"code":"backend_incomplete_response"', end)
        self.assertNotIn(b"[DONE]", end)
        self.assertNotIn(b'"finish_reason":"stop"', end)

    def test_prefill_progress_is_forwarded_before_chat_deltas(self):
        native, meta = n.openai_chat_to_native({
            'model': 'm', 'stream': True, 'messages': [], 'return_progress': True,
        })
        self.assertIs(native['return_progress'], True)
        bridge = n.OpenAIChatBridge(meta)
        progress = {'total': 300, 'cache': 100, 'processed': 120, 'time_ms': 42}
        frame = bridge.stream_events(json.dumps({'prompt_progress': progress}).encode())
        event = json.loads(frame.decode().removeprefix('data: ').strip())
        self.assertEqual(event['prompt_progress'], progress)
        self.assertEqual(event['choices'], [])
        self.assertFalse(bridge.role_sent)
        self.assertFalse(bridge.finished)

    def test_backend_errors_are_rendered_in_openai_shape(self):
        bridge = n.OpenAIChatBridge({'model': 'm'})
        self.assertEqual(bridge.error_body(400, b'{"error":"bad"}')['error']['message'], 'bad')
        self.assertEqual(bridge.error_body(500, b'boom')['error']['type'], 'api_error')
        events = bridge.stream_events(b'{"error":"runner died"}').decode()
        self.assertIn('runner died', events)
        self.assertTrue(events.endswith('data: [DONE]\n\n'))


class GpuTetrisPlannerTests(unittest.TestCase):
    def item(self, key, kind, gpu, mib, minimum=None, destinations=('g0', 'g1', 'g2')):
        return n.TetrisItem(key, kind, gpu, mib, mib if minimum is None else minimum, destinations)

    def test_existing_room_needs_no_moves(self):
        plan = n.plan_tetris_moves(['g0'], {'g0': 50000}, [], 40000)
        self.assertEqual(plan['moves'], [])

    def test_prefers_moving_a_lane_over_a_flexible_lease(self):
        free = {'g0': 47091, 'g1': 9984, 'g2': 24576}
        items = [self.item('lane:a', 'lane', 'g0', 26329, 20000),
                 self.item('lease:c', 'lease', 'g1', 16000)]
        plan = n.plan_tetris_moves(['g0', 'g1', 'g2'], free, items, 55521)
        self.assertEqual(plan['gpu'], 'g0')
        self.assertEqual([(m['key'], m['to'], m['need_mib']) for m in plan['moves']],
                         [('lane:a', 'g2', 20000)])

    def test_full_size_is_kept_when_destination_has_room(self):
        free = {'g0': 10000, 'g1': 40000}
        plan = n.plan_tetris_moves(['g0'], free, [self.item('lane:a', 'lane', 'g0', 30000, 8000, ('g0', 'g1'))],
                                   35000)
        self.assertEqual(plan['moves'][0]['need_mib'], 30000)

    def test_cascade_moves_a_lease_to_make_room_for_a_lane(self):
        free = {'g0': 20000, 'g1': 5000, 'g2': 20000}
        items = [self.item('lane:a', 'lane', 'g0', 20000, destinations=('g1',)),
                 self.item('lease:c', 'lease', 'g1', 16000, destinations=('g2',))]
        plan = n.plan_tetris_moves(['g0'], free, items, 40000)
        ordered = n.order_tetris_moves(free, plan['moves'])
        self.assertEqual([m['key'] for m in ordered], ['lease:c', 'lane:a'])

    def test_unmovable_or_ineligible_work_yields_no_plan(self):
        free = {'g0': 20000, 'g1': 5000}
        self.assertIsNone(n.plan_tetris_moves(
            ['g0'], free, [self.item('lane:a', 'lane', 'g0', 20000, destinations=('g1',))], 40000))
        self.assertIsNone(n.plan_tetris_moves(
            ['g0'], free, [self.item('lease:c', 'lease', 'g0', 30000, destinations=())], 40000))

    def test_move_limit_is_respected(self):
        free = {'g0': 0, 'g1': 100000}
        items = [self.item(f'lane:{i}', 'lane', 'g0', 10000, destinations=('g1',)) for i in range(4)]
        self.assertIsNone(n.plan_tetris_moves(['g0'], free, items, 40000, max_moves=3))
        self.assertEqual(len(n.plan_tetris_moves(['g0'], free, items, 40000, max_moves=4)['moves']), 4)


class ModelContextIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = pathlib.Path(__file__).with_name('test-negotiator-pool.py')
        loader = importlib.machinery.SourceFileLoader('context_pool_fixture', str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.pool = importlib.util.module_from_spec(spec)
        sys.modules[loader.name] = cls.pool
        loader.exec_module(cls.pool)

    def test_automatic_context_is_admitted_and_attested_through_managed_http(self):
        p = self.pool
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True, max_context=8192) as case:
            code, discovery, _ = p.http_json(case.proxy_port, 'GET',
                '/.well-known/ollama-unify-gpu-negotiator?model=' + p.MODEL)
            self.assertEqual(code, 200, discovery)
            policy = discovery['context_policy']
            self.assertEqual(policy['managed_context_policy'], 'verified_model_maximum')
            self.assertEqual(policy['legacy_backend_max_context'], 8192)
            self.assertEqual(policy['model_profiles'][p.MODEL]['context_length'], MAXIMUM)
            resolution = policy['model_context_resolutions'][p.MODEL]
            self.assertEqual(resolution['model_max_context'], MAXIMUM)
            self.assertEqual(resolution['model_digest'], p.MODEL_DIGEST)
            self.assertFalse(resolution['limit_reason'])
            self.assertFalse([event for event in p.events(case.event_log) if event['kind'] == 'start'])
            code, capacity, _ = case.capacity(p.MODEL)
            self.assertEqual(code, 200, capacity)
            lane = capacity['lanes'][0]
            self.assertEqual(lane['resolved_context_length'], MAXIMUM)
            self.assertGreater(lane['reserved_mib'], 2048)
            started = next(event for event in p.events(case.event_log) if event['kind'] == 'start')
            self.assertEqual(started['context_length'], MAXIMUM)
            for path in ('/api/chat', '/v1/chat/completions'):
                request_id = 'automatic-' + path
                code, result, _ = p.http_json(case.proxy_port, 'POST', path, {
                    'model': p.MODEL, 'stream': False, 'mock_request_id': request_id,
                    'messages': [{'role': 'user', 'content': 'CPU fixture'}],
                    'options': {'num_ctx': 8192},
                })
                self.assertEqual(code, 200, result)
                request = next(event for event in p.request_events(case.event_log)
                               if event['request_id'] == request_id)
                self.assertEqual(request['options']['num_ctx'], MAXIMUM)

    def test_inkling_managed_warmup_and_native_inference_use_the_admitted_batch(self):
        p = self.pool
        context = 32768
        with mock.patch.dict(os.environ, {'OLLAMA_UNIFY_CONTEXT_HARD_LIMIT': str(context)}):
            with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                               model_info=INKLING_INFO) as case:
                code, capacity, _ = case.capacity(p.MODEL)
                self.assertEqual(code, 200, capacity)
                lane = capacity['lanes'][0]
                self.assertEqual(lane['resolved_context_length'], context)
                self.assertEqual(lane['context_profile']['model_digest'], p.MODEL_DIGEST)
                self.assertGreaterEqual(lane['reserved_mib'], 8960)
                started = next(event for event in p.events(case.event_log)
                               if event['kind'] == 'start')
                self.assertEqual(started['context_length'], context)
                warm = next(event for event in p.events(case.event_log)
                            if event['kind'] == 'request' and event['model'] == p.MODEL
                            and event['path'] == '/api/generate')
                self.assertEqual(warm['options']['num_batch'], 128)
                self.assertEqual(warm['options']['num_predict'], 0)
                for path in ('/api/chat', '/api/generate'):
                    with self.subTest(path=path):
                        code, result, _ = p.http_json(case.proxy_port, 'POST', path, {
                            'model': p.MODEL, 'stream': False, 'mock_request_id': path,
                        })
                        self.assertEqual(code, 200, result)
                        request = next(event for event in p.request_events(case.event_log)
                                       if event['request_id'] == path)
                        self.assertEqual(request['options']['num_batch'], 128)
                        self.assertEqual(request['options']['num_ctx'], context)
                gpu_uuids = lane['gpu_uuids']
                code, proof, _ = p.http_json(case.proxy_port, 'POST',
                    '/.well-known/ollama-unify-gpu-negotiator/capacity', {
                        'model': p.MODEL, 'parallel': 1, 'gpu_uuids': gpu_uuids,
                        'endpoint': '/api/chat', 'warm_admission_proof': True,
                    })
                self.assertEqual(code, 200, proof)
                code, result, _ = p.http_json(case.proxy_port, 'POST', '/api/chat', {
                    'model': p.MODEL, 'stream': False, 'mock_request_id': 'certified-inkling',
                }, extra_headers={
                    'X-Ollama-Unify-GPU-UUIDs': ','.join(gpu_uuids),
                    'X-Ollama-Unify-Warm-Admission': json.dumps(proof['warm_admission']),
                })
                self.assertEqual(code, 200, result)
                certified = next(event for event in p.request_events(case.event_log)
                                 if event['request_id'] == 'certified-inkling')
                self.assertEqual(certified['options']['num_batch'], 128)
                self.assertEqual(certified['options']['num_ctx'], context)

    def test_inkling_cold_chat_fits_a_single_gpu_in_the_full_ordered_allowlist(self):
        p = self.pool
        maximum = INKLING_INFO['inkling2_loop.context_length']
        gpu_uuids = ['GPU-large-2', 'GPU-large-0', 'GPU-large-1']
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                           model_info=INKLING_INFO) as case:
            self.assertGreater(n.estimate_model_context_memory(INKLING_INFO, maximum)['extra_vram_mib'],
                               3 * 81920)
            code, result, _ = p.http_json(case.proxy_port, 'POST', '/api/chat', {
                'model': p.MODEL, 'stream': False, 'mock_request_id': 'cold-inkling',
                'options': {'num_ctx': maximum},
            }, extra_headers={'X-Ollama-Unify-GPU-UUIDs': ','.join(gpu_uuids)})
            self.assertEqual(code, 200, result)
            start, = [event for event in p.events(case.event_log) if event['kind'] == 'start']
            self.assertEqual(start['gpu'], gpu_uuids[0])
            context = start['context_length']
            self.assertGreaterEqual(context, 32768)
            self.assertLess(context, maximum)
            self.assertEqual(context % 4096, 0)
            request = next(event for event in p.request_events(case.event_log)
                           if event['request_id'] == 'cold-inkling')
            self.assertEqual(request['options']['num_ctx'], context)
            self.assertEqual(request['options']['num_batch'], 128)
            code, capacity, _ = case.capacity(p.MODEL, gpu_uuids=gpu_uuids)
            self.assertEqual(code, 200, capacity)
            self.assertEqual(capacity['requested_gpu_uuids'], gpu_uuids)
            lane, = capacity['lanes']
            self.assertEqual(lane['gpu_uuids'], gpu_uuids[:1])
            self.assertEqual(lane['resolved_context_length'], context)
            self.assertEqual(lane['context_resolution']['limit_reason'], 'lease_capacity_fit')
            self.assertLessEqual(lane['reserved_mib'], 81920 - 4096)

    def test_qwen4_cold_native_chat_fits_and_uses_the_attested_gpu_context(self):
        p = self.pool
        maximum = QWEN4_INFO['qwen4exp.context_length']
        gpu_uuids = ['GPU-large-2']
        tag = {'name': p.MODEL, 'model': p.MODEL, 'size': 37307407360,
               'digest': DIGEST, 'capabilities': ['completion', 'vision', 'tools', 'thinking']}
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                           tags=[tag], model_info=QWEN4_INFO) as case:
            headers = {'X-Ollama-Unify-GPU-UUIDs': ','.join(gpu_uuids)}
            code, result, _ = p.http_json(case.proxy_port, 'POST', '/api/chat', {
                'model': p.MODEL, 'stream': False, 'options': {'draft_num_predict': 4},
            }, extra_headers=headers)
            self.assertEqual((code, result['reason_code']), (400, 'invalid_model_options'))
            self.assertFalse([event for event in p.events(case.event_log) if event['kind'] == 'start'])

            code, result, _ = p.http_json(case.proxy_port, 'POST', '/api/chat', {
                'model': p.MODEL, 'stream': False, 'mock_request_id': 'cold-qwen4',
                'options': {'num_ctx': maximum},
            }, extra_headers=headers)
            self.assertEqual(code, 200, result)
            code, capacity, _ = case.capacity(p.MODEL, gpu_uuids=gpu_uuids)
            self.assertEqual(code, 200, capacity)
            lane, = capacity['lanes']
            context = lane['resolved_context_length']
            self.assertGreaterEqual(context, 32768)
            self.assertLess(context, maximum)
            self.assertEqual(lane['gpu_uuids'], gpu_uuids)
            self.assertEqual(lane['context_resolution']['limit_reason'], 'lease_capacity_fit')
            self.assertLessEqual(lane['reserved_mib'], 81920 - 4096)
            request = next(event for event in p.request_events(case.event_log)
                           if event['request_id'] == 'cold-qwen4')
            self.assertEqual(request['options']['num_ctx'], context)
            self.assertEqual(request['options']['num_batch'], 128)
            self.assertEqual(request['options']['draft_num_predict'], 0)

    def test_inkling_explicit_group_does_not_fit_a_single_gpu(self):
        p = self.pool
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                           model_info=INKLING_INFO) as case:
            code, result, _ = p.http_json(case.proxy_port, 'POST',
                '/.well-known/ollama-unify-gpu-negotiator/capacity', {
                    'model': p.MODEL, 'parallel': 1,
                    'gpu_uuids': ['GPU-large-2', 'GPU-large-0', 'GPU-large-1'],
                    'placement': 'exclusive_group',
                })
            self.assertEqual(code, 422, result)
            self.assertEqual(result['reason_code'], 'model_exceeds_gpu_capacity')
            self.assertFalse([event for event in p.events(case.event_log) if event['kind'] == 'start'])

    def test_full_window_single_runner_waits_for_its_leased_gpu(self):
        p = self.pool
        maximum = QWEN4_INFO['qwen4exp.context_length']
        gpu_uuids = ['GPU-large-2']
        tag = {'name': p.MODEL, 'model': p.MODEL, 'size': 37307407360,
               'digest': DIGEST, 'capabilities': ['completion']}
        with tempfile.TemporaryDirectory() as tmp:
            cache = pathlib.Path(tmp, 'learned-residency.json')
            env = {
                'OLLAMA_UNIFY_CONTEXT_FIT_EXEMPT': json.dumps([p.MODEL]),
                'OLLAMA_UNIFY_SINGLE_RUNNER_PARALLEL': json.dumps({p.MODEL: 2}),
                'OLLAMA_UNIFY_LEARN_RESIDENCY': '1',
                'OLLAMA_UNIFY_LEARNED_RESIDENCY': str(cache),
            }
            with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                               tags=[tag], model_info=QWEN4_INFO, extra_env=env) as case:
                code, result, _ = case.capacity(p.MODEL, parallel=2)
                self.assertEqual((code, result['reason_code']), (422, 'model_exceeds_gpu_capacity'))
                self.assertFalse([event for event in p.events(case.event_log) if event['kind'] == 'start'])

            cache.write_text(json.dumps({
                'schema': 'io.ollama-unify.learned-residency.v1',
                'models': {p.MODEL: {'digest': DIGEST, 'context_length': maximum,
                                     'extra_mib': 180736, 'observed_mib': 54494, 'parallel': 2}},
            }))
            with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                               tags=[tag], model_info=QWEN4_INFO, extra_env=env) as case:
                lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'placement-test',
                                                     'gpu_uuids': gpu_uuids, 'requested_mib': 30000,
                                                     'ttl': 60})['lease']
                self.assertTrue(p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})['ok'])
                code, result, _ = case.capacity(p.MODEL, parallel=2, gpu_uuids=gpu_uuids)
                self.assertEqual(code, 503, result)
                self.assertEqual(result['reason_code'], 'lane_capacity_wait')
                self.assertFalse([event for event in p.events(case.event_log) if event['kind'] == 'start'])

                self.assertTrue(p.control(case.socket_path, {'action': 'release', 'token': lease['token']})['ok'])
                code, result, _ = case.capacity(p.MODEL, parallel=2, gpu_uuids=gpu_uuids)
                self.assertEqual(code, 200, result)
                lane, = result['lanes']
                self.assertEqual(lane['resolved_context_length'], maximum)
                self.assertEqual(lane['parallel'], 2)
                self.assertEqual(lane['gpu_uuids'], gpu_uuids)

    def test_repacking_cannot_offer_a_shorter_window_for_an_exempt_model(self):
        p = self.pool
        with mock.patch.object(n, 'CONTEXT_FIT_EXEMPT', {p.MODEL}), \
                mock.patch.object(n, 'effective_model_context_profile') as read_profile:
            broker = n.Broker.__new__(n.Broker)
            self.assertIsNone(broker._reservation_at_context(p.MODEL, 61992, 32768))
            read_profile.assert_not_called()

    def test_cold_inkling_retains_request_until_an_eligible_gpu_fits(self):
        p = self.pool
        gpus = ['GPU-large-0', 'GPU-large-1', 'GPU-large-2']
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True, model_info=INKLING_INFO,
                           request_detached_ttl=8) as case:
            leases = {}
            for gpu in gpus:
                lease = p.control(case.socket_path, {
                    'action': 'acquire', 'owner': 'inkling-capacity-fixture-' + gpu,
                    'gpu_uuids': [gpu], 'requested_mib': 78000, 'ttl': 30,
                })['lease']
                leases[gpu] = lease['token']
                p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})

            logical_id = 'turn:inkling-cold-retained'
            code, result, _ = p.http_json(case.proxy_port, 'POST', '/api/chat', {
                'model': p.MODEL, 'stream': False, 'mock_request_id': 'inkling-cold-retained',
                'options': {'num_ctx': 135168},
            }, extra_headers={'X-Ollama-Unify-Logical-Request-Id': logical_id,
                              'X-Ollama-Unify-Admission-Wait-Ms': '1000'})
            self.assertEqual(code, 503, result)
            self.assertEqual(result['reason_code'], 'queue_admission_timeout')
            self.assertEqual(result['cause_reason_code'], 'reclaimable_placement_wait')
            self.assertIs(result['admission_retained'], True)
            self.assertFalse([event for event in p.events(case.event_log) if event['kind'] == 'start'])

            p.control(case.socket_path, {'action': 'release', 'token': leases['GPU-large-1']})
            code, result, _ = p.resume_chat(case.proxy_port, logical_id)
            self.assertEqual(code, 200, result)
            start, = [event for event in p.events(case.event_log) if event['kind'] == 'start']
            self.assertEqual(start['gpu'], 'GPU-large-1')
            requests = [event for event in p.request_events(case.event_log)
                        if event['request_id'] == 'inkling-cold-retained']
            self.assertEqual(len(requests), 1)

    def test_inkling_unbudgeted_requests_are_rejected_before_runner_start(self):
        p = self.pool
        with mock.patch.dict(os.environ, {'OLLAMA_UNIFY_CONTEXT_HARD_LIMIT': '32768'}):
            with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                               model_info=INKLING_INFO) as case:
                for path, options, status, reason in (
                    ('/api/chat', {'num_batch': 2048}, 400, 'invalid_model_options'),
                ):
                    with self.subTest(path=path):
                        code, result, _ = p.http_json(case.proxy_port, 'POST', path, {
                            'model': p.MODEL, 'stream': False, 'options': options,
                            'mock_request_id': path,
                        })
                        self.assertEqual(code, status, result)
                        self.assertEqual(result['reason_code'], reason)
                self.assertFalse([event for event in p.events(case.event_log)
                                  if event['kind'] in ('request', 'start')])

    def test_openai_chat_is_bridged_to_native_with_the_verified_batch(self):
        p = self.pool
        with mock.patch.dict(os.environ, {'OLLAMA_UNIFY_CONTEXT_HARD_LIMIT': '32768'}):
            with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                               model_info=INKLING_INFO) as case:
                code, result, headers = p.http_json(case.proxy_port, 'POST', '/v1/chat/completions', {
                    'model': p.MODEL, 'stream': False, 'max_tokens': 64,
                    'messages': [{'role': 'user', 'content': 'hi'}],
                    'options': {'num_batch': 2048}, 'mock_request_id': 'openai-bridge',
                    'mock_message': {'role': 'assistant', 'content': 'hello', 'tool_calls': [
                        {'function': {'name': 'read', 'arguments': {'path': 'x'}}}]},
                })
                self.assertEqual(code, 200, result)
                self.assertEqual(headers.get('X-Ollama-Unify-Native-Bridge'), 'openai-chat')
                self.assertEqual(result['object'], 'chat.completion')
                choice, = result['choices']
                self.assertEqual(choice['finish_reason'], 'tool_calls')
                self.assertEqual(choice['message']['content'], 'hello')
                call, = choice['message']['tool_calls']
                self.assertEqual(call['function'], {'name': 'read', 'arguments': '{"path":"x"}'})
                self.assertEqual(result['usage'], {'prompt_tokens': 7, 'completion_tokens': 3,
                                                   'total_tokens': 10})
                request, = [event for event in p.request_events(case.event_log)
                            if event['request_id'] == 'openai-bridge']
                self.assertEqual(request['path'], '/api/chat')
                self.assertEqual(request['options']['num_batch'], 128)
                self.assertEqual(request['options']['num_ctx'], 32768)
                self.assertEqual(request['options']['num_predict'], 64)

                conn = http.client.HTTPConnection('127.0.0.1', case.proxy_port, timeout=10)
                conn.request('POST', '/v1/chat/completions', body=json.dumps({
                    'model': p.MODEL, 'stream': True, 'stream_options': {'include_usage': True},
                    'messages': [{'role': 'user', 'content': 'hi'}], 'mock_request_id': 'openai-stream',
                    'mock_stream': True, 'mock_stream_count': 2, 'mock_message': {},
                }), headers={'Content-Type': 'application/json'})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader('Content-Type'), 'text/event-stream')
                events = [line[6:] for line in response.read().decode().splitlines() if line.startswith('data: ')]
                conn.close()
                self.assertEqual(events[-1], '[DONE]')
                chunks = [json.loads(event) for event in events[:-1]]
                text = ''.join(chunk['choices'][0]['delta'].get('content', '')
                               for chunk in chunks if chunk['choices'])
                self.assertEqual(text, 'chunk-1chunk-2')
                self.assertEqual(chunks[0]['choices'][0]['delta']['role'], 'assistant')
                self.assertEqual([chunk['choices'][0]['finish_reason'] for chunk in chunks
                                  if chunk['choices'] and chunk['choices'][0]['finish_reason']], ['stop'])
                self.assertEqual(chunks[-1]['usage']['completion_tokens'], 2)
                stream_request, = [event for event in p.request_events(case.event_log)
                                   if event['request_id'] == 'openai-stream']
                self.assertEqual(stream_request['options']['num_batch'], 128)

                code, result, _ = p.http_json(case.proxy_port, 'POST', '/v1/chat/completions', {
                    'model': p.MODEL, 'messages': [{'role': 'user', 'content': 'hi'}],
                }, extra_headers={'X-Ollama-Unify-Logical-Request-Id': 'turn:bridge'})
                self.assertEqual(code, 400, result)
                self.assertEqual(result['reason_code'], 'openai_bridge_unsupported_control')

    def test_disconnected_chat_drains_and_keeps_the_shared_runner(self):
        p = self.pool
        with mock.patch.dict(os.environ, {'OLLAMA_UNIFY_CONTEXT_HARD_LIMIT': '32768'}):
            with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=1, instance_parallel=2,
                               auto_model_context=True, model_info=INKLING_INFO,
                               request_activity_ttl=0, request_cancel_grace=0.1) as case:
                lifecycle = case.status()['parallel_pool']['request_lifecycle']
                self.assertEqual(lifecycle['activity_ttl_seconds'], 0)
                self.assertEqual(lifecycle['managed_disconnect_drain_seconds'], 0)
                code, capacity, _ = case.capacity(p.MODEL, parallel=2)
                self.assertEqual(code, 200, capacity)
                lane, = capacity['lanes']
                for path in ('/api/chat', '/v1/chat/completions'):
                    with self.subTest(path=path):
                        is_bridge = path == '/v1/chat/completions'
                        options = dict(stream=True, mock_stream=True, mock_stream_count=5,
                                       mock_stream_interval=0.25, mock_message={},
                                       messages=[{'role': 'user', 'content': 'test'}]) if is_bridge else {}
                        with p.open_abandonable_chat(case.proxy_port, p.MODEL, path,
                                                     delay=0 if is_bridge else 1.2,
                                                     path=path, **options) as abandoned:
                            if is_bridge:
                                received = b''
                                while b'data: ' not in received:
                                    chunk = abandoned.recv(4096)
                                    self.assertTrue(chunk, received)
                                    received += chunk
                                self.assertIn(b'X-Ollama-Unify-Native-Bridge: openai-chat', received)
                            else:
                                p.wait_until(lambda: any(event.get('request_id') == path
                                             for event in p.request_events(case.event_log)),
                                             'native request to reach the backend')
                            p.reset_connection(abandoned)
                        status = p.wait_until(lambda: (status if (status := case.status())['parallel_pool']
                                              ['request_lifecycle']['detached'] else None),
                                              'disconnected request to drain')
                        self.assertEqual(p.managed_lanes(status)[0]['state'], 'ready')
                        code, result, headers = p.chat(case.proxy_port, p.MODEL, 'follower-' + path)
                        self.assertEqual(code, 200, result)
                        self.assertEqual(headers['X-Ollama-Unify-Lane'], lane['id'])
                        final = p.wait_until(lambda: (status if (status := case.status())['active_requests'] == 0
                                             else None), 'disconnected request to finish draining')
                        lifecycle = final['parallel_pool']['request_lifecycle']
                        self.assertEqual(lifecycle['cancelled_total'], 0)
                        self.assertEqual(lifecycle['forced_lane_stop_total'], 0)
                        self.assertEqual([item['id'] for item in p.managed_lanes(final)], [lane['id']])
                self.assertEqual(sum(event['kind'] == 'start' for event in p.events(case.event_log)), 1)

                code, result, _ = p.chat(case.proxy_port, p.MODEL, 'backend-reset', mock_backend_reset=True)
                self.assertEqual((code, result['reason_code']), (503, 'backend_transport_failed'))
                final = p.wait_until(lambda: (status if (status := case.status())['active_requests'] == 0
                                     else None), 'failed backend to release its slot')
                self.assertFalse(p.managed_lanes(final))
                self.assertEqual(final['parallel_pool']['request_lifecycle']['forced_lane_stop_total'], 1)

    def test_gpu_tetris_moves_an_idle_lane_instead_of_evicting_it(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': 'fixture-small:latest', 'model': 'fixture-small:latest', 'size': 20 * gib,
                 'capabilities': ['completion']},
                {'name': 'fixture-big:latest', 'model': 'fixture-big:latest', 'size': 60 * gib,
                 'capabilities': ['completion']}]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024) as case:
            for gpu, mib in (('GPU-large-1', 75000), ('GPU-large-2', 50000)):
                lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'fixed-' + gpu,
                                                     'gpu_uuids': [gpu], 'requested_mib': mib, 'ttl': 60})['lease']
                p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})
            code, small, _ = case.capacity('fixture-small:latest', gpu_uuids=['GPU-large-0'])
            self.assertEqual(code, 200, small)
            code, big, _ = case.capacity('fixture-big:latest')
            self.assertEqual(code, 200, big)
            placed = {lane['model']: lane['gpu_uuids'] for lane in p.managed_lanes(case.status())}
            self.assertEqual(placed, {'fixture-small:latest': ['GPU-large-2'],
                                      'fixture-big:latest': ['GPU-large-0']})
            observed = p.events(case.event_log)
            self.assertEqual(len([event for event in observed if event['kind'] == 'stop']), 1)
            self.assertEqual(len([event for event in observed if event['kind'] == 'start']), 3)

    def test_gpu_tetris_asks_a_cooperative_flexible_lease_to_relocate(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': 'fixture-big:latest', 'model': 'fixture-big:latest', 'size': 60 * gib,
                 'capabilities': ['completion']}]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024) as case:
            fixed = p.control(case.socket_path, {'action': 'acquire', 'owner': 'fixed-1',
                                                 'gpu_uuids': ['GPU-large-1'], 'requested_mib': 75000,
                                                 'ttl': 60})['lease']
            p.control(case.socket_path, {'action': 'ready', 'token': fixed['token']})
            fixed2 = p.control(case.socket_path, {'action': 'acquire', 'owner': 'fixed-2',
                                                  'gpu_uuids': ['GPU-large-2'], 'requested_mib': 40000,
                                                  'ttl': 60})['lease']
            p.control(case.socket_path, {'action': 'ready', 'token': fixed2['token']})
            flexible = p.control(case.socket_path, {
                'action': 'acquire', 'owner': 'flexible-worker', 'placement': 'flexible',
                'gpu_uuids': ['GPU-large-0', 'GPU-large-2'], 'requested_mib': 30000, 'ttl': 60})['lease']
            self.assertEqual(flexible['gpu_uuids'], ['GPU-large-0'])
            p.control(case.socket_path, {'action': 'ready', 'token': flexible['token']})
            moved = []

            def cooperative_owner():
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline and not moved:
                    beat = p.control(case.socket_path, {'action': 'heartbeat', 'token': flexible['token']})
                    move = beat.get('relocation')
                    if move:
                        result = p.control(case.socket_path, {'action': 'relocate', 'token': flexible['token'],
                                                              'handoff_id': move['handoff_id']})
                        p.control(case.socket_path, {'action': 'ready', 'token': flexible['token']})
                        moved.append(result['lease']['gpu_uuids'])
                    time.sleep(0.1)
            owner = threading.Thread(target=cooperative_owner, daemon=True)
            owner.start()
            code, big, _ = case.capacity('fixture-big:latest')
            owner.join(5)
            self.assertEqual(code, 200, big)
            self.assertEqual(moved, [['GPU-large-2']])
            self.assertEqual(big['lanes'][0]['gpu_uuids'], ['GPU-large-0'])
            leases = {lease['owner']: lease['gpu_uuids'] for lease in case.status()['leases']}
            self.assertEqual(leases['fixed-1'], ['GPU-large-1'])
            self.assertEqual(leases['flexible-worker'], ['GPU-large-2'])

    def test_gpu_tetris_shrinks_a_moved_lane_so_an_oversized_graph_model_fits(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': 'fixture-lane:latest', 'model': 'fixture-lane:latest', 'size': 8 * gib,
                 'capabilities': ['completion'], 'model_info': INFO},
                {'name': 'fixture-graph:latest', 'model': 'fixture-graph:latest', 'size': 30 * gib,
                 'capabilities': ['completion'], 'model_info': INKLING_INFO}]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024,
                           auto_model_context=True) as case:
            for gpu, mib in (('GPU-large-0', 20000), ('GPU-large-1', 75000), ('GPU-large-2', 60000)):
                lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'fixed-' + gpu,
                                                     'gpu_uuids': [gpu], 'requested_mib': mib, 'ttl': 60})['lease']
                p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})
            code, lane, _ = case.capacity('fixture-lane:latest', gpu_uuids=['GPU-large-0'])
            self.assertEqual(code, 200, lane)
            self.assertEqual(lane['lanes'][0]['resolved_context_length'], MAXIMUM)
            code, graph, _ = case.capacity('fixture-graph:latest')
            self.assertEqual(code, 200, graph)
            lanes = {item['model']: item for item in p.managed_lanes(case.status())}
            self.assertEqual(lanes['fixture-graph:latest']['gpu_uuids'], ['GPU-large-0'])
            moved = lanes['fixture-lane:latest']
            self.assertEqual(moved['gpu_uuids'], ['GPU-large-2'])
            self.assertLess(moved['resolved_context_length'], MAXIMUM)
            self.assertGreaterEqual(moved['resolved_context_length'], 32768)
            self.assertLessEqual(moved['reserved_mib'], 81920 - 3072 - 60000)

    def test_idle_lane_with_nowhere_to_move_yields_to_an_oversized_graph_model(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': 'fixture-lane:latest', 'model': 'fixture-lane:latest', 'size': 8 * gib,
                 'capabilities': ['completion'], 'model_info': INFO},
                {'name': 'fixture-graph:latest', 'model': 'fixture-graph:latest', 'size': 30 * gib,
                 'capabilities': ['completion'], 'model_info': INKLING_INFO}]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024,
                           auto_model_context=True) as case:
            for gpu, mib in (('GPU-large-0', 20000), ('GPU-large-1', 75000), ('GPU-large-2', 75000)):
                lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'fixed-' + gpu,
                                                     'gpu_uuids': [gpu], 'requested_mib': mib, 'ttl': 60})['lease']
                p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})
            code, lane, _ = case.capacity('fixture-lane:latest', gpu_uuids=['GPU-large-0'])
            self.assertEqual(code, 200, lane)
            started = time.monotonic()
            code, graph, _ = case.capacity('fixture-graph:latest')
            self.assertEqual(code, 200, graph)
            self.assertLess(time.monotonic() - started, 30)
            lanes = {item['model']: item for item in p.managed_lanes(case.status())}
            self.assertEqual(list(lanes), ['fixture-graph:latest'])
            self.assertEqual(lanes['fixture-graph:latest']['gpu_uuids'], ['GPU-large-0'])
            leases = {item['owner']: item['gpu_uuids'] for item in case.status()['leases']}
            self.assertEqual(len(leases), 3)

    def test_measured_residency_shrinks_the_reservation_and_admits_a_second_model(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': name, 'model': name, 'size': 30 * gib, 'capabilities': ['completion'],
                 'model_info': INFO} for name in ('fixture-a:latest', 'fixture-b:latest')]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=4096,
                           auto_model_context=True,
                           extra_env={'OLLAMA_UNIFY_LEARN_RESIDENCY': '1'}) as case:
            for gpu in ('GPU-large-1', 'GPU-large-2'):
                lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'pinned-' + gpu,
                                                     'gpu_uuids': [gpu], 'requested_mib': 70000, 'ttl': 60})['lease']
                p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})
            code, first, _ = case.capacity('fixture-a:latest', gpu_uuids=['GPU-large-0'])
            self.assertEqual(code, 200, first)
            lane = p.managed_lanes(case.status())[0]
            # 4096 MiB measured -> 110% + 2048 MiB margin, far below the 30 GiB estimate.
            self.assertEqual(lane['reserved_mib'], 4096 * 110 // 100 + 1 + 2048)
            with open(os.path.join(case.temp_dir, 'learned-residency.json')) as handle:
                learned = json.load(handle)['models']['fixture-a:latest']
            self.assertEqual(learned['observed_mib'], 4096)
            # The estimate alone would not fit a second 30 GiB model beside the first.
            code, second, _ = case.capacity('fixture-b:latest', gpu_uuids=['GPU-large-0'])
            self.assertEqual(code, 200, second)
            self.assertEqual(sorted(lane['model'] for lane in p.managed_lanes(case.status())),
                             ['fixture-a:latest', 'fixture-b:latest'])

    def test_lane_displaced_by_a_fixed_lease_reloads_on_a_gpu_with_room(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': 'fixture-small:latest', 'model': 'fixture-small:latest', 'size': 20 * gib,
                 'capabilities': ['completion']}]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024) as case:
            busy = p.control(case.socket_path, {'action': 'acquire', 'owner': 'fixed-1',
                                                'gpu_uuids': ['GPU-large-1'], 'requested_mib': 75000,
                                                'ttl': 60})['lease']
            p.control(case.socket_path, {'action': 'ready', 'token': busy['token']})
            code, small, _ = case.capacity('fixture-small:latest', gpu_uuids=['GPU-large-0'])
            self.assertEqual(code, 200, small)
            pinned = p.control(case.socket_path, {'action': 'acquire', 'owner': 'pinned-0',
                                                  'gpu_uuids': ['GPU-large-0'], 'requested_mib': 75000,
                                                  'ttl': 60})
            self.assertTrue(pinned.get('ok'), pinned)
            p.wait_until(lambda: [lane['gpu_uuids'] for lane in p.managed_lanes(case.status())]
                         == [['GPU-large-2']], 'displaced lane reloads on the free GPU')
            leases = {lease['owner']: lease['gpu_uuids'] for lease in case.status()['leases']}
            self.assertEqual(leases['pinned-0'], ['GPU-large-0'])
            self.assertEqual(leases['fixed-1'], ['GPU-large-1'])

    def test_opt_in_context_ceiling_places_on_the_fullest_gpu_that_holds_it(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': 'fixture-graph:latest', 'model': 'fixture-graph:latest', 'size': 30 * gib,
                 'capabilities': ['completion'], 'model_info': INKLING_INFO}]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024,
                           auto_model_context=True,
                           extra_env={'OLLAMA_UNIFY_CONTEXT_FIT_MAX': '131072'}) as case:
            for gpu, mib in (('GPU-large-0', 8000), ('GPU-large-1', 25000)):
                lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'pinned-' + gpu,
                                                     'gpu_uuids': [gpu], 'requested_mib': mib, 'ttl': 60})['lease']
                p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})
            code, graph, _ = case.capacity('fixture-graph:latest')
            self.assertEqual(code, 200, graph)
            lane = graph['lanes'][0]
            self.assertEqual(lane['resolved_context_length'], 131072)
            # GPU-large-0 is fuller than the empty GPU-large-2 yet holds the capped context.
            self.assertEqual(lane['gpu_uuids'], ['GPU-large-0'])

    def test_broker_imposes_no_context_ceiling_by_default(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': 'fixture-graph:latest', 'model': 'fixture-graph:latest', 'size': 30 * gib,
                 'capabilities': ['completion'], 'model_info': INKLING_INFO}]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024,
                           auto_model_context=True) as case:
            for gpu, mib in (('GPU-large-0', 8000), ('GPU-large-1', 25000)):
                lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'pinned-' + gpu,
                                                     'gpu_uuids': [gpu], 'requested_mib': mib, 'ttl': 60})['lease']
                p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})
            code, graph, _ = case.capacity('fixture-graph:latest')
            self.assertEqual(code, 200, graph)
            lane = graph['lanes'][0]
            # The harness owns session context; the broker fits the most the
            # hardware holds, which takes the emptiest GPU.
            self.assertGreater(lane['resolved_context_length'], 131072)
            self.assertEqual(lane['gpu_uuids'], ['GPU-large-2'])

    def test_hot_reload_keeps_resident_lanes_and_leases_on_several_gpus(self):
        p = self.pool
        gib = 1024 ** 3
        tags = [{'name': name, 'model': name, 'size': 8 * gib, 'capabilities': ['completion']}
                for name in ('fixture-small:latest', 'fixture-other:latest')]
        with p.PoolHarness(HELPER, FIXTURE_BIN, max_servers=3, tags=tags, runner_vram_mib=1024) as case:
            lease = p.control(case.socket_path, {'action': 'acquire', 'owner': 'pinned-2',
                                                 'gpu_uuids': ['GPU-large-2'], 'requested_mib': 20000,
                                                 'ttl': 60})['lease']
            p.control(case.socket_path, {'action': 'ready', 'token': lease['token']})
            for model, gpu in (('fixture-small:latest', 'GPU-large-0'), ('fixture-other:latest', 'GPU-large-1')):
                code, payload, _ = case.capacity(model, gpu_uuids=[gpu])
                self.assertEqual(code, 200, payload)
            before = {lane['id']: (lane['model'], lane['gpu_uuids']) for lane in p.managed_lanes(case.status())}
            starts = len([e for e in p.events(case.event_log) if e['kind'] == 'start'])
            broker_pid = case.daemon.pid
            os.kill(broker_pid, signal.SIGHUP)

            log_path = os.path.join(case.temp_dir, 'broker.stderr.log')

            def reloaded():
                with open(log_path) as log:
                    if 'hot reload adopted 2 managed lanes (0 retired' not in log.read():
                        return False
                try:
                    status = case.status()
                except (OSError, ValueError):
                    return False
                return {lane['id']: (lane['model'], lane['gpu_uuids'])
                        for lane in p.managed_lanes(status)} == before
            p.wait_until(reloaded, 'broker re-executes and re-adopts its lanes', timeout=20)
            self.assertFalse(os.path.exists(os.path.join(case.temp_dir, 'lane-handoff.json')))
            self.assertIsNone(case.daemon.poll())
            self.assertEqual(case.daemon.pid, broker_pid)
            self.assertEqual(len([e for e in p.events(case.event_log) if e['kind'] == 'start']), starts)
            self.assertFalse([e for e in p.events(case.event_log) if e['kind'] == 'stop'])
            leases = {item['owner']: item['gpu_uuids'] for item in case.status()['leases']}
            self.assertEqual(leases['pinned-2'], ['GPU-large-2'])
            code, payload, headers = p.chat(case.proxy_port, 'fixture-small:latest', 'after-reload')
            self.assertEqual(code, 200, payload)
            self.assertIn(headers['X-Ollama-Unify-Lane'], before)

    def test_unknown_resource_geometry_returns_actionable_failure_without_start(self):
        p = self.pool
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True, model_info={
            'general.architecture': 'fixture', 'fixture.context_length': MAXIMUM,
        }) as case:
            code, failure, _ = case.capacity(p.MODEL)
            self.assertEqual(code, 422, failure)
            self.assertEqual(failure['reason_code'], 'model_context_memory_unverified')
            self.assertFalse(failure['retryable'])
            self.assertFalse([event for event in p.events(case.event_log) if event['kind'] == 'start'])

    def test_smaller_runtime_context_never_becomes_a_ready_managed_lane(self):
        p = self.pool
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                           runner_context_length=8192) as case:
            code, failure, _ = case.capacity(p.MODEL)
            self.assertEqual(code, 422, failure)
            self.assertEqual(failure['reason_code'], 'model_context_runtime_mismatch')
            self.assertFalse(failure['retryable'])
            self.assertFalse(p.managed_lanes(case.status()))

    def test_actual_resident_memory_above_admission_budget_never_becomes_ready(self):
        p = self.pool
        with p.PoolHarness(HELPER, FIXTURE_BIN, auto_model_context=True,
                           runner_vram_mib=4096) as case:
            code, failure, _ = case.capacity(p.MODEL)
            self.assertEqual(code, 503, failure)
            self.assertEqual(failure['reason_code'], 'model_context_memory_exceeded')
            self.assertFalse(failure['retryable'])
            self.assertFalse(p.managed_lanes(case.status()))


if __name__ == '__main__':
    unittest.main()
