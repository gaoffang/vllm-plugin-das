from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.moe import fused_moe_aiter as provider
from hcu_vllm_das.moe import int8_experts as experts


def make_call(tokens):
    with torch.device('meta'):
        arguments = dict(
            hidden_states=torch.empty(tokens, 4096, dtype=torch.bfloat16),
            w1=torch.empty(24, 3072, 4096, dtype=torch.int8),
            w2=torch.empty(24, 4096, 1536, dtype=torch.int8),
            topk_weights=torch.empty(tokens, 8),
            topk_ids=torch.empty(tokens, 8, dtype=torch.int32),
            expert_map=torch.empty(192, dtype=torch.int32),
            output_dtype=torch.bfloat16, activation='silu', hy3_ep8_model=True,
            moe_config=SimpleNamespace(num_experts=192, moe_parallel_config=SimpleNamespace(
                use_ep=True, ep_size=8)),
            quant_config=SimpleNamespace(use_int8_w8a8=True, per_act_token_quant=True,
                                         w1_scale=torch.empty(24, 3072, 1),
                                         w2_scale=torch.empty(24, 4096, 1)),
        )
    small = tokens <= 8
    plan = SimpleNamespace(solution_type='triton', quant_type='int8_w8a8', dtype=torch.bfloat16,
                           need_shuffle=False, need_shuffle_scale=False,
                           config=dict(BLOCK_SIZE_M=16 if small else 64, BLOCK_SIZE_N=32 if small else 64,
                                       BLOCK_SIZE_K=64 if small else 32, GROUP_SIZE_M=1 if small else 8,
                                       COMBINE_SCALE_LOAD=False))
    return arguments, plan


def dispatch(monkeypatch, arguments, plan, expected):
    calls = []
    monkeypatch.setattr(provider, '_load_aiter_api', lambda: SimpleNamespace(
        quant_type_w8a8='int8_w8a8', get_config=lambda *args, **kwargs: (True, plan),
        aiter_moe=lambda **kwargs: calls.append(kwargs) or 'aiter'))
    monkeypatch.setattr(provider, '_load_triton_fallback',
                        lambda: lambda **kwargs: calls.append(kwargs) or 'core')
    assert provider.apply_aiter_int8_moe(**arguments) == expected
    call, = calls
    for name in ('hidden_states', 'w1', 'w2', 'topk_weights', 'topk_ids', 'expert_map'):
        assert call[name] is arguments[name]
    for name in ('w1_scale', 'w2_scale'):
        assert call[name] is getattr(arguments['quant_config'], name)


@pytest.mark.parametrize('tokens', [1, 8, 64, 120])
def test_measured_hy3_plans(monkeypatch, tokens):
    arguments, plan = make_call(tokens)
    dispatch(monkeypatch, arguments, plan, 'aiter')


@pytest.mark.parametrize('change', ['model', 'tokens', 'shuffle', 'scale_shuffle', 'asm', 'dtype',
                                   'tiles', 'metadata', 'placement', 'scale_shape', 'weight_layout',
                                   'map_dtype', 'activation', 'quant_type', 'static'])
def test_unqualified_calls_keep_core(monkeypatch, change):
    arguments, plan = make_call(16 if change == 'tokens' else 8)
    if change == 'model':
        arguments.pop('hy3_ep8_model')
    elif change == 'shuffle':
        plan.need_shuffle = True
    elif change == 'scale_shuffle':
        plan.need_shuffle_scale = True
    elif change == 'asm':
        plan.solution_type = 'asm'
    elif change == 'dtype':
        plan.dtype = torch.float16
    elif change == 'tiles':
        plan.config['BLOCK_SIZE_K'] = 128
    elif change == 'metadata':
        plan.config['extra'] = 1
    elif change == 'placement':
        arguments['expert_map'] = torch.arange(192, dtype=torch.int32)
    elif change == 'scale_shape':
        arguments['quant_config'].w1_scale = torch.empty(24, 3072, device='meta')
    elif change == 'weight_layout':
        arguments['w1'] = torch.empty(24, 4096, 3072, dtype=torch.int8, device='meta').transpose(1, 2)
    elif change == 'map_dtype':
        arguments['expert_map'] = arguments['expert_map'].long()
    elif change == 'activation':
        arguments['activation'] = 'gelu'
    elif change == 'quant_type':
        plan.quant_type = 'fp8'
    elif change == 'static':
        arguments['quant_config'].per_act_token_quant = False
    dispatch(monkeypatch, arguments, plan, 'core')


@pytest.mark.parametrize('change', ['valid', 'arch', 'placement', 'model', 'explicit', 'build',
                                   'dp', 'ep_rank', 'eplb', 'pipeline', 'no_context'])
def test_hy3_model_identity(monkeypatch, change):
    import vllm.config.vllm as config_module

    parallel = SimpleNamespace(use_ep=True, ep_size=8, tp_size=1, ep_rank=3, use_passthrough_all2all=False,
                               dp_size=1, pcp_size=1, enable_eplb=False, is_sequence_parallel=False,
                               all2all_backend='allgather_reducescatter')
    config = SimpleNamespace(moe_parallel_config=parallel, num_experts=192, num_logical_experts=192,
                             num_local_experts=24, hidden_dim=4096, intermediate_size_per_partition=1536,
                             experts_per_token=8, moe_backend='aiter')
    runtime = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type='hy_v3'),
                                                          quantization='compressed-tensors'),
                              parallel_config=SimpleNamespace(tensor_parallel_size=8, pipeline_parallel_size=1,
                                                              expert_placement_strategy='linear'))
    if change == 'placement':
        runtime.parallel_config.expert_placement_strategy = 'round_robin'
    elif change == 'model':
        runtime.model_config.hf_config.model_type = 'other'
    elif change == 'explicit':
        config.moe_backend = 'auto'
    elif change == 'dp':
        parallel.dp_size = 2
    elif change == 'ep_rank':
        parallel.ep_rank = 8
    elif change == 'eplb':
        parallel.enable_eplb = True
    elif change == 'pipeline':
        runtime.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(config_module, 'get_current_vllm_config_or_none',
                        lambda: None if change == 'no_context' else runtime)
    monkeypatch.setattr(experts, '_hy3_provider_build', lambda: change != 'build')
    assert experts._hy3_ep8_model(config, 'gfx938' if change == 'arch' else 'gfx936') == (change == 'valid')
