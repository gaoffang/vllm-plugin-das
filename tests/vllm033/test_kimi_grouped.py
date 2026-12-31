from types import SimpleNamespace as NS

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs
from vllm.model_executor.model_loader.weight_cache.protocol import check_ipc_quant_support
from vllm.model_executor.utils import weights_already_processed

from hcu_vllm_das.moe import kimi_grouped as runtime
from hcu_vllm_das.quantization import kimi_grouped as owner


def weight():
    return dict(type='int', num_bits=4, strategy='group', group_size=32, symmetric=True, dynamic=False)


def topology(ep):
    parallel = NS(use_ep=ep, tp_size=1 if ep else 8, ep_size=8 if ep else 1,
                  sp_size=1, dp_size=1, pcp_size=1, enable_eplb=False,
                  all2all_backend='allgather_reducescatter')
    return NS(moe_parallel_config=parallel, moe_backend='aiter', in_dtype=torch.bfloat16,
              activation=runtime.MoEActivation.SILU, swiglu_limit=None, swiglu_alpha=None,
              swiglu_beta=None, has_bias=False, is_lora_enabled=False, is_act_and_mul=True,
              apply_router_weight_on_input=False, num_experts=384, num_logical_experts=384,
              num_local_experts=48 if ep else 384, hidden_dim=7168, experts_per_token=8,
              intermediate_size_per_partition=2048 if ep else 256)


def test_admission(monkeypatch):
    monkeypatch.setattr(owner, '_is_hcu', lambda: True)
    config = NS(model_type='kimi_k25', architectures=['KimiK25ForConditionalGeneration'],
                text_config=NS(hidden_size=7168, moe_intermediate_size=2048, n_routed_experts=384,
                               num_experts_per_tok=8, num_hidden_layers=61, hidden_act='silu'))
    group = dict(weights=weight(), input_activations=None)
    quant = dict(quant_method='compressed-tensors', format='pack-quantized', config_groups={'group_0': group})
    select = owner.KimiGroupedConfig.override_quantization_method
    assert select(quant, None, config) == owner.KimiGroupedConfig.get_name()
    assert select(quant, 'fp8', config) is None
    for field, value in [('symmetric', False), ('group_size', 128), ('actorder', 'group'), ('dynamic', True)]:
        with monkeypatch.context() as change:
            change.setitem(group['weights'], field, value)
            assert select(quant, None, config) is None
    config.model_type = 'kimi_k2'
    assert select(quant, None, config) is None


@pytest.mark.parametrize('ep', [False, True])
def test_core_loading_and_storage(monkeypatch, ep):
    moe = topology(ep)
    monkeypatch.setattr(runtime, 'is_hcu_gfx938', lambda: True)
    assert runtime.supported(moe)
    for field, value in [('moe_backend', 'auto'), ('num_local_experts', 96), ('swiglu_limit', 10.)]:
        with monkeypatch.context() as change:
            change.setattr(moe, field, value)
            assert not runtime.supported(moe)
    method = runtime.KimiGroupedMethod(QuantizationArgs(**weight()), moe)
    layer = torch.nn.Module()
    local, width = moe.num_local_experts, moe.intermediate_size_per_partition
    with torch.device('meta'):
        method.create_weights(layer, local, 7168, width, torch.bfloat16)
        assert layer.w13_weight_packed.shape == (local, 2 * width, 896)
        assert layer.w2_weight_packed.shape == (local, 7168, width // 8)
        monkeypatch.setattr(method, '_setup_kernel', lambda layer: None)
        method.process_weights_after_loading(layer)
        assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.uint8
        assert layer.w13_weight.shape == (local, 2 * width, 3584)
        assert layer.w2_weight.shape == (local, 7168, width // 2)
        quant = method.get_fused_moe_quant_config(layer)
        assert quant.w1_scale.shape == (local, 2 * width, 224)
        assert quant.w2_scale.shape == (local, 7168, width // 32)
        assert quant.use_int4_w4a16


@pytest.mark.parametrize('ep', [False, True])
def test_ipc_restores_kernel_without_repacking(monkeypatch, ep):
    monkeypatch.setattr(runtime, 'is_hcu_gfx938', lambda: True)
    moe = topology(ep)
    layer = torch.nn.Module()
    method = runtime.KimiGroupedMethod(QuantizationArgs(**weight()), moe)
    layer.quant_method = method
    check_ipc_quant_support(layer)
    monkeypatch.setattr(method, '_setup_kernel', lambda target: None)
    with torch.device('meta'):
        method.create_weights(layer, moe.num_local_experts, 7168, moe.intermediate_size_per_partition, torch.bfloat16)
        method.process_weights_after_loading(layer)
    tensors = dict(layer.named_parameters(remove_duplicate=False))
    versions = {key: value._version for key, value in tensors.items()}
    restored = []
    monkeypatch.setattr(method, '_setup_kernel', restored.append)
    monkeypatch.setattr(runtime.CompressedTensorsWNA16MoEMethod, 'process_weights_after_loading',
                        lambda *args: pytest.fail('second conversion of IPC tensors'))
    with weights_already_processed():
        method.process_weights_after_loading(layer)
        method.process_weights_after_loading(layer)
        assert restored == [layer, layer]
        for key, value in tensors.items():
            assert getattr(layer, key) is value and value._version == versions[key]
        for name in ('w13_weight', 'w2_weight'):
            original = getattr(layer, name)
            setattr(layer, name, torch.nn.Parameter(original.detach(), requires_grad=False))
            with pytest.raises(ValueError, match='shared uint8'):
                method.process_weights_after_loading(layer)
            setattr(layer, name, original)
        assert restored == [layer, layer]


@pytest.mark.parametrize('ep', [False, True])
def test_core_ipc_alias_mapping_across_two_consumers(monkeypatch, ep):
    from vllm.model_executor.model_loader.weight_cache.daemon import export_entries
    from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader
    from vllm.model_executor.model_loader.weight_cache.protocol import WeightCacheState

    producer = torch.nn.Module()
    for name in ('w13_weight', 'w2_weight'):
        packed = torch.nn.Parameter(torch.arange(8, dtype=torch.uint8), requires_grad=False)
        producer.register_parameter(name + '_packed', packed)
        producer.register_parameter(name, packed)
    entries, aliases = export_entries(producer)
    state = WeightCacheState(entries, aliases, {})
    assert aliases == {'w13_weight': 'w13_weight_packed', 'w2_weight': 'w2_weight_packed'}
    for _ in range(2):
        consumer = torch.nn.Module()
        method = runtime.KimiGroupedMethod(QuantizationArgs(**weight()), topology(ep))
        bindings = []
        monkeypatch.setattr(method, '_setup_kernel', bindings.append)
        IpcModelLoader._apply_entries(NS(mode='zero_copy'), consumer, state, 0)
        with weights_already_processed():
            method.process_weights_after_loading(consumer)
        assert bindings == [consumer]
        for name, packed_name in aliases.items():
            assert getattr(consumer, name) is getattr(consumer, packed_name)
            assert getattr(consumer, name).data_ptr() == getattr(producer, name).data_ptr()
            torch.testing.assert_close(getattr(producer, name), torch.arange(8, dtype=torch.uint8))


@pytest.mark.parametrize('ep', [False, True])
def test_aiter_dispatch_preserves_global_ids(monkeypatch, ep):
    import aiter.moe as vendor

    inputs = torch.ones(2, 7168, dtype=torch.bfloat16)
    output = torch.empty_like(inputs)
    ids = torch.arange(48, 56).repeat(2, 1)
    mapping = torch.full((384,), -1, dtype=torch.int32) if ep else None
    if ep:
        mapping[48:96] = torch.arange(48)
    owner = NS(moe_config=topology(ep), quant_config=NS(w1_scale=object(), w2_scale=object()))
    config = NS(solution_type='triton')
    monkeypatch.setattr(runtime, 'plan', lambda *args: config)

    def execute(hidden, first, second, weights, routes, solution, **kwargs):
        assert solution is config and kwargs['expert_map'] is mapping
        assert kwargs['global_num_experts'] == 384 and kwargs['block_shape'] == [0, 32]
        assert kwargs['w1_scale'] is owner.quant_config.w1_scale
        assert weights.dtype == torch.float32 and routes.dtype == torch.int32
        assert torch.equal(routes, ids)
        return hidden * 3

    monkeypatch.setattr(vendor, 'aiter_moe', execute)
    args = (owner, output, inputs, inputs, inputs, torch.ones_like(ids), ids, runtime.MoEActivation.SILU, 384)
    runtime.KimiGroupedExperts.apply(*args, mapping, None, None, None, None, None, False)
    assert torch.equal(output, inputs * 3)
    with pytest.raises(ValueError):
        runtime.KimiGroupedExperts.apply(*args, None if ep else ids, None, None, None, None, None, False)
