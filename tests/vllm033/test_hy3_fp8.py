from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das import hy3_fp8 as provider
from hcu_vllm_das import hy3_fp8_activation as activation


def profile():
    return SimpleNamespace(
        tp_size=8, dp_size=1, pcp_size=1, sp_size=1, use_ep=False, enable_eplb=False,
    )


@pytest.mark.parametrize('field,value', [
    ('tp_size', 4), ('dp_size', 2), ('pcp_size', 2), ('sp_size', 2),
    ('use_ep', True), ('enable_eplb', True),
])
def test_topology(field, value):
    parallel = profile()
    assert provider.topology(parallel)
    setattr(parallel, field, value)
    assert not provider.topology(parallel)


def test_scope_does_not_change_int8_or_original_config(monkeypatch):
    quant = Mock(spec=provider.CompressedTensorsConfig)
    quant.quant_format = 'int-quantized'
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type='hy_v3', hidden_size=4096,
                                      num_experts=192, expert_hidden_dim=1536),
            quantization='compressed-tensors'),
        parallel_config=SimpleNamespace(tensor_parallel_size=8, data_parallel_size=1,
                                        pipeline_parallel_size=1, enable_expert_parallel=False),
        kernel_config=SimpleNamespace(moe_backend='aiter'), quant_config=quant)
    monkeypatch.setattr(provider, 'is_hcu_gfx938', lambda: True)
    scoped_quant = object()
    monkeypatch.setattr(provider.Config, 'for_moe', lambda source: scoped_quant)
    assert provider.scoped(config) is config
    quant.quant_format = 'float-quantized'
    assert provider.scoped(config).quant_config is scoped_quant
    assert config.quant_config is quant
    monkeypatch.setattr(provider, 'is_hcu_gfx938', lambda: False)
    assert provider.scoped(config) is config


def test_plan_rejects_unqualified_layout(monkeypatch):
    def resolve(problem, **kwargs):
        assert (problem.tokens, problem.experts, problem.n1, problem.n2,
                problem.k, problem.topk, problem.dtype) == (64, 192, 384, 4096, 4096, 8, torch.bfloat16)
        assert kwargs == {'use_shuffle': True, 'solution_type': None}
        return SimpleNamespace(vendor_config=SimpleNamespace(solution_type='triton'))

    monkeypatch.setattr(provider.common, 'shared_config', resolve)
    with pytest.raises(ValueError, match='Unqualified Hy3'):
        provider.plan(64)


def test_registration_in_fresh_process():
    import subprocess
    import sys

    subprocess.run([sys.executable, '-B', '-c', '''
from hcu_vllm_das import hy3_fp8_activation as activation
from vllm.model_executor.models.registry import ModelRegistry
activation.activate(None)
policy = activation.compile_factor()
assert policy and len(policy) == 64
activation.activate(None)
assert activation.compile_factor() == policy
for arch, (_, _, candidate) in activation.MODELS.items():
    assert activation._owner(ModelRegistry.models[arch]) == (activation.MODULE, candidate)
'''], check=True, timeout=120)


def test_disabled_skips_publication(monkeypatch):
    monkeypatch.setattr(activation, '_disabled', lambda operation: True)
    monkeypatch.setattr(activation, '_publication', None)
    monkeypatch.setattr(activation, '_publish', lambda: pytest.fail('disabled'))
    activation.activate(None)
    assert activation.compile_factor() is None
