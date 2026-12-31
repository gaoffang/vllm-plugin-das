from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.quantization import minimax_m2_fp8 as owner


def test_minimax_tp8_ep8_no_clamp(monkeypatch):
    parallel = NS(use_ep=True, enable_eplb=False, all2all_backend='allgather_reducescatter',
                  tp_size=1, dp_size=1, ep_size=8, pcp_size=1, sp_size=1)
    moe = NS(moe_parallel_config=parallel, moe_backend='aiter', in_dtype=torch.bfloat16,
             activation=owner.MoEActivation.SILU, swiglu_limit=None, swiglu_alpha=None,
             swiglu_beta=None, apply_router_weight_on_input=False, has_bias=False,
             is_lora_enabled=False, num_experts=256, num_logical_experts=256,
             num_local_experts=32, hidden_dim=3072, intermediate_size_per_partition=1536,
             experts_per_token=8)
    assert owner.supported(moe)
    assert not owner.MiniMaxChannelExperts.consumes_expert_mask
    for target, field, value in [(parallel, 'dp_size', 8), (parallel, 'enable_eplb', True),
                                 (moe, 'num_local_experts', 256), (moe, 'swiglu_limit', 10.0),
                                 (moe, 'moe_backend', 'auto'), (moe, 'experts_per_token', 6)]:
        with monkeypatch.context() as change:
            change.setattr(target, field, value)
            assert not owner.supported(moe)


def test_minimax_plan_uses_unshuffled_channel_ep(monkeypatch):
    def query(problem, *, use_shuffle, solution_type):
        assert (problem.tokens, problem.experts, problem.n1, problem.n2, problem.k, problem.topk) == (
            257, 32, 3072, 3072, 3072, 8)
        assert problem.gemm1_limit is None and not use_shuffle and solution_type == 'triton'
        return NS(vendor_config=NS(need_shuffle=False, need_shuffle_scale=False))

    monkeypatch.setattr(owner.common, 'shared_config', query)
    owner.plan(257)
    with pytest.raises(ValueError):
        owner.MiniMaxChannelExperts.apply(NS(), None, None, None, None, None, None,
                                         owner.MoEActivation.SILU, 256, None, None, None,
                                         None, None, None, False)
