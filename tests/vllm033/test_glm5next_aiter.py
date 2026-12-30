from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das import glm5next_aiter as owner


def test_glm5next_profile_requires_full_local_experts_and_clamp(monkeypatch):
    parallel = NS(use_ep=True, enable_eplb=False, all2all_backend='allgather_reducescatter',
                  tp_size=1, dp_size=8, ep_size=8, pcp_size=1, sp_size=1)
    moe = NS(moe_parallel_config=parallel, moe_backend='aiter', in_dtype=torch.bfloat16,
             activation=owner.MoEActivation.SILU, swiglu_limit=10., swiglu_alpha=None,
             swiglu_beta=None, apply_router_weight_on_input=False, has_bias=False,
             is_lora_enabled=False, num_experts=288, num_logical_experts=288,
             num_local_experts=36, hidden_dim=4096, intermediate_size_per_partition=2048,
             experts_per_token=8)
    owner.validate_profile(moe)
    assert not owner.Glm5NextAiterExperts.consumes_expert_mask
    for obj, field, value in [(parallel, 'ep_size', 4), (parallel, 'enable_eplb', True),
                              (moe, 'num_local_experts', 288), (moe, 'swiglu_limit', None),
                              (moe, 'moe_backend', 'auto'), (moe, 'experts_per_token', 6)]:
        with monkeypatch.context() as change, pytest.raises(ValueError):
            change.setattr(obj, field, value)
            owner.validate_profile(moe)
