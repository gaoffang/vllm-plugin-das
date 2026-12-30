"""Single-node GLM5Next Channel FP8 experts for the gfx938 DP8/EP8 profile."""

import torch

from .glm53_fp8_moe import (
    AiterFp8ChannelExperts, CompressedTensorsMoEMethod, Fp8MoeBackend,
    Glm53ChannelMethod, MoEActivation, common, is_hcu_gfx938,
)


def parallel_supported(parallel):
    return (
        parallel.use_ep and not parallel.enable_eplb
        and parallel.all2all_backend == 'allgather_reducescatter'
        and (parallel.tp_size, parallel.dp_size, parallel.ep_size,
             parallel.pcp_size, parallel.sp_size) == (1, 8, 8, 1, 1)
    )


def validate_profile(moe):
    if not (
        parallel_supported(moe.moe_parallel_config)
        and moe.moe_backend == 'aiter' and moe.in_dtype == torch.bfloat16
        and moe.activation == MoEActivation.SILU and moe.swiglu_limit == 10.0
        and moe.swiglu_alpha in (None, 1.0) and moe.swiglu_beta in (None, 0.0)
        and not (moe.apply_router_weight_on_input or moe.has_bias or moe.is_lora_enabled)
        and (moe.num_experts, moe.num_logical_experts, moe.num_local_experts,
             moe.hidden_dim, moe.intermediate_size_per_partition, moe.experts_per_token)
        == (288, 288, 36, 4096, 2048, 8)
    ):
        raise ValueError('Expected GLM5Next DP8/EP8 BF16 AITER Channel FP8 SiLU clamp10')


def plan(tokens):
    problem = common.Problem(tokens, 36, 4096, 4096, 4096, 8, torch.bfloat16,
                             architecture='gfx938', gemm1_limit=10.0)
    selected = common.shared_config(problem, use_shuffle=False, solution_type='triton')
    if selected.vendor_config.need_shuffle or selected.vendor_config.need_shuffle_scale:
        raise ValueError('GLM5Next AITER EP requires canonical weights and scales')
    return selected


class Glm5NextAiterExperts(AiterFp8ChannelExperts):
    consumes_expert_mask = False
    _supports_current_device = staticmethod(is_hcu_gfx938)
    _supports_parallel_config = staticmethod(parallel_supported)

    def __init__(self, moe_config, quant_config):
        validate_profile(moe_config)
        super().__init__(moe_config, quant_config)
        self.prepared = None

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if (activation != MoEActivation.SILU or global_num_experts != 288
                or expert_map is None or tuple(expert_map.shape) != (288,)
                or a1q_scale is not None or a2_scale is not None
                or expert_tokens_meta is not None or apply_router_weight_on_input):
            raise ValueError('Unsupported GLM5Next EP routing or activation input')
        if self.prepared is None:
            raise RuntimeError('GLM5Next AITER weights not bound')
        self.prepared.validate_bindings((w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale))
        if hidden_states.shape[0]:
            common.run(hidden_states, topk_weights, topk_ids, self.prepared,
                       plan(hidden_states.shape[0]), output=output, expert_map=expert_map)


class Glm5NextAiterMethod(Glm53ChannelMethod):
    def __init__(self, weight_quant, input_quant, moe):
        validate_profile(moe)
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = weight_quant, input_quant
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = Glm5NextAiterExperts
        self.prepared = None

    def process_weights_after_loading(self, layer):
        if not is_hcu_gfx938() or layer.expert_map is None or layer.swiglu_limit != 10.0:
            raise ValueError('GLM5Next requires a gfx938 EP map and SwiGLU clamp10')
        tensors = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale)
        if self.prepared is None or not self.prepared.is_current(tensors):
            self._bind_weights(layer, tensors, plan(1))
