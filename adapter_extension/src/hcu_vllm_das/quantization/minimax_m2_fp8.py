"""MiniMax M2.7 channel-FP8 AITER MoE with Core's sigmoid routing."""

import torch
from vllm.config import get_current_vllm_config_or_none

from ..adapter_api import adapter_module
from ..glm53_fp8_moe import (
    AiterFp8ChannelExperts, CompressedTensorsMoEMethod, Fp8MoeBackend,
    Glm53ChannelMethod, MoEActivation, common,
)
from .deepseek_v3_fp8 import is_hcu_gfx938, require_resident_experts
from .dsv4_channel_fp8 import is_channel_scheme


def parallel_supported(parallel):
    return (
        parallel.use_ep and not parallel.enable_eplb
        and parallel.all2all_backend == 'allgather_reducescatter'
        and (parallel.tp_size, parallel.dp_size, parallel.ep_size,
             parallel.pcp_size, parallel.sp_size) == (1, 1, 8, 1, 1)
    )


def supported(moe):
    return (
        parallel_supported(moe.moe_parallel_config) and moe.moe_backend == 'aiter'
        and moe.in_dtype == torch.bfloat16 and moe.activation == MoEActivation.SILU
        and moe.swiglu_limit in (None, 0.0) and moe.swiglu_alpha in (None, 1.0)
        and moe.swiglu_beta in (None, 0.0)
        and not (moe.apply_router_weight_on_input or moe.has_bias or moe.is_lora_enabled)
        and (moe.num_experts, moe.num_logical_experts, moe.num_local_experts,
             moe.hidden_dim, moe.intermediate_size_per_partition, moe.experts_per_token)
        == (256, 256, 32, 3072, 1536, 8)
    )


def minimax_method(config, layer, prefix):
    context = get_current_vllm_config_or_none()
    if context is None or context.kernel_config.moe_backend != 'aiter':
        return None
    model = context.model_config.hf_config
    if (getattr(model, 'model_type', None) != 'minimax_m2'
            or getattr(model, 'architectures', None) != ['MiniMaxM2ForCausalLM']
            or getattr(model, 'num_hidden_layers', None) != 62
            or getattr(model, 'scoring_func', None) != 'sigmoid'
            or context.parallel_config.pipeline_parallel_size != 1
            or context.parallel_config.tensor_parallel_size != 8
            or not is_hcu_gfx938() or not supported(layer.moe_config)
            or adapter_module('kill_switch').op_disabled('vllm_aiter_fp8_moe')
            or any(value is not None for value in (
                config.kv_cache_scheme, config.transform_config, config.online_quantization_config))):
        return None
    config._add_fused_moe_to_target_scheme_map()
    schemes = [config.get_scheme_dict(layer, f'{prefix}.{index}.{projection}')
               for index in range(layer.moe_config.num_logical_experts)
               for projection in (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)]
    if not is_channel_scheme(schemes[0], config.quant_format) or any(item != schemes[0] for item in schemes):
        return None
    require_resident_experts()
    return MiniMaxChannelMethod(schemes[0]['weights'], schemes[0]['input_activations'], layer.moe_config)


def plan(tokens):
    problem = common.Problem(tokens, 32, 3072, 3072, 3072, 8, torch.bfloat16, architecture='gfx938')
    selected = common.shared_config(problem, use_shuffle=False, solution_type='triton')
    if selected.vendor_config.need_shuffle or selected.vendor_config.need_shuffle_scale:
        raise ValueError('MiniMax EP requires canonical FP8 weights and scales')
    return selected


class MiniMaxChannelExperts(AiterFp8ChannelExperts):
    consumes_expert_mask = False
    _supports_current_device = staticmethod(is_hcu_gfx938)
    _supports_parallel_config = staticmethod(parallel_supported)

    def __init__(self, moe_config, quant_config):
        if not supported(moe_config):
            raise ValueError('MiniMax requires unclamped BF16 SiLU, TP8/EP8 channel FP8')
        super().__init__(moe_config, quant_config)
        self.prepared = None

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if (activation != MoEActivation.SILU or global_num_experts != 256
                or expert_map is None or expert_map.shape != (256,)
                or a1q_scale is not None or a2_scale is not None
                or expert_tokens_meta is not None or apply_router_weight_on_input):
            raise ValueError('Unsupported MiniMax AITER EP input or routing')
        if self.prepared is None:
            raise RuntimeError('MiniMax AITER weights not bound')
        self.prepared.validate_bindings((w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale))
        if hidden_states.shape[0]:
            common.run(hidden_states, topk_weights, topk_ids, self.prepared,
                       plan(hidden_states.shape[0]), output=output, expert_map=expert_map)


class MiniMaxChannelMethod(Glm53ChannelMethod):
    def __init__(self, weight_quant, input_quant, moe):
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = weight_quant, input_quant
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = MiniMaxChannelExperts
        self.prepared = None

    def process_weights_after_loading(self, layer):
        if not is_hcu_gfx938() or layer.expert_map is None or layer.swiglu_limit not in (None, 0.0):
            raise ValueError('MiniMax requires gfx938 EP without a SwiGLU clamp')
        tensors = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale)
        if self.prepared is None or not self.prepared.is_current(tensors):
            self._bind_weights(layer, tensors, plan(1))
