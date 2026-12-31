from copy import copy

import torch
from vllm.logger import init_logger
from vllm.model_executor.models.hy_v3 import HYV3ForCausalLM
from vllm.model_executor.models.hy_v3_mtp import HYV3MTP
from .glm53_fp8_moe import (
    AiterFp8ChannelExperts, CompressedTensorsConfig, CompressedTensorsMoEMethod,
    Fp8MoeBackend, Glm53ChannelConfig, Glm53ChannelMethod, MoEActivation,
    RoutedExperts, common, is_hcu_gfx938,
)

logger = init_logger(__name__)


def topology(parallel):
    return (not parallel.use_ep and not parallel.enable_eplb and
            (parallel.tp_size, parallel.dp_size, parallel.pcp_size, parallel.sp_size) == (8, 1, 1, 1))


def validate(moe):
    if not (topology(moe.moe_parallel_config) and moe.moe_backend == 'aiter'
            and moe.in_dtype == torch.bfloat16 and moe.activation == MoEActivation.SILU
            and not (moe.has_bias or moe.is_lora_enabled or moe.apply_router_weight_on_input)
            and moe.swiglu_limit in (None, 0.0) and moe.swiglu_alpha in (None, 1.0)
            and moe.swiglu_beta in (None, 0.0)
            and (moe.num_logical_experts, moe.num_local_experts, moe.num_experts,
                 moe.hidden_dim, moe.intermediate_size_per_partition, moe.experts_per_token)
            == (192, 192, 192, 4096, 192, 8)):
        raise ValueError(f'Unsupported Hy3 TP8 FP8 MoE: {moe}')


def plan(tokens):
    problem = common.Problem(tokens, 192, 384, 4096, 4096, 8, torch.bfloat16, architecture='gfx938')
    selected = common.shared_config(problem, use_shuffle=True, solution_type=None)
    if selected.vendor_config.solution_type != 'moe_c':
        raise ValueError(f'Unqualified Hy3 provider for {tokens} tokens')
    return selected


class Experts(AiterFp8ChannelExperts):
    _supports_current_device = staticmethod(is_hcu_gfx938)
    _supports_parallel_config = staticmethod(topology)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if (activation != MoEActivation.SILU or global_num_experts != 192
                or expert_map is not None or a1q_scale is not None or a2_scale is not None
                or expert_tokens_meta is not None or apply_router_weight_on_input):
            raise ValueError('Unsupported Hy3 expert input or routing')
        self.prepared.validate_bindings((w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale))
        if hidden_states.shape[0]:
            common.run(hidden_states, topk_weights, topk_ids, self.prepared,
                       plan(hidden_states.shape[0]), output=output)
            logger.info_once('Hy3 TP8 executed AITER MOE_C channel FP8')


class Method(Glm53ChannelMethod):
    def __init__(self, weights, activation, moe):
        validate(moe)
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = weights, activation
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = Experts
        self.prepared = None

    def process_weights_after_loading(self, layer):
        if not is_hcu_gfx938() or layer.expert_map is not None:
            raise ValueError('Hy3 requires gfx938 with no EP')
        tensors = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale)
        if self.prepared is None or not self.prepared.is_current(tensors):
            self._bind_weights(layer, tensors, plan(1))


class Config(Glm53ChannelConfig):
    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return CompressedTensorsConfig.get_quant_method(self, layer, prefix)
        schemes = [self.get_scheme_dict(layer, f'{prefix}.{expert}.{projection}')
                   for expert in range(layer.moe_config.num_logical_experts)
                   for projection in (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)]
        scheme = schemes[0]
        if not scheme or any(item != scheme for item in schemes):
            raise ValueError('Hy3 requires uniform compressed expert projections')
        weight, activation = scheme['weights'], scheme['input_activations']
        if not (scheme['format'] == 'float-quantized' and scheme.get('output_activations') is None
                and weight.type == activation.type == 'float' and weight.num_bits == activation.num_bits == 8
                and weight.strategy == 'channel' and activation.strategy == 'token'
                and weight.symmetric and activation.symmetric and not weight.dynamic and activation.dynamic
                and weight.block_structure is None and activation.block_structure is None):
            raise ValueError('Hy3 requires static channel FP8 and dynamic token FP8')
        return Method(weight, activation, layer.moe_config)


def scoped(config):
    model = config.model_config.hf_config
    if not (config.kernel_config.moe_backend == 'aiter'
            and config.model_config.quantization == 'compressed-tensors'
            and isinstance(config.quant_config, CompressedTensorsConfig)
            and config.quant_config.quant_format == 'float-quantized'
            and config.parallel_config.pipeline_parallel_size == 1
            and config.parallel_config.tensor_parallel_size == 8
            and not config.parallel_config.enable_expert_parallel
            and config.parallel_config.data_parallel_size == 1
            and (getattr(model, 'hidden_size', None), getattr(model, 'num_experts', None),
                 getattr(model, 'expert_hidden_dim', None)) == (4096, 192, 1536)
            and is_hcu_gfx938()):
        return config
    result = copy(config)
    result.quant_config = Config.for_moe(config.quant_config)
    logger.info('Hy3 channel FP8 scope: %s', model.model_type)
    return result


class Target(HYV3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=''):
        super().__init__(vllm_config=scoped(vllm_config), prefix=prefix)


class Draft(HYV3MTP):
    def __init__(self, *, vllm_config, prefix=''):
        super().__init__(vllm_config=scoped(vllm_config), prefix=prefix)
