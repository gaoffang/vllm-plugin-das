"""AITER W4A16 experts with Core CT loading, routing and prepare/finalize."""

from fractions import Fraction
from functools import lru_cache

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (
    CompressedTensorsWNA16MoEMethod, WNA16_SUPPORTED_TYPES_MAP,
)
from vllm.model_executor.utils import is_weights_pre_processed

from ..quantization.deepseek_v3_fp8 import is_hcu_gfx938

logger = init_logger(__name__)


def supported(moe):
    parallel = moe.moe_parallel_config
    return (
        moe.moe_backend == 'aiter' and moe.in_dtype == torch.bfloat16
        and moe.activation == MoEActivation.SILU and moe.swiglu_limit in (None, 0.0)
        and moe.swiglu_alpha in (None, 1.0) and moe.swiglu_beta in (None, 0.0)
        and not (moe.has_bias or moe.is_lora_enabled or moe.apply_router_weight_on_input
                 or parallel.enable_eplb)
        and parallel.dp_size == parallel.pcp_size == parallel.sp_size == 1
        and (moe.num_experts, moe.num_logical_experts, moe.hidden_dim, moe.experts_per_token)
        == (384, 384, 7168, 8)
        and (parallel.use_ep, parallel.tp_size, parallel.ep_size, moe.num_local_experts,
             moe.intermediate_size_per_partition) in ((False, 8, 1, 384, 256), (True, 1, 8, 48, 2048))
        and (not parallel.use_ep or parallel.all2all_backend == 'allgather_reducescatter')
        and is_hcu_gfx938()
    )


@lru_cache(maxsize=256)
def plan(device, tokens, local, width):
    from aiter.moe import MoeQuantType, get_aiter_moe_config

    found, config = get_aiter_moe_config(tokens, local, 2 * width, 7168, 7168, 8, 32,
                                         torch.bfloat16, MoeQuantType.W4A16, spec_sol_type='triton')
    if (not found or config.solution_type != 'triton' or config.quant_type != MoeQuantType.W4A16
            or config.need_shuffle or config.need_shuffle_scale):
        raise RuntimeError('AITER has no canonical group-32 W4A16 solution for Kimi')
    return config


class KimiGroupedExperts(TritonWNA16Experts):
    consumes_expert_mask = False

    def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts,
                         expert_tokens_meta, activation):
        return (0,), (0,), (M, K)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        from aiter.moe import aiter_moe

        local = self.moe_config.num_local_experts
        width = self.moe_config.intermediate_size_per_partition
        tokens = hidden_states.shape[0]
        if (activation != MoEActivation.SILU or global_num_experts != 384
                or (expert_map is not None) != (local == 48)
                or (expert_map is not None and (expert_map.shape != (384,) or expert_map.dtype != torch.int32
                                                or not expert_map.is_contiguous() or expert_map.device != w1.device))
                or a1q_scale is not None or a2_scale is not None or expert_tokens_meta is not None
                or apply_router_weight_on_input or hidden_states.dtype != torch.bfloat16
                or hidden_states.shape != (tokens, 7168) or topk_ids.shape != (tokens, 8)
                or topk_weights.shape != topk_ids.shape):
            raise ValueError('Unsupported Kimi AITER W4A16 input or routing')
        if not tokens:
            return
        config = plan(w1.device, tokens, local, width)
        result = aiter_moe(hidden_states, w1, w2, topk_weights.float(), topk_ids.int(), config,
                           w1_scale=self.quant_config.w1_scale, w2_scale=self.quant_config.w2_scale,
                           block_shape=[0, 32], global_num_experts=384, expert_map=expert_map,
                           output_dtype=torch.bfloat16)
        output.copy_(result)
        logger.info_once('Kimi AITER W4A16 group32 solution=%s local_experts=%d', config.solution_type, local)


class KimiGroupedMethod(CompressedTensorsWNA16MoEMethod):
    """Use Core's N-first uint8 storage converter, not its WNA16 dispatch."""

    supports_pre_processed_weights = True

    def __init__(self, weight_quant, moe):
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = weight_quant, None
        self.symmetric, self.num_bits, self.group_size = True, 4, 32
        self.packed_factor, self.strategy = Fraction(8), weight_quant.strategy
        self.quant_type = WNA16_SUPPORTED_TYPES_MAP[4]
        self.input_dtype = torch.bfloat16
        self.is_marlin = self.is_transposed = False
        self.wna16_backend = WNA16MoEBackend.TRITON
        self.experts_cls = KimiGroupedExperts

    def process_weights_after_loading(self, layer):
        if not is_weights_pre_processed():
            return super().process_weights_after_loading(layer)
        for name in ('w13_weight', 'w2_weight'):
            packed = getattr(layer, name + '_packed', None)
            if packed is None or packed.dtype != torch.uint8 or getattr(layer, name, None) is not packed:
                raise ValueError(f'Kimi IPC requires a shared uint8 parameter for {name} and {name}_packed')
        self._setup_kernel(layer)

    def _setup_kernel(self, layer):
        local, width = self.moe.num_local_experts, self.moe.intermediate_size_per_partition
        first, second = layer.w13_weight, layer.w2_weight
        first_scale, second_scale = layer.w13_weight_scale, layer.w2_weight_scale
        if (not supported(self.moe) or (layer.expert_map is not None) != (local == 48)
                or first.shape != (local, 2 * width, 3584) or second.shape != (local, 7168, width // 2)
                or first_scale.shape != (local, 2 * width, 224) or second_scale.shape != (local, 7168, width // 32)
                or first.dtype != torch.uint8 or second.dtype != torch.uint8
                or first_scale.dtype != torch.bfloat16 or second_scale.dtype != torch.bfloat16
                or not all(item.is_contiguous() and item.device == first.device
                           for item in (first, second, first_scale, second_scale))):
            raise ValueError('Invalid Kimi AITER W4A16 weights or topology')
        plan(first.device, 1, local, width)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare = maybe_make_prepare_finalize(
            moe=self.moe, quant_config=self.moe_quant_config, routing_tables=layer._expert_routing_tables(),
            allow_new_interface=True, use_monolithic=False)
        if prepare is None or prepare.activation_format != mk.FusedMoEActivationFormat.Standard:
            raise ValueError('Kimi AITER requires standard token-major expert inputs')
        self.moe_kernel = mk.FusedMoEKernel(prepare, self.experts_cls(self.moe, self.moe_quant_config))
