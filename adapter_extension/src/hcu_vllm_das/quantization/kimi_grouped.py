"""Kimi K2.5-family group-32 CT admission for explicit AITER experts."""

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

from .dsv41_channel_fp8 import _field, _is_hcu


def grouped(scheme, default_format):
    if not scheme or (scheme.get('format') or default_format) != 'pack-quantized':
        return False
    weight = scheme.get('weights')
    return (
        scheme.get('input_activations') is None and scheme.get('output_activations') is None
        and _field(weight, 'type') == 'int' and _field(weight, 'num_bits') == 4
        and _field(weight, 'strategy') == 'group' and _field(weight, 'group_size') == 32
        and _field(weight, 'symmetric') is True and _field(weight, 'dynamic') is False
        and _field(weight, 'actorder') is None
    )


class KimiGroupedConfig(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return 'hcu_kimi_grouped_w4a16'

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (not _is_hcu() or user_quant not in (None, 'compressed-tensors', cls.get_name())
                or _field(hf_config, 'model_type') != 'kimi_k25'
                or _field(hf_config, 'architectures') != ['KimiK25ForConditionalGeneration']
                or _field(hf_quant_cfg, 'quant_method') != 'compressed-tensors'):
            return None
        text = _field(hf_config, 'text_config')
        fields = ('hidden_size', 'moe_intermediate_size', 'n_routed_experts',
                  'num_experts_per_tok', 'num_hidden_layers', 'hidden_act')
        if tuple(_field(text, key) for key in fields) != (7168, 2048, 384, 8, 61, 'silu'):
            return None
        groups = hf_quant_cfg.get('config_groups') or {}
        if groups and all(grouped(group, hf_quant_cfg.get('format')) for group in groups.values()):
            return cls.get_name()
        return None

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts) and layer.moe_config.moe_backend == 'aiter':
            from ..moe.kimi_grouped import KimiGroupedMethod, supported

            if supported(layer.moe_config) and not any(value is not None for value in (
                    self.kv_cache_scheme, self.transform_config, self.online_quantization_config)):
                self._add_fused_moe_to_target_scheme_map()
                projections = (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)
                schemes = [self.get_scheme_dict(layer, f'{prefix}.{index}.{projection}')
                           for index in range(layer.moe_config.num_logical_experts)
                           for projection in projections]
                if grouped(schemes[0], self.quant_format) and all(item == schemes[0] for item in schemes):
                    return KimiGroupedMethod(schemes[0]['weights'], layer.moe_config)
        return super().get_quant_method(layer, prefix)
