"""Lazy registration of Core Hy3 target and draft with scoped TP8 experts."""

import hashlib
from importlib.metadata import version
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module

MODULE = 'hcu_vllm_das.hy3_fp8'
FACTOR = 'VLLM_HCU_HY3_FP8_POLICY'
MODELS = {
    'HYV3ForCausalLM': ('vllm.model_executor.models.hy_v3', 'HYV3ForCausalLM', 'Target'),
    'HYV3MTPModel': ('vllm.model_executor.models.hy_v3_mtp', 'HYV3MTP', 'Draft'),
}
_lifecycle = adapter_module('runtime_lifecycle').ProcessLocalLifecycle(
    runtime_action='hy3-channel-fp8-models')
_disabled = adapter_module('kill_switch').op_disabled
_publication = None


def _owner(entry):
    return getattr(entry, 'module_name', None), getattr(entry, 'class_name', None)


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        return
    from vllm import envs

    registry, entries, _ = _publication
    if (_disabled('vllm_aiter_fp8_moe')
            or envs.environment_variables.get(FACTOR) is not compile_factor
            or any(registry.models.get(arch) is not entry or
                   _owner(entry) != (MODULE, MODELS[arch][2]) for arch, entry in entries.items())):
        raise ExtensionCommitError('Hy3 FP8 model or compile factor owner changed')


def compile_factor():
    check_health()
    return _publication[2] if _publication is not None else None


def _publish():
    global _publication
    from vllm import envs
    from vllm.model_executor.models.registry import ModelRegistry

    for arch, (module, original, candidate) in MODELS.items():
        if _owner(ModelRegistry.models.get(arch)) not in ((module, original), (MODULE, candidate)):
            raise RuntimeError(f'Unexpected model owner for {arch}')
    if envs.environment_variables.get(FACTOR) not in (None, compile_factor):
        raise RuntimeError('Unexpected owner for Hy3 FP8 compile factor')
    digest = hashlib.sha256(version('aiter').encode())
    for filename in ('hy3_fp8.py', 'glm53_fp8_moe.py', 'moe/aiter_fp8.py'):
        digest.update((Path(__file__).parent / filename).read_bytes())
    try:
        for arch, (_, _, candidate) in MODELS.items():
            if _owner(ModelRegistry.models[arch]) != (MODULE, candidate):
                ModelRegistry.register_model(arch, f'{MODULE}:{candidate}')
        envs.environment_variables[FACTOR] = compile_factor
        entries = {arch: ModelRegistry.models[arch] for arch in MODELS}
        _publication = ModelRegistry, entries, digest.hexdigest()
        check_health()
    except Exception as error:
        raise ExtensionCommitError('Hy3 FP8 model registration failed') from error


def activate(context):
    if not _disabled('vllm_aiter_fp8_moe'):
        _lifecycle.run_once('hy3-channel-fp8-models', _publish)
    check_health()


def extension_spec():
    return ExtensionSpec(name='das-hcu-hy3-fp8', api_version=1, priority=97,
                         capabilities=frozenset({'hy3-channel-fp8'}), activate=activate,
                         check_health=check_health)
