"""Use inherited Core runner algorithms with a private graph-manager factory."""

from types import FunctionType

from hcu_adapter.infra.native_namespace import bind_native

from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)

from .dsv4_graph import scoped_factory


class CaptureIntentManager(CudaGraphManager):
    def capture(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs"):
        return super().capture(scoped_factory(create_forward_fn), progress_bar_desc)


class HcuV4GraphManager(ModelCudaGraphManager, CaptureIntentManager):
    pass


class HcuV4MTPGraphManager(SpeculatorCudaGraphManager, CaptureIntentManager):
    """Preserve FULL descriptor intent for both MTP warmup and capture."""


def _bind_mtp_graph_factory(speculator):
    if not isinstance(speculator, MTPSpeculator):
        return
    original = speculator.init_cudagraph_manager.__func__
    if original.__globals__.get("SpeculatorCudaGraphManager") is not SpeculatorCudaGraphManager:
        raise RuntimeError("Core MTP graph manager factory changed")
    private = bind_native(original, {"SpeculatorCudaGraphManager": HcuV4MTPGraphManager})
    speculator.init_cudagraph_manager = private.__get__(speculator)


def _initialize_with_private_factory():
    original = GPUModelRunner.initialize_kv_cache
    if (not isinstance(original, FunctionType)
            or original.__globals__.get("ModelCudaGraphManager") is not ModelCudaGraphManager
            or "ModelCudaGraphManager" not in original.__code__.co_names):
        raise RuntimeError("Core V2 runner no longer exposes the inspected manager factory")
    return bind_native(original, {"ModelCudaGraphManager": HcuV4GraphManager})


class HcuV4ModelRunner(GPUModelRunner):
    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        _bind_mtp_graph_factory(self.speculator)

    initialize_kv_cache = _initialize_with_private_factory()
