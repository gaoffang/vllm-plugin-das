"""CPU manager, per-call snapshot and Core configuration contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hcu_vllm_das.moe import deepep_auto as candidate
from vllm.config import CUDAGraphMode, ParallelConfig
from vllm.forward_context import BatchDescriptor
from vllm.platforms.interface import Platform


def test_rdma_hint_checks_intermediate_capacities_not_only_final(monkeypatch):
    import deep_ep

    hints = {1: 1024, 2: -1024, 3: 4096}
    monkeypatch.setattr(deep_ep.Buffer, "get_low_latency_rdma_size_hint",
                        lambda **kwargs: hints[kwargs["num_max_dispatch_tokens_per_rank"]])
    with pytest.raises(ValueError, match="overflow at capacity 2"):
        candidate.validated_rdma_size_hint(3, 4096, 8, 256)


@pytest.mark.parametrize("hint", [0, -1, True, None, 2**64])
def test_rdma_hint_rejects_invalid_native_sizes(monkeypatch, hint):
    import deep_ep

    monkeypatch.setattr(deep_ep.Buffer, "get_low_latency_rdma_size_hint", lambda **kwargs: hint)
    with pytest.raises(ValueError, match="overflow"):
        candidate.validated_rdma_size_hint(1, 4096, 8, 256)


def test_rdma_hint_allows_realistic_sizes_above_two_gib(monkeypatch):
    import deep_ep

    monkeypatch.setattr(deep_ep.Buffer, "get_low_latency_rdma_size_hint",
                        lambda **kwargs: 2**31 + 4096 * kwargs["num_max_dispatch_tokens_per_rank"])
    assert candidate.validated_rdma_size_hint(512, 4096, 8, 256) == 2**31 + 4096 * 512


@pytest.mark.parametrize("mode,uniform,expected", [
    (CUDAGraphMode.FULL, True, True),
    (CUDAGraphMode.PIECEWISE, False, False),
    (CUDAGraphMode.PIECEWISE, True, False),
    (CUDAGraphMode.NONE, True, False),
    (CUDAGraphMode.NONE, False, False),
])
def test_forward_policy_does_not_guess_prefill_from_small_token_counts(mode, uniform, expected):
    context = SimpleNamespace(cudagraph_runtime_mode=mode,
                              batch_descriptor=BatchDescriptor(8, uniform=uniform))
    assert candidate.use_low_latency(context, 512) is expected


@pytest.mark.parametrize("descriptor", [None, BatchDescriptor(8, uniform=False)])
def test_full_graph_refuses_unknown_phase(descriptor):
    with pytest.raises(RuntimeError, match="uniform decode"):
        candidate.use_low_latency(SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL, batch_descriptor=descriptor,
        ), 512)


def test_full_graph_checks_capacity_before_native_dispatch():
    with pytest.raises(ValueError, match="capacity"):
        candidate.use_low_latency(SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            batch_descriptor=BatchDescriptor(513, uniform=True),
        ), 512)


def test_concrete_mode_required():
    with pytest.raises(ValueError, match="concrete"):
        candidate.use_low_latency(SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        ), 512)


def test_core_keeps_large_piecewise_buckets_out_of_full_decode_capacity():
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    manager = CudaGraphManager.__new__(CudaGraphManager)
    manager.compilation_config = SimpleNamespace(
        cudagraph_capture_sizes=[6, 384, 512], max_cudagraph_capture_size=512,
    )
    manager.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    manager.max_num_reqs = 64
    manager.decode_query_len = 6
    manager.varlen_decode = False
    manager.lora_capture_cases = [0]
    manager.ubatch_runner = None
    manager.vllm_config = SimpleNamespace(
        speculative_config=None, cache_config=SimpleNamespace(use_kda_recoverssm=False),
    )
    manager._capture_descs = {}
    manager._candidates = {}
    manager._init_candidates()
    full = manager._capture_descs[CUDAGraphMode.FULL]
    piecewise = manager._capture_descs[CUDAGraphMode.PIECEWISE]
    assert max(descriptor.num_tokens for descriptor in full) == 384
    assert max(descriptor.num_tokens for descriptor in piecewise) == 512
    for descriptor in full:
        context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL,
                                  batch_descriptor=BatchDescriptor(descriptor.num_tokens, uniform=True))
        assert candidate.use_low_latency(context, 384, token_rows=descriptor.num_tokens)
    assert not candidate.use_low_latency(SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        batch_descriptor=BatchDescriptor(512, uniform=False),
    ), 384, token_rows=512)


def test_v2_full_capture_accepts_real_context_without_uniform_legacy_descriptor():
    from vllm.config import VllmConfig
    from vllm.forward_context import get_forward_context, set_forward_context

    config = VllmConfig()
    with set_forward_context(None, config, num_tokens=8,
                             cudagraph_runtime_mode=CUDAGraphMode.FULL):
        context = get_forward_context()
        assert context.batch_descriptor.num_tokens == 8
        assert not context.batch_descriptor.uniform
        assert candidate.use_low_latency(context, 512, token_rows=8,
                                         full_decode_only=True)
        with pytest.raises(RuntimeError, match="uniform decode"):
            candidate.use_low_latency(context, 512, token_rows=8)
        with pytest.raises(ValueError, match="capacity"):
            candidate.use_low_latency(context, 512, token_rows=513,
                                      full_decode_only=True)


def test_full_decode_contract_still_checks_descriptor_input_agreement():
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL,
                              batch_descriptor=BatchDescriptor(8, uniform=True))
    with pytest.raises(ValueError, match="differ"):
        candidate.use_low_latency(context, 512, token_rows=16, full_decode_only=True)


def test_v2_full_capture_and_warmup_keep_ll_with_runtime_mode_none():
    from vllm.config import VllmConfig
    from vllm.forward_context import get_forward_context, set_forward_context
    from hcu_vllm_das.dsv4_graph import capture_scope

    config = VllmConfig()
    with capture_scope(CUDAGraphMode.FULL), set_forward_context(
            None, config, num_tokens=8, cudagraph_runtime_mode=CUDAGraphMode.NONE):
        context = get_forward_context()
        assert context.cudagraph_runtime_mode == CUDAGraphMode.NONE
        assert candidate.use_low_latency(context, 512, token_rows=8,
                                         full_decode_only=True)
    with set_forward_context(None, config, num_tokens=8):
        assert not candidate.use_low_latency(get_forward_context(), 512,
                                             token_rows=8, full_decode_only=True)


def test_real_core_config_accepts_auto_without_changing_ordinary_backends():
    from hcu_vllm_das.dsv4_config import publish_backend_choice
    from pydantic import TypeAdapter, ValidationError
    from vllm.engine.arg_utils import get_kwargs

    publish_backend_choice()
    assert ParallelConfig(all2all_backend="deepep_auto").all2all_backend == "deepep_auto"
    assert ParallelConfig().all2all_backend == "allgather_reducescatter"
    assert not hasattr(Platform, "get_custom_all2all_manager_cls")
    assert "deepep_auto" in get_kwargs(ParallelConfig)["all2all_backend"]["choices"]
    with pytest.raises(ValidationError):
        TypeAdapter(ParallelConfig).validate_python({"all2all_backend": "unknown_backend"})


def test_capture_factory_carries_descriptor_in_warmup_and_capture_and_resets():
    from hcu_vllm_das.dsv4_graph import capture_mode, scoped_factory

    seen = []

    def create(desc, warmup):
        def forward(mode):
            seen.append((warmup, mode, capture_mode()))
            if not warmup:
                raise ValueError("capture failure")
        return forward

    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)
    factory = scoped_factory(create)
    factory(desc, warmup=True)(CUDAGraphMode.NONE)
    assert capture_mode() is None
    with pytest.raises(ValueError, match="capture failure"):
        factory(desc, warmup=False)(CUDAGraphMode.NONE)
    assert capture_mode() is None
    assert seen == [(True, CUDAGraphMode.NONE, CUDAGraphMode.FULL),
                    (False, CUDAGraphMode.NONE, CUDAGraphMode.FULL)]


def test_runner_factory_does_not_rebind_core_manager_or_modify_core_method():
    from hcu_vllm_das.dsv4_runner import HcuV4GraphManager, HcuV4ModelRunner
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original = GPUModelRunner.initialize_kv_cache
    private = HcuV4ModelRunner.initialize_kv_cache
    assert private.__code__ is original.__code__
    assert original.__globals__["ModelCudaGraphManager"] is ModelCudaGraphManager
    assert private.__globals__["ModelCudaGraphManager"] is HcuV4GraphManager


@pytest.mark.parametrize("group,enabled,custom", [
    ("ep:0", True, True), ("ep:0", False, False), ("tp:0", True, False),
])
def test_native_communicator_seam_preserves_backend_and_only_selects_ep(
        monkeypatch, group, enabled, custom):
    from hcu_vllm_das.moe import dsv4_communicator as communicator

    calls = []
    config = SimpleNamespace(parallel_config=SimpleNamespace(all2all_backend="deepep_auto"))
    monkeypatch.setattr(communicator, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(communicator, "get_all2all_manager_cls", lambda backend: "sample.Manager")
    manager = object()
    monkeypatch.setattr(communicator, "resolve_obj_by_qualname",
                        lambda path: lambda *args: manager)

    def initialize(self, *args, use_all2all):
        calls.append(use_all2all)
        self.cpu_group = args[0]
        self.is_ep_communicator = group.startswith("ep:")
        self.all2all_backend = "deepep_auto"
        self.use_all2all = self.is_ep_communicator and use_all2all
        self.all2all_manager = None

    monkeypatch.setattr(communicator.CudaCommunicator, "__init__", initialize)
    instance = communicator.HcuV4Communicator(object(), unique_name=group, use_all2all=enabled)
    assert calls == [False if custom else enabled]
    assert (instance.all2all_manager is manager) == custom
    assert config.parallel_config.all2all_backend == "deepep_auto"


def test_buffer_is_shared_and_live_dimensions_cannot_change():
    manager = candidate.DeepEPAutoAll2AllManager.__new__(candidate.DeepEPAutoAll2AllManager)
    manager._auto_buffer = manager._auto_dimensions = None
    with pytest.raises(RuntimeError, match="before HT"):
        manager.get_handle({})
    handle = object()
    dimensions = {"max_num_tokens_per_dp_rank": 512}
    parent = candidate.DeepEPLLAll2AllManager
    with patch.object(parent, "get_handle", return_value=handle) as allocate:
        assert manager.get_handle(dimensions) is handle
        assert manager.get_handle({}) is handle
        assert manager.get_handle(dict(dimensions)) is handle
        assert allocate.call_count == 1
        with pytest.raises(ValueError, match="dimensions"):
            manager.get_handle({"max_num_tokens_per_dp_rank": 1024})


def test_dispatch_uses_one_snapshot_for_prepare_expert_finalize():
    events = []

    class Kernel:
        can_overlap_shared_experts = True
        prepare_finalize = SimpleNamespace(topk_indices_dtype=lambda: "int64")
        fused_experts = object()

        def __init__(self, label):
            self.label = label

        def output_is_reduced(self):
            return True

        def apply(self, hidden, first, second, *args, **kwargs):
            events.extend((self.label, first, second))
            return self.label

    weights = SimpleNamespace(w1=object(), w2=object(), s1=object(), s2=object(),
                              validate=lambda *args: None)
    low = SimpleNamespace(w1=object(), w2=object())
    dispatcher = candidate.DeepEPAutoKernel(Kernel("ht"), Kernel("ll"), weights, low, 512)
    modes = [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE]
    for mode in modes:
        context = SimpleNamespace(cudagraph_runtime_mode=mode,
                                  batch_descriptor=BatchDescriptor(8, uniform=True))
        with patch.object(candidate, "get_forward_context", return_value=context):
            assert dispatcher.apply(None, weights.w1, weights.w2) == ("ll" if mode == CUDAGraphMode.FULL else "ht")
    assert events == ["ll", low.w1, low.w2, "ht", weights.w1, weights.w2,
                      "ht", weights.w1, weights.w2]
