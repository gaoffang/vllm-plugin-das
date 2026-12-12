"""Per-forward HCU DeepEP HT/LL selection and owned buffer geometry."""

import sys

import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

logger = init_logger(__name__)


def validated_rdma_size_hint(capacity, hidden, ranks, experts):
    import deep_ep

    if any(type(value) is not int or value <= 0
           for value in (capacity, hidden, ranks, experts)):
        raise ValueError("DeepEP auto buffer dimensions must be positive integers")
    previous = 0
    for token_capacity in range(1, capacity + 1):
        hint = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=token_capacity,
            hidden=hidden, num_ranks=ranks, num_experts=experts,
        )
        if type(hint) is not int or not previous <= hint <= sys.maxsize or hint <= 0:
            raise ValueError(
                f"DeepEP auto RDMA size overflow at capacity {token_capacity}: "
                f"previous={previous}, current={hint!r}; verify the native DeepEP ABI"
            )
        previous = hint
    return previous


class DeepEPAutoAll2AllManager(DeepEPLLAll2AllManager):
    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)
        import deep_ep

        self.num_sms = 48
        self._auto_buffer = None
        self._auto_dimensions = None
        self._auto_rdma_hints = {}
        deep_ep.Buffer.set_num_sms(self.num_sms)

    def _make_all2all_kwargs(self, **dimensions):
        kwargs = super()._make_all2all_kwargs(**dimensions)
        key = tuple(dimensions[name] for name in (
            "max_num_tokens_per_dp_rank", "token_hidden_size",
            "num_ep_ranks", "num_global_experts",
        ))
        if key not in self._auto_rdma_hints:
            self._auto_rdma_hints[key] = validated_rdma_size_hint(*key)
        if kwargs["num_rdma_bytes"] != self._auto_rdma_hints[key]:
            raise ValueError("DeepEP auto native RDMA sizing changed during construction")
        kwargs["num_nvl_bytes"] = max(1_000_000_000, kwargs["num_nvl_bytes"])
        if self.internode and not envs.VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE:
            kwargs["num_rdma_bytes"] = max(500_000_000, kwargs["num_rdma_bytes"])
            kwargs["num_qps_per_rank"] = max(30, kwargs["num_qps_per_rank"])
        return kwargs

    def get_handle(self, kwargs):
        if not kwargs:
            if self._auto_buffer is None:
                raise RuntimeError("DeepEP auto must reserve LL dimensions before HT")
            return self._auto_buffer
        if self._auto_dimensions is not None:
            if kwargs != self._auto_dimensions:
                raise ValueError("DeepEP auto cannot change live native buffer dimensions")
            return self._auto_buffer
        handle = super().get_handle(kwargs)
        self._auto_dimensions = dict(kwargs)
        self._auto_buffer = handle
        return handle

    def max_sms_used(self):
        return self.num_sms


def use_low_latency(context, capacity, *, token_rows=None, full_decode_only=False):
    from ..dsv4_graph import capture_mode

    mode = capture_mode()
    if mode is None:
        mode = context.cudagraph_runtime_mode
    if mode == CUDAGraphMode.FULL:
        descriptor = context.batch_descriptor
        if (descriptor is None or not descriptor.uniform) and not full_decode_only:
            raise RuntimeError("DeepEP auto FULL capture requires a uniform decode descriptor")
        rows = token_rows if token_rows is not None else getattr(descriptor, "num_tokens", None)
        if type(rows) is not int or not 0 <= rows <= capacity:
            raise ValueError("DeepEP auto FULL descriptor exceeds LL capacity")
        if descriptor is not None and descriptor.num_tokens != rows:
            raise ValueError("DeepEP auto input rows differ from the Core descriptor")
        return True
    if mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
        return False
    raise ValueError("DeepEP auto requires a concrete Core CUDA Graph runtime mode")


class DeepEPAutoKernel:
    is_monolithic = False

    def __init__(self, ht_kernel, ll_kernel, ht_weights, ll_weights, capacity,
                 full_decode_only=False):
        if (ht_kernel.output_is_reduced() != ll_kernel.output_is_reduced()
                or ht_kernel.prepare_finalize.topk_indices_dtype()
                != ll_kernel.prepare_finalize.topk_indices_dtype()):
            raise ValueError("DeepEP auto delegates disagree on reduction or routing dtype")
        self.ht_kernel, self.ll_kernel = ht_kernel, ll_kernel
        self.ht_weights, self.ll_weights = ht_weights, ll_weights
        self.capacity = capacity
        self.full_decode_only = full_decode_only
        self.prepare_finalize = ht_kernel.prepare_finalize
        self.fused_experts = ht_kernel.fused_experts

    @property
    def can_overlap_shared_experts(self):
        return (self.ht_kernel.can_overlap_shared_experts
                and self.ll_kernel.can_overlap_shared_experts)

    def output_is_reduced(self):
        return self.ht_kernel.output_is_reduced()

    def supports_deferred_moe_finalize(self):
        return False

    def supports_lora(self):
        return False

    def apply(self, hidden_states, w1, w2, *args, **kwargs):
        self.ht_weights.validate(w1, w2, self.ht_weights.s1, self.ht_weights.s2)
        low_latency = use_low_latency(
            get_forward_context(), self.capacity,
            token_rows=None if hidden_states is None else hidden_states.shape[0],
            full_decode_only=self.full_decode_only,
        )
        kernel, packed = ((self.ll_kernel, self.ll_weights) if low_latency
                          else (self.ht_kernel, self.ht_weights))
        logger.info_once("DeepEP auto selected %s", "LL/masked" if low_latency else "HT/contiguous")
        if not low_latency and BreakableCUDAGraphCapture.is_active():
            from ..dsv4_breakable import apply_ht_capture

            return apply_ht_capture(
                kernel, hidden_states, packed.w1, packed.w2, *args, **kwargs,
            )
        return kernel.apply(hidden_states, packed.w1, packed.w2, *args, **kwargs)
