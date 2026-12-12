# DeepSeek-R1-0528-W4A8-V2: existing v0.33 path and validation

## Scope and ownership

This is a documentation-only delivery for the exact checkpoint
`hygon/DeepSeek-R1-0528-W4A8-V2`. It records existing v0.33 support and actual
v0.28/v0.33 measurements, not a new optimization or a fix for all failed gates.
Do not substitute `DeepSeek-R1-W4A8-V2_6`, a V4 checkpoint or another model's score.
Hardware: nmz10 (10.16.1.10), BW1100/gfx938, TP8 on eight devices, without EP.

The qualified source bases are:

| Repository | Commit | Runtime changes in this delivery |
| --- | --- | --- |
| Core | `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d` | None |
| Adapter | `d83d04a7acae9f640575aa5546894620dc2366f8` | None |
| Plugin | `9ff7c4f6b2140e0c97cec7c578aec6b849afd9c8` | None; Skill/reference only |

Keep one model branch, `port/deepseek-r1-0528-w4a8-v033`, and one Plugin
documentation PR. Adapter and Core need neither empty commits nor empty PRs.
The documentation commit does not create a new cross-repository runtime dependency.

## Existing features, not new ports

- Core owns the DeepSeek model, MLA, MTP, checkpoint loading, scheduling and KV
  lifecycle. Reuse its `deepseek_v2.py` and `deepseek_mtp.py` implementations.
- Plugin already owns checkpoint-driven `slimquant_w4a8`, dense INT8 selection,
  and packed AITER expert preparation. Relevant existing commits are
  `54c9771` (#578), `254fa1a` (#580) and `f92b727` (#615). Their broader EP/other-model
  scope is not evidence that this plain TP8 model exercised those paths.
- Adapter's existing platform/attention registration and
  `vllm_dense_flashmla_dtk.py` supply the dense FLASHMLA/E4M3 route. Do not replace
  it with V4 sparse attention or copy the old Core implementation.
- The old Plugin reference was `65a33fe1924e34b00eb383f9bcbb46ce207524f1` and was
  refreshed to `138b8b47cc42542ff56e97e343ba1704300dee61`; relevant R1 files did not
  change between those references. This source inspection is distinct from
  the measured installed v0.28 baseline container.
- Preserve `LMSLIM_USE_GLOBAL_MOE_CACHE=1` and `VLLM_HCU_USE_CAT_MLA=0`. Retaining
  an environment variable or finding a vendor reader does not prove the old
  Global MoE cache optimization is active or equivalent on the current AITER path.
- Actual packed AITER dispatch selected **triton/raw**, not MOE_C. Backend names
  are not proof of a different native implementation or of a performance gain.

## Original launch contract

```bash
export LMSLIM_USE_GLOBAL_MOE_CACHE=1
export VLLM_HCU_USE_CAT_MLA=0

vllm serve hygon/DeepSeek-R1-0528-W4A8-V2 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --dtype bfloat16 \
  --attention-backend FLASHMLA \
  --moe-backend aiter \
  --kv-cache-dtype fp8_e4m3 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --max-model-len 131072 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64
```

The original project `test.sh` uses the three-repository Python source overlay.
Only deployment metadata changes: local weights
`/llm-models/vllm-w8a8-models/DeepSeek-R1-0528-W4A8-V2`, loopback port8251 and
served name `default_model`. Do not add a quantization CLI, EP, reasoning/tool
parser, no-async flag or another backend not requested by the user.

Target container: `gf_test_vllm_033_1130`; baseline: `gf_test_vllm_028_1120`.
Python3.12.12, Torch2.13/DTK2610, Transformers5.20.2, EvalScope1.15.1.
The overlay reuses installed native libraries; this is not a native rebuild or
installed-wheel qualification. Runtime module/native paths are preserved in
the project's `run/serve-*/source-runtime.json`.
The local checkpoint has 163 shards and 91991 tensors (about356.5GB); index
existence and selected headers were checked, not every payload byte. No immutable
Hub revision or complete payload hash is claimed.

## Measured results, 2026-12-12

Original-command serving, generation and main/draft FULL_AND_PIECEWISE Graph
capture pass. CPU regression: **91 passed, 10 hardware skipped**. Independent
dense loading/changed-input Graph: BF16 and FP16, **2 passed**. Packed production
method: local TP8 shard geometry H7168/I256/E256/top8, batch1/8/64 with two
changed-input/routing waves each, **6 passed**. Fixed `rtol=0.01, atol=0.001`,
zero observed maximum absolute error against the independent FP64 reference
with the actual BF16 intermediate-storage rounding.
These structured single-shard probes are not independent eight-rank collective
or broad random-weight qualification.

Full HumanEval uses 164 tasks, one generated answer per task, batch8, seed42,
temperature0, top_p1, max_tokens30000 and timeout6000. Preserve the project's
original code extraction; the launch command has no reasoning parser. Both
runtimes use identical per-task actual messages and input token counts.

| Runtime | Passed / total | Single-sample Pass@1 | Request errors | Truncated |
| --- | --- | --- | --- | --- |
| v0.28 measured baseline | 158/164 | 96.3415% | 0 | 0 |
| v0.33 measured target | 162/164 | 98.7805% | 0 | 0 |

All164 responses stop normally in both runs. The measured delta is +4 tasks,
**+2.4390 percentage points**: improvements47,57,75,163, no regressed tasks;
116 and145 fail in both. Every failure remains in the score. One complete run
per runtime is not statistical equivalence or a general performance claim.

Use the original project's `nuhup-acc.sh --foreground` only against the already
running target service, with `VLLM_PYTHON` set to the recorded Python3.12
interpreter and `HUMANEVAL_SCORER_URL` set to an independently started isolated
scorer owned by this run. Do not execute generated code in the service container
or point at another task's gateway. The expanded measured command is preserved
in `run/accuracy-20261212_155809-712914/accuracy.command`:

```bash
"$VLLM_PYTHON" -I tool/evaluate_isolated.py eval \
  --model default_model --api-url http://127.0.0.1:8251/v1 \
  --api-key EMPTY --eval-type openai_api \
  --generation-config '{"temperature":0,"top_p":1,"max_tokens":30000,"timeout":6000}' \
  --eval-batch-size 8 --datasets humaneval --limit 164 --seed 42 \
  --work-dir run/new-humaneval-evidence
```

The target accuracy process exits0, but the combined validation controller
exits1: **strict prefix full-output equality fails**. Both requests return the
target marker; raw content includes unseparated reasoning and differs. Prefix
hit delta1984 and MTP counters67 drafts/201 draft tokens/121 accepted tokens
show execution, not cache numerical equivalence. The v0.28 raw prefix pair also
differs; that neither clears the v0.33 failed gate nor diagnoses cache corruption.
Do not describe this as every functional gate passing.

Generated code executes only in the isolated non-root/read-only Docker scorer,
without network/GPU/credentials/Home mounts, with resource limits and the official
four-second task limit. Official scorer SHA256:
`912739f5b439505aaf616de316793782d2a08405e82e1b9025190362c7ca406b`.

## Evidence and remaining gates

Project root:
`/public/home/gaofang/gf_proj/vllm033-update/vllm033-DeepSeek-R1-0528-W4A8-V2`.
Evidence paths below are archived locally, not bundled in this repository.

- CPU: `run/serial-adaptation-20261212_1540/cpu-retry1/junit.xml`.
- Target serving/accuracy/source freeze/failed prefix:
  `run/serial-adaptation-20261212_1552`.
- Target predictions/reviews: `run/accuracy-20261212_155809-712914/20261212_155843`.
- Baseline: `run/baseline-028-20261212_1656`; samples/reviews:
  `run/accuracy-20261212_170601-714202/20261212_170639`.
- Exact-input comparison: `run/serial-adaptation-20261212_1552/humaneval-comparison.json`.
- Native: `run/native-completion-20261212_1736`; packed selection/errors are in
  `packed/probe/result.json`.

The initial launcher/controller and host/container path-mapping failures, plus
the dense probe's missing plugin activation, remain archived in `MIGRATION.md`.
They are not additional completed accuracy runs. Both measured services exited
under controlled cleanup, but nanobind shutdown warnings remain; do not claim
warning-free shutdown.

There is no 131072-token request boundary, full-length concurrency, independent
throughput or old Global MoE cache equivalence qualification. Configured limits
are not completed stress tests. Remote CI and human review remain separate.
During this documentation publication nmz10's eight cards were busy, so no new
GPU service or accuracy run was started and no other task was interrupted.
Final product-file hashes must match the pre/post full-accuracy freeze; a
documentation-only commit is not a second runtime validation or a prefix fix.
Keep this remaining-gate status visible in the PR, preferably as a draft until
the owner agrees on the unresolved functional acceptance scope.

Rollback of this documentation commit changes no runtime behavior. Reproduce
the qualified source combination above rather than changing the original
attention/KV/Graph contract. This report and its preparation used AI assistance.
