# Hy3 Channel INT8 EP8 v0.33

Historical user-run service: run/20261208_111743, Application startup complete.
HumanEval: 152/164, 92.68%; raw report retained in humaneval.json.
Core3e7a4fe40e, Adaptera625e68f, Plugin44bfe6d plus working changes.
Runtime uses candidate gfx936 native binaries under artifacts/core-native-gfx936,
not arbitrary installed Core libraries. The submitted source is not a fresh wheel qualification.

## Implementation and limits

Core owns model, CT loading, routing and reduction. Plugin admits only Hy3 BF16
E192/local24/H4096/I1536/top8 EP8 on gfx936; existing EP2 remains separate.
The native AITER component recheck FAILED numerical comparison (77.1% mismatch);
retain that failure. The Hy3 execution guard forces whole-call Core Triton fallback
rather than executing the unqualified native plan. AITER selection is not ASM
qualification or a performance improvement. No new Adapter production change.
The historical parser CPU check passed; native/Graph and final-source model
revalidation remain separate. Do not interpret the model score as native-plan acceptance.

## Recorded launch recipe

    vllm serve /public/opendas/DL_DATA/llm-models/Hy3-Channel-INT8-w8a8 --tensor-parallel-size 8 --host 127.0.0.1 --port 8202 --served-model-name default_model --trust-remote-code --enable-expert-parallel --dtype bfloat16 --attention-backend FLASH_ATTN --moe-backend aiter --kv-cache-dtype fp8_e5m2 --enable-prefix-caching --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 --enable-auto-tool-choice --tool-call-parser hy_v3 --reasoning-parser hy_v3 --max-num-batched-tokens 16384 --max-num-seqs 64

Effective model length in engine log:262144. See original run's test.sh for source overlay and native selection.
AI-assisted preparation; original full-model evaluation manually executed by user.

## Historical withdrawn 028-contract experiment

A previous experimental branch used the52c7bf4 selector, layout preparation
and public AITER execution contract. That early execution branch was removed
from production by e6ea5f3. Current Hy3 EP8 production always uses Core Triton
fallback with canonical weights, scales and expert_map. The028 helper is only
a diagnostic under tools/diagnostics, outside the wheel source directory.

Service run20261208_152525 reached readiness with the isolated candidate source.
HumanEval150/164 (91.46%),164 requests succeeded, no request errors.
Report:humaneval-028-contract.json. Compared with the original fallback cohort,
the same12tasks fail and tasks101/130 additionally fail; no failed sample is
token-truncated. Prompts match. Candidate max_tokens30000, baseline16384;
baseline sent enable_thinking=false, candidate omitted it. Checkpoint template
defaults reasoning_effort=no_think; neither cohort retains nonempty reasoning.
These are historical cohorts, not a controlled numerical equivalence proof.

Synthetic saved-input component comparison: both actual028 AITER and033 AITER
produce bitwise-equal outputs for each shuffle request. Both select Triton,
need_shuffle=false and need_shuffle_scale=false; each differs from Core
fallback by max_abs0.4306640625 and fails the existing comparison tolerance.
No independent oracle verdict, performance or native ASM acceptance is claimed.
Reintroducing this experiment requires independent numerical, changed-input
Graph, checkpoint-weight and final installed-combination qualification.

## Historical review correction (e6ea5f3)

The subsequent028-contract early execution branch was removed from production after review.
It bypassed the unqualified-plan guard and omitted solution-specific expert-map and shuffle contracts.
The exact028 helper is retained only at tools/diagnostics/hy3_dispatch_028.py for comparison, not imported by production.
That revision refused all Hy3 native plans and passed canonical tensors to Core fallback.
The150/164 report describes the removed experimental path only, not the current production route.
The independent811 tool candidate is unchanged and remains experimental.

## BW1000 / gfx936: bounded public AITER Triton candidate

The exception is for AITER `0.1.9+dtk2610.torch2130.2612291926.g241f2f`
with boltops `0.1.0+dtk2610.2612270938.g74bb0c`. Only non-shuffled dynamic
W8A8 SiLU plans with `COMBINE_SCALE_LOAD=False` qualify. Tile tuples are
`(BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M)`:

| Token count | Tuple |
| --- | --- |
| 1, 8 | (16, 32, 64, 1) |
| 64, 120 | (64, 64, 32, 8) |

The isolated 8-rank check used the first MoE layer's 192 real experts,
router and bias, synthetic BF16 states, changing routes, and the original
0.28 dispatch helper. Across 96 rank samples, graph replay matched each
path's own eager result bitwise; all 33 empty-route outputs were zero.
Across 12 FP32 reductions outside capture, relative L2 to an independent
dynamic INT8 reference was 0.1904–0.5578% for AITER and 0.7050–1.1368% for
Core. This is not bitwise agreement between providers, a reversal of the
historical failure, or qualification of ASM, other builds or arbitrary M.

### 2026-12-31 full model, case 517

BW1000 x8, Core 3e7a4f, Adapter ef7bdf unchanged, candidate Plugin wheel
SHA256 `bfe6460738359d4a43e423349871c1fc2c1ca7a6f2e6b3a9a1ebd27d9fec2b0f`.
The two local runs used the same image (not the original CI image), all
112 checkpoint files, launch recipe, scoring scripts and 164 request bodies.
TP8, EP, BF16, FLASH_ATTN, HND, FP8 E5M2 KV, MTP3 and `--moe-backend aiter`
were retained. All eight ranks logged `executed:hy3-ep8-triton` for each of
the four admitted sizes. Another 67 distinct sizes retained the Core fallback.
These are deduplicated events including graph capture, not traffic shares.

HumanEval pass@1: Core guard 153/164 (93.29%), candidate 154/164 (93.90%).
New passes: 127, 135, 163. New failures: 83, 130. No truncations. One
completion per task, temperature 0, top_p 1, seed 517, no_think, max_tokens
16384, concurrency 32. The offline harness used EvalScope 1.9.1 templates,
extraction and isolated correctness checks, not the EvalScope CLI. This
single comparison is not a statistical improvement or speedup claim.

Both runs passed 4/4 health and 5/7 functional checks: F01 failed strict
answer matching and F07 returned the answer without reasoning. Enabling
reasoning separately does not replace F07. Only F01 was available from the
original case 517; the rest used supplemental case 455 requests. This is
not a full CI pass. The candidate server exited with code 0 and released
all eight devices.
