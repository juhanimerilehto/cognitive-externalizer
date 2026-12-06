# Local Model Evaluation

Measured on the Cognitive Externalizer workstation on 2026-12-05. This is a
research evaluation. No candidate replaced the configured model, and the
live knowledge store was not used for replays.

The results support a **Qwen3.5-4B Q4/Vulkan quality pilot** while retaining
the current model as a rollback target. Use **LFM3 QAD Q4** when the CPU
profile needs low memory, or **MiniCPM5-15B Q4** when this workstation can
spend roughly 15 GiB of RAM on stronger extraction. Use **d1 binary support**
for review signals, with DeBERTa FP32 as an independent comparison.
None of the tested models or pairs qualifies for autonomous knowledge approval.

The completed set contains 5,838 scored case executions across 117 model
profiles or repetitions, plus 82 application sessions and six ranking runs.
Cases are reused between profiles. The totals exclude failed template-only
requests and the encoder-only reranking runs with no scoring head.

## What Was Measured

- **Evidence:** 90 author-written premise/claim pairs from 30 excerpts, with 30
  supported, 30 contradicted and 30 insufficient. The cases stress scope,
  numeric bounds, time, attribution, partial support and untrusted text. Six
  pairs are Finnish, which is too few to qualify language support.
- **External evidence:** Two contiguous 100-row slices of round 1 and the first
  100 rows of round 3 from the [ANLI test sets](https://huggingface.co/datasets/facebook/anli).
  These are diagnostic samples, not the full benchmark. DeBERTa was fine-tuned
  using ANLI training data. The slices have 39, 25 and 47 supported claims.
- **Graph-admission holdout:** 54 new pairs from 18 excerpts about claim scope,
  correction, relation direction, repeated provenance and other graph-specific
  errors. The evidence thresholds were fixed before this set was written.
- **Extraction:** 16 four-passage source selection cases. The full ID set
  must match, including an empty set when no evidence answers the question.
- **Reporting:** The same 16 questions with prose and citations. Exact
  citation-set match measures selection only. An answer can cite an irrelevant
  passage when explaining that it is irrelevant; it can also cite the right
  passage while making a claim the passage does not support.
- **Application:** The same four related queries and a fresh store per replay,
  with raw agent outputs, repair/fallback markers, graph snapshots and Markdown.
  The current app's hash embedding mode was active. This tests where a model
  swap helps the current implementation, not a fully source-grounded pipeline.

False support is a contradicted or insufficient pair classified as supported.
Its denominator is the number of non-support pairs. Missed support and the
full confusion matrix are saved separately. These measures are source-relative,
not indicators of ground truth.

## Hardware and Conditions

Ryzen 9 5950X (16 cores, 32 threads), 128 GiB RAM, RTX 4070 (12,282 MiB), Windows,
Python 3.12.12. The installed model ran on CUDA with PyTorch 2.6.0+cu124 and
Transformers 5.3.0. GGUF ran on [llama.cpp b13005](https://github.com/ggml-org/llama.cpp/releases/tag/b13005),
with the CPU-only or Vulkan Windows build. The evidence and extraction runs
typically used 4,096 context tokens, up to 96 generated tokens, one request in
flight, thinking disabled, greedy decoding and JSON grammar on GGUF.
BF16 Transformers had prompt instructions without grammar. These are concrete
deployable profiles, so comparisons spanning those profiles cannot isolate
the effect of quantization from backend, template or grammar differences.

Per-item latencies for batched classifiers are amortized, not latency to
serve a single request. Some runs overlapped with downloads or other CPU jobs.
GPU memory sampled with nvidia-smi includes the desktop and other processes;
PyTorch allocator measurements are separate. Server logs record CPU or GPU
placement, runtime buffers and token counts.

## Main Results

| Model and runtime | Local evidence | Local false support | Extraction | ANLI R1 first 100 | ANLI false support | Local p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B BF16 CUDA | 78/90 | 3/60 | 9/16 | 44/100 | 4/61 | 1.417 s |
| Qwen3.5-2B Q4 Vulkan | 78/90 | 3/60 | 9/16 | 52/100 | 7/61 | 0.155 s |
| Qwen3.5-2B Q4 CPU | 79/90 | 3/60 | 9/16 | 51/100 | 7/61 | 1.010 s |
| Qwen3.5-4B Q4 Vulkan | 86/90 | 1/60 | 11/16 | 63/100 | 11/61 | 0.266 s |
| Qwen3.5-4B Q4 CPU | 86/90 | 1/60 | 12/16 | n/a | n/a | 2.370 s |
| LFM3-1.7B QAD Q4 Vulkan | 79/90 | 4/60 | 11/16 | 50/100 | 17/61 | 0.100 s |
| LFM3-1.7B QAD Q4 CPU | 80/90 | 4/60 | 11/16 | n/a | n/a | 1.018 s |
| MiniCPM5-2B Q4 Vulkan | 71/90 | 5/60 | 11/16 | 58/100 | 20/61 | 0.117 s |
| MiniCPM5-2B Q4 CPU | 72/90 | 5/60 | 10/16 | n/a | n/a | 1.252 s |
| MiniCPM5-15B-A2.5B Q4 Vulkan | 87/90 | 1/60 | 14/16 | 60/100 | 3/61 | 0.121 s |
| MiniCPM5-15B-A2.5B Q4 CPU | 87/90 | 1/60 | 14/16 | 62/100 | 2/61 | 1.345 s |
| MiniCPM5-1B Q4 CPU | 36/90 | 0/60 | 0/16 | n/a | n/a | 0.645 s |
| K2-Horizon 0.9B Q6 CPU | 41/90 | 1/60 | 8/16 | n/a | n/a | 0.574 s |
| Granite 4.2 3B Q4 Vulkan | 78/90 | 1/60 | 7/16 | 45/100 | 5/61 | 0.167 s |
| Granite 4.2 3B Q4 CPU | 80/90 | 1/60 | 9/16 | n/a | n/a | 2.282 s |
| DeBERTa FP32 CPU | 81/90 | 1/60 | n/a | 72/100 | 8/61 | 0.276 s |
| DeBERTa INT8 ONNX CPU | 70/90 | 5/60 | n/a | 59/100 | 16/61 | 0.026 s |
| d1-2B Q4 ONNX CPU, three-way | 73/90 | 7/60 | 11/16 | 63/100 | 14/61 | 0.507 s |

Judge p50 for authored evidence is amortized across a batch of three. d1
extraction is a separate typed multiple-choice run at 1.322 s p50. The LFM3,
Qwen and MiniCPM Vulkan local runs peaked at 2,508, 2,772 and 2,968 MiB of
sampled dedicated GPU usage including the desktop. Logs confirm 25/25, 25/25
and 43/43 GPU layers. CUDA Qwen peaked at 4,284 MiB of reserved PyTorch memory
on the local suite, a different measurement from total GPU usage.
Qwen3.5-4B offloaded 33/33 layers with a sampled total peak of 4,530 MiB.
Granite peaked at 4,032 MiB on the same suite. MiniCPM5-1B missed 28/30
supported cases and the sampled 0.70-temperature replay did not recover its
extraction performance. Its zero false approvals are not a quality win.
The [K2-Horizon card](https://huggingface.co/IFM/K2-Horizon-0.9B-GGUF)
uses large reasoning budgets. A separate bounded 128-token thinking probe
improved K2 from 11/24 to 19/24 on matched examples at 3.91 s median, up from
0.59 s. Sampling and reasoning both changed, so the improvement is for the
profile. The run did not reproduce the model card's expansive setup.

The [MiniCPM5-15B-A2.5B GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)
is a sparse model with a 9.12 GB checkpoint. The CPU and Vulkan runs used a
2,048-token context and agreed on 104 of 106 individual outputs. CPU peak
working set was 15,262 MiB (14.9 GiB). Vulkan offloaded 29/29 layers, required
10,300 MiB free before launch, and peaked at 10,281 MiB system-wide GPU use
on the local suite. This passed on the idle RTX 4070, but leaves much less
room for other GPU work and exceeds the original 9 GiB benchmark target if
applied to total system use. The reported CPU result is for a 128 GiB host,
not a tiny-memory machine.

On ANLI round 3 the same MiniCPM Vulkan profile scored 47/100 and made
5/53 false approvals, but missed 41/47 supported examples. Qwen4 scored
54/100 with 9/53 false approvals. Strong in-domain extraction should not
be confused with reliable evidence approval on a shifted distribution.

### Inkling CPU Feasibility

[Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) loaded as
an `inkling2_loop` GGUF on the same host. The 16.61 GB verified checkpoint
exceeds the GPU's physical VRAM, so it was tested on CPU only. Its chat
template rejects the generic `reasoning_effort=off` profile. The template's
`none` setting without a generation budget still produced an empty answer
at the 96-token cap on the first case. Those runs are not accuracy results.

With 16 CPU threads, 2,048 context tokens, explicit minimal effort and a
24-token reasoning cap, it returned valid JSON on all 12 smoke cases and
got 11/12 correct, with 0/8 false approvals. Median request time was 9.13 s
and process peak working set 15,261 MiB. On the same first 12 cases, LFM3 CPU
scored 11/12 and Qwen4 and MiniCPM5-15B CPU scored 12/12. This is a feasibility
test of the bounded runtime profile, not a full Inkling capability ranking.
At template effort `none` with an explicit one-token thinking cap, the same
12 labels were predicted with a 6.13 s median and 14,993 MiB process peak.
The cap controls the runtime budget; other output tokens include control
tokens and the final JSON.

That shorter profile then matched **14/16** passage sets, with no invalid
responses, at **7.07 s** median and 15,741 MiB peak process working set. It
tied MiniCPM5-15B CPU on extraction but was much slower. The two missed
exact sets were the Linux backup policy (omitted the storage detail) and
the electricity source (included the storage battery). It resisted the
quoted instruction and abstained on both no-evidence cases. There is no
demonstrated advantage here that warrants promoting it over MiniCPM5-15B
or Qwen4 for this application.

On matched 24 evidence cases, inserting 100 unrelated records reduced BF16
Qwen from 22/24 to 17/24 at up to 3,054 input tokens. It reserved 5,242 MiB
of PyTorch CUDA memory. LFM3 CPU dropped from 23/24 to 17/24 at up to 2,843
tokens, with median time rising to 9.79 s. LFM3 Vulkan also got 17/24 on the
long test (0.268 s p50). A bounded context is important for relevance as well
as memory. This experiment does not recreate or validate the historical
unbounded reporter path.

Qwen3.5-4B held 23/24 with the distractors (24/24 without them), and scored
53/54 on the graph holdout with zero false support. On ANLI round 3 it still
made 9 false approvals among 53 non-support trials. Those distributions
have different difficulty and drafting patterns.

### Judge Thresholds

Three-way classification is a different task from deciding if one passage
fully supports a claim. Reversing the d1 three-way option order changed 12
of 90 predictions. A separate binary d1 prompt used its native yes/no
probability, without generation or label-order selection.

The table gives **true / false approvals**, not overall accuracy. The frozen
policy used d1 binary support score >= 0.80 and DeBERTa support score >= 0.90.
The agreement rule required both. Scores are not calibrated truth probabilities.

| Suite | Supports / non-supports | d1 binary | DeBERTa | Both |
| --- | ---: | ---: | ---: | ---: |
| Local authored | 30 / 60 | 29 / 0 | 25 / 0 | 24 / 0 |
| ANLI R1, rows 0-99 | 39 / 61 | 17 / 0 | 24 / 5 | 13 / 0 |
| ANLI R1, rows 100-199 | 25 / 75 | 13 / 3 | 16 / 2 | 12 / 0 |
| ANLI R3, rows 0-99 | 47 / 53 | 4 / 2 | 15 / 9 | 2 / 2 |
| Graph-admission holdout | 18 / 36 | 13 / 0 | 13 / 1 | 12 / 0 |

There is no defensible automatic graph-promotion threshold here. Use a judge
to prioritize review, diagnose scope mismatch, or request better evidence.
A failed support check is not a contradiction. A double approval does not
qualify a source's credibility, independence or completeness.

### Reporting

| Writer | All four passages | LFM3 selections | d1 selections | Reference passages only |
| --- | ---: | ---: | ---: | ---: |
| LFM3 QAD Q4 Vulkan | 4/16 | 11/16 | 11/16 | 16/16 |
| Qwen3.5-2B Q4 Vulkan | not run | 7/16 | not run | 11/16 |
| Qwen3.5-4B Q4 Vulkan | 7/16 | 11/16 | not run | not run |
| MiniCPM5-2B Q4 Vulkan | 3/16 | not run | 10/16 | 15/16 |
MiniCPM5-15B with its **own** selected passages matched 13/16 citation sets.
Supplying the same selected passages to Qwen4 or LFM3 yielded 14/16 for
each at a 200-token cap, with median writing latency of 0.473 s and 0.455 s.
This tests selected evidence separately from prose generation. The passes
ran sequentially, so it does not measure a two-model resident production stack.

This is exact citation-set agreement. In one LFM3 answer the correct Finnish
passage was cited but "on Monday" was rendered as "for the night". The writer
also overstated what graph rollback guarantees in one selected-passage run.
Some passage labels (for example measurement vs sample count) involve rubric
judgment. The cases show why the architecture should preserve actual excerpt
IDs and check individual sentences rather than reward the presence of citations.

### Application Replay

| Model and per-stage limits | Sessions | Structured recoveries | Last graph nodes / edges |
| --- | ---: | ---: | ---: |
| Installed Qwen BF16, 180 / 128 | 4 | 11/12 | 18 / 13 |
| LFM3 Vulkan, 180 / 128 | 4 | 12/12 | 16 / 11 |
| LFM3 Vulkan, 384 / 128 | 4 | 5/12 | 16 / 14 |
| MiniCPM5-2B Vulkan, 180 / 128 | 4 | 9/12 | 20 / 11 |
| Qwen3.5-2B Q4 Vulkan, 384 / 240 | 4 | 3/12 | 24 / 19 |
| LFM3 Vulkan, 384 / 240 | 4 | 3/12 | 23 / 23 |
| Granite 4.2 3B Vulkan, 384 / 240 | 4 | 2/12 | 17 / 16 |
| Qwen3.5-4B Q4 Vulkan, 384 / 240 | 4 | 5/12 | 15 / 16 |
| MiniCPM5-15B Q4 Vulkan, 384 / 240 | 4 | 10/12 | 41 / 20 |
| Qwen3.5-4B Q4 Vulkan, 384 / 240, extended | 14 | 21/42 | 49 / 63 |
| Qwen3.5-4B Q4 Vulkan, 384 / 240, without graph seeds | 14 | 7/42 | 33 / 12 |
| LFM3 Vulkan, 384 / 240, extended | 14 | 19/42 | 53 / 56 |

Every listed replay persisted zero contradiction edges. Several answers still
described contradictions. Some reported disagreements were actually equivalent
or differently scoped definitions. The current agent loop may materialize
salvaged and synthetic fallback payloads without differentiating their origin.
Neither switching the checkpoint nor increasing token limits fixes those
semantics. The application harness only swaps the model call for GGUF;
temperature sampling remains stage-specific, so these rows are not deterministic
measurements across backends.
The MiniCPM5-15B application replay at 2,048 context tokens took 25.6 s
median and peaked at 10,367 MiB sampled GPU use. It produced nine salvaged
structured outputs and one synthetic fallback. Its evidence microbenchmark
does not predict end-to-end session speed or structured-output reliability.

The extended LFM3 replay sent 49 cross-query seed references out of 57
total at first retrieval. Cross-topic retrieval is not inherently wrong,
but one ML/DL comparison received five seeds from prior RAG or general
concept material. The replay ended with eight length stops from the Refiner
and a stored `refutes` relation outside the agent's allowed vocabulary.
`ProposedEdge.relation` is a string and `create_edge` only special-cases
`contradicts`. That is a validation failure observable in the saved graph,
independent of whether the disputed content really contradicts anything.
The extended Qwen4 run had zero Refiner length stops and four synthetic
fallback payloads across 42 structured attempts. It still stored no
`contradicts` edges.

Disabling graph seeds in the identical 14-question Qwen4 sequence
reduced structured recoveries from 21 to 7, and median session time
from 27.1 s to 12.5 s. The no-seed run still gave narrative contradictions
without graph edges, and could introduce new unsupported generalizations.
The RAG answer correctly allowed lexical retrieval but described neural
retrieval as nearly universal. This is an ablation of the current
retrieval/prompt path, not evidence that useful retrieval should be removed.

### Typed Graph Edges

The 16-case graph fixture distinguishes directional dependencies, alias versus
related concept, contrary records versus scoped statements, and explicit
correction versus later chronology. Exact match includes direction, relation,
and the cited excerpt's ID.

| Profile | Exact edge sets | Extra proposed edges | Omitted reference edges |
| --- | ---: | ---: | ---: |
| LFM3 CPU, direct | 7/16 | 6 | 12 |
| MiniCPM5-2B CPU, direct plus two examples | 12/16 | 4 | 3 |
| Qwen3.5-4B Vulkan, expanded candidate list | 9/16 | 8 | 2 |
| Qwen3.5-4B Vulkan, direct plus two examples | 14/16 | 0 | 2 |
| MiniCPM5-15B Vulkan, direct plus two examples | 13/16 | 1 | 2 |
| DeBERTa CPU, one claim per candidate at 0.90 | 10/16 | 6 | 2 |
| d1-2B CPU, one binary check per candidate at 0.80 | 15/16 | 0 | 2 |

Candidate-selection tests use curated lists containing the reference edges.
They measure the filter, not whether retrieval or candidate generation can
find the reference edges in a live graph. LFM3 copied example IDs in its
first selection prompt, then over-selected after the IDs were removed.
Worked examples and a higher response cap helped MiniCPM5-2B on direct
outputs, but hurt LFM3. Saturated JSON validity is not semantic validity.
Packing d1 checks by excerpt preserved 15/16 and reduced median time from
1.90 to 1.76 s per four-candidate group on the observed runs.

Filtering **actual proposals** changes the decision. At the same cutoff d1
removed two true Qwen4 edges and no false ones (14/16 to 13/16, omissions
2 to 4). For MiniCPM5-2B it removed all four extras and two true edges
(12/16 before and after, omissions 3 to 5). A shadow reviewer can flag
those candidates and preserve their evidence without forcing the trade-off
at graph commit time.

### CPU Reranking

| Four-passage ranking | First result relevant | Recall@2 | p50 per question |
| --- | ---: | ---: | ---: |
| BM25 | 10/14 | 82.1% | 0.057 ms |
| Ettin 32M INT8 encoder + matching head | 13/14 | 89.3% | 21.1 ms |
| Ettin 32M FP32 ONNX O2 encoder + matching head | 14/14 | 92.9% | 19.9 ms |

The two unanswerable cases are excluded from ranking metrics. Reranking is
not abstention, and cutoff decisions were not qualified here. The published
[Ettin checkpoint](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1/tree/b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd)
has separate CLS pooling and dense/norm/scoring layers. The raw ONNX graph
outputs token embeddings, not relevance scores. Only the runs applying the
verified head count. The model card identifies the model as English, so
these results cannot establish Finnish production coverage.

In the first 100 rows of [MS MARCO v1.1 validation](https://huggingface.co/datasets/microsoft/ms_marco),
97 had a selected passage. The FP32 reranker put a labeled passage first in
47/97 and recovered 64.4% of relevant passages at two, compared with BM25's
20/97 and 39.7%. INT8 gave 42/97 and 61.9%. This is a fixed-candidate ranking
probe rather than a corpus retrieval benchmark. The ONNX O2 and INT8 median
times for these longer passage batches were 184 ms and 173 ms respectively.

## Reproduce

Use the project root and the existing Python environment. The benchmark
paths and model artifacts are under `.model-eval`, separate from
`models/base` and `storage`. Each command requires a fresh output filename.
The [artifact manifest](../research/model_eval_artifacts.json) records revisions
and primary weight hashes.

```powershell
python -m research.model_eval --backend transformers --model models/base/qwen3.5-2B --output .model-eval/results/qwen-replay.jsonl
python -m research.model_eval --backend llama --server .model-eval/llama-cpu/llama-server.exe --model .model-eval/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf --constrained --output .model-eval/results/lfm3-replay.jsonl
python -m research.model_eval_report .model-eval/results
python -m research.model_eval_report .model-eval/results --compare deberta-cpu-anli qwen2-bf16-gpu-anli
python -m research.model_eval_app --model models/base/qwen3.5-2B --destination .model-eval/app-replay
python -m research.model_eval_app_report .model-eval
```

For the CPU judge, `--batch 3` packs three questions about one excerpt for d1;
ANLI examples use independent excerpts and require `--batch 1`. Its Q4
runtime uses `CPUExecutionProvider` for both ONNX graph sessions. The experiment
used the publisher's [ONNX bundle](https://huggingface.co/LiquidAI/d1-2B-ONNX/tree/2fd61486312020c30a1e3aa5aa677424672b2b37)
with [LiquidONNX](https://github.com/Liquid4All/onnx-export/tree/26857c2e4d12381c6c630e7f7daf00bb3589f721)
and ONNX Runtime 1.32.0. Local dependencies were isolated from the installed
environment. An ANLI run accepts the local Hugging Face rows response via
`--task evidence --anli-rows <file>`.

All subsequent model qualifications should pin the artifact, measure
first-request and warm latency on a clean worker, and use distinct data for
threshold selection and validation. Compare quality at the admission boundary
before enabling any model to alter durable knowledge.

## What to Build Next

1. Make graph admission deterministic and transactional. Distinguish model
   drafts, attributed assertions and source-supported statements. Reject invalid
   endpoints/citations and synthetic fallback payloads before publication.
2. Keep the existing Qwen deployment as a rollback target. Use Qwen3.5-4B
   Q4/Vulkan as the first quality challenger behind a bounded worker, and
   qualify its schema, timeout and memory headroom with a reviewed source corpus.
3. Offer LFM3 QAD Q4 as an explicit CPU profile for compact generation or
   passage selection. Keep the CPU route separate from the GPU profile so
   device loss cannot silently degrade serving. On the 128 GiB workstation,
   MiniCPM5-15B is a stronger CPU extraction profile when an extra 13 GiB of
   resident memory is acceptable. Keep it an optional profile rather than
   a second always-resident model.
4. Put d1 binary support and DeBERTa FP32 in a shadow-review lane. Persist
   the cited excerpt, atomic claim, score, cutoff, model revision and disagreement,
   and never assign source-supported status based solely on a model score.
5. Benchmark lexical retrieval with optional Ettin FP32 reranking on real
   session material. Preserve an empty retrieval result and give readers exact
   claim-to-excerpt citations. The final Markdown should derive contradictions
   and knowledge changes from committed typed records, not an unconstrained
   narrative.

Review the model license before any distribution or product deployment.
The [LFM3](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) and
[d1](https://huggingface.co/LiquidAI/d1-2B-ONNX) checkpoint cards list LFM 1.0.
Downloaded model weights, raw public dataset rows and runtime output are kept
in the local evaluation directory rather than the project source.
