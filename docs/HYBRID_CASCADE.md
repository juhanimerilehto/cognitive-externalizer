# Offline Hybrid Cascade Pilot

One Qwen3.5-4B Q4/Vulkan model answers the initial query and proposes one follow-up per depth. One resident LFM3-1.7B Q4 model serves one to four parallel CPU scouts with different roles. The curator runs MiniLM semantic retrieval and an INT8 DeBERTa pair classifier on CPU. Three scouts means four concurrent generation requests, not four separate model weight copies. The encoder and classifier are loaded but do not generate text.

The pilot does not replace the default profile. It defaults to one CPU scout. It uses `storage/pilot-hybrid` unless `--store` selects a separate scratch directory. The old graph and the single-model evidence stores are not migrated.

## Run

From the project directory in Windows PowerShell, using the existing research dependencies on this workstation:

```powershell
$env:PYTHONPATH = (Resolve-Path .model-eval/python).Path
python interface/cli.py "How do large language models generate text?" --profile hybrid-pilot --library tests/fixtures --json
```

For deployment, provision the pinned `onnxruntime` in `requirements-hybrid.txt` from an approved local wheelhouse rather than depending on that research directory. The pilot also needs the already evaluated Qwen4 and LFM3 GGUF weights, the b13005 Vulkan and CPU runtime archives, DeBERTa ONNX and tokenizer files, and the pinned MiniLM cache snapshot. The application verifies these assets and does not download them. See `engine/bounded_inference.py`, `engine/local_review.py`, and `research/model_eval_artifacts.json` for paths and checksums. Missing assets fail explicitly. Local RPC uses authenticated loopback without environment proxies or redirects; this does not replace OS-level isolation.

## Admission

- The pilot searches up to 384 recent stored statements and their saved exploration questions. It uses embeddings and word overlap to select compact prior context for each scout. Hypotheses remain marked as unverified, never source text.
- Scouts investigate different angles on the current frontier. The curator uses relevance and a diversity penalty to avoid using all slots on variations of one idea, checks duplicates against past and sibling candidates, then asks the local writer in a separate review pass whether each candidate adds a concrete, useful point. It admits at most three hypotheses per depth and stops when no fresh branch survives. Unavailable utility review does not publish the affected candidate.
- Exact text or high bidirectional entailment may reuse an existing statement for cascade deduplication. Numerical literals, comparison operators, and some scope/polarity differences prevent the model-based merge. This is conservative, not a complete logical equivalence checker. A similar unsupported answer to a covered question can be deferred rather than merged; the candidate and decision remain in the run log.
- Local passages are considered separately from novelty. The shortlist includes exact adjacent-sentence windows so the judge can see local qualifications. A CPU classifier and separate GPU review must agree before the user sees possible support or opposition, and literal/scope checks can veto support. Strong unresolved opposition defers an otherwise unsupported candidate to the run record rather than declaring a contradiction. No hypothesis or contradiction edge is promoted automatically.
- The CLI JSON labels the root answer in `answer_status`. `source_quote` contains selected quotes, `partial_source_quote` identifies uncovered parts, and `source_limit` quotes an explicit gap in the record rather than claiming that an event did or did not happen. `hypothesis` and `insufficient` still distinguish an uncited draft from abstention. A successful run by itself does not imply a verified answer.
- Critical-review holds run before loading models. Runtime and graph mutations are local; independent ground-truth verification is not claimed.

## Replay

### Checked Discovery

The hybrid pilot can save new **source-relative hypotheses** from explicit, local prerequisite records.
For example, if dispatch requires packing and packing requires inspection, one step discovers that
dispatch indirectly requires inspection. Another step can use a record that inspection is unavailable
to identify it as a blocker. Every conclusion preserves its ordered premise quotes and snapshot
offsets. The same proof is shown again only if it still checks against the current files, and it is not
stored twice. If more than four results fit at a step, repeat queries show new results first. The store
records the full input set for each checked session, including files that vetoed a conclusion.
If a new snapshot supplies a different proof of the same conclusion, it records a proof refresh,
not a new hypothesis.
A matching reader query shows those deductions or abstains rather than substituting a
model-selected quote from another scope. Old session reports and mode 3 results are historical
snapshots, not claims about the current state of the files.

Opt in with a local UTF-8 file like this:

```text
# Checked prerequisites v1
Scope: Workshop
Dispatch requires Packing.
Packing requires Inspection.
Inspection is unavailable.
```

Files with the same scope can contribute premises to one proof. The other accepted forms are
`A does not require B.` and `A is available.`. Malformed marked files stop the checked pass; unmarked
prose, missing states, and generated text are not premises. Explicit `--source` files take precedence
over the library in this pass. It explores up to three steps and displays at most four conclusions
per step, even in stress mode. Source records can be wrong, so these conclusions remain unverified
and cannot become evidence for the next model run. The checked route does not initialize inference
workers for marked records.

### Discovery From Prose

The hybrid profile also checks a bounded class of ordinary prose in local UTF-8 documents. It can
combine explicit sentences such as "Bench release cannot proceed without an optical check" and
"The optical check depends on a calibration card" into a new, source-relative hypothesis about the
calibration card. An explicit availability statement can yield a blocker. The proof checker
does not ask a model to interpret a premise, and the database rebuilds the proof from the original
text before admitting it. Each hypothesis retains ordered quotes and offsets.

Unmarked sources are scoped to one current file, with ambiguous headings, qualifications, and
conflicting records handled conservatively. Use the local filename stem (with spaces in place of
hyphens) to disambiguate queries such as "What could block bench release in telescope manual?"
Checked prose findings are not independently verified and do not become inputs to model-led
hypotheses. The system does not infer general causes, resolve pronouns, or merge claims across
different unmarked documents. The normal quote and model-review gates stay in place.

```powershell
python -m research.prose_discovery_benchmark --suite main --output .model-eval/prose-main-new
python -m research.prose_discovery_benchmark --suite holdout --output .model-eval/prose-holdout-new
python -m research.prose_discovery_stress --trials 400 --seed 76132
```

In the first two-corpus evaluation, the live GPU writer and three CPU scout slots ran 52 sessions.
The checked path saved all 24 expected prose hypotheses, reached depth 3, and rechecked all 24 on
the second passes without writing duplicates. The first run exposed an unrelated cross-document
quote in the reader answer; the revised live holdout passed both its scope and display checks.
Separately, 104 proof-only store sessions passed, and 1,500 generated corpora matched the reference
on 13,500 query-depth cases and 9,000 scope or date abstention checks. This measures the supported
language patterns, not broad natural-language entailment.

```powershell
python -m research.discovery_benchmark --output .model-eval/discovery-new --passes 10
python -m research.discovery_stress --trials 1200 --seed 20261206
python -m research.discovery_prose_replay --output .model-eval/prose-new --scouts 3 --passes 2
```

The checked replay uses a fresh isolated store and audits saved proof records and duplicate suppression.
The generated graph test compares the checked engine with an exhaustive reference over randomized inputs.
The prose replay uses the actual offline models and a separate, authored citation-scoring rubric.
These tests do not measure unrestricted discovery.

Release replay: 200 checked sessions across 20 passes saved 10 hypotheses through depth 3, then
rechecked them 190 times without another write. The reader and snapshot audit passed every session
(median 31 ms, no model calls). Three generated seeds covered 4,000 graphs and 36,000 query-depth
pairs, with no discrepancy against the reference. Both forced database races passed in 10 consecutive
repetitions: either reuse one proof or refresh the existing conclusion with a different witness.

The 36-session model-driven prose replay used four CPU slots and one GPU writer. It passed 24/24
labelled citation checks, saved four unexecuted tests on the first pass, and added no hypotheses or
duplicate tests on the second. Its median was 14.92 s; peak sampled total GPU use was 7,935 MiB.
The separate fresh prose corpus passed 16/16 citation checks with three CPU slots and one GPU
writer (median 11.82 s), with no scope errors, database errors, saved hypotheses, or proposed tests.
These results predate the narrow prose prerequisite extractor; they remain the comparison for
unrestricted, model-generated prose hypotheses.

```powershell
python -m research.cascade_benchmark --output .model-eval/baseline-new --sample-vram
python -m research.cascade_benchmark --output .model-eval/hybrid-new --scouts 3 --sample-vram
python -m research.cascade_benchmark --output .model-eval/hybrid-holdout-new --suite holdout --library research/fixtures/hybrid --scouts 1 --sample-vram
python -m research.novelty_benchmark --output .model-eval/novelty-new.json
python -m research.holdout_score .model-eval/hybrid-holdout-new/runs.jsonl
python -m research.cascade_quality --output .model-eval/quality-new.jsonl
```

Use new output directories. Replays use isolated stores, one resident GPU worker per replay, and record the per-session result, candidate decisions, latency and optional total GPU memory samples. Per-session medians do not include initial GPU startup. The first hybrid session includes CPU asset startup. Counts of saved hypotheses are not counts of useful discoveries.

## First Iterations

These are workstation measurements, not comparisons against cloud systems or a claim of state of the art. The changes from the first to second hybrid iteration also changed curation and prompts; the difference is not a controlled scout-count ablation.

| Replay and revision | Queries | Saved hypotheses | Distinct question strings | Median time | Peak sampled GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeat: existing Qwen4 | 12 | 66 | 65 | 3.56 s | Not sampled |
| Repeat: first hybrid, four CPU slots | 12 | 105 | 91 | 36.93 s | Not sampled |
| Repeat: revised hybrid, three CPU slots | 12 | 86 | 75 | 31.10 s | 5,032 MiB |
| Holdout: existing Qwen4 | 12 | 60 | 59 | 3.25 s | 5,028 MiB |
| Holdout: early one-CPU-slot hybrid | 12 | 40 | 39 | 13.31 s | 5,032 MiB |
| Holdout: revised four-CPU-slot hybrid | 12 | 105 | 104 | 34.30 s | 5,032 MiB |

The original Qwen4 run admitted six additional ideas on the second exact query, zero on a paraphrase, and six on the final repeat. The revised three-slot hybrid admitted six, three, and three, respectively, and reused 17 candidates over the full sequence. Some paraphrases still survived. Increasing width alone clearly did not buy proportionate novelty.

On the authored exact-quote coverage rubric, existing Qwen4 and the one-scout holdout both passed 11/12; the later four-scout run passed 10/12. All three substituted a schedule for an execution record on one question. The bigger scout count increased the number of unverified ideas; the two hybrid runs also used different prompt revisions, so the scores do not establish that scouts caused the source-selection difference. The CLI now removes schedule-only excerpts from occurrence questions when the retrieved material explicitly identifies a gap in the record. A targeted CLI rerun abstained instead of citing the schedule, but still did not select the gap passage. The exact-quote rubric would still mark that response incomplete.

In a separate CPU runtime check, the LFM3 server reported four slots actively processing at once and all four ended normally. The four-scout hybrid also measured five simultaneous in-flight requests (four on CPU and one on GPU). It does not keep five separate generating checkpoints resident.

The pinned classifier and encoder matched 8 of 12 authored paraphrases in both directions and did not suppress any of 20 distinct pairs. This is a small diagnostic, not a basis for destructive global merging. At the advisory evidence threshold the judge incorrectly indicated support on 6 of 96 non-support pairs across the authored and graph-holdout suites, and on 34 of 189 non-support pairs across three local 100-row ANLI slices. Source assessment is deliberately not admission or verification. The system never upgrades a hypothesis on a model vote.

Keep the faster existing profile for routine use. Use the hybrid to explore harder questions in a bounded scratch or research workflow. Before widening further, build a reviewed benchmark that scores whether each surviving idea is useful, distinct, in scope, and correctly grounded.

## Selection And Evidence Follow-Up

Matched 12-query local holdout, Qwen4 plus one CPU scout, identical corpus and separate fresh stores:

| Measure | Previous | Test-first review |
| --- | ---: | ---: |
| Saved hypotheses | 67 | 7 |
| Saved hypotheses across the three exact repeats of the opening question | 17 | 0 |
| Median time | 12.16 s | 4.32 s |
| Peak sampled total GPU memory | 5,057 MiB | 5,036 MiB |
| Root quote rubric | 10/12 | 10/12 |
| Cascade passage signals | 18 | 0 |

The saved count fell chiefly because branches ended earlier, not because each generation became cheaper. The seven survivors include useful directions, semantic repetition (two variants of inspecting the equipment directly), and weak or erroneous content (a conjecture about new thresholds despite the fixture saying the thresholds did not change). Zero passage signals in this replay means the system did not present locally vetted backing for any of the surviving hypotheses. No support signal should be read as proof, and its absence does not prove a candidate wrong.

The fixed claim/passage benchmark has 144 cases (48 support, 48 opposition, 48 insufficient). The old score is the previous CPU-only rule. The new score requires CPU/GPU agreement plus scope checks. These are pair-classification results, not full retrieval recall.

| Measure | CPU-only | Two-model review |
| --- | ---: | ---: |
| False support on non-support pairs | 6/96 | 1/96 |
| Correct support | 36/48 | 35/48 |
| Correct opposition | 36/48 | 27/48 |

There was one **new** false support on `equivalence-insufficient`; the second reviewer did not catch it, and the new CPU threshold let it reach the reviewer. On 16 authored utility cases, the reviewer retained 7/8 useful examples and rejected 8/8 weak ones. This small authored test measures the review decision on fixed candidates, not end-to-end usefulness or a guarantee of generalization.

Artifacts: `.model-eval/quality-before-live-20261205/`, `.model-eval/quality-measurement-live-20261205/`, `.model-eval/quality-hardened-judges-20261205.jsonl`. Intermediate iterations are retained in separate scratch stores. The 69-test full suite and the live offset/foreign-key checks were run independently of the model quality scores. No production graph migration or default profile switch was made.

## Coverage And Source Qualifications

The hybrid profile now makes bounded independent selections for recognized two- or three-part questions. If at least one part has no selected passage, it names the missing part instead of implying full coverage. For an occurrence question, a related explicit gap in the record can be quoted as a `source_limit`. A schedule alone cannot answer whether the event took place, and an occurrence explicitly reported under a prior policy cannot answer what happened under the current one. This is bounded English pattern matching and local retrieval, not general question decomposition.

Cascade generation and review receive the paragraph surrounding an initial citation when it fits the budget. This retains qualifications in adjacent sentences and limits topic drift from unrelated passages. A definition or procedure alone cannot supply an evidence signal for an improvement claim about a metric; a source describing revision or update is not automatically evidence for creation of a new entity.

| Check | Prior result | Coverage release |
| --- | ---: | ---: |
| Original live quote coverage | 10/12 | 12/12 |
| Separate live source fixture, plain vs coverage routing | 6/9 | 9/9 |
| False support on the 96 non-support pairs | 1 | 0 |
| Correct support out of 48 | 35 | 35 |
| Correct opposition out of 48 | 27 | 28 |
| Full automated suite | 69 | 81 |

The pair benchmark is the same diagnostic set as before, not a new independent test of the revised thresholds. Zero false support here is not a guarantee on unseen inputs. A concrete improvement in the live orchard case: the root still reports that the cause was not established, and the cascade proposes varying fertilizer while holding rainfall constant instead of assuming the nearby sensor replacement caused the change. The proposal is still an unverified hypothesis, not a measured result.

The final 12-query replay saved 10 hypotheses, made no cascade support or opposition assertions, and deferred four candidates over disputed evidence. The three spurious metric-improvement support signals seen before the final guard did not recur. Median time was 10.06 s, up from 4.32 s for the earlier, narrower test-first run; peak sampled total GPU memory was 5,036 MiB. Stated evidence, quality, and latency are bounded results on these fixtures rather than an unrestricted release guarantee. Artifacts: `.model-eval/coverage-release-20261205/`, `.model-eval/coverage-separate-final-20261205/`, and `.model-eval/coverage-evidence-final-20261205.jsonl`.

## Contribution Admission

The hybrid profile selects a bounded memory pool from 96 recent statements plus up to 288 older topical matches. It searches that pool by the root, candidate question and claim, and gives the reviewer numbered comparison notes. A positive contribution must identify a distinct addition and a concrete check; a covered candidate must name the matching note. Both a paraphrase and a faulty variant may be rejected as covered without asserting that they are logically equivalent.

Measurement and evidence-coverage roles produce proposed actions and observables, not results. Proposed tests are stored transactionally with their contribution, reported separately in CLI/search/Markdown, and never enter the factual frontier. Explicit simple ratios are checked in code. The deliberately conservative cascade support policy withholds support for paraphrased claims rather than calling a related quote proof. It is not a general entailment or arithmetic solver.

Where a source explicitly states a supported pattern (a strict temperature threshold, a missing execution record, or an uncontrolled fertilizer variable), the engine can formulate a narrow deterministic test with a source pointer. These checks are proposals, not observations. Model-drafted plans and unbacked factual candidates remain available in the session trace and are not expanded. This intentionally trades coverage for a cleaner graph.

The replay runner has a comparison-only `--legacy-curator` switch for the earlier admission path. Use the same questions, source directory, depth, and scout count for a matched comparison. `python -m research.contribution_gate --output .model-eval/contribution-gate-new.jsonl` replays labeled utility cases and the saved stress candidates reviewed in the audit.

December 6 matched replay: 18 questions asked twice, three levels requested, one CPU scout. The older curator saved 43 hypotheses (20 then 23) at 10.33 s median. The contribution profile saved four source-derived proposed tests and no hypotheses (four then zero), at 5.26 s median. Both passed 24/24 scoped root-quote checks and database integrity, offsets and lineage checks. The four source links in the new run motivate tests; they are not support labels or test results. A separate workshop query about an unlogged generator run also saved a completion-record check and left the outcome unknown. Artifacts: `.model-eval/contribution-control-20261206/`, `.model-eval/contribution-release-20261206/`, `.model-eval/contribution-transfer-20261206/`.

The model-only gate was not sufficient: its final diagnostic admitted 20 of the 30 audited error examples before the graph's separate source policy. Some valid plans were rejected too. This is why the validated gain is bounded investigation planning and reduced graph churn, not improved general-purpose factual discovery. The default CLI profile and pre-existing graph were not changed; 103 automated tests passed.

## Extended Stress Run

The opt-in stress profile supports up to eight levels and nine CPU scouts sharing the LFM3 weights. One GPU writer adds a tenth generation slot. Levels stop if no new branch survives, but a stalled level can try different angles without advancing its depth. The default stress limit is four accepted ideas per level and one retry. The per-query budget stops scheduling additional rounds and reviews; it does not forcibly kill calls already in flight. Normal queries retain their existing defaults and do not migrate the existing store.

```powershell
$env:PYTHONPATH = (Resolve-Path .model-eval/python).Path
python -u -m research.cascade_benchmark --suite stress --library research/fixtures/hybrid --scouts 9 --depth 8 --stress --passes 2 --sample-vram --output .model-eval/stress-new
```

Each pass contains 18 questions. Subsequent passes read the same isolated store and use the same local sources. The replay logs each finished session immediately in `runs.jsonl` and writes `summary.json` at completion. `--passes 4`, `--seconds-per-query 1200`, `--stall-retries 2`, and `--width 6` are the upper limits. Choose a new output directory for each replay. To run one stress query, use `python interface/cli.py "Your query" --profile hybrid-pilot --stress --json`; its default store is `storage/pilot-hybrid-stress`.

Check progress from a separate terminal with `python -m research.stress_report .model-eval/stress-new`. It does not load models and differentiates requested depth, actual accepted depth, stalled retries, and retries that rescued a level. It also checks persisted lineage, foreign keys, and exact excerpt offsets. `--pass-size` should match `--count` if you shortened the replay. A first session may take several minutes; no result row is published before its SQLite commit.

Initial result from `.model-eval/stress-9x8-20261205`: the first real question reached depth 8, peaked at 10 overlapping generation requests, and saved 23 hypotheses from 80 drafts in 290 s. The database had no broken lineage, foreign keys, or quote offsets. A late draft incorrectly described 4 of 20 as 0.25. This replay is a stress test of capacity and failure modes, not a basis for treating deep hypotheses as trusted facts.

To replay the cross-checks locally:

```powershell
python -m research.source_coverage_benchmark --output .model-eval/coverage-new
python -m research.cascade_benchmark --suite holdout --library research/fixtures/hybrid --scouts 1 --sample-vram --output .model-eval/coverage-holdout-new
python -m research.holdout_score .model-eval/coverage-holdout-new/runs.jsonl
python -m research.cascade_quality --output .model-eval/coverage-judges-new.jsonl
```
