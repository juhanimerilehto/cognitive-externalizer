# Evidence Workflow and Qwen4 Pilot

The CLI now runs the first evidence-admission slice. It does not import the
legacy graph, use old model outputs as sources, or replace the default
Qwen3.5-2B checkpoint. Reader answers are projections of one validated draft.

```powershell
python interface/cli.py "How do large language models generate text?" --source tests/fixtures/local_llm_notes.txt --mode 2 --profile qwen4-pilot --json
python interface/cli.py "language models" --mode 3 --profile qwen4-pilot --json
python interface/cli.py --rebuild-markdown --profile qwen4-pilot
```

Omit `--profile qwen4-pilot` for installed Qwen2B. Use the same `--store`
override on queries and rebuilds if you set one. In either profile, modes 1
and 2 both report citations when sources are supplied. Without sources, the
result is an unverified draft. Mode 3 reads only the new SQLite store, with
no model startup. Legacy files are preserved under their original paths;
there is intentionally no automatic migration.

## What Enters Storage

- Supply up to four local UTF-8 files of up to 64 KiB each. Retrieval ranks
  short excerpts by lexical overlap and can return no match. The model
  selects IDs. The host resolves them against the exact presented excerpts,
  keeps the UTF-8 decoded text snapshot, and records character offsets (end
  exclusive). This is attributed extraction, not entailment or truth checking.
- Source-free proposals have closed shapes and no citation fields. Their
  status is `unverified`. An edge must use the closed vocabulary and reference
  two distinct statements from the same session. All such edges stay
  `pending_review`, including proposed contradictions. No role votes or
  generated confidence scores are written.
- The store commits session, sources, excerpts, statements, and relations
  in one SQLite transaction. Invalid drafts are recorded as failed attempts.
  Markdown is derived from the committed report and can be rebuilt after a
  file failure. SQLite uses its default rollback journal, not WAL.

## Runtime Boundaries

Qwen4 uses the local benchmark weights and verified llama.cpp b13005 Vulkan
archive listed in the [model evaluation](LOCAL_MODEL_EVALUATION.md). Both
are checksum-checked at launch. The archive is unpacked in a temporary
directory, and the worker binds to authenticated loopback. Startup requires
at least 5 GiB free VRAM and confirms all 33 model layers offloaded. The
worker tokenizes its actual rendered prompt, checks a 3,072-token input
limit and 4,096-token context cap, and uses that token sequence for constrained
generation. The output cap is 64 tokens for source selection or 384 for a draft.
The worker is stopped after the CLI session or on cancellation/error.

Qwen2B uses the existing local CUDA runtime, token and completion checks,
and at most one retry after validation failure. Its time limit is cooperative.
The CLI profiles share a nonblocking GPU lock; unrelated software is not
covered by that lock. The current CLI starts its worker per invocation,
not as a resident service. There are no automatic downloads or CPU fallbacks.

## Offline Exploration

`--depth 3` is the default. Each step uses the previous accepted ideas as
its frontier. Qwen4 can add at most two hypotheses per step; Qwen2B uses a
smaller one-idea contract. Use `--depth 0` for a single answer. Exploration
can stop earlier if there are no new ideas, output is invalid, or the time
budget prevents starting another step. A failed stage cannot publish its
proposals, and earlier validated steps survive.

The default library is `storage/sources/`, read without recursion. It accepts
up to 32 direct UTF-8 text or Markdown files, up to 64 KiB each. Explicit
`--source` files take precedence for the initial cited answer. Each step
checks the library, supplied files, and recent stored source snapshots.
Relevant prior hypotheses are separately labeled as unverified context.
They never become evidence by repetition. The graph records hypothesis
lineage and exact local evidence leads; lexical overlap does not establish
entailment. An empty lookup does not block saving a hypothesis.

The CLI has no web connector or remote inference. CUDA loads the checkpoint
with offline flags, local-files-only loading, and remote model code
disabled. The Vulkan worker only accepts authenticated loopback requests.
Windows UNC and mapped network paths are rejected for sources, the evidence
store, and the configurable CUDA checkpoint. This is offline
application behavior, not an OS-level air gap. Enforce a network block or
physically isolate the workstation when that is required.

Routine uncertainty and possible contradictions do not ask for approval.
Explicit `--critical` or a narrow set of imminent severe-harm and
irreversible decision signals return `human_review_required` before model
startup and exit with code 2. This guard is not a comprehensive safety or
risk classifier; use the explicit flag for critical decisions. General
discussion of existential risk is not itself an escalation trigger.

Multiple branches improve coverage of possible mechanisms and questions.
They do not multiply independent evidence. The fixed frontier prevents
exponential runtime and unbounded speculative growth.

## Remaining Work

This slice does not yet include a human approval UI, independent support
assessment, trusted-source policy, automatic concept promotion, migration,
or a persistent worker. The source selector can still pick an irrelevant but
real excerpt, miss evidence, or lose context between sentences. Keep the
pilot isolated until a reviewed corpus qualifies those behaviors. The
broader runtime and evaluation context is in the [hybrid guide](HYBRID_CASCADE.md).
