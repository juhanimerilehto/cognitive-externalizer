# Cognitive Externalizer

![Cognitive Externalizer research preview: a source-backed proof from a synthetic observatory example](docs/assets/research-preview.svg)

**An offline knowledge notebook that turns local documents into traceable answers and source-backed hypotheses.**

[Run the demo](#quick-start) · [See the proof](demo/example.md) · [Set up offline](docs/OFFLINE_SETUP.md) · [Read the evaluation](#what-we-measured)

## What it does

Ask a question about local text. The model-backed profiles select exact passages for a reader answer. When a document explicitly states a chain of mandatory prerequisites, the checked engine can trace it up to three steps and save a new **source-relative hypothesis** with the exact passages behind it. SQLite holds the evidence and Markdown provides a readable, rebuildable notebook.

**How to read the diagram:** The arrows mean **requires**, not “happens next.”

1. **Read the record.** The document says the calibration card is unavailable.
2. **Trace the dependencies.** Night release requires an optical check, and that check requires the card.
3. **Draw a conclusion.** Even though the document never says so directly, night release is blocked while the card is unavailable. The engine saves that inference with the source passages, not as an independently verified fact.

## Quick start

Requires Python 3.12. This synthetic demo uses the real proof checker, SQLite store, and Markdown writer. **No model, GPU, API key, or network access at runtime.**

```sh
python -m pip install -r requirements-demo.txt
python demo/run_demo.py
```

The first run produces four hypotheses and a Markdown report under `.demo-store/`. Run it again to see the same proofs rechecked without duplicate writes. See [offline wheelhouse instructions](docs/OFFLINE_SETUP.md#air-gapped-installation) if the target machine is disconnected.

## Choose a profile

| Profile | What to use it for | Requirements |
| --- | --- | --- |
| Model-free demo | Inspect a reproducible proof and the Markdown notebook | Python + Pydantic |
| `qwen2` | Local source quotations and bounded model exploration | NVIDIA CUDA + local Qwen3.5-2B |
| `hybrid-pilot` | Offline CPU scouts, advisory review, and checked discovery from supported prose | Windows x64, NVIDIA/Vulkan, separately provisioned assets |

Model-backed commands, tested versions, artifact checksums, and limitations are in the [offline setup guide](docs/OFFLINE_SETUP.md). [Third-party notices](THIRD_PARTY_NOTICES.md) explain what is not covered by this project's MIT license.

## What we measured

- **Explicit records:** 200 persisted sessions saved 10 expected hypotheses through depth 3 and rechecked them 190 times without duplicate writes.
- **Bounded prose:** Two authored corpora, 52 live sessions, all 24 expected hypotheses saved and rechecked. An initial wrong-document citation exposed a reader-answer bug; all six targeted live reruns passed after the fix.
- **Long documents:** A separate 100-question local run cited at least one source in 95 answers and a reference page in 84. Twelve cascade attempts saved no hypotheses. Manual checks found misses despite high automated scores.

These are local research runs, not general accuracy estimates. The preview does not verify the truth of source documents, infer arbitrary causes, or treat a model vote as proof. It can miss relevant passages, abstain, and fail to produce novel hypotheses. Read the [hybrid evaluation notes](docs/HYBRID_CASCADE.md) for scope and failure cases.

**Status:** Research preview. The code is [MIT licensed](LICENSE). No model weights, runtime binaries, private source material, or live session data are included.

