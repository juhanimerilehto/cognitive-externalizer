# Cognitive Externalizer

![Cognitive Externalizer: add local documents, ask a question, and get an answer you can trace](docs/assets/research-preview.svg)

**Ask questions about your own documents. See exactly where the answer came from.**

Give Cognitive Externalizer your notes, manuals, or articles as text or Markdown. It finds relevant passages, shows them alongside the answer, and saves the session in a searchable notebook on your computer. It runs offline.

[Run the demo](#quick-start) · [See the proof](demo/example.md) · [Set up offline](docs/OFFLINE_SETUP.md) · [Read the evaluation](#what-we-measured)

## How it works

1. **Find the passages.** The system searches your local files for relevant text. A local language model selects passages from those results, and the code checks that each citation matches the source exactly.
2. **Check what follows.** When passages state explicit requirements, a separate rule checker can follow the chain up to three steps. If a release requires inspection, and inspection requires a signed checklist, the system can infer that the release also requires the checklist. It shows both passages and labels the result as an inference, not an independently verified fact.
3. **Keep the trail.** SQLite stores the question, selected passages, and any admitted inferences. The system writes a Markdown report you can read later and lets you search saved statements without loading a model.

## Quick start

Try a fictional observatory: the notes say night release requires an optical check, and that check requires a calibration card. The demo discovers that night release indirectly requires the card, and saves the passages that support it.

Requires Python 3.12. The demo uses the real proof checker, SQLite store, and Markdown writer. **No model, GPU, API key, or network access at runtime.**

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

