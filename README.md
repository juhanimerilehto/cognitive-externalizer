# Cognitive Externalizer

![Cognitive Externalizer: add local documents, ask a question, and get an answer you can trace](docs/assets/research-preview.svg)

**Ask questions about your own documents. See exactly where the answer came from.**

Give Cognitive Externalizer your notes, manuals, or articles as text or Markdown. It finds relevant passages, shows them alongside the answer, and saves the session in a searchable notebook on your computer. It runs offline.

**More than a local chatbot:** The optional hybrid profile can keep investigating after the first answer. A GPU writer and parallel CPU scouts take different angles, and only new leads that pass review get to seed the next round.

[Run the demo](#quick-start) · [See the proof](demo/example.md) · [Set up offline](docs/OFFLINE_SETUP.md) · [Read the evaluation](#what-we-measured)

## How it works

1. **Find the passages.** The system searches your local files for relevant text. A local language model selects passages from those results, and the code checks that each citation matches the source exactly.
2. **Explore in parallel.** In `hybrid-pilot`, a GPU model prepares the initial answer and proposes follow-ups. A smaller CPU model serves up to four parallel scouts in the standard profile. They look at different angles, such as a missing prerequisite, an exception, or a way to test an idea. The scouts share one loaded CPU model.
3. **Review and cascade.** The system compares suggestions with earlier notes to avoid repeating work, then checks relevance and local evidence. A fresh lead that passes review can seed another round, up to three steps by default. Unchecked guesses don't become facts or seed another round.
4. **Check what follows and keep the trail.** A separate rule checker can connect explicit requirements without a model's say-so. If a release requires inspection, and inspection requires a signed checklist, the system can infer that the release also requires the checklist. It stores both passages and labels the result as an inference, not a verified fact. SQLite keeps the history; Markdown makes it readable.

The [hybrid guide](docs/HYBRID_CASCADE.md) explains the worker roles and where the cascade stops. The quick-start demo below runs only the rule checker, so it needs no models.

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

