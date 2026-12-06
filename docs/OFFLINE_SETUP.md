# Offline setup

## Air-gapped installation

Use Python 3.12. On a connected staging machine with the same OS, architecture, and Python version, prepare the wheelhouse. Transfer it and this source tree to the offline machine through your approved process.

```sh
python -m pip download --only-binary=:all: -r requirements-demo.txt -d wheelhouse
```

On the offline machine, create and activate a virtual environment, or invoke its Python directly:

```sh
python -m pip install --no-index --find-links wheelhouse -r requirements-demo.txt
python demo/run_demo.py
```

That is the supported first run. The deterministic demo needs no inference dependencies. The optional profiles below are research configurations, not a promise of broad hardware compatibility.

## Optional NVIDIA CUDA profile

The local Windows evaluation used Python 3.12, PyTorch 2.6.0 with CUDA 12.4, and Transformers 5.3.0. Provision the compatible Windows CUDA wheel using the [PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/); install PyTorch deliberately rather than letting pip select a CPU build. The tested userspace combination was `torch==2.6.0+cu124`, `transformers==5.3.0`, `accelerate==1.13.0`, and `pydantic==2.12.5`. Prepare a separate wheelhouse for these packages and their dependencies. `requirements.txt` also contains dependencies used by the legacy engine and development tests; it is not the CUDA lockfile.

Acquire [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) on the connected machine. Transfer the full snapshot, including tokenizer files, config, and safetensors, to `models/base/qwen3.5-2B/`. Specify that directory explicitly if other checkpoints are present:

```powershell
$env:COGNITIVE_EXTERNALIZER_BASE_MODEL = (Resolve-Path models/base/qwen3.5-2B).Path
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python interface/cli.py "How do large language models generate text?" --profile qwen2 --depth 0 --source tests/fixtures/local_llm_notes.txt
```

CUDA availability must be `True`; this profile intentionally does not fall back to CPU. Configure your driver before disconnecting.

## Optional Windows hybrid pilot

The evaluated runtime uses Windows x64, Vulkan device 0, and `nvidia-smi`; it checks for at least 5 GiB free dedicated GPU memory before starting the writer. Use a staging computer to provision the following original artifacts. Do not repack the ZIPs.

| Artifact | Destination from the repo root |
| --- | --- |
| [llama.cpp b13005](https://github.com/ggml-org/llama.cpp/releases/tag/b13005) `llama-b13005-bin-win-vulkan-x64.zip` | `.model-eval/vulkan-verified.zip` |
| Same release, `llama-b13005-bin-win-cpu-x64.zip` | `.model-eval/llama-cpu.zip` |
| [Qwen3.5-4B Q4_K_M, pinned revision](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) | `.model-eval/weights/Qwen3.5-4B-Q4_K_M.gguf` |
| [LFM3-1.7B QAD Q4_0, pinned revision](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) | `.model-eval/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf` |
| [Xenova DeBERTa, pinned revision](https://huggingface.co/Xenova/DeBERTa-v3-base-mnli-fever-anli/tree/72a1ce83a0144efaf828b3c3844320a61197a53d): `onnx/model_quantized.onnx`, `tokenizer.json` | Both files directly in `.model-eval/models/deberta-int8/` |
| [MiniLM L6 v2, pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/fa97f6e7cb1a59073dff9e6b13e2715cf7475ac9) | A complete Hugging Face cache snapshot accessible via `HF_HOME` |

For the encoder, initialize a dedicated Hugging Face cache on the connected staging machine with `hf download sentence-transformers/all-MiniLM-L6-v2 --revision fa97f6e7cb1a59073dff9e6b13e2715cf7475ac9`. Transfer the complete cache, preserving links or their file contents, and set `HF_HOME` to that cache root offline. [Runtime and model hashes](../engine/bounded_inference.py) and [encoder and judge hashes](../engine/local_review.py) are checked at launch.

The hybrid also needs PyTorch, Transformers, `sentence-transformers==5.3.0`, and `onnxruntime==1.32.0`; provision compatible wheels on the staging machine. The full development environment can use `requirements-hybrid.txt` after the PyTorch build is selected. Then try:

```powershell
python interface/cli.py "What could block bench release in telescope manual?" --profile hybrid-pilot --scouts 3 --library research/fixtures/prose_discovery --json
```

The application does not fetch models during inference. Optional native workers bind to authenticated IPv4 loopback; the code does not enforce OS-level air-gapping. Use an OS or physical network policy when isolation matters. Research download utilities and the initial provisioning step are not offline. Local source snapshots and reports are plaintext; protect the storage directory as you would the original documents.
