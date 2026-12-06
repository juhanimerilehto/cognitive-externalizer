"""Explicit, bounded local inference profiles for the admission workflow."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
from tempfile import TemporaryDirectory, gettempdir
import time
import urllib.request
import zipfile

from ce_config import CONFIG, PROJECT_ROOT
from engine.admission import local_path
from engine.expansion_limits import MAX_SCOUT_SLOTS


CONTEXT = 4096
INPUT_LIMIT = 3072
OUTPUT_LIMIT = 768
TIMEOUT = 60
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PILOT_MODEL = PROJECT_ROOT / ".model-eval/weights/Qwen3.5-4B-Q4_K_M.gguf"
PILOT_RUNTIME = PROJECT_ROOT / ".model-eval/vulkan-verified.zip"
PILOT_HASH = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
RUNTIME_HASH = "85cc4dea30c97ad8fa5f889be556eed70b7f1f35f6c4e7f9bd5a1f6b93aca87f"
SCOUT_MODEL = PROJECT_ROOT / ".model-eval/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf"
SCOUT_RUNTIME = PROJECT_ROOT / ".model-eval/llama-cpu.zip"
SCOUT_HASH = "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"
CPU_RUNTIME_HASH = "f423649f6afd938946296d2bf6d58bff5a4979f2e4a5ced1ac1932b43a7709b0"
THINKING_OFF = {"enable_thinking": False, "reasoning_effort": "off"}


def check_context(input_count, output_limit):
    if not 0 < output_limit <= OUTPUT_LIMIT:
        raise ValueError(f"Output budget must be within 1..{OUTPUT_LIMIT}")
    if not 0 < input_count <= INPUT_LIMIT or input_count + output_limit > CONTEXT:
        raise ValueError(f"Request exceeds context budget: {input_count} input + {output_limit} output tokens")


def verify(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"Artifact checksum mismatch: {path}")


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@contextmanager
def gpu_slot():
    with (Path(gettempdir()) / "cognitive-externalizer-gpu.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            def acquire():
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as error:
            raise RuntimeError("Another Cognitive Externalizer inference session is using the GPU") from error
        yield


class Qwen4Worker:
    identity = f"qwen4-vulkan/b13005/sha256:{PILOT_HASH}"
    device = "vulkan:0"
    model_path, model_hash = PILOT_MODEL, PILOT_HASH
    runtime_path, runtime_hash = PILOT_RUNTIME, RUNTIME_HASH
    slots, threads = 1, 8
    placement = ("Vulkan0", "999")
    expected_layers = "33"

    def request(self, path, body=None, timeout=TIMEOUT):
        req = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        with self.opener.open(req, timeout=timeout) as response:
            data = response.read(256 * 1024 + 1)
        if len(data) > 256 * 1024:
            raise RuntimeError("Worker response exceeded byte limit")
        return json.loads(data)

    @contextmanager
    def running(self):
        verify(local_path(local_path(self.runtime_path).resolve()), self.runtime_hash)
        verify(local_path(local_path(self.model_path).resolve()), self.model_hash)
        device, layers = self.placement
        if self.expected_layers:
            free = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=5, creationflags=NO_WINDOW,
            )
            if int(free.strip()) < 5120:
                raise RuntimeError("Qwen4 pilot requires at least 5120 MiB of free dedicated GPU memory")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.key = secrets.token_urlsafe(24)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirects())
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith("LLAMA_ARG_")}
        with TemporaryDirectory(prefix="cognitive-local-worker-") as directory:
            with zipfile.ZipFile(self.runtime_path) as archive:
                archive.extractall(directory)
            server = Path(directory) / "llama-server.exe"
            log_path = Path(directory) / "worker.log"
            with log_path.open("wb") as log:
                child = subprocess.Popen(
                    [str(server), "-m", str(self.model_path), "--host", "127.0.0.1", "--port", str(port),
                     "--api-key", self.key, "--device", device, "-ngl", layers, "-np", str(self.slots),
                     "-c", str(CONTEXT * self.slots), "-t", str(self.threads), "--fit", "off", "--reasoning", "off",
                     "--no-context-shift", "--cache-ram", "0", "--no-webui", "-lv", "4"],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env=env, cwd=directory, creationflags=NO_WINDOW,
                )
                try:
                    deadline = time.monotonic() + 120
                    while time.monotonic() < deadline:
                        if child.poll() is not None:
                            raise RuntimeError(f"Qwen4 worker exited at startup (code {child.returncode})")
                        try:
                            ready = self.request("/health", timeout=1).get("status") == "ok"
                        except OSError:
                            ready = False
                        if ready:
                            if not self.expected_layers:
                                slots = self.request("/slots", timeout=5)
                                if len(slots) != self.slots or any(slot.get("n_ctx") != CONTEXT for slot in slots):
                                    raise RuntimeError("CPU scout worker did not allocate the requested per-slot context")
                                yield self
                                return
                            logs = log_path.read_text(encoding="utf-8", errors="replace")
                            match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", logs)
                            if match and match[1] == match[2] == self.expected_layers and "using device Vulkan0 (NVIDIA" in logs:
                                yield self
                                return
                            if match:
                                raise RuntimeError(f"Unexpected Qwen4 GPU placement: {match[0]}")
                        time.sleep(0.25)
                    raise TimeoutError(f"{self.identity} worker did not report ready with requested placement")
                finally:
                    if child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=5)

    def generate(self, messages, schema, output_limit):
        prompt = self.request("/apply-template", {"messages": messages, "chat_template_kwargs": THINKING_OFF},
                              timeout=5)["prompt"]
        tokens = self.request("/tokenize", {"content": prompt, "add_special": True}, timeout=5)["tokens"]
        check_context(len(tokens), output_limit)
        result = self.request("/completion", {
            "prompt": tokens, "n_predict": output_limit, "temperature": 0, "seed": 7,
            "json_schema": schema, "cache_prompt": False, "stream": False,
        })
        if result.get("truncated") or result.get("stop_type") not in ("eos", "word"):
            raise ValueError(f"{self.identity} did not finish its structured response within the token budget")
        return result["content"], {
            "device": self.device, "input_tokens": len(tokens),
            "output_tokens": result.get("tokens_predicted"), "finish_reason": result["stop_type"],
        }


class CPUScoutWorker(Qwen4Worker):
    identity = f"lfm3-cpu/b13005/sha256:{SCOUT_HASH}"
    device = "cpu"
    model_path, model_hash = SCOUT_MODEL, SCOUT_HASH
    runtime_path, runtime_hash = SCOUT_RUNTIME, CPU_RUNTIME_HASH
    placement = ("none", "0")
    expected_layers = None
    threads = 8

    def __init__(self, slots):
        if not 1 <= slots <= MAX_SCOUT_SLOTS:
            raise ValueError(f"CPU scout slots must be between 1 and {MAX_SCOUT_SLOTS}")
        self.slots = slots


class TransformersWorker:
    def __init__(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from engine.agents import LocalLLM

        model = local_path(local_path(CONFIG["base_model_id"]).resolve())
        if not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
            raise RuntimeError("The default profile requires the configured local safetensors checkpoint")
        self.llm = LocalLLM(str(model), {
            **CONFIG, "require_gpu": True, "allow_heuristic_llm_fallback": False, "local_inference_only": True,
        })
        devices = {str(param.device) for param in self.llm.model.parameters()}
        if not self.llm.execution_device.startswith("cuda:") or devices != {self.llm.execution_device}:
            raise RuntimeError(f"Expected fully CUDA-resident model, got {devices}")
        self.identity = f"transformers:{model}"
        self.device = self.llm.execution_device

    def generate(self, messages, schema, output_limit):
        import torch
        from transformers import MaxTimeCriteria, StoppingCriteriaList

        llm = self.llm
        prompt = llm.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = llm.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        count = inputs.input_ids.shape[-1]
        check_context(count, output_limit)
        started = time.monotonic()
        eos = llm.model.generation_config.eos_token_id
        end_tokens = eos if isinstance(eos, list) else [eos]
        pad = llm.tokenizer.pad_token_id
        with torch.inference_mode():
            output = llm.model.generate(
                **inputs.to(self.device), max_new_tokens=output_limit, do_sample=False,
                pad_token_id=llm.tokenizer.eos_token_id if pad is None else pad,
                stopping_criteria=StoppingCriteriaList([MaxTimeCriteria(TIMEOUT)]),
            )
        tail = output[0, count:]
        if time.monotonic() - started >= TIMEOUT or not len(tail) or tail[-1].item() not in end_tokens:
            raise ValueError("Qwen2B did not finish its structured response within its budget")
        return llm.tokenizer.decode(tail, skip_special_tokens=True), {
            "device": self.device, "input_tokens": count, "output_tokens": len(tail), "finish_reason": "eos",
        }
