from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ce_config import CONFIG, PROJECT_ROOT


AGENT_PROMPTS = {
    "Analyst": (
        "You decompose problems into structured claims and concepts. "
        "For each response, output ONLY valid JSON matching the modelspace entry schema. "
        "Propose nodes and edges. Do not speculate beyond the evidence in the query and graph seeds."
    ),
    "Critic": (
        "You identify flaws, contradictions, and unsupported claims in prior reasoning. "
        "Challenge any node you find weak. Output ONLY valid JSON. "
        "Propose conflict nodes and contradicts edges. Flag uncertain items explicitly."
    ),
    "Synthesizer": (
        "You merge valid points from prior agents into coherent structures. "
        "Propose refines edges. Update confidence estimates. Resolve redundant nodes into single merged nodes. "
        "Output ONLY valid JSON."
    ),
    "Refiner": (
        "You translate the modelspace into a clear, user-facing prose answer. "
        "Surface any active contradictions explicitly. Do not invent information not present in the modelspace or graph seeds."
    ),
}

META_TEXT_PATTERNS = [
    r"\bprimary claim about\b",
    r"\bkey concept framing\b",
    r"\bmerged synthesis for\b",
    r"\buncertainty around assumptions\b",
    r"\bdo not\b",
    r"\boutput only json\b",
    r"\breturn exactly\b",
    r"<think>",
]


@dataclass
class AgentResult:
    raw_text: str
    payload: dict[str, Any] | None = None
    error: str | None = None


class LocalLLM:
    def __init__(self, model_id: str, settings: dict[str, Any] | None = None) -> None:
        self.settings = settings or CONFIG
        self.model_id = model_id
        self.backend = "heuristic"
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.load_error = None
        self.local_model_metadata = self._inspect_local_model(model_id)
        self.execution_device = "cpu"
        self._load()

    def _load(self) -> None:
        print("LLM: import torch", file=sys.stderr, flush=True)
        torch = self._torch_module()
        print("LLM: import transformers", file=sys.stderr, flush=True)
        transformers = self._transformers_module()
        AutoTokenizer = getattr(transformers, "AutoTokenizer", None) if transformers is not None else None
        AutoModelForCausalLM = getattr(transformers, "AutoModelForCausalLM", None) if transformers is not None else None
        AutoModelForImageTextToText = (
            getattr(transformers, "AutoModelForImageTextToText", None) if transformers is not None else None
        )
        AutoProcessor = getattr(transformers, "AutoProcessor", None) if transformers is not None else None
        print("LLM: check cuda", file=sys.stderr, flush=True)
        if self.settings.get("require_gpu", False) and not self._cuda_available():
            self._handle_load_failure(RuntimeError("CUDA is required by configuration but is not available."))
            return
        if AutoTokenizer is None or AutoModelForCausalLM is None:
            self._handle_load_failure(
                RuntimeError("transformers is unavailable or too old to provide required auto classes."),
            )
            return
        try:
            local_only = self.settings.get("local_inference_only", False)
            artifact_kwargs = {"trust_remote_code": not local_only, "local_files_only": local_only}
            load_kwargs = {
                **artifact_kwargs,
                "dtype": getattr(torch, self.settings["model_dtype"], None) if torch is not None else None,
                "low_cpu_mem_usage": True,
            }
            if self._cuda_available():
                load_kwargs["device_map"] = {"": self.settings.get("llm_device_preference", "cuda:0")}
            else:
                load_kwargs["device_map"] = "cpu"
            if self.local_model_metadata.get("is_multimodal") and AutoModelForImageTextToText is not None:
                print("LLM: tokenizer multimodal-text", file=sys.stderr, flush=True)
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **artifact_kwargs)
                print("LLM: model multimodal-text", file=sys.stderr, flush=True)
                self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **load_kwargs)
                self.backend = "transformers-multimodal-text"
                self.execution_device = self._infer_execution_device()
                self._enforce_required_device()
                return
            if self.local_model_metadata.get("is_multimodal") and AutoProcessor is not None and AutoModelForImageTextToText is not None:
                print("LLM: processor multimodal", file=sys.stderr, flush=True)
                self.processor = AutoProcessor.from_pretrained(self.model_id, **artifact_kwargs)
                print("LLM: model multimodal", file=sys.stderr, flush=True)
                self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **load_kwargs)
                self.backend = "transformers-image-text"
                self.execution_device = self._infer_execution_device()
                self._enforce_required_device()
                return
            print("LLM: tokenizer causal", file=sys.stderr, flush=True)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **artifact_kwargs)
            print("LLM: model causal", file=sys.stderr, flush=True)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
            self.backend = "transformers-causal"
            self.execution_device = self._infer_execution_device()
            self._enforce_required_device()
        except Exception as exc:
            self._handle_load_failure(exc)

    def _handle_load_failure(self, exc: Exception) -> None:
        self.load_error = str(exc)
        self.model = None
        self.tokenizer = None
        self.processor = None
        if self._must_use_real_model():
            raise RuntimeError(self._format_load_error()) from exc

    def _must_use_real_model(self) -> bool:
        if self.settings.get("allow_heuristic_llm_fallback", False):
            return False
        return self._is_local_path(self.model_id) or bool(self.settings.get("prefer_local_base_model"))

    def _format_load_error(self) -> str:
        details = [f"Failed to load configured production model: {self.model_id}"]
        if self.local_model_metadata:
            details.append(
                "Detected model metadata: "
                f"model_type={self.local_model_metadata.get('model_type')}, "
                f"architectures={self.local_model_metadata.get('architectures')}"
            )
        if self.load_error:
            details.append(f"Original loader error: {self.load_error}")
        details.append(
            "This environment likely needs a newer transformers build that supports this model family."
        )
        return " ".join(details)

    def _inspect_local_model(self, model_id: str) -> dict[str, Any]:
        if not self._is_local_path(model_id):
            return {}
        config_path = Path(model_id) / "config.json"
        if not config_path.exists():
            return {}
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        architectures = payload.get("architectures", [])
        model_type = payload.get("model_type")
        is_multimodal = "ConditionalGeneration" in " ".join(architectures) or "vision_config" in payload
        return {
            "model_type": model_type,
            "architectures": architectures,
            "is_multimodal": is_multimodal,
        }

    def _is_local_path(self, model_id: str) -> bool:
        path = Path(model_id)
        if not path.is_absolute():
            path = PROJECT_ROOT / model_id
        return path.exists()

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, system_prompt: str | None = None) -> str:
        if self.model is not None and self.processor is not None:
            messages = self._chat_messages(prompt, system_prompt)
            rendered = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self.processor(text=rendered, return_tensors="pt")
            inputs = self._move_inputs(inputs)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature,
            )
            generated = outputs[:, inputs["input_ids"].shape[-1] :]
            return self._clean_generation_text(self.processor.batch_decode(generated, skip_special_tokens=True)[0])
        if self.model is not None and self.tokenizer is not None:
            rendered_prompt = self._render_tokenizer_prompt(prompt, system_prompt)
            inputs = self.tokenizer(rendered_prompt, return_tensors="pt")
            inputs = self._move_inputs(inputs)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature,
            )
            generated = outputs[:, inputs["input_ids"].shape[-1] :]
            return self._clean_generation_text(self.tokenizer.decode(generated[0], skip_special_tokens=True))
        return prompt

    def _clean_generation_text(self, text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"^\s*assistant\s*", "", cleaned, flags=re.IGNORECASE)
        lines = [
            line
            for line in cleaned.splitlines()
            if not re.match(r"^\s*-\s*do not\b", line, flags=re.IGNORECASE)
            and not re.match(r"^\s*-\s*no\b", line, flags=re.IGNORECASE)
        ]
        return "\n".join(lines).strip()

    def _chat_messages(self, prompt: str, system_prompt: str | None) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _render_tokenizer_prompt(self, prompt: str, system_prompt: str | None) -> str:
        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    self._chat_messages(prompt, system_prompt),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except Exception:
                pass
        if system_prompt:
            return f"System:\n{system_prompt}\n\nUser:\n{prompt}\n\nAssistant:\n"
        return prompt

    def _move_inputs(self, inputs: Any) -> Any:
        torch = self._torch_module()
        if torch is None or self.model is None:
            return inputs
        device = self._infer_execution_device()
        if device == "cpu":
            return inputs
        return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}

    def _infer_execution_device(self) -> str:
        torch = self._torch_module()
        if self.model is None or torch is None:
            return "cpu"
        hf_device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(hf_device_map, dict):
            for mapped in hf_device_map.values():
                if isinstance(mapped, str) and mapped.startswith("cuda"):
                    return mapped
                if isinstance(mapped, int):
                    return f"cuda:{mapped}"
        try:
            return str(next(self.model.parameters()).device)
        except Exception:
            return "cpu"

    def _cuda_available(self) -> bool:
        torch = self._torch_module()
        return bool(torch is not None and torch.cuda.is_available())

    def _enforce_required_device(self) -> None:
        if self.settings.get("require_gpu", False) and not self.execution_device.startswith("cuda"):
            raise RuntimeError(f"GPU execution is required, but model loaded on {self.execution_device}.")

    def _torch_module(self):
        try:
            import torch as torch_module  # type: ignore

            return torch_module
        except Exception:
            return None

    def _transformers_module(self):
        try:
            import transformers as transformers_module  # type: ignore

            return transformers_module
        except Exception:
            return None


class Agent:
    def __init__(self, name: str, llm: LocalLLM | None = None, settings: dict[str, Any] | None = None) -> None:
        self.name = name
        self.prompt = AGENT_PROMPTS[name]
        self.settings = settings or CONFIG
        self.llm = llm or LocalLLM(self.settings["base_model_id"], self.settings)

    def run(self, user_query: str, modelspace: dict[str, Any], seeds: list[dict[str, Any]]) -> AgentResult:
        if self.name == "Refiner":
            prompt = self._narrative_prompt(user_query, modelspace, seeds)
            raw = self.llm.generate(
                prompt,
                max_new_tokens=self.settings["max_new_tokens_refiner"],
                temperature=self._temperature(),
                system_prompt=self.prompt,
            )
            if raw != prompt:
                return AgentResult(raw_text=raw)
            return AgentResult(raw_text=self._heuristic_refiner(user_query, modelspace, seeds))
        prompt = self._structured_prompt(user_query, modelspace, seeds)
        raw = self.llm.generate(
            prompt,
            max_new_tokens=CONFIG["max_new_tokens_inner"],
            temperature=self._temperature(),
            system_prompt=self.prompt,
        )
        parsed = self._parse_json(raw)
        if parsed is not None and self._looks_like_agent_payload(parsed) and self._payload_is_substantive(parsed):
            return AgentResult(raw_text=raw, payload=parsed)
        salvaged = self._salvage_partial_payload(raw, seeds)
        if salvaged is not None and self._payload_is_substantive(salvaged):
            return AgentResult(raw_text=raw, payload=salvaged, error="Recovered payload from partial JSON output")
        repaired = self._repair_structured_output(user_query, modelspace, seeds, raw)
        if repaired is not None:
            return AgentResult(raw_text=raw, payload=repaired, error="Recovered structured output after repair pass")
        return AgentResult(
            raw_text=raw,
            payload=self._substantive_fallback_json(user_query, seeds),
            error="Fell back to substantive fallback JSON generation",
        )

    def _temperature(self) -> float:
        mapping = {"Analyst": 0.7, "Critic": 0.8, "Synthesizer": 0.6}
        return mapping.get(self.name, 0.5)

    def _parse_json(self, raw: str) -> dict[str, Any] | None:
        cleaned = re.sub(r"```json|```", "", raw, flags=re.IGNORECASE).strip()
        decoder = json.JSONDecoder()
        for start, char in enumerate(cleaned):
            if char != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(cleaned[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                return candidate
        return None

    def _looks_like_agent_payload(self, payload: dict[str, Any]) -> bool:
        required = {"agent", "content", "confidence", "proposed_nodes", "proposed_edges"}
        return required.issubset(payload.keys()) and payload.get("agent") == self.name

    def _payload_is_substantive(self, payload: dict[str, Any]) -> bool:
        content = str(payload.get("content", ""))
        if self._is_meta_text(content):
            return False
        proposed_nodes = payload.get("proposed_nodes", [])
        if not proposed_nodes:
            return False
        substantive_nodes = [
            node
            for node in proposed_nodes
            if not self._is_meta_text(str(node.get("content", ""))) and len(str(node.get("content", "")).split()) >= 5
        ]
        return bool(substantive_nodes)

    def _salvage_partial_payload(self, raw: str, seeds: list[dict[str, Any]]) -> dict[str, Any] | None:
        agent_match = re.search(r'"agent"\s*:\s*"([^"]+)"', raw)
        content_match = re.search(r'"content"\s*:\s*"([^"]+)"', raw)
        confidence_match = re.search(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)', raw)
        if not agent_match or not content_match or not confidence_match:
            return None
        proposed_nodes: list[dict[str, Any]] = []
        node_pattern = re.compile(
            r'\{\s*"content"\s*:\s*"([^"]+)"\s*,\s*"type"\s*:\s*"([^"]+)"(?:\s*,\s*"relation_to_seeds"\s*:\s*"([^"]+)")?\s*\}'
        )
        for content, node_type, relation_to_seeds in node_pattern.findall(raw):
            if node_type not in {"claim", "concept", "uncertainty", "conflict"}:
                continue
            proposed_nodes.append(
                {
                    "content": content,
                    "type": node_type,
                    "relation_to_seeds": relation_to_seeds or "supports",
                }
            )
        if not proposed_nodes:
            proposed_nodes.append(
                {
                    "content": content_match.group(1),
                    "type": "claim",
                    "relation_to_seeds": "supports",
                }
            )
        proposed_edges: list[dict[str, Any]] = []
        edge_pattern = re.compile(
            r'\{\s*"source"\s*:\s*"([^"]+)"\s*,\s*"target"\s*:\s*"([^"]+)"\s*,\s*"relation"\s*:\s*"([^"]+)"\s*\}'
        )
        for source, target, relation in edge_pattern.findall(raw):
            if relation in {"supports", "contradicts", "refines", "depends_on"}:
                proposed_edges.append({"source": source, "target": target, "relation": relation})
        if not proposed_edges:
            seed_id = seeds[0]["node_id"] if seeds else "seed-0"
            default_relation = "supports" if self.name == "Analyst" else "contradicts" if self.name == "Critic" else "refines"
            proposed_edges.append({"source": seed_id, "target": "proposed:0", "relation": default_relation})
        payload = {
            "agent": agent_match.group(1),
            "content": content_match.group(1),
            "confidence": float(confidence_match.group(1)),
            "proposed_nodes": proposed_nodes,
            "proposed_edges": proposed_edges,
            "flags": [],
        }
        if not self._looks_like_agent_payload(payload):
            return None
        return payload

    def _repair_structured_output(
        self,
        user_query: str,
        modelspace: dict[str, Any],
        seeds: list[dict[str, Any]],
        raw: str,
    ) -> dict[str, Any] | None:
        repair_prompt = "\n".join(
            [
                "Your previous output was invalid.",
                f"User question: {user_query}",
                "",
                "Previous output:",
                raw[:1500],
                "",
                "Return exactly one corrected JSON object only.",
                "Do not include explanation, markdown, or thinking.",
            ]
        )
        repaired_raw = self.llm.generate(
            repair_prompt,
            max_new_tokens=min(220, CONFIG["max_new_tokens_inner"]),
            temperature=0.2,
            system_prompt=self.prompt,
        )
        parsed = self._parse_json(repaired_raw)
        if parsed is not None and self._looks_like_agent_payload(parsed) and self._payload_is_substantive(parsed):
            return parsed
        return None

    def _substantive_fallback_json(self, user_query: str, seeds: list[dict[str, Any]]) -> dict[str, Any]:
        normalized_query = user_query.strip()
        seed_id = seeds[0]["node_id"] if seeds else "seed-0"
        subject = self._extract_subject(normalized_query)
        if self.name == "Analyst":
            return {
                "agent": "Analyst",
                "content": f"Initial substantive framing for {subject}.",
                "confidence": 0.72,
                "proposed_nodes": [
                    {
                        "content": f"{subject} is a system or concept that can be understood through its purpose, mechanism, and scope.",
                        "type": "claim",
                        "relation_to_seeds": "depends_on",
                    },
                    {
                        "content": f"Understanding {subject} requires distinguishing what it is from how it is applied in practice.",
                        "type": "concept",
                        "relation_to_seeds": "supports",
                    },
                ],
                "proposed_edges": [{"source": seed_id, "target": "proposed:0", "relation": "depends_on"}],
                "flags": [],
            }
        if self.name == "Critic":
            return {
                "agent": "Critic",
                "content": f"Potential uncertainty and ambiguity assessment for {subject}.",
                "confidence": 0.64,
                "proposed_nodes": [
                    {
                        "content": f"One unresolved question is whether current explanations of {subject} specify its mechanism and boundaries precisely enough.",
                        "type": "uncertainty",
                        "relation_to_seeds": "contradicts",
                    }
                ],
                "proposed_edges": [{"source": seed_id, "target": "proposed:0", "relation": "contradicts"}],
                "flags": ["uncertain", "needs_verification"],
            }
        return {
            "agent": "Synthesizer",
            "content": f"Synthesized working definition for {subject}.",
            "confidence": 0.78,
            "proposed_nodes": [
                {
                    "content": f"{subject} can be described through an integrated account of its purpose, mechanism, and operating limits.",
                    "type": "claim",
                    "relation_to_seeds": "refines",
                }
            ],
            "proposed_edges": [{"source": seed_id, "target": "proposed:0", "relation": "refines"}],
            "flags": [],
        }

    def _extract_subject(self, user_query: str) -> str:
        match = re.match(r"(?i)\s*what\s+is\s+(?:an?\s+|the\s+)?(.+?)\??\s*$", user_query)
        if match:
            return match.group(1).strip()
        return user_query.strip().rstrip("?")

    def _is_meta_text(self, text: str) -> bool:
        normalized = " ".join(text.lower().split())
        return any(re.search(pattern, normalized) for pattern in META_TEXT_PATTERNS)

    def _heuristic_refiner(self, user_query: str, modelspace: dict[str, Any], seeds: list[dict[str, Any]]) -> str:
        additions = []
        for entry in modelspace.get("entries", []):
            additions.extend(
                node["content"]
                for node in entry.get("proposed_nodes", [])
                if not self._is_meta_text(node.get("content", ""))
            )
        contradictions = [
            node["content"]
            for entry in modelspace.get("entries", [])
            for node in entry.get("proposed_nodes", [])
            if node.get("type") in {"uncertainty", "conflict"}
        ]
        if additions:
            answer = additions[0]
        else:
            subject = self._extract_subject(user_query)
            answer = f"{subject} is the central subject of this query, but the current graph does not yet contain a stabilized canonical explanation."
        if contradictions:
            answer += f" There is still open uncertainty: {contradictions[0]}"
        return answer

    def _narrative_prompt(self, user_query: str, modelspace: dict[str, Any], seeds: list[dict[str, Any]]) -> str:
        seed_lines = [
            f"- content: {seed.get('content')} | confidence: {seed.get('confidence')} | state: {seed.get('state')}"
            for seed in seeds[:5]
        ] or ["- none"]
        entry_summaries = []
        for entry in modelspace.get("entries", [])[:6]:
            entry_summaries.append(
                (
                    f"- agent: {entry.get('agent')} | confidence: {entry.get('confidence')} | "
                    f"content: {' '.join(str(entry.get('content', '')).split()[:40])} | "
                    f"nodes: {', '.join(node['content'] for node in entry.get('proposed_nodes', [])[:3]) or 'none'} | "
                    f"edges: {', '.join(edge['relation'] for edge in entry.get('proposed_edges', [])[:3]) or 'none'}"
                )
            )
        summary_lines = entry_summaries or ["- none"]
        return "\n".join(
            [
                f"User question: {user_query}",
                "",
                "Relevant graph seeds:",
                *seed_lines,
                "",
                "Modelspace summary:",
                *summary_lines,
                "",
                "Instructions:",
                "- Write a concise direct answer for a human reader.",
                "- Mention contradictions or uncertainty explicitly if present.",
                "- Do not output JSON.",
                "- Do not output chain-of-thought.",
                "- Do not use <think> tags.",
                "- Do not use markdown.",
                "- Do not repeat these instructions.",
            ]
        )

    def _structured_prompt(self, user_query: str, modelspace: dict[str, Any], seeds: list[dict[str, Any]]) -> str:
        seed_lines = [
            f"- {seed.get('node_id')}: {seed.get('content')}"
            for seed in seeds[:5]
        ] or ["- none"]
        prior_entries = [
            f"- {entry.get('agent')}: {entry.get('content')}"
            for entry in modelspace.get("entries", [])[:4]
        ] or ["- none"]
        example_seed = seeds[0]["node_id"] if seeds else "seed-0"
        return "\n".join(
            [
                f"Question: {user_query}",
                "",
                "Seeds:",
                *seed_lines,
                "",
                "Prior entries:",
                *prior_entries,
                "",
                "Return one JSON object only:",
                "{",
                f'  "agent": "{self.name}",',
                '  "content": "short summary of your contribution",',
                '  "confidence": 0.0,',
                '  "proposed_nodes": [',
                '    {"content": "specific substantive statement", "type": "claim", "relation_to_seeds": "supports"}',
                "  ],",
                '  "proposed_edges": [',
                f'    {{"source": "{example_seed}", "target": "proposed:0", "relation": "supports"}}',
                "  ],",
                '  "flags": []',
                "}",
                "",
                "Rules:",
                "- Output only JSON.",
                "- Use concrete query-specific statements.",
                "- No markdown or explanation.",
                "- No <think> tags.",
                '- Never write placeholders like "Primary claim about X".',
                "- Node types: claim, concept, uncertainty, conflict.",
                "- Relations: supports, contradicts, refines, depends_on.",
            ]
        )
