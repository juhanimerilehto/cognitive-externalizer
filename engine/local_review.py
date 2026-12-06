"""Bounded CPU-only semantic retrieval and advisory entailment."""

import os

from engine.admission import local_path
from engine.bounded_inference import verify
from ce_config import PROJECT_ROOT


ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REV = "fa97f6e7cb1a59073dff9e6b13e2715cf7475ac9"
ENCODER_FILES = {
    "config_sentence_transformers.json": "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
}
JUDGE_PATH = PROJECT_ROOT / ".model-eval/models/deberta-int8"
JUDGE_FILES = {
    "model_quantized.onnx": "ab9da76bb06054ea6b921560c1ecf5683a9e4d96f0ea73d78d3b4a8990aea882",
    "tokenizer.json": "a86f883318afa11c8c10466f1bf4efaeb6ded28a52cbe57217a8fa0d0a2a87df",
}


def checked_assets(root, manifest):
    for name, checksum in manifest.items():
        verify(local_path(local_path(root / name).resolve()), checksum)


class LocalEncoder:
    identity = f"{ENCODER_ID}@{ENCODER_REV}/cpu"

    def __init__(self):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        path = snapshot_download(ENCODER_ID, revision=ENCODER_REV, local_files_only=True)
        path = local_path(local_path(path).resolve())
        checked_assets(path, ENCODER_FILES)
        torch.set_num_threads(4)
        self.encoder = SentenceTransformer(str(path), device="cpu", local_files_only=True, trust_remote_code=False)

    def encode(self, texts):
        return self.encoder.encode(texts, batch_size=24, normalize_embeddings=True, show_progress_bar=False)


class LocalJudge:
    identity = "deberta-v3-base-mnli-fever-anli/int8-onnx/cpu"

    def __init__(self):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as error:
            if error.name != "onnxruntime":
                raise
            raise RuntimeError("The hybrid profile requires local onnxruntime; see requirements-hybrid.txt") from error
        from tokenizers import Tokenizer

        root = local_path(local_path(JUDGE_PATH).resolve())
        checked_assets(root, JUDGE_FILES)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / "model_quantized.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.names = {value.name for value in self.session.get_inputs()}

    def score(self, pairs):
        import numpy as np

        if not pairs:
            return []
        values = []
        for start in range(0, len(pairs), 12):
            tokens = self.tokenizer.encode_batch(pairs[start:start + 12])
            if max(len(token.ids) for token in tokens) > 512:
                raise ValueError("Local review input exceeded 512 tokens")
            feeds = {
                name: np.asarray([getattr(token, field) for token in tokens], dtype=np.int64)
                for name, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids"))
                if name in self.names
            }
            logits = self.session.run(["logits"], feeds)[0]
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            values.extend(dict(zip(("supports", "insufficient", "opposes"), map(float, row))) for row in p)
        return values
