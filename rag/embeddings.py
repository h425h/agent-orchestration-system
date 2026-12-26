"""
Text to vectors. Two interchangeable embedders:

  StaticEmbedder  - WordLlama (16 MB, ships inside a pip package). No network, no cost. It averages
                    word vectors, so it knows vocabulary but not word order.
  BedrockEmbedder - Amazon Titan Text Embeddings V2. Better, costs $0.02 per million tokens.
"""
import functools
from typing import List, Protocol, Tuple

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: List[str]) -> np.ndarray:
        """Return one unit-length row per text."""


@functools.lru_cache(maxsize=1)
def _static_model() -> Tuple[object, np.ndarray]:
    from pathlib import Path

    import wordllama
    from safetensors.numpy import load_file
    from tokenizers import Tokenizer

    root = Path(wordllama.__file__).parent
    # Read the two files directly: WordLlama.load() looks for the tokenizer on the network.
    tokenizer = Tokenizer.from_file(str(root / "tokenizers" / "l2_supercat_tokenizer_config.json"))
    (weights,) = load_file(str(root / "weights" / "l2_supercat_256.safetensors")).values()
    return tokenizer, weights.astype(np.float32)


def unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)


class StaticEmbedder:
    name = "wordllama-l2-supercat-256"

    def token_ids(self, texts: List[str]) -> List[List[int]]:
        tokenizer, _ = _static_model()
        return [encoding.ids for encoding in tokenizer.encode_batch(texts, add_special_tokens=False)]

    def token_vectors(self, text: str) -> np.ndarray:
        _, weights = _static_model()
        return unit(weights[self.token_ids([text])[0]])

    def embed(self, texts: List[str]) -> np.ndarray:
        _, weights = _static_model()
        rows = [weights[ids].mean(axis=0) if ids else np.zeros(weights.shape[1], np.float32)
                for ids in self.token_ids(texts)]
        return unit(np.stack(rows)) if rows else np.zeros((0, weights.shape[1]), np.float32)


class BedrockEmbedder:
    def __init__(self, client=None, dimensions: int = 512):
        from agents.bedrock_llm import TitanEmbeddings

        self._model = TitanEmbeddings(client=client, dimensions=dimensions)
        self.name = f"{self._model.model_id}:{dimensions}"

    def embed(self, texts: List[str]) -> np.ndarray:
        return unit(np.array([self._model.embed(text) for text in texts], dtype=np.float32))
