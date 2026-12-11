"""Prompt embeddings (BAAI/bge-small-en-v1.5, CPU) for the router features and the cache.

The text embedded is the user message exactly as the gateway receives it (the rendered prompt),
so training features and serving features are computed the same way. Embeddings are
L2-normalized (cosine similarity = dot product). Item embeddings are cached in
data/embeddings/ by a hash of the model revision and the texts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import DATA

MODEL = "BAAI/bge-small-en-v1.5"


class Embedder:
    """sentence-transformers model loaded from a pinned snapshot (revision recorded)."""

    def __init__(self, model: str = MODEL, revision: str | None = None, device: str = "cpu"):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        path = snapshot_download(model, revision=revision)
        self.model_name = model
        self.revision = Path(path).name  # snapshot folder = commit hash
        self.model = SentenceTransformer(path, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 256,
            ),
            dtype=np.float32,
        )

    def info(self) -> dict:
        return {"model": self.model_name, "revision": self.revision, "dim": self.dim}


def cached_encode(embedder, texts: list[str], cache_dir: Path = DATA / "embeddings") -> np.ndarray:
    """Encode with an on-disk cache keyed by (model, revision, texts)."""
    h = hashlib.sha256()
    h.update(f"{embedder.model_name}@{embedder.revision}\n".encode())
    for t in texts:
        h.update(t.encode("utf-8") + b"\x00")
    path = Path(cache_dir) / f"{embedder.model_name.replace('/', '__')}_{h.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    vecs = embedder.encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs


def features(emb: np.ndarray, prompts: list[str]) -> np.ndarray:
    """Router features: the embedding plus log prompt length (characters)."""
    lengths = np.log1p(np.array([len(p) for p in prompts], dtype=np.float32))[:, None]
    return np.hstack([np.asarray(emb, dtype=np.float32), lengths])
