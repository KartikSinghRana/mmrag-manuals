"""Encoders behind one small interface, so retrieval code and tests do not touch models.

- text:  bge-m3 dense vectors (sentence-transformers), L2-normalised, float32.
- image: SigLIP so400m image vectors, and SigLIP text vectors for text-to-image queries.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from mmrag.common import config


class Encoder(Protocol):
    def encode_texts(self, texts: list[str]) -> np.ndarray: ...
    def encode_image_queries(self, texts: list[str]) -> np.ndarray: ...


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def encode_texts(texts: list[str], batch_size: int | None = None) -> np.ndarray:
    from mmrag.common import models

    cfg = config.load("models")["text_embedder"]
    m = models.text_embedder()
    v = m.encode(texts, batch_size=int(batch_size or cfg.get("batch_size", 32)),
                 normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return _norm(v)


def encode_images(images: list[Any]) -> np.ndarray:
    import torch

    from mmrag.common import models

    model, proc = models.image_embedder()
    inputs = proc(images=[im.convert("RGB") for im in images], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        feats = model.get_image_features(pixel_values=inputs["pixel_values"].to(model.dtype))
    feats = getattr(feats, "pooler_output", feats)
    return _norm(feats.float().cpu().numpy())


def encode_image_queries(texts: list[str]) -> np.ndarray:
    """SigLIP text tower. SigLIP was trained with text padded to 64 tokens, so pad the same way."""
    import torch

    from mmrag.common import models

    model, proc = models.image_embedder()
    inputs = proc(text=texts, padding="max_length", max_length=64, truncation=True,
                  return_tensors="pt").to(model.device)
    with torch.inference_mode():
        feats = model.get_text_features(input_ids=inputs["input_ids"])
    feats = getattr(feats, "pooler_output", feats)
    return _norm(feats.float().cpu().numpy())


class ModelEncoder:
    """The real encoders (GPU)."""

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return encode_texts(texts)

    def encode_image_queries(self, texts: list[str]) -> np.ndarray:
        return encode_image_queries(texts)
