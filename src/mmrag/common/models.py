"""Lazy model registry: load each model on first use, unload between stages.

  from mmrag.common import models
  vlm = models.vlm()            # VLMBackend (hf or ollama, per configs/models.yaml)
  emb = models.text_embedder()  # sentence-transformers bge-m3
  models.unload("text_embedder")
"""

from __future__ import annotations

import gc
import logging
from typing import Any

from mmrag.common import config

log = logging.getLogger(__name__)

_LOADED: dict[str, Any] = {}


def _cuda_gb() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return f"card used {(total - free) / 1024**3:.2f}/{total / 1024**3:.2f} GB"
    except ImportError:
        pass
    return "no CUDA"


def vlm() -> Any:
    if "vlm" not in _LOADED:
        from mmrag.generation.vlm import load_vlm

        _LOADED["vlm"] = load_vlm()
        log.info("VLM ready (%s); %s", _LOADED["vlm"].name, _cuda_gb())
    return _LOADED["vlm"]


def text_embedder() -> Any:
    if "text_embedder" not in _LOADED:
        import torch
        from sentence_transformers import SentenceTransformer

        cfg = config.load("models")["text_embedder"]
        m = SentenceTransformer(cfg["model_id"], device="cuda",
                                model_kwargs={"dtype": getattr(torch, cfg.get("dtype", "float16"))})
        m.max_seq_length = int(cfg.get("max_length", 1024))
        _LOADED["text_embedder"] = m
        log.info("Text embedder %s ready; %s", cfg["model_id"], _cuda_gb())
    return _LOADED["text_embedder"]


def reranker() -> Any:
    if "reranker" not in _LOADED:
        import torch
        from sentence_transformers import CrossEncoder

        cfg = config.load("models")["reranker"]
        _LOADED["reranker"] = CrossEncoder(
            cfg["model_id"], device="cuda", max_length=int(cfg.get("max_length", 1024)),
            model_kwargs={"dtype": getattr(torch, cfg.get("dtype", "float16"))},
        )
        log.info("Reranker %s ready; %s", cfg["model_id"], _cuda_gb())
    return _LOADED["reranker"]


def image_embedder() -> tuple[Any, Any]:
    """(model, processor) for SigLIP."""
    if "image_embedder" not in _LOADED:
        import torch
        from transformers import AutoModel, AutoProcessor

        cfg = config.load("models")["image_embedder"]
        model = AutoModel.from_pretrained(cfg["model_id"], dtype=getattr(torch, cfg.get("dtype", "float16")))
        model = model.to("cuda").eval()
        _LOADED["image_embedder"] = (model, AutoProcessor.from_pretrained(cfg["model_id"]))
        log.info("Image embedder %s ready; %s", cfg["model_id"], _cuda_gb())
    return _LOADED["image_embedder"]


def unload(name: str) -> None:
    obj = _LOADED.pop(name, None)
    if obj is None:
        return
    if hasattr(obj, "unload"):
        obj.unload()
    del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    log.info("Unloaded %s; %s", name, _cuda_gb())


def unload_all() -> None:
    for name in list(_LOADED):
        unload(name)
