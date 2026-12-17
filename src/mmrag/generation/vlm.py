"""Vision-language model backends behind one interface (docs/DECISIONS.md D-006).

`hf`: Qwen3-VL in-process via transformers + bitsandbytes NF4.
`ollama`: a local Ollama server (vision GGUF), used if the HF path fails the gate.
Both decode greedily (temperature 0) with a fixed seed.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from typing import Any, Protocol

from PIL import Image
from pydantic import BaseModel

from mmrag.common import config

log = logging.getLogger(__name__)


class VLMResponse(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class VLMBackend(Protocol):
    name: str

    def generate(
        self, prompt: str, images: list[Image.Image] | None = None, system: str | None = None,
        max_new_tokens: int | None = None,
    ) -> VLMResponse: ...

    def unload(self) -> None: ...


def fit_image(img: Image.Image, max_pixels: int) -> Image.Image:
    """Downscale (never upscale) so width*height <= max_pixels; convert to RGB."""
    img = img.convert("RGB")
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = (max_pixels / (w * h)) ** 0.5
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)


class HFVLM:
    """Qwen-VL family in-process with transformers."""

    name = "hf"

    def __init__(self, cfg: dict[str, Any] | None = None, model_id: str | None = None) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        from mmrag.common.env import seed_everything

        self.cfg = cfg or config.load("models")["vlm"]
        hf = self.cfg["hf"]
        self.model_id = model_id or hf["model_id"]
        self.gen_cfg = self.cfg["generation"]
        self.max_pixels = int(self.cfg.get("image_max_pixels", 1003520))
        seed_everything(int(self.gen_cfg.get("seed", 1234)), include_torch=True)
        dtype = getattr(torch, hf.get("compute_dtype", "bfloat16"))
        kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": "cuda:0",
            "attn_implementation": hf.get("attn_implementation", "sdpa"),
        }
        if hf.get("quantization", "nf4") == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=bool(hf.get("double_quant", True)),
                llm_int8_skip_modules=list(hf.get("skip_quant_modules", [])) or None,
            )
        t0 = time.time()
        log.info("Loading VLM %s (%s)...", self.model_id, hf.get("quantization"))
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs)
        self.model.eval()
        self.torch = torch
        log.info("VLM loaded in %.1fs", time.time() - t0)

    def generate(
        self, prompt: str, images: list[Image.Image] | None = None, system: str | None = None,
        max_new_tokens: int | None = None,
    ) -> VLMResponse:
        torch = self.torch
        content: list[dict[str, Any]] = [
            {"type": "image", "image": fit_image(im, self.max_pixels)} for im in (images or [])
        ]
        content.append({"type": "text", "text": prompt})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        n_in = int(inputs["input_ids"].shape[1])
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens or self.gen_cfg.get("max_new_tokens", 512)),
                do_sample=False, temperature=None, top_p=None, top_k=None,
            )
        new = out[0, n_in:]
        text = self.processor.decode(new, skip_special_tokens=True).strip()
        return VLMResponse(text=text, prompt_tokens=n_in, completion_tokens=int(new.shape[0]),
                           latency_s=time.time() - t0)

    def unload(self) -> None:
        import gc

        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


class OllamaVLM:
    """A vision model served by a local Ollama server."""

    name = "ollama"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        import requests

        self.cfg = cfg or config.load("models")["vlm"]
        o = self.cfg["ollama"]
        self.model = o["model"]
        self.host = o.get("host", "http://127.0.0.1:11434").rstrip("/")
        self.num_ctx = int(o.get("num_ctx", 16384))
        self.keep_alive = o.get("keep_alive", "30m")
        self.gen_cfg = self.cfg["generation"]
        self.max_pixels = int(self.cfg.get("image_max_pixels", 1003520))
        self.session = requests.Session()
        r = self.session.post(f"{self.host}/api/show", json={"model": self.model}, timeout=30)
        if r.status_code == 404:
            raise RuntimeError(f"Ollama model {self.model!r} is not pulled. Run: ollama pull {self.model}")
        r.raise_for_status()
        info = r.json()
        self.capabilities = set(info.get("capabilities", []))
        self.details = info.get("details", {})
        if "vision" not in self.capabilities:
            raise RuntimeError(f"Ollama model {self.model!r} has no vision capability")
        # Only send `think` to models that support thinking (others reject the field).
        self.think = o.get("think") if "thinking" in self.capabilities else None
        if "thinking" in self.capabilities:
            log.warning("Ollama model %s is a thinking model; sending think=%s", self.model, self.think)

    def generate(
        self, prompt: str, images: list[Image.Image] | None = None, system: str | None = None,
        max_new_tokens: int | None = None,
    ) -> VLMResponse:
        msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            enc = []
            for im in images:
                buf = io.BytesIO()
                fit_image(im, self.max_pixels).save(buf, format="PNG")
                enc.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            msg["images"] = enc
        messages = ([{"role": "system", "content": system}] if system else []) + [msg]
        payload = {
            "model": self.model, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
            "options": {
                "temperature": float(self.gen_cfg.get("temperature", 0.0)),
                "seed": int(self.gen_cfg.get("seed", 1234)),
                "num_ctx": self.num_ctx,
                "num_predict": int(max_new_tokens or self.gen_cfg.get("max_new_tokens", 512)),
            },
        }
        if self.think is not None:
            payload["think"] = bool(self.think)
        t0 = time.time()
        r = self.session.post(f"{self.host}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        data = r.json()
        return VLMResponse(
            text=data["message"]["content"].strip(),
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            latency_s=time.time() - t0,
        )

    def unload(self) -> None:
        try:
            self.session.post(f"{self.host}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30)
        except Exception:  # noqa: BLE001
            pass


def load_vlm(backend: str | None = None) -> VLMBackend:
    cfg = config.load("models")["vlm"]
    backend = backend or cfg.get("backend", "hf")
    if backend == "hf":
        return HFVLM(cfg)
    if backend == "ollama":
        return OllamaVLM(cfg)
    raise ValueError(f"unknown VLM backend {backend!r}")
