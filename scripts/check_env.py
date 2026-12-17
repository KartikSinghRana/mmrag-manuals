"""Phase 0 environment check: GPU, 4-bit loading, VLM throughput, VRAM budget, disk.

  python -m scripts.check_env                  # everything
  python -m scripts.check_env --skip-vlm       # quick: GPU + bnb + tiny 4-bit model
  python -m scripts.check_env --backend ollama # test the Ollama VLM path instead

Writes the measured numbers to results/env_check.json (used by DECISIONS.md and
the runtime estimates). Exit code 0 only if every check that ran passed.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from datetime import datetime
from typing import Any, Callable

from mmrag.common.env import repo_root, setup

setup()

RESULTS: dict[str, Any] = {"time": datetime.now().isoformat(timespec="seconds"), "checks": {}}


def check(name: str) -> Callable[[Callable[[], dict[str, Any]]], Callable[[], bool]]:
    def deco(fn: Callable[[], dict[str, Any]]) -> Callable[[], bool]:
        def run() -> bool:
            print(f"\n=== {name} ===", flush=True)
            t0 = time.time()
            try:
                info = fn() or {}
                info["ok"] = bool(info.get("ok", True))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            info["seconds"] = round(time.time() - t0, 1)
            RESULTS["checks"][name] = info
            for k, v in info.items():
                print(f"  {k}: {v}")
            print(f"  -> {'PASS' if info['ok'] else 'FAIL'}", flush=True)
            return info["ok"]

        return run

    return deco


def gb(n: float) -> float:
    return round(n / 1024**3, 2)


@check("torch_cuda")
def torch_cuda() -> dict[str, Any]:
    import torch

    free, total = torch.cuda.mem_get_info()
    arch = torch.cuda.get_arch_list()
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    return {
        "ok": torch.cuda.is_available() and "sm_120" in arch and "5080" in name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": name,
        "capability": f"{cap[0]}.{cap[1]}",
        "arch_list": arch,
        "vram_total_gb": gb(total),
        "vram_free_gb_at_start": gb(free),
        "sdpa_available": hasattr(torch.nn.functional, "scaled_dot_product_attention"),
    }


@check("gpu_matmul")
def gpu_matmul() -> dict[str, Any]:
    import torch

    torch.manual_seed(0)
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):  # warm-up (cuBLAS init and heuristics)
        a @ b
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
    dt = time.time() - t0
    tflops = 20 * 2 * 4096**3 / dt / 1e12
    small_a, small_b = a[:64, :64].float(), b[:64, :64].float()
    err = (small_a @ small_b - (small_a.cpu() @ small_b.cpu()).cuda()).abs().max().item()
    return {"ok": bool(torch.isfinite(c).all()) and err < 1e-2, "bf16_tflops": round(tflops, 1),
            "max_abs_err_vs_cpu_fp32": err}


@check("bnb_linear4bit")
def bnb_linear4bit() -> dict[str, Any]:
    import bitsandbytes as bnb
    import torch

    torch.manual_seed(0)
    ref = torch.nn.Linear(512, 512, bias=False).to(torch.bfloat16)
    q = bnb.nn.Linear4bit(512, 512, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
    q.weight = bnb.nn.Params4bit(ref.weight.data.clone(), requires_grad=False, quant_type="nf4")
    q = q.cuda()
    ref = ref.cuda()
    x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    y, y_ref = q(x), ref(x)
    rel = ((y - y_ref).norm() / y_ref.norm()).item()
    return {"ok": bool(torch.isfinite(y).all()) and rel < 0.2, "bitsandbytes": bnb.__version__,
            "relative_error_vs_bf16": round(rel, 4)}


@check("tiny_4bit_model")
def tiny_4bit_model() -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(
        mid, device_map="cuda:0", dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16),
    )
    msgs = [{"role": "user", "content": "What is 12 + 30? Answer with the number only."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**ids, max_new_tokens=8, do_sample=False, temperature=None, top_p=None, top_k=None)
    text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    footprint = model.get_memory_footprint()
    del model
    torch.cuda.empty_cache()
    return {"ok": "42" in text, "model": mid, "answer": text, "footprint_gb": gb(footprint)}


def _test_image():
    """A synthetic labelled diagram: a red circle, a blue box and a text label."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 400), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((60, 100, 260, 300), fill=(220, 30, 30), outline="black", width=4)
    d.rectangle((380, 120, 580, 280), fill=(30, 60, 220), outline="black", width=4)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    d.text((150, 330), "BRAKE CALIPER", fill="black", font=font)
    d.line((260, 200, 380, 200), fill="black", width=5)
    return img


_VLM: Any = None


def _smi_used_gb() -> float | None:
    """Card-wide used VRAM from nvidia-smi (sees other processes, e.g. Ollama)."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        return round(float(out.strip().splitlines()[0]) / 1024, 2)
    except Exception:  # noqa: BLE001
        return None


def vlm_check(backend: str) -> Callable[[], bool]:
    @check(f"vlm_{backend}")
    def run() -> dict[str, Any]:
        global _VLM
        import torch

        from mmrag.common import config
        from mmrag.generation.vlm import load_vlm

        torch.cuda.reset_peak_memory_stats()
        free_before, _ = torch.cuda.mem_get_info()
        smi_before = _smi_used_gb()
        t0 = time.time()
        vlm = load_vlm(backend)
        load_s = time.time() - t0
        img_q = ("Look at the image. What text label is written in it, and what colour is the circle? "
                 "Answer in one short sentence.")
        r1 = vlm.generate(img_q, images=[_test_image()], max_new_tokens=48)
        r2 = vlm.generate(
            "Explain in about 200 words how a hydraulic disc brake on a light aircraft works.",
            max_new_tokens=256,
        )
        tok_s = r2.completion_tokens / max(r2.latency_s, 1e-6)
        info: dict[str, Any] = {
            "model": getattr(vlm, "model_id", getattr(vlm, "model", "?")),
            "load_seconds": round(load_s, 1),
            "image_answer": r1.text,
            "image_prompt_tokens": r1.prompt_tokens,
            "image_latency_s": round(r1.latency_s, 2),
            "decode_tokens": r2.completion_tokens,
            "decode_seconds": round(r2.latency_s, 2),
            "decode_tok_per_s": round(tok_s, 1),
        }
        label_ok = "caliper" in r1.text.lower() and "red" in r1.text.lower()
        if backend == "hf":
            peak = torch.cuda.max_memory_allocated()
            free_after, _ = torch.cuda.mem_get_info()
            budget = float(config.get("models", "vram_budget_gb.vlm", 11.0))
            info.update({
                "peak_allocated_gb": gb(peak),
                "vram_used_by_process_gb": gb(free_before - free_after),
                "budget_gb": budget,
                "within_budget": gb(peak) <= budget,
            })
            info["ok"] = label_ok and gb(peak) <= budget
        else:
            used = _smi_used_gb()
            budget = float(config.get("models", "vram_budget_gb.vlm", 11.0))
            vlm_gb = round(used - smi_before, 2) if used is not None and smi_before is not None else None
            info.update({"card_used_gb_after_load": used, "vram_used_by_vlm_gb": vlm_gb, "budget_gb": budget,
                         "within_budget": vlm_gb is not None and vlm_gb <= budget})
            info["ok"] = label_ok and vlm_gb is not None and vlm_gb <= budget
        info["image_answer_correct"] = label_ok
        info["gate_decode_ok"] = tok_s >= 15.0
        _VLM = vlm
        return info

    return run


@check("all_models_together")
def all_models_together() -> dict[str, Any]:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from transformers import AutoModel, AutoProcessor

    from mmrag.common import config

    m = config.load("models")
    emb = SentenceTransformer(m["text_embedder"]["model_id"], device="cuda",
                              model_kwargs={"dtype": torch.float16})
    v = emb.encode(["torque the caliper bolts to 90 inch-pounds"], normalize_embeddings=True)
    rer = CrossEncoder(m["reranker"]["model_id"], device="cuda", model_kwargs={"dtype": torch.float16})
    s = rer.predict([("brake caliper torque", "Torque the caliper bolts to 90 in-lb."),
                     ("brake caliper torque", "The fuel tank is vented to the atmosphere.")])
    sig_id = m["image_embedder"]["model_id"]
    sig = AutoModel.from_pretrained(sig_id, dtype=torch.float16).to("cuda").eval()
    sproc = AutoProcessor.from_pretrained(sig_id)
    with torch.inference_mode():
        px = sproc(images=[_test_image()], return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
        iv = sig.get_image_features(pixel_values=px)
        iv = getattr(iv, "pooler_output", iv)  # transformers 5 returns a ModelOutput
    free, total = torch.cuda.mem_get_info()
    used_by_all = total - free
    out: dict[str, Any] = {
        "vlm_loaded_too": _VLM is not None,
        "text_dim": int(v.shape[1]),
        "rerank_scores": [round(float(x), 3) for x in s],
        "image_dim": int(iv.shape[-1]),
        "peak_allocated_gb": gb(torch.cuda.max_memory_allocated()),
        "card_used_gb_incl_other_apps": gb(used_by_all),
        "card_free_gb": gb(free),
    }
    out["ok"] = s[0] > s[1] and free > 0.5 * 1024**3
    return out


@check("disk")
def disk() -> dict[str, Any]:
    from scripts.check_disk import c_free, report

    warns = report(verbose=False)
    return {"ok": not warns, "c_free_gb": gb(c_free()), "warnings": warns}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--backend", default=None, help="hf | ollama (default: configs/models.yaml)")
    args = ap.parse_args()
    from mmrag.common import config

    backend = args.backend or config.get("models", "vlm.backend", "hf")
    steps = [torch_cuda, gpu_matmul, bnb_linear4bit, tiny_4bit_model]
    if not args.skip_vlm:
        steps += [vlm_check(backend), all_models_together]
    steps.append(disk)
    ok = all([step() for step in steps])
    RESULTS["all_ok"] = ok
    out = repo_root() / "results" / "env_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
