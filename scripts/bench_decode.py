"""Why is in-process HF decoding slow on this machine? (evidence for DECISIONS D-010)

  python -m scripts.bench_decode           # launch latency, TFLOPS, tiny-model decode
  python -m scripts.bench_decode --vlm     # also Qwen3-VL-8B NF4 decode (slow to load)

Writes results/bench_decode.json.
"""

from __future__ import annotations

import argparse
import json
import time

from mmrag.common.env import repo_root, setup

setup()

import torch  # noqa: E402


def launch_latency_us(n: int = 2000) -> float:
    x = torch.randn(64, 64, device="cuda")
    for _ in range(100):
        x = x + 1
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        x = x + 1
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e6


def matmul_tflops() -> float:
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        a @ a
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    return 20 * 2 * 8192**3 / (time.perf_counter() - t) / 1e12


def decode_tok_s(model, ids, n: int = 200) -> float:
    model.generate(**ids, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = model.generate(**ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
    torch.cuda.synchronize()
    return (out.shape[1] - ids["input_ids"].shape[1]) / (time.perf_counter() - t)


def tiny(quant: bool) -> float:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(mid)
    kw: dict = {"device_map": "cuda:0", "dtype": torch.bfloat16}
    if quant:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    m = AutoModelForCausalLM.from_pretrained(mid, **kw)
    ids = tok.apply_chat_template([{"role": "user", "content": "Write 300 words about aircraft brakes."}],
                                  add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
    r = decode_tok_s(m, ids)
    del m
    torch.cuda.empty_cache()
    return r


def vlm_nf4() -> float:
    from mmrag.generation.vlm import HFVLM

    v = HFVLM()
    ids = v.processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "Write 300 words about aircraft brakes."}]}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
    r = decode_tok_s(v.model, ids)
    v.unload()
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true")
    args = ap.parse_args()
    res = {
        "kernel_launch_us": round(launch_latency_us(), 1),
        "bf16_matmul_tflops": round(matmul_tflops(), 1),
        "qwen2.5_0.5b_bf16_tok_s": round(tiny(False), 1),
        "qwen2.5_0.5b_nf4_tok_s": round(tiny(True), 1),
    }
    if args.vlm:
        res["qwen3_vl_8b_nf4_tok_s"] = round(vlm_nf4(), 1)
    for k, v in res.items():
        print(f"{k}: {v}")
    out = repo_root() / "results" / "bench_decode.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
