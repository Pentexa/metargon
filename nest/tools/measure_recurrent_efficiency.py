"""Measure one Lora checkpoint at a selected recurrent depth on CPU.

Run this once with ``--recurrent-steps 1`` and once with ``--recurrent-steps 2``
to compare compute cost while keeping the checkpoint weights and parameter
count fixed. No model or checkpoint is written.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import threading
import time

try:
    import psutil
except ImportError:  # optional; latency and checkpoint size still work
    psutil = None

import torch

from nest.local_brain import LocalBrain, tokenizer_from_state
from nest.storage import NestStorage


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1,
                max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--recurrent-steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args(argv)
    if args.recurrent_steps <= 0:
        parser.error("--recurrent-steps must be positive")
    if args.warmup < 0 or args.repeats <= 0 or args.max_new_tokens <= 0:
        parser.error("warmup must be nonnegative; repeats and token budget must be positive")

    checkpoint = (NestStorage().root / "lora-brain-micro.pt"
                  if args.checkpoint is None else Path(args.checkpoint))
    brain, _, payload = LocalBrain.from_checkpoint(checkpoint, device="cpu")
    brain.config = replace(brain.config,
                           recurrent_steps=args.recurrent_steps)
    tokenizer = tokenizer_from_state(payload.get("tokenizer"))
    prompt = ("system: You are Lora. Reply briefly in Turkish.\n"
              "user: Yağmur nasıl oluşur?\nassistant:")

    def generate(index: int) -> str:
        torch.manual_seed(args.seed + index)
        return brain.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=0.8,
            top_k=40,
            device="cpu",
            tokenizer=tokenizer,
        )

    process = psutil.Process() if psutil is not None else None
    rss_before = process.memory_info().rss if process is not None else None
    peak_rss = [rss_before]
    stop = threading.Event()

    def sample_memory() -> None:
        if process is None:
            return
        while not stop.is_set():
            try:
                current = process.memory_info().rss
                if peak_rss[0] is None or current > peak_rss[0]:
                    peak_rss[0] = current
            except psutil.Error:
                return
            stop.wait(0.005)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    if process is not None:
        sampler.start()
    latencies = []
    generated_chars = []
    last_output = ""
    try:
        for index in range(args.warmup):
            generate(index)
        for index in range(args.repeats):
            started = time.perf_counter()
            last_output = generate(args.warmup + index)
            latencies.append((time.perf_counter() - started) * 1000)
            generated_chars.append(max(0, len(last_output) - len(prompt)))
    finally:
        stop.set()
        if process is not None:
            sampler.join(timeout=1)
            final_rss = process.memory_info().rss
            if peak_rss[0] is None or final_rss > peak_rss[0]:
                peak_rss[0] = final_rss

    result = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "parameters": brain.parameter_count,
        "unique_layers": brain.config.layers,
        "recurrent_steps": brain.config.recurrent_steps,
        "effective_depth": brain.config.layers * brain.config.recurrent_steps,
        "device": "cpu",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "max_new_tokens": args.max_new_tokens,
        "latency_ms_median": round(statistics.median(latencies), 3),
        "latency_ms_p90": round(_percentile(latencies, 0.9), 3),
        "generated_characters_median": round(statistics.median(generated_chars), 1),
        "rss_before_mib": (round(rss_before / (1024 * 1024), 2)
                            if rss_before is not None else None),
        "rss_peak_mib": (round(peak_rss[0] / (1024 * 1024), 2)
                         if peak_rss[0] is not None else None),
        "rss_peak_delta_mib": (
            round((peak_rss[0] - rss_before) / (1024 * 1024), 2)
            if peak_rss[0] is not None and rss_before is not None else None),
        "sample": last_output[len(prompt):].strip(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
