"""Grow and train the conversation layers of an existing METARGON checkpoint."""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import torch

from nest.local_brain import (
    LocalBrain,
    configure_cpu_threads,
    save_checkpoint,
    tokenizer_from_state,
    train_on_examples,
)
from nest.train_local_brain import read_training_examples


def grow_dialogue(brain: LocalBrain, layers: int) -> LocalBrain:
    """Add initially inactive residual blocks above the shared model."""
    if layers <= 0:
        raise ValueError("the number of added layers must be positive")
    previous_layers = brain.config.dialogue_layers
    config = replace(brain.config, dialogue_layers=previous_layers + layers)
    parameter = next(brain.parameters())
    grown = LocalBrain(config).to(device=parameter.device, dtype=parameter.dtype)
    missing, unexpected = grown.load_state_dict(brain.state_dict(), strict=False)
    if unexpected or any(not name.startswith("dialogue_blocks.") for name in missing):
        raise RuntimeError("the expanded model did not preserve the original weights")

    with torch.no_grad():
        for index in range(previous_layers, config.dialogue_layers):
            block = grown.dialogue_blocks[index]
            block.load_state_dict(brain.blocks[index % len(brain.blocks)].state_dict())
            for projection in (block.attention.out_proj, block.feed_forward[2]):
                projection.weight.zero_()
                projection.bias.zero_()
    return grown.eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.00045)
    parser.add_argument("--threads", default="2")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must be a new checkpoint")
    if not args.data.is_file():
        parser.error("--data must be a dialogue JSONL file")

    configure_cpu_threads(args.threads)
    torch.manual_seed(args.seed)
    source_digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    data_digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    source, device, payload = LocalBrain.from_checkpoint(args.input)
    tokenizer = tokenizer_from_state(payload.get("tokenizer"))
    examples = read_training_examples(args.data)
    brain = grow_dialogue(source, args.layers)
    for parameter in brain.parameters():
        parameter.requires_grad_(False)
    for parameter in brain.dialogue_blocks.parameters():
        parameter.requires_grad_(True)
    print(f"{source.parameter_count:,} -> {brain.parameter_count:,} parameters; "
          f"{len(examples)} dialogue examples; {device}", flush=True)

    _, loss = train_on_examples(
        brain, examples, tokenizer, args.steps, args.batch_size, args.learning_rate,
        device, log_every=50, lr_schedule="cosine", warmup_steps=min(20, args.steps // 10),
    )
    training = dict(payload.get("training") or {})
    training["natural_dialogue"] = {
        "layers": brain.config.dialogue_layers,
        "steps": args.steps,
        "examples": len(examples),
        "final_loss": loss,
        "source_sha256": source_digest,
        "data_sha256": data_digest,
        "seed": args.seed,
    }
    save_checkpoint(args.output, brain, tokenizer=tokenizer, training=training)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
