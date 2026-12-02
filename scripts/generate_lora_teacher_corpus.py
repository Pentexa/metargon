"""Generate a small, bounded Turkish corpus for Lora's local model.

This uses the configured EVREN teacher only to prepare supervised examples;
the generated data is saved locally and the local Lora checkpoint is trained
separately. The API credential is never printed or written to the corpus.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import certifi
except ImportError:
    certifi = None
if certifi is not None:
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from academy.evren.provider import (  # noqa: E402
    EvrenProvider, ProviderConfig, QuotaGuard,
)


def _parse_examples(content: str, limit: int) -> list[dict]:
    raw = content.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.splitlines()[1:-1]).strip()
    try:
        data = json.loads(raw)
        values = data.get("examples") if isinstance(data, dict) else None
    except json.JSONDecodeError:
        values = _salvage_example_objects(raw)
    if not isinstance(values, list):
        raise ValueError("teacher response must contain an examples list")

    output: list[dict] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, dict):
            continue
        prompt, answer = value.get("prompt"), value.get("answer")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        prompt, answer = prompt.strip(), answer.strip()
        key = prompt.casefold()
        if (not 3 <= len(prompt) <= 300 or not 3 <= len(answer) <= 500
                or key in seen):
            continue
        seen.add(key)
        output.append({
            "prompt": prompt,
            "answer": answer,
            "source": "evren-teacher",
        })
        if len(output) >= limit:
            break
    if len(output) < min(16, limit):
        raise ValueError(f"teacher returned only {len(output)} valid examples")
    return output


def _salvage_example_objects(raw: str) -> list[dict]:
    """Recover complete example objects when the outer JSON is malformed."""
    key = raw.find('"examples"')
    opening = raw.find("[", key) if key >= 0 else -1
    if opening < 0:
        return []
    decoder = json.JSONDecoder()
    values = []
    cursor = opening + 1
    while cursor < len(raw):
        while cursor < len(raw) and (raw[cursor].isspace() or raw[cursor] == ","):
            cursor += 1
        if cursor >= len(raw) or raw[cursor] == "]":
            break
        if raw[cursor] != "{":
            next_object = raw.find("{", cursor + 1)
            if next_object < 0:
                break
            cursor = next_object
        try:
            value, end = decoder.raw_decode(raw, cursor)
        except json.JSONDecodeError:
            next_object = raw.find("{", cursor + 1)
            if next_object < 0:
                break
            cursor = next_object
            continue
        if isinstance(value, dict):
            values.append(value)
        cursor = end
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="glm-5.3")
    parser.add_argument("--examples", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=2200)
    args = parser.parse_args(argv)
    if not 16 <= args.examples <= 32:
        parser.error("--examples must be between 16 and 32")
    if not 512 <= args.max_tokens <= 3000:
        parser.error("--max-tokens must be between 512 and 3000")

    provider = EvrenProvider(
        ProviderConfig(timeout=90, max_retries=1, max_tokens=args.max_tokens),
        QuotaGuard(max_calls=1, max_total_tokens=4500,
                   run_id="lora-bootstrap-v1"),
        seed=11,
    )
    request = (
        f"Create exactly {args.examples} short supervised Turkish chat examples "
        "for training a tiny model from scratch. Return only JSON with this "
        "schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\"}]}. "
        "Use natural, varied Turkish phrasing and concise, kind answers. Include "
        "ordinary greetings, thanks, asking for clarification, requests to "
        "explain or repeat, admitting uncertainty, and a few common everyday "
        "questions. Include a small number of accurate identity examples: the "
        "assistant is called METARGON Lora and its user teaches it. Do not claim "
        "human-level intelligence, perfect memory, or capabilities it does not "
        "have. Do not mention any external model or API. Do not invent current "
        "events, personal details, or project performance numbers. Each prompt "
        "and answer should be one or two short sentences. Avoid duplicate prompts."
    )
    response = provider.chat(
        [
            {"role": "system", "content": (
                "Create concise, factual Turkish supervised-learning examples. "
                "Output valid JSON only.")},
            {"role": "user", "content": request},
        ],
        model=args.model,
        temperature=0.2,
        max_tokens=args.max_tokens,
    )
    examples = _parse_examples(response.content, args.examples)

    from nest.storage import NestStorage

    root = NestStorage().root
    root.mkdir(parents=True, exist_ok=True)
    training, validation = examples[:-4], examples[-4:]
    (root / "lora_teacher_corpus_v1.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in training),
        encoding="utf-8",
    )
    (root / "lora_teacher_validation_v1.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in validation),
        encoding="utf-8",
    )
    metadata = {
        "teacher": args.model,
        "examples": len(examples),
        "training_examples": len(training),
        "validation_examples": len(validation),
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "total_tokens": response.total_tokens,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (root / "lora_teacher_corpus_v1.meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps({
        "saved": len(examples),
        "training": len(training),
        "validation": len(validation),
        "tokens": {
            "prompt": response.prompt_tokens,
            "completion": response.completion_tokens,
            "total": response.total_tokens,
        },
        "corpus": str(root / "lora_teacher_corpus_v1.jsonl"),
        "validation": str(root / "lora_teacher_validation_v1.jsonl"),
        "sample": examples[0],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
