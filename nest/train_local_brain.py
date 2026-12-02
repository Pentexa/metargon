#!/usr/bin/env python3
"""Train Lora's small local language model from user-provided text.

Example:
    python -m nest.train_local_brain --data training_text

The trainer reads local .txt, .md, and .jsonl files. It does not download a
model or send the corpus anywhere.
"""
from __future__ import annotations

import argparse
import atexit
from collections import deque
from dataclasses import replace
import heapq
from itertools import islice
import json
import os
import random
import tempfile
from array import array
from pathlib import Path
from typing import Iterable, Iterator

try:
    import torch
except ImportError as exc:  # pragma: no cover - depends on optional install
    raise SystemExit(
        "Local training needs PyTorch. Install it with: "
        "python -m pip install -r nest/requirements-local-brain.txt"
    ) from exc

from .local_brain import (
    BASE_VOCAB_SIZE, BOS_ID, EOS_ID, BPEByteTokenizer, BrainConfig, LocalBrain,
    _AnswerWindow, _answer_losses, _build_adamw,
    CORPUS_REPLAY_MAX_TOKENS, CORPUS_REPLAY_MAX_WINDOWS,
    configure_cpu_threads, expand_token_vocabulary, format_answer_prompt,
    load_optimizer_state,
    read_example_context, read_example_history, read_rejected_context, save_checkpoint,
    tokenizer_from_state,
    train_on_examples, train_on_tokens,
)
from .brain_learning import BrainLessons
from .resource_profile import GIB, available_memory_bytes, training_profile
from .replay_policy import replay_priority

TOKENIZER_QA_BUDGET_BYTES = 50_000
PERSONAL_NOTES_FILE_NAME = "lora_memory_facts.jsonl"


def _record_text(record: object) -> str:
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        return ""
    if record.get("status", "active") == "superseded":
        return ""
    if isinstance(record.get("text"), str):
        return record["text"]
    for prompt_key, answer_key in (("prompt", "answer"), ("user", "assistant")):
        prompt, answer = record.get(prompt_key), record.get(answer_key)
        if isinstance(prompt, str) and isinstance(answer, str):
            grounding = read_example_context(record)
            history = read_example_history(record)
            return (f"{format_answer_prompt(prompt, grounding, history=history)} {answer}"
                    if grounding is not None and history is not None else "")
    messages = record.get("messages")
    if isinstance(messages, list):
        lines = []
        for message in messages:
            if isinstance(message, dict):
                role = message.get("role", "öğretmen")
                content = message.get("content", "")
                if isinstance(content, str) and content.strip():
                    lines.append(f"{role}: {content.strip()}")
        return "\n".join(lines)
    return ""


def _record_examples(record: object) -> list[dict]:
    if not isinstance(record, dict) or record.get("status", "active") == "superseded":
        return []

    def make_example(prompt: object, answer: object,
                     metadata: dict | None = None) -> dict | None:
        if not isinstance(prompt, str) or not isinstance(answer, str):
            return None
        prompt, answer = prompt.strip(), answer.strip()
        if not (2 <= len(prompt) <= 4000 and 1 <= len(answer) <= 4000):
            return None
        example = {"prompt": prompt, "answer": answer}
        if isinstance(metadata, dict):
            grounding = read_example_context(metadata)
            history = read_example_history(metadata)
            if grounding is None or history is None:
                return None
            if history:
                example["history"] = history
            if grounding:
                example["context"] = grounding
                rejected_context = read_rejected_context(metadata, grounding)
                if rejected_context:
                    example["rejected_context"] = rejected_context
            alternatives = BrainLessons.question_forms(
                {"prompt": prompt, "alternatives": metadata.get("alternatives")})[1:]
            if alternatives:
                example["alternatives"] = list(alternatives)
            source = metadata.get("source")
            if isinstance(source, str):
                example["source"] = source
            try:
                confirmation_count = max(
                    0, int(metadata.get("confirmation_count", 0)))
            except (TypeError, ValueError):
                confirmation_count = 0
            if confirmation_count:
                example["confirmation_count"] = confirmation_count
            if metadata.get("correction") is True:
                example["correction"] = True
            rejected_answers = metadata.get("rejected_answers")
            if isinstance(rejected_answers, list):
                rejected = [item.strip() for item in rejected_answers[:2]
                            if (isinstance(item, str)
                                and 2 <= len(item.strip()) <= 4000)]
                if rejected:
                    example["rejected_answers"] = rejected[:2]
        return example

    if isinstance(record.get("prompt"), str) and isinstance(record.get("answer"), str):
        example = make_example(record["prompt"], record["answer"], record)
        return [example] if example else []
    if isinstance(record.get("user"), str) and isinstance(record.get("assistant"), str):
        example = make_example(record["user"], record["assistant"], record)
        return [example] if example else []
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    examples = []
    pending_user = None
    history = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if message.get("role") == "user":
            pending_user = content.strip()
        elif message.get("role") == "assistant" and pending_user is not None:
            example = make_example(pending_user, content, {"history": history[-4:]})
            if example:
                examples.append(example)
            history.extend((("user", pending_user), ("assistant", content.strip())))
            pending_user = None
    return examples


def _iter_personal_note_examples(path: Path) -> Iterator[dict]:
    """Turn saved personal notes into compact answer-focused lessons."""
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8-sig") as source_file:
        for line_number, line in enumerate(source_file, 1):
            if not line.strip():
                continue
            try:
                note = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSONL at {path}:{line_number}") from exc
            if (not isinstance(note, dict)
                    or note.get("status", "active") == "superseded"):
                continue
            topic = note.get("topic")
            text = note.get("text")
            if not isinstance(text, str) or len(text.strip()) < 2:
                continue
            text = text.strip()
            topic = topic.strip() if isinstance(topic, str) else ""
            is_english = note.get("language") == "en"
            if topic and is_english:
                prompt = f"What did I teach you about {topic}?"
                answer = f"According to your unverified note: {text}"
            elif topic:
                prompt = f"Bu derste {topic} hakkında sana ne öğrettim?"
                answer = f"Senden öğrendiğim, henüz doğrulanmamış nota göre: {text}"
            elif is_english:
                prompt = "What general fact did I teach you?"
                answer = f"According to your unverified note: {text}"
            else:
                prompt = "Genel belleğimdeki senden öğrendiğim not ne?"
                answer = f"Senden öğrendiğim, henüz doğrulanmamış genel nota göre: {text}"
            example = {"prompt": prompt, "answer": answer,
                       "source": "human-note"}
            rejected_texts = note.get("rejected_texts")
            if isinstance(rejected_texts, list):
                rejected_answers = [
                    ("According to your unverified note: "
                     if note.get("language") == "en" else
                     "Senden öğrendiğim, henüz doğrulanmamış nota göre: ")
                    + item.strip()
                    for item in rejected_texts[:2]
                    if (isinstance(item, str)
                        and 2 <= len(item.strip()) <= 1024)
                ]
                if rejected_answers:
                    example["rejected_answers"] = rejected_answers
            yield example


def _corpus_paths(source: Path) -> Iterator[Path]:
    for path in sorted(source.rglob("*") if source.is_dir() else [source]):
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".jsonl"}:
            yield path


def read_corpus(source: Path) -> Iterator[str]:
    found = False
    for path in _corpus_paths(source):
        if path.suffix.lower() != ".jsonl":
            with path.open("r", encoding="utf-8-sig") as source_file:
                while True:
                    chunk = source_file.read(64 * 1024)
                    if not chunk:
                        break
                    if chunk.strip():
                        found = True
                        yield chunk
            continue
        with path.open("r", encoding="utf-8-sig") as source_file:
            for line_number, line in enumerate(source_file, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
                text = _record_text(item).strip()
                if text:
                    found = True
                    yield text
    if not found:
        raise ValueError("no training text found; provide .txt, .md, or .jsonl files")


def _jsonl_paths(source: Path) -> list[Path]:
    return [path for path in _corpus_paths(source) if path.suffix.lower() == ".jsonl"]


def _iter_training_examples(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as source_file:
            for line_number, line in enumerate(source_file, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
                yield from _record_examples(item)


def read_training_examples(source: Path) -> list[dict]:
    """Compatibility helper for callers that explicitly need all examples."""
    return list(_iter_training_examples(_jsonl_paths(source)))


def _deduplicate_examples(examples: list[dict]) -> list[dict]:
    """Merge overlapping examples without discarding teacher feedback."""
    unique = {}
    for example in examples:
        prompt = BrainLessons._key(example["prompt"])
        answer = " ".join(example["answer"].split()).casefold()
        key = (example.get("context", ""), read_example_history(example), prompt, answer)
        previous = unique.get(key)
        if previous is None:
            unique[key] = dict(example)
            continue

        merged = dict(example)
        merged["alternatives"] = [
            *BrainLessons.question_forms(previous)[1:],
            *BrainLessons.question_forms(example)[1:],
        ]
        alternatives = BrainLessons.question_forms(merged)[1:]
        if alternatives:
            merged["alternatives"] = list(alternatives)
        else:
            merged.pop("alternatives")
        if (previous.get("source") == "human-confirmed"
                or example.get("source") == "human-confirmed"):
            merged["source"] = "human-confirmed"
        counts = []
        for item in (previous, example):
            try:
                counts.append(max(0, int(item.get("confirmation_count", 0))))
            except (TypeError, ValueError):
                counts.append(0)
        confirmation_count = max(counts)
        if confirmation_count:
            merged["confirmation_count"] = confirmation_count
        elif "confirmation_count" in merged:
            merged.pop("confirmation_count")
        if (previous.get("correction") is True
                or example.get("correction") is True):
            merged["correction"] = True
        else:
            merged.pop("correction", None)
        if "rejected_context" in previous:
            merged.setdefault("rejected_context", previous["rejected_context"])
        rejected_answers = []
        for item in (previous, example):
            values = item.get("rejected_answers")
            if not isinstance(values, list):
                continue
            for rejected in values:
                if (isinstance(rejected, str) and len(rejected.strip()) >= 2
                        and all(" ".join(rejected.split()).casefold()
                                != " ".join(saved.split()).casefold()
                                for saved in rejected_answers)):
                    rejected_answers.append(rejected.strip())
        if rejected_answers:
            merged["rejected_answers"] = rejected_answers[:2]
        else:
            merged.pop("rejected_answers", None)
        unique[key] = merged
    return list(unique.values())


def _bounded_examples(examples: Iterable[dict], limit: int = 256) -> tuple[list[dict], int]:
    """Keep recent examples, uniform older replay, and a bounded priority set."""
    limit = max(1, int(limit))
    recent_count = max(1, limit // 2)
    older_limit = limit - recent_count
    priority_limit = older_limit // 4
    recent = deque(maxlen=recent_count)
    older = []
    priority_heap = []
    older_seen = 0
    total = 0
    for example in examples:
        total += 1
        if len(recent) == recent_count:
            previous = recent.popleft()
            older_index = older_seen
            older_seen += 1
            if len(older) < older_limit:
                older.append((older_index, previous))
            elif older_limit:
                slot = random.randrange(older_seen)
                if slot < older_limit:
                    older[slot] = (older_index, previous)
            priority = replay_priority(previous)
            if priority and priority_limit:
                candidate = (priority, older_index, previous)
                if len(priority_heap) < priority_limit:
                    heapq.heappush(priority_heap, candidate)
                elif candidate[:2] > priority_heap[0][:2]:
                    heapq.heapreplace(priority_heap, candidate)
        recent.append(example)
    priority_examples = sorted(
        ((index, example) for _, index, example in priority_heap),
        key=lambda item: item[0],
    )
    priority_indices = {index for index, _ in priority_examples}
    selected_older = list(priority_examples)
    for index, example in older:
        if index in priority_indices:
            continue
        selected_older.append((index, example))
        if len(selected_older) >= older_limit:
            break
    selected_older.sort(key=lambda item: item[0])
    return [example for _, example in selected_older] + list(recent), total


def _tokenizer_documents(corpus_documents: Iterable[str], examples: list[dict],
                         qa_budget_bytes: int = TOKENIZER_QA_BUDGET_BYTES):
    """Reserve part of tokenizer training for recent teacher examples."""
    remaining = max(0, int(qa_budget_bytes))
    for example in reversed(examples):
        if remaining <= 0:
            break
        prompt = format_answer_prompt(example["prompt"], example.get("context", ""),
                                      history=example.get("history", ()))
        text = f"{prompt} {example['answer']}"
        encoded = text.encode("utf-8")
        if len(encoded) > remaining:
            encoded = encoded[:remaining]
            text = encoded.decode("utf-8", errors="ignore")
        if text:
            yield text
            remaining -= len(text.encode("utf-8"))
    yield from corpus_documents


def _write_token_stream(documents: Iterable[str], tokenizer) -> tuple[Path, int, int]:
    """Encode documents to a compact temporary stream for mmap-backed batches."""
    if array("q").itemsize != 8:
        raise RuntimeError("local training requires a 64-bit token buffer")
    token_file = tempfile.NamedTemporaryFile(
        prefix="lora-tokens-", suffix=".bin", delete=False)
    token_path = Path(token_file.name)
    token_buffer = array("q")
    token_count = 0
    corpus_byte_count = 0
    document_count = 0
    try:
        for document in documents:
            corpus_byte_count += len(document.encode("utf-8"))
            encoded = tokenizer.encode(
                document, add_bos=False, add_eos=False)
            token_buffer.append(BOS_ID)
            token_buffer.extend(encoded)
            token_buffer.append(EOS_ID)
            token_count += len(encoded) + 2
            document_count += 1
            if len(token_buffer) >= 262_144:
                token_file.write(token_buffer.tobytes())
                token_buffer = array("q")
        if not document_count:
            raise ValueError("no training text found; provide .txt, .md, or .jsonl files")
        if token_buffer:
            token_file.write(token_buffer.tobytes())
        token_file.flush()
        token_file.close()
        return token_path, token_count, corpus_byte_count
    except BaseException:
        token_file.close()
        token_path.unlink(missing_ok=True)
        raise


@torch.inference_mode()
def _evaluate_corpus(brain, tokenizer, source: Path, device, batch_size: int) -> dict:
    """Score each validation byte once, with context from its own document."""
    document_count = byte_count = 0
    context = brain.config.context
    stride = max(1, context // 2)

    def windows():
        nonlocal document_count, byte_count
        for document in read_corpus(source):
            document_count += 1
            byte_count += len(document.encode("utf-8"))
            tokens = tokenizer.encode(document, add_bos=True, add_eos=False)
            for target in range(1, len(tokens), stride):
                end = min(target + stride, len(tokens))
                start = max(0, end - context - 1)
                yield _AnswerWindow(tokens[start:end], target - start)

    was_training = brain.training
    brain.eval()
    total_loss = 0.0
    batches = windows()
    try:
        while batch := list(islice(batches, batch_size)):
            losses, _ = _answer_losses(brain, batch, device)
            total_loss += losses.sum().item()
    finally:
        brain.train(was_training)
    return {"documents": document_count, "bytes": byte_count,
            "nats_per_byte": total_loss / byte_count}


def sample_corpus_replay(source: Path, tokenizer, context: int, seed: int) -> torch.Tensor:
    """Choose short spans from the explicit training corpus in bounded memory."""
    def spans():
        for document in read_corpus(source):
            for line in document.splitlines():
                text = line.strip()
                for start in range(0, len(text), 1024):
                    yield text[start:start + 1024]

    population = sum(1 for _ in spans())
    rng = random.Random(seed)
    indices = rng.sample(range(population), min(population, CORPUS_REPLAY_MAX_WINDOWS))
    slots = {index: slot for slot, index in enumerate(indices)}
    token_limit = min(context + 1, CORPUS_REPLAY_MAX_TOKENS)
    buffer = torch.full((len(indices), token_limit), -1, dtype=torch.int32)
    for index, text in enumerate(spans()):
        slot = slots.pop(index, None)
        if slot is not None:
            ids = tokenizer.encode(text)[:token_limit]
            buffer[slot, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
            if not slots:
                break
    if slots:
        raise ValueError("training corpus changed while sampling replay windows")
    return buffer


def _default_nest_root() -> Path:
    from .storage import NestStorage

    return NestStorage().root


def _output_conflicts_with_inputs(output: Path, data: Path,
                                  lessons: Path, notes: Path) -> bool:
    output_path = output.resolve()
    data_path = data.resolve()
    if data_path.is_file() and output_path == data_path:
        return True
    if data_path.is_dir():
        try:
            output_path.relative_to(data_path)
            inside_data = True
        except ValueError:
            inside_data = False
        if inside_data and output_path.suffix.lower() in {".txt", ".md", ".jsonl"}:
            return True
    return output_path in {lessons.resolve(), notes.resolve()}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train Lora's local byte-pair Transformer")
    parser.add_argument("--data", required=True, type=Path,
                        help="local text file or directory of .txt/.md/.jsonl files")
    parser.add_argument("--validation-data", type=Path,
                        help="score separate local text before and after training in nats per UTF-8 byte")
    parser.add_argument("--retain-corpus-replay", action=argparse.BooleanOptionalAction, default=None,
                        help="store short samples of --data for faster online teaching with corpus replay")
    parser.add_argument("--output", type=Path, default=None,
                        help="checkpoint path (defaults to the profile path or configured local brain path)")
    training_mode = parser.add_mutually_exclusive_group()
    training_mode.add_argument("--resume", action="store_true",
                               help="continue training from the output checkpoint")
    training_mode.add_argument("--overwrite", action="store_true",
                               help="start fresh and replace an existing checkpoint after training")
    parser.add_argument("--lessons", type=Path, default=None,
                        help="also replay saved human lessons from this JSONL file")
    parser.add_argument("--no-lessons", action="store_true",
                        help="do not include the saved human lessons file")
    parser.add_argument("--notes", type=Path, default=None,
                        help="also learn from saved topic notes in this JSONL file")
    parser.add_argument("--no-notes", action="store_true",
                        help="do not include the saved personal notes file")
    parser.add_argument("--profile", choices=("auto", "standard", "micro"),
                        default="auto",
                        help=("resource defaults for a new checkpoint; auto selects "
                              "micro below 4 GiB available RAM or when unknown"))
    parser.add_argument(
        "--rebuild-tokenizer", action="store_true",
        help="expand a byte-only checkpoint with BPE tokens while preserving its learned weights")
    parser.add_argument("--qa-example-limit", type=int, default=256,
                        help="maximum structured Q/A examples kept for training (default: 256)")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--qa-steps", type=int, default=None,
                        help="override number of Q/A fine-tuning steps (default: 25%% of --steps when Q/A exist)")
    parser.add_argument("--checkpoint-every", type=int, default=250,
                        help="atomically save every N optimizer steps; 0 disables periodic saves")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--qa-lr", type=float, default=None,
                        help="optional separate learning rate for Q/A fine-tuning")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--mix-corpus-during-qa", action="store_true",
                        help="rehearse corpus windows during Q/A fine-tuning to prevent forgetting")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument(
        "--recurrent-steps", type=int, default=None,
        help="reuse the same learned blocks for extra depth without adding weights")
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="target vocabulary for a new model or rebuilt tokenizer")
    parser.add_argument("--tokenizer-bytes", type=int, default=100_000,
                        help="maximum UTF-8 bytes used to train BPE merges")
    parser.add_argument("--tokenizer-qa-bytes", type=int, default=TOKENIZER_QA_BUDGET_BYTES,
                        help="UTF-8 byte budget reserved for Q/A examples in BPE training")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compact-dialogue", action="store_true",
                        help="use the trained role markers directly during local chat")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args(argv)
    profile_was_auto = args.profile == "auto"
    if profile_was_auto:
        available_memory = available_memory_bytes()
        args.profile = training_profile(available_memory)
        memory_text = ("available RAM unknown" if available_memory is None else
                       f"{available_memory / GIB:.1f} GiB RAM available")
        print(f"resource profile for a new checkpoint: auto -> {args.profile} "
              f"({memory_text})")
    profiles = {
        "standard": {
            "batch_size": 16, "sequence_length": 128, "width": 128,
            "layers": 4, "heads": 4, "context": 256, "vocab_size": 512,
        },
        "micro": {
            "batch_size": 4, "sequence_length": 64, "width": 64,
            "layers": 2, "heads": 2, "context": 128, "vocab_size": 512,
        },
    }
    for option, default in profiles[args.profile].items():
        if getattr(args, option) is None:
            setattr(args, option, default)
    nest_root = _default_nest_root()
    configured_brain_path = os.environ.get("METARGON_LOCAL_BRAIN_PATH")
    profile_path = nest_root / ("lora-brain-micro.pt"
                                if args.profile == "micro" else "lora-brain.pt")
    if args.output is None:
        if configured_brain_path:
            args.output = Path(configured_brain_path)
        elif args.resume and profile_was_auto:
            existing_profiles = [path for path in (
                nest_root / "lora-brain.pt", nest_root / "lora-brain-micro.pt")
                if path.is_file()]
            if len(existing_profiles) > 1:
                parser.error(
                    "--resume found multiple profile checkpoints; specify --output")
            args.output = existing_profiles[0] if existing_profiles else profile_path
        elif args.resume:
            args.output = profile_path
        else:
            args.output = profile_path
    args.lessons = args.lessons or nest_root / "lora-brain-lessons.jsonl"
    args.notes = args.notes or nest_root / PERSONAL_NOTES_FILE_NAME

    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.rebuild_tokenizer and not args.resume:
        parser.error("--rebuild-tokenizer requires --resume")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.qa_example_limit <= 0:
        parser.error("--qa-example-limit must be positive")
    if args.recurrent_steps is not None and args.recurrent_steps <= 0:
        parser.error("--recurrent-steps must be positive")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every cannot be negative")
    if args.resume and not args.output.is_file():
        parser.error("--resume requires an existing --output checkpoint")
    if args.output.exists() and not args.output.is_file():
        parser.error("--output exists but is not a checkpoint file")
    if args.output.is_file() and not (args.resume or args.overwrite):
        parser.error("--output already exists; use --resume to continue or --overwrite to start fresh")
    if _output_conflicts_with_inputs(
            args.output, args.data, args.lessons, args.notes):
        parser.error("--output must not replace the training data, saved lessons, or saved notes")
    if args.sequence_length > args.context:
        parser.error("--sequence-length cannot exceed --context")

    configure_cpu_threads()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_jsonl_paths = _jsonl_paths(args.data)
    lesson_path = args.lessons.resolve()
    include_saved_lessons = not args.no_lessons and args.lessons.is_file()
    lesson_is_in_data = any(path.resolve() == lesson_path
                            for path in data_jsonl_paths)
    notes_path = args.notes.resolve()
    include_saved_notes = not args.no_notes and args.notes.is_file()
    notes_are_in_data = any(path.resolve() == notes_path
                            for path in data_jsonl_paths)
    if args.validation_data is not None:
        validation_files = {path.resolve() for path in _corpus_paths(args.validation_data)}
        training_files = {path.resolve() for path in _corpus_paths(args.data)}
        if include_saved_lessons:
            training_files.add(lesson_path)
        if include_saved_notes:
            training_files.add(notes_path)
        if not validation_files:
            parser.error("--validation-data must contain a supported text file")
        if validation_files & training_files:
            parser.error("--validation-data must use different files from training data and saved teaching")
        if args.output.resolve() in validation_files:
            parser.error("--output must not replace validation data")
    saved_lesson_count = 0
    saved_note_count = 0

    def examples_for_training():
        nonlocal saved_lesson_count, saved_note_count
        for path in data_jsonl_paths:
            is_saved_lesson_file = include_saved_lessons and path.resolve() == lesson_path
            for example in _iter_training_examples([path]):
                if is_saved_lesson_file:
                    saved_lesson_count += 1
                yield example
        if include_saved_lessons and not lesson_is_in_data:
            for example in _iter_training_examples([args.lessons]):
                saved_lesson_count += 1
                yield example
        if include_saved_notes:
            for example in _iter_personal_note_examples(args.notes):
                saved_note_count += 1
                yield example

    def corpus_documents():
        yield from read_corpus(args.data)
        if include_saved_notes and not notes_are_in_data:
            yield from read_corpus(args.notes)

    qa_examples, qa_examples_available = _bounded_examples(
        examples_for_training(), limit=args.qa_example_limit)
    qa_examples = _deduplicate_examples(qa_examples)
    if args.qa_steps is not None:
        if not 0 <= args.qa_steps <= args.steps:
            parser.error("--qa-steps must be between 0 and --steps")
        qa_steps = args.qa_steps if qa_examples else 0
    else:
        qa_steps = max(1, args.steps // 4) if qa_examples else 0
    corpus_steps = args.steps - qa_steps
    qa_learning_rate = args.qa_lr if args.qa_lr is not None else args.learning_rate
    if qa_learning_rate <= 0:
        parser.error("--qa-lr must be positive")
    if args.grad_accum_steps <= 0:
        parser.error("--grad-accum-steps must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    previous_training = {}
    checkpoint_shape_changed = False
    tokenizer_rebuilt = False

    betas = (0.9, 0.95) if args.lr_schedule == "cosine" else (0.9, 0.999)
    if args.resume:
        brain, loaded_device, payload = LocalBrain.from_checkpoint(args.output, device=str(device))
        if loaded_device != device:
            raise RuntimeError("checkpoint loaded on an unexpected device")
        if args.recurrent_steps is not None:
            checkpoint_shape_changed = (
                args.recurrent_steps != brain.config.recurrent_steps)
            brain.config = replace(brain.config,
                                   recurrent_steps=args.recurrent_steps)
        payload.pop("model", None)
        saved_training = payload.get("training")
        previous_training = (dict(saved_training)
                             if isinstance(saved_training, dict) else {})
        tokenizer = tokenizer_from_state(payload.get("tokenizer"))
        if args.rebuild_tokenizer:
            if brain.config.vocab_size != BASE_VOCAB_SIZE:
                parser.error("--rebuild-tokenizer currently supports byte-only checkpoints")
            new_tokenizer = BPEByteTokenizer.train(
                _tokenizer_documents(corpus_documents(), qa_examples,
                                     qa_budget_bytes=args.tokenizer_qa_bytes),
                vocab_size=args.vocab_size,
                max_training_bytes=args.tokenizer_bytes,
            )
            if new_tokenizer.vocab_size > tokenizer.vocab_size:
                previous_vocab_size = tokenizer.vocab_size
                brain = expand_token_vocabulary(brain, new_tokenizer)
                tokenizer = new_tokenizer
                tokenizer_rebuilt = True
                checkpoint_shape_changed = True
                print(f"expanded tokenizer: {previous_vocab_size} -> "
                      f"{tokenizer.vocab_size} entries; copied existing weights "
                      "and initialized merge rows from their byte embeddings",
                      flush=True)
            else:
                print("tokenizer rebuild found no repeated byte pairs; keeping "
                      "the current vocabulary", flush=True)
        optimizer_state = (None if checkpoint_shape_changed else
                           load_optimizer_state(
                               args.output, payload, map_location=device))
        if optimizer_state is not None:
            group_count = len(optimizer_state.get("param_groups", []))
            candidate_opt = _build_adamw(
                brain, args.learning_rate, weight_decay=args.weight_decay, betas=betas)
            if len(candidate_opt.param_groups) == group_count:
                optimizer = candidate_opt
            else:
                optimizer = torch.optim.AdamW(brain.parameters(), lr=args.learning_rate)
            optimizer.load_state_dict(optimizer_state)
        else:
            optimizer = _build_adamw(
                brain, args.learning_rate, weight_decay=args.weight_decay, betas=betas)
        del optimizer_state
        payload.pop("optimizer", None)
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
    else:
        if args.vocab_size < BASE_VOCAB_SIZE:
            parser.error(f"--vocab-size must be at least {BASE_VOCAB_SIZE}")
        tokenizer = BPEByteTokenizer.train(
            _tokenizer_documents(corpus_documents(), qa_examples,
                                 qa_budget_bytes=args.tokenizer_qa_bytes),
            vocab_size=args.vocab_size,
            max_training_bytes=args.tokenizer_bytes,
        )
        config = BrainConfig(
            args.width, args.layers, args.heads, args.context,
            vocab_size=tokenizer.vocab_size,
            recurrent_steps=args.recurrent_steps or 1)
        brain = LocalBrain(config).to(device)
        optimizer = _build_adamw(
            brain, args.learning_rate, weight_decay=args.weight_decay, betas=betas)

    if args.retain_corpus_replay is not None:
        previous_training.pop("corpus_replay", None)
        previous_training.pop("online_corpus_replay_rows", None)
        if args.retain_corpus_replay:
            replay = sample_corpus_replay(args.data, tokenizer, brain.config.context, args.seed)
            previous_training["corpus_replay"] = replay
            print(f"stored corpus replay: {len(replay)} windows of up to {replay.shape[1]} tokens")
    qa_corpus_replay = previous_training.get("corpus_replay")
    if qa_corpus_replay is None and args.mix_corpus_during_qa and qa_steps:
        qa_corpus_replay = sample_corpus_replay(
            args.data, tokenizer, brain.config.context, args.seed)

    validation_before = None
    if args.validation_data is not None:
        validation_before = _evaluate_corpus(
            brain, tokenizer, args.validation_data, device, args.batch_size)
        print(f"validation before: {validation_before['nats_per_byte']:.4f} nats/byte "
              f"over {validation_before['documents']:,} documents", flush=True)

    token_path, token_count, corpus_byte_count = _write_token_stream(
        corpus_documents(), tokenizer)

    def remove_token_stream() -> None:
        try:
            token_path.unlink(missing_ok=True)
        except OSError:
            pass

    atexit.register(remove_token_stream)
    tokens = torch.from_file(
        str(token_path), shared=False, size=token_count, dtype=torch.int64)
    print(f"device: {device} · parameters: {brain.parameter_count:,} · "
          f"unique/effective depth: {brain.config.layers}/"
          f"{brain.config.layers * brain.config.recurrent_steps} · "
          f"vocabulary: {tokenizer.vocab_size:,} · "
          f"corpus bytes: {corpus_byte_count:,}")
    print(f"answer examples: {len(qa_examples):,}/{qa_examples_available:,} · "
          f"replay limit: {args.qa_example_limit:,} · "
          f"saved lessons loaded: {saved_lesson_count:,} · "
          f"saved topic-note examples loaded: {saved_note_count:,}")
    if args.resume and previous_training.get("in_progress"):
        completed = previous_training.get("run_steps_completed", 0)
        target = previous_training.get("run_target_steps", "?")
        print(f"resuming an interrupted run saved at {completed}/{target} steps; "
              f"this run adds {args.steps} more steps")
    prior_total_steps = previous_training.get(
        "total_steps", previous_training.get("steps", 0))
    try:
        prior_total_steps = max(0, int(prior_total_steps))
    except (TypeError, ValueError):
        prior_total_steps = 0
    try:
        prior_runs = max(0, int(previous_training.get("training_runs", 0)))
    except (TypeError, ValueError):
        prior_runs = 0
    try:
        prior_decoder_steps = max(0, int(previous_training.get(
            "decoder_training_steps", 0)))
    except (TypeError, ValueError):
        prior_decoder_steps = 0
    if "decoder_training_steps" not in previous_training:
        if previous_training.get("in_progress") is True:
            try:
                prior_decoder_steps = max(0, int(
                    previous_training.get("run_steps_completed", 0)))
            except (TypeError, ValueError):
                prior_decoder_steps = 0
        else:
            for key in ("corpus_steps", "qa_steps"):
                try:
                    prior_decoder_steps += max(0, int(previous_training.get(key, 0)))
                except (TypeError, ValueError):
                    continue
    run_progress = {"completed_steps": 0, "last_loss": 0.0}
    corpus_loss = 0.0

    def progress_metadata(in_progress: bool, last_loss: float) -> dict:
        metadata = dict(previous_training)
        metadata.pop("validation", None)
        metadata.update({
            "steps": args.steps,
            "run_steps_completed": run_progress["completed_steps"],
            "run_target_steps": args.steps,
            "total_steps": prior_total_steps + run_progress["completed_steps"],
            "training_runs": prior_runs + 1,
            "decoder_training_steps": prior_decoder_steps + (
                run_progress["completed_steps"] if corpus_steps or qa_steps else 0),
            "corpus_steps": corpus_steps,
            "qa_steps": qa_steps,
            "corpus_loss": corpus_loss,
            "qa_examples": len(qa_examples),
            "qa_examples_available": qa_examples_available,
            "qa_examples_limit": args.qa_example_limit,
            "online_partial_update": False,
            "saved_lesson_examples": saved_lesson_count,
            "saved_topic_note_examples": saved_note_count,
            "last_loss": last_loss,
            "in_progress": in_progress,
            "corpus_bytes": corpus_byte_count,
            "device": str(device),
            "vocabulary_size": tokenizer.vocab_size,
            "unique_layers": brain.config.layers,
            "recurrent_steps": brain.config.recurrent_steps,
            "effective_depth": (brain.config.layers
                                * brain.config.recurrent_steps),
            "optimizer_reset_for_architecture_change": checkpoint_shape_changed,
            "tokenizer_rebuilt": tokenizer_rebuilt,
        })
        if not in_progress:
            metadata["final_loss"] = last_loss
        if args.compact_dialogue:
            metadata["compact_dialogue"] = True
        return metadata

    def checkpoint_after_step(_step: int, step_loss: float) -> None:
        run_progress["completed_steps"] += 1
        run_progress["last_loss"] = step_loss
        interval = args.checkpoint_every
        if interval and run_progress["completed_steps"] % interval == 0:
            save_checkpoint(
                args.output, brain, optimizer,
                training=progress_metadata(True, step_loss),
                tokenizer=tokenizer,
            )
            print(f"checkpoint saved after {run_progress['completed_steps']} steps",
                  flush=True)

    try:
        if corpus_steps:
            sequence_length = min(
                args.sequence_length, brain.config.context, tokens.numel() - 1)
            if sequence_length < 2:
                parser.error("training corpus is too short; add more teaching text")
            corpus_warmup = (min(args.warmup_steps, max(1, corpus_steps // 10))
                             if args.warmup_steps > 0 else 0)
            optimizer, corpus_loss = train_on_tokens(
                brain, tokens, corpus_steps, args.batch_size, sequence_length,
                args.learning_rate, device, optimizer=optimizer,
                log_every=args.log_every,
                step_callback=checkpoint_after_step,
                lr_schedule=args.lr_schedule,
                warmup_steps=corpus_warmup,
                min_lr_ratio=args.min_lr_ratio,
                grad_accum_steps=args.grad_accum_steps,
                weight_decay=args.weight_decay,
            )
        loss = corpus_loss
        if qa_steps:
            qa_warmup = min(args.warmup_steps, max(1, qa_steps // 10)) if args.warmup_steps > 0 else 0
            optimizer, loss = train_on_examples(
                brain, qa_examples, tokenizer, qa_steps, args.batch_size,
                qa_learning_rate, device, optimizer=optimizer,
                log_every=args.log_every,
                step_callback=checkpoint_after_step,
                corpus_replay=qa_corpus_replay,
                lr_schedule=args.lr_schedule,
                warmup_steps=qa_warmup,
                min_lr_ratio=args.min_lr_ratio,
                weight_decay=args.weight_decay,
            )
        training = progress_metadata(False, loss)
        if validation_before is not None:
            validation_after = _evaluate_corpus(
                brain, tokenizer, args.validation_data, device, args.batch_size)
            training["validation"] = {"before": validation_before, "after": validation_after}
            print(f"validation after: {validation_after['nats_per_byte']:.4f} nats/byte "
                  f"over {validation_after['documents']:,} documents", flush=True)
    except KeyboardInterrupt:
        completed = run_progress["completed_steps"]
        if completed:
            save_checkpoint(
                args.output, brain, optimizer,
                training=progress_metadata(True, run_progress["last_loss"]),
                tokenizer=tokenizer,
            )
            print(f"interrupted; recovery checkpoint saved after {completed} steps",
                  flush=True)
        else:
            print("interrupted before the first completed optimizer step; "
                  "the previous checkpoint was kept", flush=True)
        raise
    finally:
        del tokens
        remove_token_stream()
    save_checkpoint(args.output, brain, optimizer, training=training,
                    tokenizer=tokenizer)
    print(f"saved local weights: {args.output.resolve()}")
    print("These weights only learn the supplied corpus; they are not ChatGPT-level yet.")


if __name__ == "__main__":
    main()
