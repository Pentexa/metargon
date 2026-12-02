"""Extract verbatim answers from explicitly supplied source text."""
from __future__ import annotations

from dataclasses import dataclass
import re

import torch

from .brain_learning import BrainLessons
from .local_brain import EOS_ID, SOURCE_ALIGNMENT_FEATURES, read_example_context
from .text_signals import character_ngram_similarity, stem_turkish_word


MAX_SPAN_TOKENS = 16
SOURCE_REPLAY_LIMIT = 64
_SOURCE_REPLAY_ROWS = 4
_OLDER_LESSONS = 3
_REPLAY_TEMPERATURE = 3.0
_REPLAY_LOGIT_WEIGHT = 0.5
_REPLAY_ABSTENTION_WEIGHT = 2.5
_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class SourceInput:
    tokens: list[int]
    source_end: int
    alignment: list[tuple[float, ...]]
    target: tuple[int, int] = (0, 0)


def _source_alignment(context: str, question: str, token_sizes: list[int]) -> list[tuple[float, ...]]:
    """Mark where question words align with words in the source."""
    query = {stem_turkish_word(word.group(), max_suffixes=2) for word in _WORD.finditer(question)}
    zero = (0.0,) * SOURCE_ALIGNMENT_FEATURES
    marks = [zero] * len(context)
    start = 0
    for boundary in [*_SENTENCE_BOUNDARY.finditer(context), None]:
        end = boundary.start() if boundary else len(context)
        words = []
        for word in _WORD.finditer(context, start, end):
            key = stem_turkish_word(word.group(), max_suffixes=2)
            exact = key in query
            similarity = (1.0 if exact else max(
                (character_ngram_similarity(key, candidate) for candidate in query), default=0.0))
            words.append((word.start(), word.end(), float(exact), similarity))
        coverage = min(1.0, sum(exact for _, _, exact, _ in words) / 4)
        soft_coverage = min(1.0, sum(score >= 0.6 for _, _, _, score in words) / 4)
        for left, right, exact, score in words:
            marks[left:right] = [(exact, score, coverage, soft_coverage)] * (right - left)
        if boundary:
            start = boundary.end()
    byte_marks = [mark for character, mark in zip(context, marks) for _ in character.encode("utf-8")]
    alignment = [zero]
    offset = 0
    for size in token_sizes:
        marks_in_token = byte_marks[offset:offset + size]
        alignment.append(tuple(map(max, zip(*marks_in_token))))
        offset += size
    return alignment


def source_input(tokenizer, context: str, question: str, limit: int,
                 answer: str | None = None) -> SourceInput | None:
    if not context.strip() or not question.strip():
        return None
    source = tokenizer.encode(context, add_eos=False)
    question_ids = tokenizer.encode(question, add_bos=False)
    tokens = source + [EOS_ID] + question_ids
    if len(tokens) > limit:
        return None
    token_bytes = getattr(tokenizer, "token_bytes", None)
    sizes = [len(token_bytes[token]) if token_bytes is not None else 1 for token in source[1:]]
    alignment = _source_alignment(context, question, sizes)
    if answer is None:
        return SourceInput(tokens, len(source), alignment)

    raw = context.encode("utf-8")
    expected = answer.encode("utf-8")
    start = raw.find(expected)
    if not expected or start < 0:
        raise ValueError("the training answer must be a nonempty span in the source")
    end = start + len(expected)
    offset = 0
    start_token = None
    for index, size in enumerate(sizes, 1):
        boundary = offset + size
        if offset <= start < boundary:
            start_token = index
        if start_token is not None and boundary >= end:
            if (index - start_token >= MAX_SPAN_TOKENS
                    or tokenizer.decode(source[start_token:index + 1]).strip() != answer):
                raise ValueError("the training answer does not align with a supported token span")
            return SourceInput(tokens, len(source), alignment, (start_token, index))
        offset = boundary
    raise ValueError("the tokenizer did not preserve the training answer")


def batch_source_logits(brain, inputs: list[SourceInput], device) -> torch.Tensor:
    length = max(len(example.tokens) for example in inputs)
    batch = torch.full((len(inputs), length), EOS_ID, dtype=torch.long)
    alignment = torch.zeros(len(inputs), max(example.source_end for example in inputs), SOURCE_ALIGNMENT_FEATURES)
    for row, example in enumerate(inputs):
        batch[row, :len(example.tokens)] = torch.tensor(example.tokens, dtype=torch.long)
        alignment[row, :example.source_end] = torch.tensor(example.alignment)
    source_ends = torch.tensor([example.source_end for example in inputs], device=device)
    question_ends = torch.tensor([len(example.tokens) - 1 for example in inputs], device=device)
    return brain.source_logits(batch.to(device), source_ends, question_ends, alignment.to(device))


def source_loss(brain, inputs: list[SourceInput], device, *,
                reference_logits: torch.Tensor | None = None) -> torch.Tensor:
    targets = torch.tensor([example.target for example in inputs], device=device)
    scores = batch_source_logits(brain, inputs, device)
    if reference_logits is None:
        return torch.nn.functional.cross_entropy(scores, targets)

    prior = reference_logits[:, :scores.shape[1]].detach().to(device=device, dtype=scores.dtype)
    padding = scores.isneginf()
    # Finite masked values keep the divergence defined at padded positions.
    reference = torch.log_softmax(prior.masked_fill(padding, -1e4) / _REPLAY_TEMPERATURE, dim=1)
    predicted = torch.log_softmax(scores.masked_fill(padding, -1e4) / _REPLAY_TEMPERATURE, dim=1)
    divergence = (reference.exp() * (reference - predicted)).sum(1).mean(1)
    labels = torch.nn.functional.cross_entropy(scores, targets, reduction="none").mean(1)
    losses = labels + _REPLAY_LOGIT_WEIGHT * _REPLAY_TEMPERATURE ** 2 * divergence
    weights = torch.where(targets[:, 0] == 0, _REPLAY_ABSTENTION_WEIGHT, 1.0)
    return (losses * weights).sum() / weights.sum()


def _try_source_input(tokenizer, context, question, limit, answer=None):
    try:
        return source_input(tokenizer, context, question, limit, answer)
    except ValueError:
        return None


def _lesson_rows(tokenizer, example: dict, limit: int):
    answer = example.get("answer")
    if not isinstance(answer, str) or not answer.strip() or not isinstance(example.get("prompt"), str):
        return []
    answer = answer.strip()
    grounding = read_example_context(example)
    forms = BrainLessons.question_forms(example)
    focus = example.get("focus_form")
    if focus in forms[1:]:
        forms = (focus, *(form for form in forms if form != focus))
    rows = []
    for form in forms:
        context, question = BrainLessons.split_contextual_prompt(form) or (grounding, form)
        if not context or context.count(answer) != 1:
            continue
        positive = _try_source_input(tokenizer, context, question, limit, answer)
        if positive is None:
            continue
        reduced = " ".join(sentence for sentence in _SENTENCE_BOUNDARY.split(context) if answer not in sentence)
        negative = source_input(tokenizer, reduced or context.replace(answer, ""), question, limit)
        rows.append((positive, negative))
    return rows


def _reader_replay(tokenizer, records, limit):
    if not isinstance(records, (list, tuple)):
        return []
    rows = []
    for record in records[:SOURCE_REPLAY_LIMIT]:
        if not isinstance(record, (list, tuple)) or len(record) != 3:
            continue
        context, question, answer = record
        texts = (context, question) if answer is None else (context, question, answer)
        if not all(isinstance(item, str) and 0 < len(item) <= BrainLessons.MAX_FIELD_CHARS for item in texts):
            continue
        row = _try_source_input(tokenizer, context, question, limit, answer)
        if row is not None:
            rows.append(row)
    return rows


@torch.inference_mode()
def record_replay_logits(brain, tokenizer, records, device) -> torch.Tensor | None:
    """Keep the base reader's endpoint scores for its replay notes."""
    rows = _reader_replay(tokenizer, records, brain.config.context)
    if not rows:
        return None
    scores = batch_source_logits(brain, rows, device)
    return scores.masked_fill(scores.isneginf(), 0).to(device="cpu", dtype=torch.float16)


def adapt_source_reader(brain, tokenizer, examples: list[dict], device, records, replay_offset: int,
                        *, cover_replay: bool = False, replay_logits: torch.Tensor | None = None
                        ) -> tuple[int, int]:
    """Train from compatible human answers and rehearse the reader's earlier examples."""
    limit = brain.config.context
    focus = _lesson_rows(tokenizer, examples[-1], limit)
    if not focus and not cover_replay:
        return 0, 0
    older = []
    for example in reversed(examples[:-1]):
        rows = _lesson_rows(tokenizer, example, limit)
        if rows:
            older.append(rows)
            if not cover_replay and len(older) >= _OLDER_LESSONS:
                break
    if not focus:
        if not older:
            return 0, 0
        focus = older.pop(0)
    older.reverse()

    anchors = _reader_replay(tokenizer, records, limit)
    replay_count = min(_SOURCE_REPLAY_ROWS, len(anchors))
    if replay_logits is not None:
        height = max((row.source_end for row in anchors), default=0)
        if (not isinstance(replay_logits, torch.Tensor)
                or replay_logits.dtype != torch.float16
                or replay_logits.shape != (len(anchors), height, 2)
                or not torch.isfinite(replay_logits).all()):
            replay_logits = None
    steps = 12 if replay_count else 8
    steps = max(steps, (len(older) + _OLDER_LESSONS - 1) // _OLDER_LESSONS)
    rate = 0.004 if replay_count else 0.001
    parameters = [parameter for name, parameter in brain.named_parameters() if name.startswith("span_")]
    optimizer = torch.optim.AdamW(parameters, lr=rate)
    was_training = brain.training
    brain.train()
    try:
        for step in range(steps):
            start = step * _OLDER_LESSONS
            selected = [older[(start + index) % len(older)]
                        for index in range(min(len(older), _OLDER_LESSONS))]
            batch = [forms[step % len(forms)] for forms in (focus, *selected)]
            positives = [positive for positive, _ in batch]
            negatives = [negative for _, negative in batch if negative is not None]
            loss = source_loss(brain, positives, device)
            if negatives:
                loss = loss + 0.15 * source_loss(brain, negatives, device)
            if replay_count:
                cursor = replay_offset + step * replay_count
                indices = [(cursor + index) % len(anchors) for index in range(replay_count)]
                replay = [anchors[index] for index in indices]
                reference = replay_logits[indices] if replay_logits is not None else None
                loss = loss + source_loss(brain, replay, device, reference_logits=reference)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    finally:
        brain.train(was_training)
    return steps, steps * replay_count


@torch.inference_mode()
def read_source(brain, tokenizer, context: str, question: str, device, *,
                margin: float = 0.0) -> str | None:
    example = source_input(tokenizer, context, question, brain.config.context)
    if example is None:
        return None
    scores = batch_source_logits(brain, [example], device)[0, :example.source_end]
    null_score = scores[0].sum()
    scores = scores[1:]
    positions = torch.arange(len(scores), device=device)
    distances = positions[None, :] - positions[:, None]
    pair_scores = (scores[:, 0, None] + scores[None, :, 1]).masked_fill(
        (distances < 0) | (distances >= MAX_SPAN_TOKENS), -torch.inf)
    best = int(pair_scores.argmax())
    start, end = divmod(best, len(scores))
    if float(pair_scores[start, end] - null_score) <= margin:
        return None
    answer = tokenizer.decode(example.tokens[start + 1:end + 2]).strip()
    return answer if answer and answer in context else None
