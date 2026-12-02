"""Recognize short Turkish requests that are missing a task input."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nlargest
from math import sqrt
from pathlib import Path

from .announcement_summary import asks_for_summary_guidance


_DATA = Path(__file__).resolve().parents[1] / "training_data"
_FILES = ("lora_dialogue_pilot_v1_train.jsonl", "lora_clarification_router_v1_negatives.jsonl")
_WORD = re.compile(r"[^\W_]+")
_PAYLOAD = re.compile(r"[:\r\n`\"“”«»]|(?<=\s)'(?=\S)")
_REFERENCE = re.compile(r"\b(?:bu|bunu|bunları|bunun|şu|şunu|şunun|ikisini|bunların)\b", re.I)
_COMPARISON_PAIR = re.compile(r"\b\w+\s+(?:ve|ile|veya)\s+\w+(?:\s+\w+){0,3}\s+(?:karşılaştır|kıyasla)", re.I)
_COMPARISON_ATTRIBUTES = re.compile(
    r"\b(?:art\w* ve eksi\w*|avantaj\w* ve dezavantaj\w*|benzer\w* ve farklı\w*)\b", re.I)
_MIN_SIMILARITY = 0.22
_MIN_MARGIN = 0.04
_CUES = {category: re.compile(pattern, re.I) for category, pattern in {
    "translation": r"çevir|\bdile\b|başka bir dil|yabancı bir dil|karşılığını",
    "summary": r"özet|ana fik|önemli nokta|kısalt|özünü|ana hat",
    "debug": r"\bkod|program|beti[kğ]|derle|fonksiyon|konsol|uygulama|script|python|debug|\btest",
    "comparison": r"seçenek|alternatif|hangis|kıyas|karşılaştır|\biki\b|\bikis",
    "planning": r"plan|takvim|yol haritası|program|aşamaları|çalışma düzeni",
}.items()}


def _features(text: str) -> Counter:
    features = Counter()
    for word in _WORD.findall(text.casefold().replace("ı", "i").replace("i\u0307", "i")):
        padded = f" {word} "
        for size in (3, 4):
            features.update(padded[i:i + size] for i in range(len(padded) - size + 1))
    return features


def _norm(features: Counter) -> float:
    return sqrt(sum(count * count for count in features.values()))


@lru_cache(maxsize=1)
def _fit():
    """Index labeled examples and keep one clarification per task."""
    examples = []
    questions = {}
    try:
        for filename in _FILES:
            with (_DATA / filename).open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    features = _features(row["prompt"])
                    category = row["category"]
                    examples.append((category, features, _norm(features)))
                    if category != "answerable":
                        questions.setdefault(category, row["answer"])
    except (OSError, ValueError, KeyError, TypeError):
        return (), {}
    return tuple(examples), questions


def clarification_question(text: str, history=(), *, categories=None) -> str | None:
    """Suggest a question when a close group of examples agrees on what is missing."""
    text = text.strip()
    if len(text) > 180 or _PAYLOAD.search(text):
        return None
    if _REFERENCE.search(text) and any(
            turn.get("role") == "user" and isinstance(turn.get("content"), str)
            and (len(turn["content"]) >= 40 or _PAYLOAD.search(turn["content"]))
            for turn in history[-4:]):
        return None
    features = _features(text)
    query_norm = _norm(features)
    if not query_norm:
        return None
    examples, questions = _fit()
    similarities = defaultdict(list)
    for category, example, norm in examples:
        if norm:
            overlap = sum(count * example.get(feature, 0) for feature, count in features.items())
            similarities[category].append(overlap / (query_norm * norm))
    ranked = nlargest(2, ((sum(nlargest(3, scores)) / min(3, len(scores)), category)
                          for category, scores in similarities.items()))
    if len(ranked) < 2:
        return None
    (score, category), (alternative, _) = ranked
    if categories is not None and category not in categories:
        return None
    cue = _CUES.get(category)
    if (cue is not None and cue.search(text) and score >= _MIN_SIMILARITY
            and score - alternative >= _MIN_MARGIN):
        if category == "summary" and asks_for_summary_guidance(text):
            return None
        if category == "comparison" and _COMPARISON_PAIR.search(_COMPARISON_ATTRIBUTES.sub("", text)):
            return None
        return questions.get(category)
    return None
