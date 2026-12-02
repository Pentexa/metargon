"""Persistent, human-supervised lessons for Lora's local brain."""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import heapq
import json
from pathlib import Path
import re
import threading

from .learning_cache import clear_learning_caches
from .persistence import durable_replace
from .replay_policy import replay_priority, retrieval_reinforcement
from .text_signals import has_explicit_negation, stem_turkish_word


_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_QUERY_STOPWORDS = frozenset(
    word.replace("ı", "i").replace("i\u0307", "i")
    for word in {
        "a", "about", "an", "and", "am", "are", "be", "bu", "bunu", "can",
        "could", "da", "daki", "de", "deki", "describe", "do", "does", "did",
        "explain", "for", "give", "how", "i", "is", "it", "ile", "için",
        "lütfen", "me", "mi", "mı", "mu", "mü", "ne", "nedir", "neden",
        "niçin", "kim", "kimi", "kimin", "kime", "kimden", "neresi", "nerede",
        "nereden", "nereye", "neler", "neyi", "neyin", "kaç", "kaçta",
        "kaçıncı", "zaman", "tane", "of", "or", "please", "say", "show",
        "sana", "bana",
        "ta", "te", "tell", "the", "this", "that", "to", "ve", "what",
        "when", "which", "who", "whom", "whose", "where", "many", "much",
        "why", "with", "would", "will", "was", "were", "has", "have", "had",
        "there", "our", "their", "my", "he", "she", "we", "they", "you", "your",
        "ben", "sen", "senin", "benim", "anlat", "söyle", "göster", "taki", "teki",
    }
)
_MIN_RECALL_SCORE = 0.64
RELATED_LESSON_CONTEXT_SCORE = 0.48
_AMBIGUITY_MARGIN = 0.10
_MAX_PROMPT_MATCH_TOKENS = 64
_MAX_FUZZY_TOKEN_CHARS = 128


_TEACH_RE = re.compile(r"^\s*(?:öğren|öğret|learn|teach)\s*[:：]\s*(?P<body>.+?)\s*$", re.I | re.S)
_SAME_QUESTION_RE = re.compile(
    r"^\s*(?P<command>aynı\s+soru|same\s+question)\s*[:：]\s*(?P<body>.*)$",
    re.I | re.S)
_QUESTION_FOLLOWUP_RE = re.compile(
    r"^\s*(?P<command>aynı\s+soru\s+şöyle\s+de\s+sorulabilir|"
    r"you\s+can\s+also\s+ask\s+it\s+this\s+way)\s*[:：]\s*(?P<body>.*)$",
    re.I | re.S)
_PAIR_RE = re.compile(
    r"^\s*(?:soru\s*:\s*)?(?P<prompt>.+?)\s*(?:=>|->|→)\s*"
    r"(?:cevap\s*:\s*)?(?P<answer>.+?)\s*$",
    re.I | re.S,
)
_CONTEXT_FIELDS = (
    r"\s*(?:not|notlar|note|context|kaynak)\s*[:：][ \t]*(?P<context>.+?)"
    r"\r?\n[ \t]*(?:soru|question)\s*[:：][ \t]*(?P<question>[^\r\n]+?)")
_CONTEXT_PROMPT_RE = re.compile(_CONTEXT_FIELDS + r"\s*", re.I | re.S)
_CONTEXT_ANSWER_RE = re.compile(
    rf"(?P<prompt>{_CONTEXT_FIELDS})\r?\n[ \t]*(?:cevap|answer)\s*[:：][ \t]*(?P<answer>.+?)\s*",
    re.I | re.S)
_NATURAL_QUESTION_RE = re.compile(
    r"\b(?:ne|nedir|nasıl|hangi|neden|niçin|mi|mı|mu|mü|what|what's|"
    r"how|why|which|when|where|who|is|are|do|does|can|could|would)\b",
    re.I,
)
_CODE_MARKER_RE = re.compile(
    r"```|=>|->|::|[{};]|\bfn\s+\w+\s*\(|\blet\s+\w+\s*=|"
    r"\bpub\s+(?:fn|struct|enum|type)\b|\bimpl\s+\w+|"
    r"\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[:(]|\bfunction\s+\w+\s*\(|"
    r"^\s*(?:import|from)\s+[\w.]+|^\s*[A-Za-z_]\w*\s*=\s*\S",
    re.I | re.M,
)
_CORRECTION_PATTERNS = (
    re.compile(
        r"^\s*(?:düzeltme|doğrusu|doğru\s+cevap)\s*[:：]\s*"
        r"(?P<answer>.+?)\s*$", re.I | re.S),
    re.compile(
        r"^\s*(?:yanlış(?:\s+cevap)?|hayır)[.!,:]?\s*"
        r"(?:doğrusu|doğru\s+cevap|cevap)\s*[:：,-]?\s*"
        r"(?P<answer>.+?)\s*$", re.I | re.S),
    re.compile(
        r"^\s*(?:correction\s*[:：]|(?:actually\s*,?\s*)?"
        r"(?:the\s+)?correct\s+answer(?:\s+is)?\s*[:：])\s*"
        r"(?P<answer>.+?)\s*$", re.I | re.S),
    re.compile(
        r"^\s*(?:no|wrong(?:\s+answer)?)[.!,:]?\s*"
        r"(?:the\s+)?correct\s+answer(?:\s+is)?\s*[:：,-]?\s*"
        r"(?P<answer>.+?)\s*$", re.I | re.S),
    re.compile(
        r"^\s*the\s+answer\s+should\s+be\s*[:：]\s*"
        r"(?P<answer>.+?)\s*$", re.I | re.S),
    re.compile(
        r"^\s*(?:aslında|actually)\s*[,;:]?\s*(?P<answer>.+?)\s*$",
        re.I | re.S),
)
_CONFIRMATION_PATTERNS = (
    (re.compile(
        r"^\s*(?:(?:evet)\s*[,! ]*)?"
        r"(?:doğru(?:\s+cevap)?|aynen|tam\s+olarak|bildin|"
        r"(?:bu(?:\s+cevap)?|cevap|cevabın)\s+doğru)"
        r"[.! ]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:(?:yes)\s*[,! ]*)?"
        r"(?:correct|exactly|that['’]s\s+right|that\s+is\s+right|"
        r"you['’]re\s+right|you\s+are\s+right|"
        r"that['’]s\s+correct|that\s+is\s+correct|"
        r"(?:this|your\s+answer)\s+is\s+correct)"
        r"[.! ]*\s*$", re.I), "en"),
)
_NEGATIVE_FEEDBACK_PATTERNS = (
    re.compile(
        r"^\s*(?:(?:hayır)\s*[,! ]*)?"
        r"(?:yanlış|yanlış\s+cevap|"
        r"(?:bu(?:\s+cevap)?|cevabın|cevabım)\s+yanlış|"
        r"(?:bu(?:\s+cevap)?|cevabın|cevabım)?\s*doğru\s+değil|"
        r"olmadı)[.!? ]*\s*$", re.I),
    re.compile(
        r"^\s*(?:(?:no)\s*[,! ]*)?"
        r"(?:wrong|incorrect|not\s+correct|not\s+right|"
        r"(?:that|this|your\s+answer|the\s+answer)\s+(?:is\s+)?"
        r"(?:wrong|incorrect|not\s+correct|not\s+right)|"
        r"(?:that['’]s|this['’]s)\s+"
        r"(?:wrong|incorrect|not\s+correct|not\s+right))"
        r"[.!? ]*\s*$", re.I),
)


class BrainLessons:
    """Stores prompt/answer examples; corrections supersede old answers."""

    FILE_NAME = "lora-brain-lessons.jsonl"
    MAX_FIELD_CHARS = 4000
    MAX_ALTERNATIVES = 4

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / self.FILE_NAME
        self._lock = threading.RLock()
        self._memory_snapshot_cache: dict | None = None
        self._memory_snapshot_signature: tuple[int, int] | None = None
        self._search_cache: OrderedDict[tuple, dict | None] = OrderedDict()
        self._source_transfer_cache = None

    def _invalidate_caches(self) -> None:
        self._memory_snapshot_cache = None
        self._memory_snapshot_signature = None
        self._search_cache.clear()
        self._source_transfer_cache = None
        BrainLessons._cached_token_similarity.cache_clear()
        clear_learning_caches()

    def _lesson_signature(self) -> tuple[int, int, int, int]:
        try:
            stat = self.path.stat()
        except OSError:
            return (0, 0, 0, 0)
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, getattr(stat, "st_ino", 0)

    @classmethod
    def split_contextual_prompt(cls, text: str) -> tuple[str, str] | None:
        if "\n" not in text or len(text) > cls.MAX_FIELD_CHARS:
            return None
        match = _CONTEXT_PROMPT_RE.fullmatch(text)
        if match is not None:
            context = match["context"].replace("\r\n", "\n").strip()
            question = match["question"].strip()
            if context and len(question) >= 2:
                return context, question
        return None

    @staticmethod
    def contextual_prompt(context: str, question: str) -> str:
        return f"Context: {context}\nQuestion: {question}"

    @classmethod
    def _key(cls, text: str) -> str:
        scoped = cls.split_contextual_prompt(text)
        if scoped is not None:
            context, question = scoped
            return cls.contextual_prompt(context, " ".join(question.split()).casefold())
        return " ".join(text.split()).casefold()

    @classmethod
    def question_forms(cls, example: dict) -> tuple[str, ...]:
        prompt = example["prompt"]
        saved = example.get("alternatives")
        if not isinstance(saved, list):
            return (prompt,)
        forms = [prompt]
        seen = {cls._key(prompt)}
        for form in saved:
            if isinstance(form, str) and 2 <= len(form.strip()) <= cls.MAX_FIELD_CHARS:
                key = cls._key(form)
                if key not in seen:
                    forms.append(form.strip())
                    seen.add(key)
                    if len(forms) > cls.MAX_ALTERNATIVES:
                        break
        return tuple(forms)

    @classmethod
    def parse_same_question(cls, text: str) -> tuple[str, str | None, str] | None:
        match = _SAME_QUESTION_RE.fullmatch(text)
        if match is None:
            followup = _QUESTION_FOLLOWUP_RE.fullmatch(text)
            if followup is None:
                return None
            language = "en" if followup["command"].lower().startswith("you") else "tr"
            return language, None, followup["body"].strip()
        language = "en" if match["command"].lower().startswith("same") else "tr"
        original, _, alternative = match["body"].partition("=>")
        return language, original.strip(), alternative.strip()

    def canonical_prompt(self, prompt: str) -> str:
        """Resolve a saved alternative, including one awaiting a correction."""
        key = self._key(prompt)
        with self._lock:
            for example in self._iter_examples():
                if (example.get("status", "active") != "active"
                        and example.get("superseded_reason") != "human_disputed"):
                    continue
                if any(self._key(form) == key for form in self.question_forms(example)):
                    return example["prompt"]
        return prompt

    def add_alternative(self, original: str, alternative: str) -> tuple[str, dict | None]:
        """Attach another natural-language prompt to exactly one saved answer."""
        original, alternative = original.strip(), alternative.strip()
        if (not 2 <= len(original) <= self.MAX_FIELD_CHARS
                or not 2 <= len(alternative) <= self.MAX_FIELD_CHARS):
            return "invalid", None
        original_scope = self.split_contextual_prompt(original)
        alternate_scope = self.split_contextual_prompt(alternative)
        if alternate_scope is not None:
            if original_scope is None or alternate_scope[0] != original_scope[0]:
                return "conflict", None
        elif original_scope is not None:
            alternative = self.contextual_prompt(original_scope[0], alternative)
        if len(alternative) > self.MAX_FIELD_CHARS:
            return "invalid", None
        original_key, alternative_key = self._key(original), self._key(alternative)
        with self._lock:
            lesson = None
            lesson_index = None
            owner_keys = set()
            for index, example in enumerate(self._iter_examples()):
                active = example.get("status", "active") == "active"
                if not active and example.get("superseded_reason") != "human_disputed":
                    continue
                keys = {self._key(form) for form in self.question_forms(example)}
                if alternative_key in keys:
                    owner_keys.add(self._key(example["prompt"]))
                if active and original_key in keys:
                    if lesson is not None:
                        return "conflict", None
                    lesson, lesson_index = example, index
            if lesson is None:
                return "missing", None
            if owner_keys - {self._key(lesson["prompt"])}:
                return "conflict", None
            forms = self.question_forms(lesson)
            if any(self._key(form) == alternative_key for form in forms):
                return "exists", lesson
            if len(forms) > self.MAX_ALTERNATIVES:
                return "limit", None
            lesson["alternatives"] = [*forms[1:], alternative]
            self._save(lesson if index == lesson_index else example
                       for index, example in enumerate(self._iter_examples()))
            return "added", lesson

    @classmethod
    def parse_teaching_text(cls, text: str) -> dict | None:
        marker = _TEACH_RE.fullmatch(text)
        body = marker["body"] if marker is not None else text
        pair = (_CONTEXT_ANSWER_RE.fullmatch(body)
                if "\n" in body and len(body) <= cls.MAX_FIELD_CHARS * 2 + 32 else None)
        if pair is not None and cls.split_contextual_prompt(pair["prompt"]) is None:
            pair = None
        if pair is None and marker is not None:
            pair = _PAIR_RE.fullmatch(body)
        if pair is None and marker is not None:
            pair = cls.parse_natural_teaching_pair(body)
        if pair is None:
            return None
        if isinstance(pair, dict):
            prompt, answer = pair["prompt"], pair["answer"]
        else:
            prompt, answer = pair.group("prompt"), pair.group("answer")
        prompt = prompt.strip()
        answer = answer.strip()
        if (len(prompt) < 2 or len(answer) < 2
                or len(prompt) > cls.MAX_FIELD_CHARS
                or len(answer) > cls.MAX_FIELD_CHARS):
            return None
        return {"prompt": prompt, "answer": answer}

    @classmethod
    def parse_natural_teaching_pair(cls, text: str) -> dict | None:
        """Recognize a natural question followed by its answer."""
        if len(text) > cls.MAX_FIELD_CHARS * 2:
            return None
        if cls.looks_like_code(text):
            return None
        marker = re.search(r"[?？]", text)
        if marker is None:
            return None
        prompt = text[:marker.start()].strip() + marker.group()
        answer = text[marker.end():].strip()
        if (not _NATURAL_QUESTION_RE.search(prompt)
                or len(prompt) < 2 or len(answer) < 2
                or len(prompt) > cls.MAX_FIELD_CHARS
                or len(answer) > cls.MAX_FIELD_CHARS):
            return None
        return {"prompt": prompt, "answer": answer}

    @staticmethod
    def looks_like_code(text: str) -> bool:
        return bool(_CODE_MARKER_RE.search(text))

    def learn_from_text(self, text: str) -> dict | None:
        pair = self.parse_teaching_text(text)
        if pair is None:
            return None
        return self.add(pair["prompt"], pair["answer"])

    @classmethod
    def parse_correction_text(cls, text: str) -> str | None:
        for pattern in _CORRECTION_PATTERNS:
            match = pattern.fullmatch(text)
            if match is None:
                continue
            answer = match.group("answer").strip()
            if pattern is _CORRECTION_PATTERNS[-1]:
                # "Actually, can you explain?" is a new question, not a lesson.
                if (answer.endswith(("?", "？"))
                        or re.match(
                            r"^(?:can|could|would|will|do|does|is|are|what|why|"
                            r"when|where|who|how)\b", answer, re.I)
                        or re.search(r"\b(?:mı|mi|mu|mü)\s*$", answer, re.I)):
                    continue
                if re.match(
                        r"^(?:thanks?\b|thank\s+you\b|no\s+thanks\b|"
                        r"teşekkür(?:ler|\s+ederim)?\b|sağ\s+ol(?:un)?\b|"
                        r"gerek\s+yok\b|istemiyorum\b)", answer, re.I):
                    continue
            if 2 <= len(answer) <= cls.MAX_FIELD_CHARS:
                return answer
        return None

    @staticmethod
    def parse_confirmation_text(text: str) -> str | None:
        """Recognize explicit feedback that confirms a previous answer."""
        for pattern, language in _CONFIRMATION_PATTERNS:
            if pattern.fullmatch(text):
                return language
        return None

    @staticmethod
    def parse_negative_feedback(text: str) -> str | None:
        """Recognize explicit feedback that rejects a previous answer."""
        for pattern, language in zip(
                _NEGATIVE_FEEDBACK_PATTERNS, ("tr", "en")):
            if pattern.fullmatch(text):
                return language
        return None

    def add(self, prompt: str, answer: str,
            source: str = "human", correction: bool = False,
            rejected_answers: list[str] | None = None) -> dict:
        prompt = prompt.strip()
        answer = answer.strip()
        if (len(prompt) < 2 or len(answer) < 2
                or len(prompt) > self.MAX_FIELD_CHARS
                or len(answer) > self.MAX_FIELD_CHARS):
            raise ValueError("teaching prompt and answer must each be 2–4000 characters")
        if source not in ("human", "human-confirmed"):
            raise ValueError("unsupported lesson source")
        if not isinstance(correction, bool):
            raise ValueError("correction must be a boolean")
        explicit_rejections = []
        if rejected_answers is not None:
            if not isinstance(rejected_answers, list):
                raise ValueError("rejected_answers must be a list")
            for rejected_answer in rejected_answers[:2]:
                if not isinstance(rejected_answer, str):
                    continue
                rejected_answer = rejected_answer.strip()
                if (2 <= len(rejected_answer) <= self.MAX_FIELD_CHARS
                        and self._key(rejected_answer) != self._key(answer)
                        and all(self._key(rejected_answer) != self._key(saved)
                                for saved in explicit_rejections)):
                    explicit_rejections.append(rejected_answer)

        with self._lock:
            prompt_key = self._key(prompt)
            answer_key = self._key(answer)
            alternatives = ()
            record_count = 0
            active_count = 0
            duplicate_found = False
            for example in self._iter_examples():
                record_count += 1
                if example.get("status", "active") != "superseded":
                    active_count += 1
                active = example.get("status", "active") == "active"
                if not active and example.get("superseded_reason") != "human_disputed":
                    continue
                forms = self.question_forms(example)
                if any(self._key(form) == prompt_key for form in forms):
                    prompt = forms[0]
                    alternatives = forms[1:] or alternatives
                    if active and self._key(example["answer"]) == answer_key:
                        duplicate_found = True
            if duplicate_found:
                return {"prompt": prompt, "answer": answer, "changed": False,
                        "superseded": 0, "example_count": active_count}

            new_example = {
                "prompt": prompt,
                "answer": answer,
                "source": source,
                "status": "active",
                "learned_at": datetime.now(timezone.utc).isoformat(),
            }
            if alternatives:
                new_example["alternatives"] = list(alternatives)
            prompt_key = self._key(prompt)
            temporary = self.path.with_suffix(".tmp")
            superseded_count = 0
            resolved_dispute_count = 0
            remaining_active = 0
            saved_rejections = list(explicit_rejections)
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for previous in self._iter_examples():
                        if (previous.get("status", "active") == "active"
                                and self._key(previous.get("prompt", "")) == prompt_key):
                            rejected_answer = previous.get("answer")
                            if (isinstance(rejected_answer, str)
                                    and self._key(rejected_answer) != answer_key
                                    and len(saved_rejections) < 2
                                    and all(self._key(rejected_answer) != self._key(saved)
                                            for saved in saved_rejections)):
                                saved_rejections.append(rejected_answer)
                            previous["status"] = "superseded"
                            previous["superseded_by"] = record_count + 1
                            previous["superseded_reason"] = "human_correction"
                            superseded_count += 1
                        elif (previous.get("status", "active") == "superseded"
                              and previous.get("superseded_reason") == "human_disputed"
                              and self._key(previous.get("prompt", "")) == prompt_key):
                            rejected_answer = previous.get("answer")
                            if (isinstance(rejected_answer, str)
                                    and self._key(rejected_answer) != answer_key
                                    and len(saved_rejections) < 2
                                    and all(self._key(rejected_answer) != self._key(saved)
                                            for saved in saved_rejections)):
                                saved_rejections.append(rejected_answer)
                            previous["superseded_reason"] = "human_correction_resolved"
                            previous["resolved_by"] = record_count + 1
                            resolved_dispute_count += 1
                        elif previous.get("status", "active") != "superseded":
                            remaining_active += 1
                        target.write(json.dumps(previous, ensure_ascii=False) + "\n")
                    is_correction = (correction or superseded_count > 0
                                     or resolved_dispute_count > 0)
                    if is_correction:
                        new_example["correction"] = True
                        new_example["replaces_count"] = (
                            superseded_count + resolved_dispute_count)
                    if saved_rejections:
                        # Keep only a tiny, explicit counterexample set. These
                        # answers were replaced by the user for this exact prompt.
                        new_example["rejected_answers"] = saved_rejections[:2]
                    target.write(json.dumps(new_example, ensure_ascii=False) + "\n")
                durable_replace(temporary, self.path)
                self._invalidate_caches()
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            return {"prompt": prompt, "answer": answer, "changed": True,
                    "superseded": superseded_count,
                    "example_count": remaining_active + 1,
                    "correction": (correction or superseded_count > 0
                                   or resolved_dispute_count > 0)}

    def confirm(self, prompt: str, answer: str) -> dict:
        """Persist a user-confirmed assistant answer as a supervised lesson."""
        prompt, answer = prompt.strip(), answer.strip()
        if (len(prompt) < 2 or len(answer) < 2
                or len(prompt) > self.MAX_FIELD_CHARS
                or len(answer) > self.MAX_FIELD_CHARS):
            raise ValueError("teaching prompt and answer must each be 2–4000 characters")

        prompt_key = self._key(prompt)
        answer_key = self._key(answer)
        now = datetime.now(timezone.utc).isoformat()
        temporary = self.path.with_suffix(".tmp")
        recorded = False
        confirmation_count = 0
        try:
            with self._lock:
                with temporary.open("w", encoding="utf-8") as target:
                    for example in self._iter_examples():
                        if (example.get("status", "active") == "active"
                                and any(self._key(form) == prompt_key
                                        for form in self.question_forms(example))
                                and self._key(example.get("answer", "")) == answer_key):
                            try:
                                confirmation_count = max(
                                    0, int(example.get("confirmation_count", 0))) + 1
                            except (TypeError, ValueError):
                                confirmation_count = 1
                            example["source"] = "human-confirmed"
                            example["confirmation_count"] = confirmation_count
                            example.setdefault("first_confirmed_at", now)
                            example["last_confirmed_at"] = now
                            recorded = True
                        target.write(json.dumps(example, ensure_ascii=False) + "\n")
                if recorded:
                    durable_replace(temporary, self.path)
                    self._invalidate_caches()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        if recorded:
            return {"prompt": prompt, "answer": answer, "changed": False,
                    "confirmation_recorded": True,
                    "confirmation_count": confirmation_count}
        temporary.unlink(missing_ok=True)
        return self.add(prompt, answer, source="human-confirmed")

    def mark_disputed(self, prompt: str, answer: str) -> int:
        """Retire or persist an answer the user explicitly rejected."""
        prompt, answer = prompt.strip(), answer.strip()
        if (not 2 <= len(prompt) <= self.MAX_FIELD_CHARS
                or not 2 <= len(answer) <= self.MAX_FIELD_CHARS):
            return 0
        prompt_key = self._key(prompt)
        answer_key = self._key(answer)
        now = datetime.now(timezone.utc).isoformat()
        temporary = self.path.with_suffix(".tmp")
        disputed_count = 0
        matching_dispute = False
        appended_dispute = False
        with self._lock:
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for example in self._iter_examples():
                        matches = any(self._key(form) == prompt_key
                                      for form in self.question_forms(example))
                        if (example.get("status", "active") == "active"
                                and matches
                                and self._key(example.get("answer", "")) == answer_key):
                            example["status"] = "superseded"
                            example["superseded_reason"] = "human_disputed"
                            example["disputed_at"] = now
                            disputed_count += 1
                            matching_dispute = True
                        elif (example.get("status", "active") == "superseded"
                              and example.get("superseded_reason") == "human_disputed"
                              and matches
                              and self._key(example.get("answer", "")) == answer_key):
                            matching_dispute = True
                        target.write(json.dumps(example, ensure_ascii=False) + "\n")
                    if not matching_dispute:
                        target.write(json.dumps({
                            "prompt": prompt,
                            "answer": answer,
                            "source": "human-rejected",
                            "status": "superseded",
                            "superseded_reason": "human_disputed",
                            "learned_at": now,
                            "disputed_at": now,
                        }, ensure_ascii=False) + "\n")
                        appended_dispute = True
                if disputed_count or appended_dispute:
                    durable_replace(temporary, self.path)
                    self._invalidate_caches()
            finally:
                temporary.unlink(missing_ok=True)
        return disputed_count

    def search_disputed(self, query: str,
                        min_score: float = _MIN_RECALL_SCORE) -> dict | None:
        """Find a strongly matching answer the user explicitly rejected."""
        query_key = self._key(query)
        contextual = self.split_contextual_prompt(query) is not None
        with self._lock:
            try:
                stat = self.path.stat()
                signature = (stat.st_mtime_ns, stat.st_ctime_ns,
                             stat.st_size, getattr(stat, "st_ino", 0))
            except OSError:
                signature = (0, 0, 0, 0)
            cache_key = (signature, "disputed", query_key, min_score)
            if cache_key in self._search_cache:
                self._search_cache.move_to_end(cache_key)
                return deepcopy(self._search_cache[cache_key])

            best = None
            second = None
            for example in self._iter_examples():
                if (example.get("status", "active") != "superseded"
                        or example.get("superseded_reason") != "human_disputed"):
                    continue
                scoped_example = self.split_contextual_prompt(example["prompt"]) is not None
                if scoped_example != contextual:
                    continue
                forms = self.question_forms(example)
                if contextual:
                    if not any(self._key(form) == query_key for form in forms):
                        continue
                    score = 1.0
                else:
                    score = max(self._prompt_similarity(query, form, query_key=query_key)
                                for form in forms)
                if score < min_score:
                    continue
                candidate = (score, example)
                if best is None or score > best[0]:
                    second, best = best, candidate
                elif second is None or score > second[0]:
                    second = candidate

            result = None
            if best is not None:
                ambiguous = (
                    second is not None
                    and best[0] - second[0] < _AMBIGUITY_MARGIN
                    and self._key(best[1].get("answer", ""))
                    != self._key(second[1].get("answer", "")))
                if not ambiguous:
                    result = {
                        "prompt": best[1].get("prompt", ""),
                        "answer": best[1].get("answer", ""),
                        "score": round(best[0], 3),
                        "direct_match": best[0] >= _MIN_RECALL_SCORE,
                        "status": "human_disputed",
                    }
            self._search_cache[cache_key] = deepcopy(result)
            self._search_cache.move_to_end(cache_key)
            while len(self._search_cache) > 64:
                self._search_cache.popitem(last=False)
            return deepcopy(result)

    def forget_prompt(self, prompt: str) -> bool:
        """Delete all saved answer revisions for one taught question."""
        prompt = prompt.strip()
        if len(prompt) < 2:
            return False
        temporary = self.path.with_suffix(".tmp")
        changed = False
        with self._lock:
            prompt_key = self._key(self.canonical_prompt(prompt))
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for example in self._iter_examples():
                        if self._key(example.get("prompt", "")) == prompt_key:
                            changed = True
                            continue
                        target.write(json.dumps(example, ensure_ascii=False) + "\n")
                if changed:
                    durable_replace(temporary, self.path)
                    self._invalidate_caches()
            finally:
                temporary.unlink(missing_ok=True)
        return changed

    def _source_index(self):
        from .lesson_transfer import index_source_lessons

        signature = self._lesson_signature()
        cache = self._source_transfer_cache
        if cache is None or cache[0] != signature:
            cache = (signature, index_source_lessons(self._iter_examples()))
            self._source_transfer_cache = cache
        return cache[1]

    def _find_source_frames(self, relations):
        from .lesson_transfer import iter_taught_relations

        index = self._source_index().frames
        if index is None:
            for example in iter_taught_relations(self._iter_examples()):
                if relations is None or example.frame.relation in relations:
                    yield example.frame
        elif relations is None:
            for frames in index.values():
                yield from frames
        else:
            for relation in relations:
                yield from index.get(relation, ())

    def transfer_from_context(self, context: str, question: str):
        from .lesson_transfer import infer_source_transfer

        with self._lock:
            return infer_source_transfer(context, question, self._find_source_frames)

    def answer_saved_chain(self, query, read_notes, topic: str | None):
        from .lesson_transfer import (
            current_relation_evidence, iter_taught_relations, resolve_source_chain, taught_chain_evidence,
        )

        def candidates(entity, forms, scope):
            if scope in (None, ""):
                index = self._source_index().examples
                examples = (iter_taught_relations(self._iter_examples()) if index is None else
                            index.get(entity, ()))
                yield from taught_chain_evidence(examples, entity, forms)
            yield from read_notes(entity, forms, scope)

        def read_edges(entity, forms, scope):
            return current_relation_evidence(
                read_notes(entity, forms, scope, revisions_only=True),
                candidates(entity, forms, scope))

        with self._lock:
            return resolve_source_chain(query, self._find_source_frames, read_edges, topic=topic, saved=True)

    def parse_relation_update(self, text: str, *, language: str | None = None):
        from .lesson_transfer import parse_relation_update

        with self._lock:
            return parse_relation_update(text, self._find_source_frames, language=language)

    def match_saved_relation_alias(self, text: str):
        from .lesson_transfer import match_saved_relation_alias

        with self._lock:
            return match_saved_relation_alias(text, self._find_source_frames)

    def active_examples(self, limit: int | None = 256) -> list[dict]:
        with self._lock:
            if limit is None:
                return deepcopy([
                    example for example in self._iter_examples()
                    if example.get("status", "active") == "active"
                ])
            limit = max(1, int(limit))
            active_count = sum(
                example.get("status", "active") == "active"
                for example in self._iter_examples()
            )
            if active_count <= limit:
                return deepcopy([
                    example for example in self._iter_examples()
                    if example.get("status", "active") == "active"
                ])

            recent_count = max(1, limit // 2)
            older_count = active_count - recent_count
            older_slots = limit - recent_count
            priority_slots = older_slots // 4
            uniform_indices = set()
            if older_slots >= older_count:
                uniform_indices.update(range(older_count))
            elif older_slots == 1:
                uniform_indices.add(older_count // 2)
            elif older_slots > 1:
                uniform_indices.update(
                    round(index * (older_count - 1) / (older_slots - 1))
                    for index in range(older_slots)
                )
            uniform_examples = {}
            priority_heap = []
            recent = deque(maxlen=recent_count)
            active_index = 0
            for example in self._iter_examples():
                if example.get("status", "active") != "active":
                    continue
                if active_index < older_count:
                    if active_index in uniform_indices:
                        uniform_examples[active_index] = example
                    priority = replay_priority(example)
                    if priority and priority_slots:
                        candidate = (priority, active_index, example)
                        if len(priority_heap) < priority_slots:
                            heapq.heappush(priority_heap, candidate)
                        elif candidate[:2] > priority_heap[0][:2]:
                            heapq.heapreplace(priority_heap, candidate)
                else:
                    recent.append(example)
                active_index += 1

            priority_examples = sorted(
                ((index, example) for _, index, example in priority_heap),
                key=lambda item: item[0],
            )
            priority_indices = {index for index, _ in priority_examples}
            uniform_pool = [
                (index, example)
                for index, example in sorted(uniform_examples.items())
                if index not in priority_indices
            ]
            uniform_slots = older_slots - len(priority_examples)
            if uniform_slots >= len(uniform_pool):
                selected_uniform = uniform_pool
            elif uniform_slots == 1:
                selected_uniform = [uniform_pool[len(uniform_pool) // 2]]
            elif uniform_slots > 1:
                selected_uniform = [
                    uniform_pool[round(
                        index * (len(uniform_pool) - 1) / (uniform_slots - 1))]
                    for index in range(uniform_slots)
                ]
            else:
                selected_uniform = []
            selected = [example for _, example in sorted(
                priority_examples + selected_uniform, key=lambda item: item[0])]
            selected.extend(recent)
            return deepcopy(selected)

    def memory_snapshot(self, recent_limit: int = 3) -> dict:
        """Summarize lesson memory without loading its full history into RAM."""
        recent_limit = max(0, int(recent_limit))
        with self._lock:
            try:
                stat = self.path.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
            except FileNotFoundError:
                signature = (0, 0)
            if (self._memory_snapshot_cache is not None
                    and signature == self._memory_snapshot_signature
                    and self._memory_snapshot_cache.get("recent_limit") == recent_limit):
                return deepcopy(self._memory_snapshot_cache["snapshot"])

            count = 0
            recent = deque(maxlen=recent_limit)
            for example in self._iter_examples():
                if example.get("status", "active") != "active":
                    continue
                count += 1
                if recent_limit:
                    recent.append(example)
            snapshot = {
                "example_count": count,
                "recent_examples": deepcopy(list(recent)),
            }
            try:
                stat = self.path.stat()
                final_signature = (stat.st_mtime_ns, stat.st_size)
            except FileNotFoundError:
                final_signature = (0, 0)
            if signature == final_signature:
                self._memory_snapshot_signature = final_signature
                self._memory_snapshot_cache = {
                    "recent_limit": recent_limit,
                    "snapshot": snapshot,
                }
            else:
                self._memory_snapshot_signature = None
                self._memory_snapshot_cache = None
            return deepcopy(snapshot)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        normalized = text.casefold().replace("ı", "i").replace("i\u0307", "i")
        normalized = re.sub(r"(?<=\w)['’](?:ta|te|da|de)\b", "", normalized)
        tokens = []
        for token in _WORD_RE.findall(normalized):
            if token in _QUERY_STOPWORDS or len(token) <= 1:
                continue
            token = stem_turkish_word(token, max_suffixes=2)
            if token not in _QUERY_STOPWORDS and len(token) > 1:
                tokens.append(token)
        if len(tokens) > _MAX_PROMPT_MATCH_TOKENS:
            half = _MAX_PROMPT_MATCH_TOKENS // 2
            return tokens[:half] + tokens[-half:]
        return tokens

    @staticmethod
    def _token_similarity(left: str, right: str) -> float:
        if right < left:
            left, right = right, left
        if len(left) <= 64 and len(right) <= 64:
            return BrainLessons._cached_token_similarity(left, right)
        return BrainLessons._compute_token_similarity(left, right)

    @staticmethod
    @lru_cache(maxsize=2048)
    def _cached_token_similarity(left: str, right: str) -> float:
        return BrainLessons._compute_token_similarity(left, right)

    @staticmethod
    def _compute_token_similarity(left: str, right: str) -> float:
        if left == right:
            return 1.0
        shorter, longer = sorted((left, right), key=len)
        if len(shorter) >= 4 and longer.startswith(shorter):
            return len(shorter) / len(longer)
        if max(len(left), len(right)) > _MAX_FUZZY_TOKEN_CHARS:
            return 0.0
        if min(len(left), len(right)) < 3:
            return 0.0
        left_grams = {left[index:index + 3]
                      for index in range(len(left) - 2)}
        right_grams = {right[index:index + 3]
                       for index in range(len(right) - 2)}
        overlap = len(left_grams & right_grams)
        return 2 * overlap / (len(left_grams) + len(right_grams))

    @classmethod
    def _prompt_similarity(cls, query: str, taught_prompt: str,
                           query_tokens: list[str] | None = None,
                           prompt_tokens: list[str] | None = None,
                           query_key: str | None = None,
                           prompt_key: str | None = None) -> float:
        if has_explicit_negation(query) != has_explicit_negation(taught_prompt):
            return 0.0
        query_key = query_key or " ".join(query.split()).casefold()
        prompt_key = prompt_key or " ".join(taught_prompt.split()).casefold()
        if query_key == prompt_key:
            return 1.0

        query_tokens = cls._tokens(query) if query_tokens is None else query_tokens
        prompt_tokens = (cls._tokens(taught_prompt) if prompt_tokens is None
                         else prompt_tokens)
        if not query_tokens or not prompt_tokens:
            return 0.0

        candidates = []
        for query_index, query_token in enumerate(query_tokens):
            for prompt_index, prompt_token in enumerate(prompt_tokens):
                similarity = cls._token_similarity(query_token, prompt_token)
                if similarity >= 0.34:
                    candidates.append(
                        (similarity, query_index, prompt_index))
        candidates.sort(reverse=True)
        used_query = set()
        used_prompt = set()
        matched_weight = 0.0
        for similarity, query_index, prompt_index in candidates:
            if query_index in used_query or prompt_index in used_prompt:
                continue
            used_query.add(query_index)
            used_prompt.add(prompt_index)
            matched_weight += similarity

        precision = matched_weight / len(query_tokens)
        recall = matched_weight / len(prompt_tokens)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def search(self, query: str,
               min_score: float = _MIN_RECALL_SCORE, *,
               report_context_missing: bool = False) -> dict | None:
        """Retrieve a durable lesson, caching a small set of recent lookups."""
        query_key = self._key(query)
        contextual = self.split_contextual_prompt(query) is not None
        # Retrieval searches the full durable lesson set; neural replay remains
        # deliberately bounded by active_examples()'s default 256-example limit.
        with self._lock:
            signature = self._lesson_signature()
            cache_key = (signature, query_key, min_score, report_context_missing)
            if cache_key in self._search_cache:
                self._search_cache.move_to_end(cache_key)
                return deepcopy(self._search_cache[cache_key])

            query_tokens = [] if contextual else self._tokens(query)
            query_token_set = set(query_tokens)

            def candidate_rank(candidate):
                score, example = candidate
                return (score + retrieval_reinforcement(example), score)

            def remember(result: dict | None) -> dict | None:
                self._search_cache[cache_key] = deepcopy(result)
                self._search_cache.move_to_end(cache_key)
                while len(self._search_cache) > 64:
                    self._search_cache.popitem(last=False)
                return deepcopy(result)

            def association_context(candidates, match_basis: str) -> list[dict]:
                related = []
                seen = set()
                for candidate in candidates:
                    if candidate is None:
                        continue
                    score, example = candidate
                    prompt = example.get("prompt", "")
                    answer = example.get("answer", "")
                    key = (self._key(prompt), self._key(answer))
                    if key in seen:
                        continue
                    seen.add(key)
                    related.append({
                        "prompt": prompt,
                        "answer": answer,
                        "source": example.get("source", "human"),
                        "score": round(score, 3),
                        "direct_match": False,
                        "match_basis": match_basis,
                    })
                return related[:2]

            best = None
            second = None
            answer_best = None
            answer_second = None
            exact_answer_key = None
            exact_conflict = False
            exact_example = None
            context_missing = False
            for example in self._iter_examples():
                if example.get("status", "active") != "active":
                    continue
                prompt = example.get("prompt", "")
                answer = example.get("answer", "")
                if not prompt or not answer:
                    continue
                scoped = self.split_contextual_prompt(prompt) is not None
                if scoped != contextual:
                    if scoped and report_context_missing and not context_missing:
                        for form in self.question_forms(example):
                            parts = self.split_contextual_prompt(form)
                            if parts is None:
                                continue
                            if (self._key(parts[1]) == query_key
                                    or self._prompt_similarity(
                                        query, parts[1],
                                        query_tokens=query_tokens,
                                        query_key=query_key,
                                    ) >= _MIN_RECALL_SCORE):
                                context_missing = True
                                break
                    continue
                forms = self.question_forms(example)
                if any(self._key(form) == query_key for form in forms):
                    answer_key = self._key(answer)
                    if exact_answer_key is None:
                        exact_answer_key = answer_key
                    elif answer_key != exact_answer_key:
                        exact_conflict = True
                    exact_example = example
                    continue

                # Exact matches always outrank fuzzy candidates. Keep scanning
                # for conflicting exact lessons, but skip their fuzzy scoring.
                if contextual or exact_example is not None or context_missing:
                    continue
                score = max(self._prompt_similarity(
                    query, form, query_tokens=query_tokens, query_key=query_key)
                    for form in forms)
                if score >= min_score:
                    candidate = (score, example)
                    if best is None or candidate_rank(candidate) > candidate_rank(best):
                        second, best = best, candidate
                    elif (second is None
                          or candidate_rank(candidate) > candidate_rank(second)):
                        second = candidate
                else:
                    # A query may describe a taught concept without resembling
                    # the original question. Keep answer-side matches as weak
                    # associations only; they must never become direct recalls.
                    answer_tokens = self._tokens(answer)
                    if query_token_set.isdisjoint(answer_tokens):
                        continue
                    answer_score = self._prompt_similarity(
                        query, answer, query_tokens=query_tokens,
                        prompt_tokens=answer_tokens,
                    )
                    if answer_score >= min_score:
                        candidate = (answer_score, example)
                        if (answer_best is None
                                or candidate_rank(candidate)
                                > candidate_rank(answer_best)):
                            answer_second, answer_best = answer_best, candidate
                        elif (answer_second is None
                              or candidate_rank(candidate)
                              > candidate_rank(answer_second)):
                            answer_second = candidate

            if exact_example is not None:
                if exact_conflict or min_score > 1:
                    return remember(None)
                return remember({
                    "prompt": exact_example.get("prompt", ""),
                    "answer": exact_example.get("answer", ""),
                    "source": exact_example.get("source", "human"),
                    "score": 1.0, "direct_match": True,
                    "exact_match": True,
                    "match_basis": "prompt",
                    "learned_at": exact_example.get("learned_at", ""),
                })
            if context_missing:
                return remember({"context_required": True})
            if best is not None:
                if (second is not None
                        and (candidate_rank(best)[0]
                             - candidate_rank(second)[0]) < _AMBIGUITY_MARGIN
                        and self._key(best[1].get("answer", ""))
                        != self._key(second[1].get("answer", ""))):
                    return remember(None)
                result = {
                    "prompt": best[1].get("prompt", ""),
                    "answer": best[1].get("answer", ""),
                    "source": best[1].get("source", "human"),
                    "score": round(best[0], 3),
                    "direct_match": best[0] >= _MIN_RECALL_SCORE,
                    "match_basis": "prompt",
                }
                if best[0] < _MIN_RECALL_SCORE:
                    result["related_examples"] = association_context(
                        (best, second), "prompt")
                return remember(result)
            if answer_best is None:
                return remember(None)
            if (answer_second is not None
                    and answer_best[0] - answer_second[0] < _AMBIGUITY_MARGIN
                    and self._key(answer_best[1].get("answer", ""))
                    != self._key(answer_second[1].get("answer", ""))):
                return remember(None)
            return remember({
                "prompt": answer_best[1].get("prompt", ""),
                "answer": answer_best[1].get("answer", ""),
                "source": answer_best[1].get("source", "human"),
                "score": round(answer_best[0], 3),
                "direct_match": False,
                "match_basis": "answer",
                "related_examples": association_context(
                    (answer_best, answer_second), "answer"),
            })

    def search_in_context(self, context: str, query: str,
                          min_score: float = _MIN_RECALL_SCORE, *,
                          include_disputed: bool = False) -> dict | None:
        """Find a taught answer only when its saved source passage also matches."""
        if (not isinstance(context, str) or not isinstance(query, str)
                or not 2 <= len(context.strip()) <= self.MAX_FIELD_CHARS
                or not 2 <= len(query.strip()) <= self.MAX_FIELD_CHARS
                or not isinstance(include_disputed, bool)):
            return None
        context_key = " ".join(context.split()).casefold()
        query = query.strip()
        query_key = self._key(query)
        query_tokens = self._tokens(query)
        if not query_tokens:
            return None
        with self._lock:
            signature = self._lesson_signature()
            cache_key = (signature, "source_context", context_key,
                         query_key, min_score, include_disputed)
            if cache_key in self._search_cache:
                self._search_cache.move_to_end(cache_key)
                return deepcopy(self._search_cache[cache_key])

            def remember(result):
                self._search_cache[cache_key] = deepcopy(result)
                self._search_cache.move_to_end(cache_key)
                while len(self._search_cache) > 64:
                    self._search_cache.popitem(last=False)
                return deepcopy(result)

            best = None
            second = None
            for example in self._iter_examples():
                active = example.get("status", "active") == "active"
                disputed = (example.get("status") == "superseded"
                            and example.get("superseded_reason") == "human_disputed")
                if not active and not (include_disputed and disputed):
                    continue
                for form in self.question_forms(example):
                    scoped = self.split_contextual_prompt(form)
                    if scoped is None:
                        continue
                    saved_context, saved_question = scoped
                    if " ".join(saved_context.split()).casefold() != context_key:
                        continue
                    score = self._prompt_similarity(
                        query, saved_question, query_tokens=query_tokens,
                        query_key=query_key,
                    )
                    if score < min_score:
                        continue
                    candidate = (score + retrieval_reinforcement(example),
                                 score, example,
                                 self._key(saved_question) == query_key)
                    if best is None or candidate[:2] > best[:2]:
                        second, best = best, candidate
                    elif second is None or candidate[:2] > second[:2]:
                        second = candidate

            if best is None:
                return remember(None)
            ambiguous = (
                second is not None
                and best[0] - second[0] < _AMBIGUITY_MARGIN
                and self._key(best[2].get("answer", ""))
                != self._key(second[2].get("answer", ""))
            )
            if ambiguous and not include_disputed:
                return remember({"status": "ambiguous", "ambiguous": True})
            example = best[2]
            is_disputed = (example.get("status") == "superseded"
                           and example.get("superseded_reason") == "human_disputed")
            return remember({
                "prompt": example.get("prompt", ""),
                "answer": example.get("answer", ""),
                "source": example.get("source", "human"),
                "status": "human_disputed" if is_disputed else "active",
                "ambiguous": ambiguous,
                "score": round(best[1], 3),
                "direct_match": best[1] >= _MIN_RECALL_SCORE,
                "exact_match": best[3],
                "match_basis": "source_context",
            })

    def search_topic_examples(self, topic: str,
                              limit: int = 3) -> list[dict]:
        """Find saved Q/A lessons that mention the requested topic."""
        if limit <= 0:
            return []
        query_tokens = set(self._tokens(topic))
        if not query_tokens:
            return []
        with self._lock:
            ranked = []
            for example in self._iter_examples():
                if example.get("status", "active") != "active":
                    continue
                answer = example.get("answer", "")
                text = " ".join((*self.question_forms(example), answer))
                example_tokens = set(self._tokens(text))
                matched = {
                    query_token for query_token in query_tokens
                    if any(self._token_similarity(query_token, token) >= 0.58
                           for token in example_tokens)
                }
                score = len(matched) / len(query_tokens)
                if score < 0.5:
                    continue
                boost = retrieval_reinforcement(example)
                ranked.append((score, boost, example.get("learned_at", ""), example))
                ranked.sort(key=lambda row: (row[0] + row[1], row[0], row[2]),
                            reverse=True)
                del ranked[limit:]
            return [dict(example, relevance=round(score, 3))
                    for score, _, _, example in ranked]

    @staticmethod
    def _active_count(examples: list[dict]) -> int:
        return sum(example.get("status", "active") == "active"
                   for example in examples)

    def _load(self) -> list[dict]:
        return list(self._iter_examples())

    def _iter_examples(self):
        """Stream validated lesson records without reading the file at once."""
        if not self.path.exists():
            return
        try:
            with self.path.open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if (not isinstance(item, dict)
                            or not isinstance(item.get("prompt"), str)
                            or not isinstance(item.get("answer"), str)):
                        raise ValueError(
                            f"invalid lesson record on line {line_number}")
                    yield item
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(
                f"Local brain lessons could not be read; original file kept: {self.path}"
            ) from exc

    def _save(self, examples: Iterable[dict]) -> None:
        temporary = self.path.with_suffix(".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as target:
                for item in examples:
                    target.write(json.dumps(item, ensure_ascii=False) + "\n")
            durable_replace(temporary, self.path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        self._invalidate_caches()
