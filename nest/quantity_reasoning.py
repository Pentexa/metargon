"""Exact arithmetic over item counts supplied or taught in notes."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
import re

from .learning_cache import register_learning_cache_clearer
from .location_reasoning import active_note_text, location_key


_LABEL = r"[\w][\w '’\-]{0,79}?"
_AMOUNT = r"(?P<amount>[0-9]{1,12})\s+(?P<unit>" + _LABEL + r")"
_TR_LOCATIVE = r"['’]?(?:da|de|ta|te)"
_NOTES = tuple((re.compile(pattern, re.I), language) for pattern, language in (
    (rf"(?P<first>{_LABEL})\s+(?:has|contains|holds)\s+{_AMOUNT}", "en"),
    (rf"(?P<first>{_LABEL})\s+{_AMOUNT}\s+içerir", "tr"),
    (rf"(?P<first>{_LABEL}){_TR_LOCATIVE}\s+{_AMOUNT}\s+var", "tr"),
))
_QUERIES = tuple((re.compile(pattern + r"\s*\??", re.I), language, operation)
                 for pattern, language, operation in (
    (rf"(?P<first>{_LABEL})\s+ile\s+(?P<second>{_LABEL})\s+arasında\s+kaç\s+"
     rf"(?P<unit>{_LABEL})\s+fark\s+var", "tr", "difference"),
    (rf"(?P<first>{_LABEL})\s+m[ıiuü]\s+yoksa\s+(?P<second>{_LABEL})\s+m[ıiuü]\s+"
     rf"daha\s+(?:çok|fazla)\s+(?P<unit>{_LABEL})\s+içerir", "tr", "compare"),
    (rf"(?P<group>.+?)\s+toplam\s+kaç\s+(?P<unit>{_LABEL})\s+içerir", "tr", "sum"),
    (rf"(?P<group>.+?){_TR_LOCATIVE}\s+toplam\s+kaç\s+(?P<unit>{_LABEL})\s+var", "tr", "sum"),
    (rf"toplam\s+kaç\s+(?P<unit>{_LABEL})\s+var", "tr", "sum"),
    (rf"(?P<first>{_LABEL})\s+(?:toplam\s+)?kaç\s+(?P<unit>{_LABEL})\s+içerir", "tr", "count"),
    (rf"(?P<first>{_LABEL}){_TR_LOCATIVE}\s+(?:toplam\s+)?kaç\s+(?P<unit>{_LABEL})\s+var", "tr", "count"),
    (rf"how\s+many\s+(?P<unit>{_LABEL})\s+does\s+(?P<first>{_LABEL})\s+"
     r"(?:have|contain|hold)", "en", "count"),
    (rf"how\s+many\s+(?P<unit>{_LABEL})\s+do\s+(?P<group>.+?)\s+"
     r"(?:have|contain|hold)\s+in\s+total", "en", "sum"),
    (rf"how\s+many\s+(?P<unit>{_LABEL})\s+are\s+listed\s+in\s+total", "en", "sum"),
    (rf"what\s+is\s+the\s+difference\s+in\s+(?P<unit>{_LABEL})\s+between\s+"
     rf"(?P<first>{_LABEL})\s+and\s+(?P<second>{_LABEL})", "en", "difference"),
    (rf"which\s+has\s+more\s+(?P<unit>{_LABEL})\s*,\s*(?P<first>{_LABEL})\s+or\s+"
     rf"(?P<second>{_LABEL})", "en", "compare"),
))
_WHOLE_LABEL = re.compile(_LABEL)
_QUALIFIED = re.compile(
    r"\b(?:and|or|if|about|roughly|around|not|never|at least|at most|more than|"
    r"ve|veya|yahut|ise|yaklaşık|tahminen|değil|en az|en çok|daha az|daha fazla)\b", re.I)
_NUMBER = re.compile(r"\b[0-9]{1,12}\s+")
_QUERY_MARKER = re.compile(r"\b(?:kaç|how\s+many|difference|more|daha\s+(?:çok|fazla))\b", re.I)
_MAX_SUBJECTS = 8


def _plain_label(label: str) -> bool:
    return _WHOLE_LABEL.fullmatch(label) is not None and not _QUALIFIED.search(label)


def _unit_key(unit: str, language: str) -> str:
    key = location_key(unit)
    if language == "en":
        if key.endswith("ies") and len(key) > 3:
            return key[:-3] + "y"
        if key.endswith(("ches", "shes", "sses", "xes", "zes")):
            return key[:-2]
        if key.endswith("s") and not key.endswith(("ss", "us", "is")):
            return key[:-1]
    return key


@dataclass(frozen=True)
class QuantityQuery:
    subjects: tuple[str, ...]
    unit: str
    operation: str
    language: str


def parse_quantity_query(text: str) -> QuantityQuery | None:
    text = text.strip()
    if len(text) > 780 or not _QUERY_MARKER.search(text):
        return None
    for pattern, language, operation in _QUERIES:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        fields = match.groupdict()
        if fields.get("group"):
            joiner = "and" if language == "en" else "ve"
            subjects = tuple(part.strip() for part in re.split(
                rf"\s*,\s*(?:{joiner}\s+)?|\s+{joiner}\s+", fields["group"], flags=re.I))
            if len(subjects) < 2:
                continue
        else:
            subjects = tuple(fields[name].strip() for name in ("first", "second") if name in fields)
        unit = fields["unit"].strip()
        if all(_plain_label(label) for label in (*subjects, unit)):
            return QuantityQuery(subjects, unit, operation, language)
    return None


@dataclass(frozen=True)
class QuantityNote:
    subject: str
    unit: str
    amount: int
    text: str
    topic: str


@lru_cache(maxsize=512)
def _parse_note(text: str) -> tuple[str, str, int] | None:
    for pattern, language in _NOTES:
        match = pattern.fullmatch(text.removesuffix("."))
        if match is not None:
            subject, unit = match["first"].strip(), match["unit"].strip()
            if _plain_label(subject) and _plain_label(unit):
                return location_key(subject), _unit_key(unit, language), int(match["amount"])
    return None


register_learning_cache_clearer("quantity-note-patterns", _parse_note.cache_clear)


def read_quantity_note(fact: dict) -> QuantityNote | None:
    text = active_note_text(fact, 220)
    if text is None or not _NUMBER.search(text):
        return None
    note = _parse_note(text)
    return QuantityNote(*note, text, location_key(fact.get("topic") or "")) if note else None


def replaces_quantity(new: QuantityNote, old: QuantityNote) -> bool:
    return (new.subject, new.unit, new.topic) == (old.subject, old.unit, old.topic)


@dataclass(frozen=True)
class QuantityResult:
    status: str
    value: int | None = None
    winner: str | None = None
    evidence: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


def infer_quantity(query: QuantityQuery, notes: Iterable[QuantityNote], *,
                   supplied: bool = False) -> QuantityResult:
    requested = {location_key(subject): subject for subject in query.subjects}
    if not requested and not supplied:
        return QuantityResult("needs_subjects")
    if len(requested) != len(query.subjects):
        return QuantityResult("duplicate_subject")
    if len(requested) > _MAX_SUBJECTS:
        return QuantityResult("limit")

    unit = _unit_key(query.unit, query.language)
    found: dict[str, QuantityNote] = {}
    scope = None
    conflict = ()
    for note in notes:
        if note.unit != unit or (requested and note.subject not in requested):
            continue
        if scope is None:
            scope = note.topic
        elif scope != note.topic:
            return QuantityResult("ambiguous_topic")
        previous = found.get(note.subject)
        if not conflict and previous is not None and previous.amount != note.amount:
            conflict = (previous.text, note.text)
        found.setdefault(note.subject, note)
        if len(found) > _MAX_SUBJECTS:
            return QuantityResult("limit")

    if conflict:
        return QuantityResult("conflict", evidence=conflict)
    missing = tuple(label for key, label in requested.items() if key not in found)
    if missing or not found:
        return QuantityResult("missing", evidence=tuple(note.text for note in found.values()), missing=missing)

    operands = [found[key] for key in requested or found]
    evidence = tuple(note.text for note in operands)
    amounts = [note.amount for note in operands]
    if query.operation in {"count", "sum"}:
        return QuantityResult("found", value=sum(amounts), evidence=evidence)
    left, right = amounts
    if query.operation == "difference":
        return QuantityResult("found", value=abs(left - right), evidence=evidence)
    if left == right:
        return QuantityResult("found", value=left, evidence=evidence)
    winner = query.subjects[0 if left > right else 1]
    return QuantityResult("found", winner=winner, evidence=evidence)
