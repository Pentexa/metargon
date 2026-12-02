"""Bounded containment reasoning over the user's active teaching notes."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from .learning_cache import register_learning_cache_clearer


_ENTITY = r"[\w][\w '’\-]{0,79}?"
_QUESTION_PATTERNS = (
    (r"where\s+is\s+(?P<subject>{entity})", "en"),
    (r"is\s+(?P<subject>{entity})\s+inside\s+(?P<target>{entity})", "en"),
    (r"(?P<subject>{entity})\s+nerede", "tr"),
    (r"(?P<subject>{entity})\s*,\s*(?P<target>{entity})\s+içinde\s+mi", "tr"),
)
_STATEMENT_PATTERNS = tuple(re.compile(pattern.format(entity=_ENTITY), re.I) for pattern in (
    r"(?P<subject>{entity})\s+is\s+(?P<negated>not\s+)?inside\s+(?P<target>{entity})",
    r"(?P<subject>{entity})\s*,\s*(?P<target>{entity})\s+içinde(?P<negated>\s+değil)?",
))
_STATEMENT_MARKER = re.compile(r"inside|içinde", re.I)
_QUESTIONS = tuple(
    (re.compile(pattern.format(entity=_ENTITY) + r"\s*\??", re.I), language)
    for pattern, language in _QUESTION_PATTERNS
)
# Do not use conjunctions, hypotheticals, or negation inside an entity name.
_QUALIFIER = re.compile(
    r"\b(?:if|then|or|and|maybe|probably|perhaps|not|never|unless|"
    r"eğer|ise|veya|ve|yahut|belki|değil|asla)\b", re.I)
MAX_LOCATION_LINKS = 6


def location_key(label: str) -> str:
    normalized = unicodedata.normalize("NFC", label).casefold()
    return " ".join(normalized.replace("i\u0307", "i").split())


def _labels(match: re.Match) -> tuple[str, str | None] | None:
    subject = " ".join(match["subject"].split())
    target_value = match.groupdict().get("target")
    target = " ".join(target_value.split()) if target_value else None
    for label in (subject, target):
        if label and _QUALIFIER.search(label):
            return None
    return subject, target


@dataclass(frozen=True)
class LocationQuery:
    subject: str
    target: str | None
    language: str


def parse_location_query(text: str) -> LocationQuery | None:
    text = text.strip()
    if len(text) > 200:
        return None
    for pattern, language in _QUESTIONS:
        match = pattern.fullmatch(text)
        labels = _labels(match) if match else None
        if labels:
            return LocationQuery(*labels, language)
    return None


@dataclass(frozen=True)
class LocationNote:
    subject: str
    target: str
    text: str
    topic: str
    negated: bool


@dataclass(frozen=True)
class LocationResult:
    status: str
    chain: tuple[LocationNote, ...] = ()
    evidence: tuple[LocationNote, ...] = ()


@lru_cache(maxsize=512)
def _parse_statement(text: str) -> tuple[str, str, bool] | None:
    if not _STATEMENT_MARKER.search(text):
        return None
    for pattern in _STATEMENT_PATTERNS:
        match = pattern.fullmatch(text.removesuffix("."))
        labels = _labels(match) if match else None
        if labels:
            subject, target = labels
            if target is not None:
                return subject, target, bool(match["negated"])
    return None


register_learning_cache_clearer("location-note-patterns", _parse_statement.cache_clear)


def active_note_text(fact: dict, max_length: int) -> str | None:
    """Only read active human teaching notes as structured evidence."""
    if (fact.get("status", "active") != "active"
            or fact.get("source", "human") != "human"
            or fact.get("content_kind") == "code"
            or (fact.get("teaching_group_id") and fact.get("source_chunk_count") != 1)):
        return None
    text = fact["text"].strip()
    return text if len(text) <= max_length else None


def read_location_note(fact: dict) -> LocationNote | None:
    text = active_note_text(fact, 200)
    if text is None:
        return None
    parts = _parse_statement(text)
    if parts is None:
        return None
    subject, target, negated = parts
    return LocationNote(subject, target, text, location_key(fact.get("topic") or ""), negated)


def replaces_location(new: LocationNote, old: LocationNote) -> bool:
    """Replace the subject's placement or retract one specific relation."""
    return (new.topic == old.topic and location_key(new.subject) == location_key(old.subject)
            and (location_key(new.target) == location_key(old.target)
                 or not (new.negated or old.negated)))


def scan_location_notes(facts: Iterable[dict], subjects: tuple[str, ...],
                        topic: str | None) -> Iterable[LocationNote]:
    """Look up a subject directly in the facts file when no index is available."""
    for fact in facts:
        if topic is not None and location_key(fact.get("topic") or "") != topic:
            continue
        note = read_location_note(fact)
        if note is not None and location_key(note.subject) in subjects:
            yield note


def infer_location(query: LocationQuery,
                   read_notes: Callable[[tuple[str, ...], str | None], Iterable[LocationNote]],
                   active_topic: str | None = None, *, verify_chain: bool = False,
                   ) -> LocationResult | None:
    """Follow a single containment chain within a lesson using bounded memory."""
    origin = location_key(query.subject)
    target = location_key(query.target) if query.target else None
    topic = location_key(active_topic) if active_topic is not None else None
    first_note = None
    for note in read_notes((origin,), topic):
        if first_note is None:
            first_note = note
        elif note.topic != first_note.topic:
            return LocationResult("ambiguous_topic", evidence=(first_note, note))
    if first_note is None:
        return LocationResult("unknown") if topic is not None else None

    topic = first_note.topic
    chain = []
    visited = [origin]
    explicit_denial = None
    reached_at = None
    for _ in range(MAX_LOCATION_LINKS):
        candidate = None
        for note in read_notes((visited[-1],), topic):
            container = location_key(note.target)
            if note.negated:
                if visited[-1] == origin and container == target:
                    explicit_denial = note
                continue
            if candidate is not None and container != location_key(candidate.target):
                return LocationResult("ambiguous_location", tuple(chain), (candidate, note))
            candidate = note
        if candidate is None:
            break
        if location_key(candidate.target) in visited:
            return LocationResult("cycle", tuple(chain), (candidate,))
        chain.append(candidate)
        visited.append(location_key(candidate.target))
        if visited[-1] == target:
            reached_at = len(chain)
            if not verify_chain:
                break

    # An active negative statement can contradict any inferred ancestor pair,
    # even when it is not the edge used to traverse the graph.
    ancestors = {inner: set(visited[index + 1:]) for index, inner in enumerate(visited[:-1])}
    if ancestors:
        for note in read_notes(tuple(ancestors), topic):
            if note.negated and location_key(note.target) in ancestors[location_key(note.subject)]:
                return LocationResult("contradiction", tuple(chain), (note,))

    if reached_at is not None:
        return LocationResult("found", tuple(chain[:reached_at]))
    if target is None and chain:
        return LocationResult("found", tuple(chain))
    if explicit_denial is not None:
        return LocationResult("denied", tuple(chain), (explicit_denial,))
    return LocationResult("unknown", tuple(chain))
