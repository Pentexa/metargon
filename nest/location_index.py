"""Rebuildable disk index for structured notes in the JSONL facts file."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from typing import BinaryIO, TypeVar

from .lesson_transfer import MAX_RELATION_NOTE_LENGTH, relation_subjects, saved_note_evidence
from .location_reasoning import (
    LocationNote, LocationQuery, LocationResult, active_note_text, infer_location,
    location_key, read_location_note, scan_location_notes,
)
from .quantity_reasoning import QuantityNote, QuantityQuery, QuantityResult, infer_quantity, read_quantity_note
from .text_signals import unfenced_lines
from .rule_reasoning import RuleNote, RuleQuery, RuleResult, RuleRows, infer_rule, read_rule_note, rule_key


INDEX_NAME = "lora-location-index.sqlite3"
_VERSION = 10
_LOCATION, _CLASSIFICATION, _RULE, _QUANTITY, _RELATION_SOURCE, _RELATION_UPDATE = 1, 2, 3, 4, 5, 6
_Result = TypeVar("_Result")


class _IndexMiss(Exception):
    """The cached index does not match the open facts file."""


@dataclass(frozen=True)
class PassageNotes:
    """Structured statements supplied for one question."""

    statements: tuple[tuple[int, RuleNote], ...]
    placements: tuple[LocationNote, ...]
    quantities: tuple[QuantityNote, ...]

    @classmethod
    def read(cls, text: str) -> PassageNotes:
        statements = []
        placements = []
        quantities = []
        for line in unfenced_lines(text):
            for statement in re.split(r"(?<=\.)[ \t]+", line):
                fact = {"text": statement}
                rule = read_rule_note(fact)
                if rule is not None:
                    statements.append((len(statements), rule))
                location = read_location_note(fact)
                if location is not None:
                    placements.append(location)
                quantity = read_quantity_note(fact)
                if quantity is not None:
                    quantities.append(quantity)
        return cls(tuple(statements), tuple(placements), tuple(quantities))

    def read_subject(self, subject: str, _scope: str | None, _find_scope: bool) -> RuleRows:
        return ((offset, note) for offset, note in self.statements if note.subject == subject)

    def read_rules(self, labels: tuple[str, ...]) -> RuleRows:
        # A supplied copy is the witness when it duplicates a saved rule.
        return ((offset - len(self.statements), note) for offset, note in self.statements
                if note.subject is None and note.kind in labels)

    def read_locations(self, subjects: tuple[str, ...], _scope: str | None) -> Iterator[LocationNote]:
        return (note for note in self.placements if location_key(note.subject) in subjects)


def _signature(source: BinaryIO) -> str:
    info = os.fstat(source.fileno())
    return repr((_VERSION, info.st_dev, info.st_ino, info.st_size,
                 info.st_mtime_ns, info.st_ctime_ns))


def _digest(key: str) -> bytes:
    return hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()


def _records(source: BinaryIO | None, decode: Callable[[bytes], dict]
             ) -> Iterator[tuple[int, dict]]:
    if source is None:
        return
    source.seek(0)
    offset = 0
    while True:
        line = source.readline()
        if not line:
            break
        if line.strip():
            yield offset, decode(line)
        offset += len(line)


def _index_rows(source: BinaryIO, decode: Callable[[bytes], dict]):
    for offset, fact in _records(source, decode):
        location = read_location_note(fact)
        if location is not None:
            yield (_LOCATION, _digest(location_key(location.subject)),
                   _digest(location.topic), offset)
        statement = read_rule_note(fact)
        if statement is not None:
            category = _RULE if statement.subject is None else _CLASSIFICATION
            name = statement.kind if statement.subject is None else statement.subject
            yield category, _digest(name), _digest(statement.topic), offset
        quantity = read_quantity_note(fact)
        if quantity is not None:
            yield _QUANTITY, _digest(quantity.subject), _digest(quantity.topic), offset
        text = active_note_text(fact, MAX_RELATION_NOTE_LENGTH)
        if text is not None:
            scope = _digest(location_key(fact.get("topic") or ""))
            for subject in relation_subjects(text):
                head = _digest(subject)
                yield _RELATION_SOURCE, head, scope, offset
                if isinstance(fact.get("relation_revision"), list):
                    yield _RELATION_UPDATE, head, scope, offset


def _rebuild(path: Path, source: BinaryIO, signature: str,
             decode: Callable[[bytes], dict]) -> None:
    with TemporaryDirectory(prefix="lora-location-", dir=path.parent) as directory:
        staged = Path(directory) / INDEX_NAME
        with closing(sqlite3.connect(staged)) as connection, connection:
            connection.execute("PRAGMA cache_size = -1024")
            connection.execute("CREATE TABLE metadata (signature TEXT NOT NULL)")
            connection.execute("""
                CREATE TABLE notes (
                    category INTEGER NOT NULL,
                    name BLOB NOT NULL,
                    scope BLOB NOT NULL,
                    offset INTEGER NOT NULL,
                    PRIMARY KEY (category, name, scope, offset)
                ) WITHOUT ROWID
            """)
            connection.executemany("INSERT INTO notes VALUES (?, ?, ?, ?)",
                                   _index_rows(source, decode))
            connection.execute("INSERT INTO metadata VALUES (?)", (signature,))
        if _signature(source) != signature:
            raise _IndexMiss()
        staged.replace(path)


def _indexed_records(connection: sqlite3.Connection, source: BinaryIO,
                     decode: Callable[[bytes], dict], category: int,
                     names: tuple[str, ...], topic: str | None,
                     find_scope: bool = False) -> Iterator[tuple[int, dict]]:
    placeholders = ", ".join("?" for _ in names)
    offset_column = "MIN(offset)" if find_scope else "offset"
    sql = f"SELECT {offset_column} FROM notes WHERE category = ? AND name IN ({placeholders})"
    args = [category, *(_digest(name) for name in names)]
    if topic is not None:
        sql += " AND scope = ?"
        args.append(_digest(topic))
    if find_scope:
        sql += " GROUP BY scope ORDER BY MIN(offset) LIMIT 2"
    else:
        sql += " ORDER BY name, scope, offset"
    for (offset,) in connection.execute(sql, args):
        if type(offset) is not int or offset < 0:
            raise _IndexMiss()
        source.seek(offset)
        try:
            fact = decode(source.readline())
        except ValueError as exc:
            raise _IndexMiss() from exc
        yield offset, fact


def _indexed_locations(connection: sqlite3.Connection, source: BinaryIO,
                       decode: Callable[[bytes], dict], subjects: tuple[str, ...],
                       topic: str | None) -> Iterator[LocationNote]:
    for _, fact in _indexed_records(connection, source, decode, _LOCATION, subjects, topic):
        note = read_location_note(fact)
        if (note is None or location_key(note.subject) not in subjects
                or (topic is not None and note.topic != topic)):
            raise _IndexMiss()
        yield note


def _rule_notes(records: Iterator[tuple[int, dict]], category: int,
                names: tuple[str, ...], topic: str | None, *, indexed: bool) -> RuleRows:
    names_set = set(names)
    for offset, fact in records:
        note = read_rule_note(fact)
        if note is not None and (topic is None or note.topic == topic):
            if category == _RULE and note.subject is None and note.kind in names_set:
                yield offset, note
                continue
            if category == _CLASSIFICATION and note.subject in names_set:
                yield offset, note
                continue
        if indexed:
            raise _IndexMiss()


def _query_index(path: Path, source: BinaryIO, signature: str,
                 answer: Callable[[sqlite3.Connection, BinaryIO], _Result]) -> _Result:
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True,
                                 timeout=0.2)) as connection:
        connection.execute("PRAGMA cache_size = -256")
        row = connection.execute("SELECT signature FROM metadata").fetchone()
        if row != (signature,):
            raise _IndexMiss()
        return answer(connection, source)


def _answer_from_file(
    facts_path: Path, decode: Callable[[bytes], dict],
    indexed: Callable[[sqlite3.Connection, BinaryIO], _Result],
    scan: Callable[[BinaryIO | None], _Result],
) -> _Result:
    """Read one snapshot of the facts file and fall back to scanning on index errors."""
    try:
        source = facts_path.open("rb")
    except FileNotFoundError:
        return scan(None)
    with source:
        index_path = facts_path.with_name(INDEX_NAME)
        signature = _signature(source)
        try:
            return _query_index(index_path, source, signature, indexed)
        except (sqlite3.Error, OSError, _IndexMiss):
            pass
        try:
            _rebuild(index_path, source, signature, decode)
            return _query_index(index_path, source, signature, indexed)
        except (sqlite3.Error, OSError, _IndexMiss):
            return scan(source)


def answer_location_from_file(facts_path: Path, query: LocationQuery,
                              topic: str | None, decode: Callable[[bytes], dict]
                              ) -> LocationResult | None:
    def indexed(connection, source):
        return infer_location(query, lambda subjects, scope: _indexed_locations(
            connection, source, decode, subjects, scope), topic)

    def scan(source):
        return infer_location(query, lambda subjects, scope: scan_location_notes(
            (fact for _, fact in _records(source, decode)), subjects, scope), topic)

    return _answer_from_file(facts_path, decode, indexed, scan)


def answer_quantity_from_file(facts_path: Path, query: QuantityQuery,
                              topic: str | None, decode: Callable[[bytes], dict]) -> QuantityResult:
    if not query.subjects:
        return infer_quantity(query, ())
    subjects = tuple(location_key(label) for label in query.subjects)
    scope = location_key(topic) if topic is not None else None

    def notes(records, indexed):
        for _, fact in records:
            note = read_quantity_note(fact)
            if (note is not None and note.subject in subjects
                    and (scope is None or note.topic == scope)):
                yield note
            elif indexed:
                raise _IndexMiss()

    def indexed(connection, source):
        records = _indexed_records(connection, source, decode, _QUANTITY, subjects, scope)
        return infer_quantity(query, notes(records, indexed=True))

    def scan(source):
        return infer_quantity(query, notes(_records(source, decode), indexed=False))

    return _answer_from_file(facts_path, decode, indexed, scan)


def answer_learned_chain_from_file(facts_path: Path, query, lessons, topic: str | None,
                                   decode: Callable[[bytes], dict]):
    """Resolve a chain from one snapshot of the active personal notes."""
    scope = location_key(topic) if topic is not None else None

    def evidence(records, entity, forms, selected_scope, *, indexed, revisions_only):
        for _, fact in records:
            stored_form = fact.get("relation_revision")
            if revisions_only and not isinstance(stored_form, list):
                if indexed:
                    raise _IndexMiss()
                continue
            text = active_note_text(fact, MAX_RELATION_NOTE_LENGTH)
            fact_scope = location_key(fact.get("topic") or "")
            if (text is not None and (selected_scope is None or fact_scope == selected_scope)
                    and entity[0] in relation_subjects(text)):
                stamp = fact.get("learned_at")
                selected_forms = ([form for form in forms if [list(part) for part in form] == stored_form]
                                  if revisions_only else forms)
                yield from saved_note_evidence(
                    text, entity, selected_forms, fact_scope, stamp if isinstance(stamp, str) else "")
            elif indexed:
                raise _IndexMiss()

    def indexed(connection, source):
        def read(entity, forms, selected_scope, *, revisions_only=False):
            category = _RELATION_UPDATE if revisions_only else _RELATION_SOURCE
            records = _indexed_records(connection, source, decode, category,
                                       (entity[0],), selected_scope)
            return evidence(records, entity, forms, selected_scope,
                            indexed=True, revisions_only=revisions_only)

        return lessons.answer_saved_chain(query, read, scope)

    def scan(source):
        def read(entity, forms, selected_scope, *, revisions_only=False):
            return evidence(_records(source, decode), entity, forms, selected_scope,
                            indexed=False, revisions_only=revisions_only)

        return lessons.answer_saved_chain(query, read, scope)

    return _answer_from_file(facts_path, decode, indexed, scan)


def answer_rule_from_file(facts_path: Path, query: RuleQuery,
                          topic: str | None, decode: Callable[[bytes], dict],
                          *, passage: PassageNotes | None = None,
                          ) -> RuleResult | None:
    assumption = query.assumption
    origin = location_key(query.subject)
    projected_chains: dict[str, LocationResult | None] = {}

    def placement(container, scope, read_notes):
        location_query = LocationQuery(query.subject, container, query.language)
        if assumption is None or not assumption.location:
            return infer_location(location_query, read_notes, scope, verify_chain=passage is not None)

        # A hypothetical move replaces only this subject's outgoing placements.
        projected = LocationNote(query.subject, assumption.label, "", scope, assumption.negative)
        if projected.negated:
            if container == location_key(projected.target):
                return LocationResult("denied", evidence=(projected,))
            return LocationResult("unknown")

        def projected_notes(names, note_scope):
            if origin in names:
                yield projected
                names = tuple(name for name in names if name != origin)
            if names:
                yield from read_notes(names, note_scope)

        # Check the chain beyond the assumed container too, since moving an
        # object into its own descendant can otherwise look valid at the first edge.
        if scope not in projected_chains:
            projected_chains[scope] = infer_location(
                LocationQuery(query.subject, None, query.language), projected_notes, scope)
        result = projected_chains[scope]
        if result is None or result.status != "found":
            return result
        for index, note in enumerate(result.chain):
            if location_key(note.target) == container:
                return LocationResult("found", result.chain[:index + 1])
        return LocationResult("unknown", result.chain)

    def solve(read_subject, read_saved_rules, read_locations):
        active_topic = topic
        read_rules = read_saved_rules
        if passage is not None:
            read_subject = passage.read_subject
            read_locations = passage.read_locations
            active_topic = None
            saved_scope = rule_key(topic or "")

            def read_rules(kinds, _passage_scope):
                yield from passage.read_rules(kinds)
                yield from read_saved_rules(kinds, saved_scope)

        return infer_rule(query, read_subject, read_rules,
                          lambda container, scope: placement(container, scope, read_locations),
                          active_topic)

    def indexed(connection, source):
        def notes(category, names, scope, find_scope=False):
            records = _indexed_records(connection, source, decode, category,
                                       names, scope, find_scope)
            return _rule_notes(records, category, names, scope, indexed=True)

        def locations(names, scope):
            return _indexed_locations(connection, source, decode, names, scope)

        return solve(lambda subject, scope, first: notes(_CLASSIFICATION, (subject,), scope, first),
                     lambda kinds, scope: notes(_RULE, kinds, scope), locations)

    def scan(source):
        def locations(names, scope):
            return scan_location_notes((fact for _, fact in _records(source, decode)), names, scope)

        return solve(lambda subject, scope, _: _rule_notes(
                         _records(source, decode), _CLASSIFICATION, (subject,), scope, indexed=False),
                     lambda kinds, scope: _rule_notes(
                         _records(source, decode), _RULE, kinds, scope, indexed=False), locations)

    return _answer_from_file(facts_path, decode, indexed, scan)
