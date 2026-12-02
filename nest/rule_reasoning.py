"""Bounded inference over classifications and rules taught as personal notes."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
import re
import unicodedata

from .learning_cache import register_learning_cache_clearer
from .location_reasoning import LocationResult, active_note_text, read_location_note


_NAME = r"[\w][\w '’\-]{0,79}?"
_EN_FACT = re.compile(
    rf"(?P<subject>{_NAME})\s+is\s+(?P<neg>not\s+)?an?\s+(?P<kind>{_NAME})", re.I)
_TR_FACT = re.compile(
    rf"(?P<subject>{_NAME})\s+bir\s+(?P<kind>{_NAME})(?P<neg>\s+değil)?", re.I)
_EN_RULE_START = r"if\s+something\s+is\s+"
_EN_CLASS = rf"(?P<first_not>not\s+)?an?\s+(?P<first>{_NAME})"
_EN_LOCATION = rf"(?P<container_not>not\s+)?inside\s+(?P<container>{_NAME})"
_EN_AND = r"\s+and\s+(?:(?:it\s+)?is\s+)?"
_EN_RULE_END = rf"\s*,?\s+then\s+it\s+is\s+(?P<neg>not\s+)?an?\s+(?P<kind>{_NAME})"
_TR_RULE_START = r"(?:eğer\s+)?bir\s+şey\s+"
_TR_CLASS = rf"(?P<first>{_NAME})(?P<first_not>\s+değil)?"
_TR_LOCATION = rf"(?P<container>{_NAME})\s+içinde(?P<container_not>\s+değil)?"
_TR_AND = r"\s+ve\s+"
_TR_IF = r"(?:\s+ise|(?<=\sdeğil)se)"
_TR_RULE_END = rf"\s*,?\s+(?P<kind>{_NAME})\s+sayıl(?:ır|(?P<neg>maz))"
_RULE_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    _EN_RULE_START + _EN_CLASS + rf"(?:{_EN_AND}(?P<second_not>not\s+)?an?\s+(?P<second>{_NAME}))?"
    + _EN_RULE_END,
    _TR_RULE_START + _TR_CLASS + rf"(?:{_TR_AND}(?P<second>{_NAME})(?P<second_not>\s+değil)?)?"
    + _TR_IF + _TR_RULE_END,
    _EN_RULE_START + _EN_CLASS + _EN_AND + _EN_LOCATION + _EN_RULE_END,
    _EN_RULE_START + _EN_LOCATION + _EN_AND + _EN_CLASS + _EN_RULE_END,
    _TR_RULE_START + _TR_CLASS + _TR_AND + _TR_LOCATION
    + r"(?:\s+ise|(?<=\sdeğil)se|(?<=içinde)yse)" + _TR_RULE_END,
    _TR_RULE_START + _TR_LOCATION + _TR_AND + _TR_CLASS + _TR_IF + _TR_RULE_END,
))
_QUERIES = (
    (re.compile(rf"is\s+(?P<subject>{_NAME})\s+an?\s+(?P<kind>{_NAME})\s*\??", re.I), "en"),
    (re.compile(rf"(?P<subject>{_NAME})\s+bir\s+(?P<kind>{_NAME})\s+m[ıiuü]\s*\??", re.I), "tr"),
)
_TR_HYPOTHETICAL_END = rf"\s*,\s*(?:bir\s+)?(?P<kind>{_NAME})\s+(?:sayılır\s+mıydı|olur\s+muydu)\s*\??"
_HYPOTHETICAL_QUERIES = (
    (re.compile(rf"if\s+(?P<subject>{_NAME})\s+(?:were|was)\s+(?P<neg>not\s+)?"
                rf"(?:(?P<location>inside)\s+|an?\s+)(?P<assumption>{_NAME})\s*,\s*"
                rf"would\s+it\s+be\s+an?\s+(?P<kind>{_NAME})\s*\??", re.I), "en"),
    (re.compile(rf"(?:eğer\s+)?(?P<subject>{_NAME})\s+bir\s+(?P<assumption>{_NAME})"
                r"\s+ol(?P<neg>ma)?saydı" + _TR_HYPOTHETICAL_END, re.I), "tr"),
    (re.compile(rf"(?:eğer\s+)?(?P<subject>{_NAME})\s*,\s*(?P<assumption>{_NAME})"
                r"\s+(?P<location>içinde)\s+ol(?P<neg>ma)?saydı" + _TR_HYPOTHETICAL_END, re.I), "tr"),
)
_UNSAFE_LABEL = re.compile(
    r"\b(?:if|unless|and|or|then|maybe|probably|not|never|inside|"
    r"eğer|ise|ve|veya|belki|değil|değilse|içinde|içindeyse)\b", re.I)
_MAX_RULES = 128
_MAX_LITERALS = 64
_MAX_LOCATION_CHECKS = 16
_MAX_GAP_DEPTH = 6
_MAX_GAP_CALLS = 128
_MAX_GAP_ROUTES = 8
_MAX_MISSING_LABELS = 3


@dataclass(frozen=True, order=True)
class RuleCondition:
    label: str
    negative: bool = False
    location: bool = False

    @property
    def key(self) -> tuple[str, bool]:
        return self.label, self.location

    @property
    def question_key(self) -> tuple[str, bool]:
        return rule_key(self.label), self.location

    def opposite(self) -> RuleCondition:
        return replace(self, negative=not self.negative)


def rule_key(value: str) -> str:
    if not value:
        return ""
    return " ".join(unicodedata.normalize("NFC", value).casefold().replace("i\u0307", "i").split())


def _labels(*values: str | None) -> bool:
    return all(value is None or not _UNSAFE_LABEL.search(value) for value in values)


@dataclass(frozen=True)
class RuleQuery:
    subject: str
    kind: str
    language: str
    assumption: RuleCondition | None = None


def parse_rule_query(text: str) -> RuleQuery | None:
    text = text.strip()
    if len(text) > 320:
        return None
    for pattern, language in _HYPOTHETICAL_QUERIES:
        match = pattern.fullmatch(text)
        if match and _labels(match["subject"], match["kind"], match["assumption"]):
            condition = RuleCondition(match["assumption"].strip(), bool(match["neg"]),
                                      bool(match.groupdict().get("location")))
            return RuleQuery(match["subject"].strip(), match["kind"].strip(), language, condition)
    if len(text) > 180:
        return None
    for pattern, language in _QUERIES:
        match = pattern.fullmatch(text)
        if match and _labels(match["subject"], match["kind"]):
            return RuleQuery(match["subject"].strip(), match["kind"].strip(), language)
    return None


@dataclass(frozen=True)
class RuleNote:
    subject: str | None
    premises: tuple[RuleCondition, ...]
    kind: str
    negative: bool
    premise_labels: tuple[str, ...]
    text: str
    topic: str
    source_topic: str | None = None

    @property
    def literal(self) -> RuleCondition:
        return RuleCondition(self.kind, self.negative)


@lru_cache(maxsize=512)
def _parse_note(text: str) -> tuple[str | None, tuple[RuleCondition, ...], str, bool, tuple[str, ...]] | None:
    statement = text.removesuffix(".").rstrip()
    for pattern in _RULE_PATTERNS:
        match = pattern.fullmatch(statement)
        if not match:
            continue
        fields = match.groupdict()
        labels = {}
        for name in ("first", "second", "container"):
            label = fields.get(name)
            if label is not None:
                premise = RuleCondition(rule_key(label), bool(fields.get(f"{name}_not")),
                                        location=name == "container")
                labels[premise] = " ".join(label.split())
        if _labels(*labels.values(), match["kind"]):
            premises = tuple(sorted(labels))
            return (None, premises, rule_key(match["kind"]), match["neg"] is not None,
                    tuple(labels[premise] for premise in premises))
    for pattern in (_EN_FACT, _TR_FACT):
        match = pattern.fullmatch(statement)
        if match and _labels(match["subject"], match["kind"]):
            return (rule_key(match["subject"]), (), rule_key(match["kind"]),
                    match["neg"] is not None, ())
    return None


register_learning_cache_clearer("rule-note-patterns", _parse_note.cache_clear)


def read_rule_note(fact: dict) -> RuleNote | None:
    text = active_note_text(fact, 300)
    if text is None:
        return None
    parts = _parse_note(text)
    topic = fact.get("topic") or None
    return RuleNote(*parts, text, rule_key(topic or ""), topic) if parts else None


def condition_note_from_answer(text: str, query: RuleQuery, condition: RuleCondition) -> str | None:
    """Turn a short reply into a note or keep the user's matching statement."""
    response = rule_key(text.strip().rstrip(".!")).replace("’", "'")
    if response in {"evet", "evet, öyle", "yes", "yes, it is"}:
        return describe_rule_condition(query, condition, applies=True)
    if response in {"hayır", "hayir", "hayır, değil", "no", "no, it isn't", "no, it is not"}:
        return describe_rule_condition(query, condition, applies=False)
    if condition.location:
        placement = read_location_note({"text": text})
        if (placement is not None and rule_key(placement.subject) == rule_key(query.subject)
                and rule_key(placement.target) == rule_key(condition.label)):
            return placement.text
        return None
    note = read_rule_note({"text": text})
    if (note is not None and note.subject == rule_key(query.subject)
            and note.kind == rule_key(condition.label)):
        return note.text
    return None


def describe_rule_condition(query: RuleQuery, condition: RuleCondition, applies: bool) -> str:
    kind = condition.label
    if condition.location:
        if query.language == "tr":
            return f"{query.subject}, {kind} içinde" + ("" if applies else " değil")
        verb = "is" if applies else "is not"
        return f"{query.subject} {verb} inside {kind}"
    if query.language == "tr":
        return f"{query.subject} bir {kind}" + ("" if applies else " değil")
    article = "an" if kind[0].lower() in "aeiou" else "a"
    verb = "is" if applies else "is not"
    return f"{query.subject} {verb} {article} {kind}"


def replaces_rule_note(new: RuleNote, old: RuleNote) -> bool:
    """A correction revises the same assertion without retiring sibling properties."""
    return ((new.subject, new.premises, new.kind, new.topic)
            == (old.subject, old.premises, old.kind, old.topic))


@dataclass(frozen=True)
class RuleGap:
    missing: tuple[RuleCondition, ...]
    evidence: tuple[str, ...]
    denies: bool


@dataclass(frozen=True)
class RuleResult:
    status: str
    evidence: tuple[str, ...] = ()
    gaps: tuple[RuleGap, ...] = ()
    topic: str | None = None
    location_links_needed: frozenset[str] = frozenset()

    def next_condition(self, skipped: frozenset[tuple[str, bool]] = frozenset()
                       ) -> RuleCondition | None:
        """Prefer a question shared by several paths, then the shortest path."""
        paths: dict[tuple[str, bool], list[int]] = {}
        options = []
        for gap in self.gaps:
            for condition in gap.missing:
                key = condition.question_key
                if key in skipped or (condition.location and key[0] in self.location_links_needed):
                    continue
                paths.setdefault(key, []).append(len(gap.missing))
                options.append(condition)

        def priority(condition):
            lengths = paths[condition.question_key]
            return -len(lengths), min(lengths)

        return min(options, key=priority, default=None)


@dataclass(frozen=True)
class _Proof:
    premises: tuple[RuleCondition, ...] = ()
    notes: tuple[str, ...] = ()


def _derive(seeds: dict[RuleCondition, _Proof], rules: Iterable[RuleNote],
            blocked: set[tuple[str, bool]], override: RuleCondition | None = None,
            ) -> dict[RuleCondition, _Proof] | None:
    known = {literal: proof for literal, proof in seeds.items() if literal.key not in blocked}
    while True:
        before = len(known)
        for rule in rules:
            literal = rule.literal
            if (literal not in known and literal.key not in blocked
                    and (override is None or literal.key != override.key)
                    and all(premise in known for premise in rule.premises)):
                if len(known) >= _MAX_LITERALS:
                    return None
                known[literal] = _Proof(rule.premises, (rule.text,))
        if len(known) == before:
            return known


def _conflicted(known: dict[RuleCondition, _Proof]) -> set[tuple[str, bool]]:
    return {literal.key for literal in known if literal.negative and literal.opposite() in known}


def _evidence(known: dict[RuleCondition, _Proof], *targets: RuleCondition,
              include_conflicts: bool = False, assumptions: set[RuleCondition] | None = None
              ) -> tuple[str, ...]:
    seen = set()
    ordered = []

    def visit(literal):
        if literal in seen:
            return
        seen.add(literal)
        proof = known[literal]
        for premise in proof.premises:
            visit(premise)
        if proof.notes:
            ordered.extend(proof.notes)
        elif assumptions is not None:
            assumptions.add(literal)
        opposite = literal.opposite()
        if include_conflicts and opposite in known:
            visit(opposite)

    for target in targets:
        visit(target)
    return tuple(dict.fromkeys(ordered))


def _smallest_sets(
    candidates: Iterable[frozenset[RuleCondition]],
) -> list[frozenset[RuleCondition]]:
    ordered = sorted({items for items in candidates if len(items) <= _MAX_MISSING_LABELS
                      and all(literal.opposite() not in items for literal in items)},
                     key=lambda items: (len(items), tuple(sorted(items))))
    best = []
    for items in ordered:
        if not any(previous <= items for previous in best):
            best.append(items)
            if len(best) >= _MAX_GAP_ROUTES:
                break
    return best


def _gaps_for(target: RuleCondition, seeds: dict[RuleCondition, _Proof],
              rules: Iterable[RuleNote], known: dict[RuleCondition, _Proof],
              disputed_locations: set[str],
              ) -> tuple[RuleGap, ...]:
    """Suggest new starting facts only when their hypothetical proof survives."""
    producers: dict[RuleCondition, list[RuleNote]] = {}
    titles = {}
    for rule in rules:
        producers.setdefault(rule.literal, []).append(rule)
        for premise, label in zip(rule.premises, rule.premise_labels):
            titles.setdefault(premise, label)
    if target not in producers:
        return ()

    contested = _conflicted(known)
    supported = _derive(seeds, rules, contested) if contested else known
    if supported is None:
        return ()
    calls = 0

    def missing_for(goal: RuleCondition, trail: frozenset[RuleCondition]
                    ) -> list[frozenset[RuleCondition]]:
        nonlocal calls
        if (goal.opposite() in known or goal in trail
                or (goal.location and goal.label in disputed_locations)):
            return []
        if goal in supported:
            return [frozenset()]
        if calls >= _MAX_GAP_CALLS:
            return []
        calls += 1
        if goal not in producers:
            return [frozenset((goal,))]
        if len(trail) >= _MAX_GAP_DEPTH:
            return []
        path = trail | {goal}
        choices = []
        for rule in producers[goal]:
            combined: list[frozenset[RuleCondition]] = [frozenset()]
            for premise in rule.premises:
                leg = missing_for(premise, path)
                combined = _smallest_sets(left | right for left in combined for right in leg)
                if not combined:
                    break
            choices = _smallest_sets((*choices, *combined))
        return choices

    gaps: dict[tuple[RuleCondition, ...], RuleGap] = {}
    for missing in missing_for(target, frozenset()):
        if not missing or len(seeds) + len(missing) > _MAX_LITERALS:
            continue
        hypothetical = dict(seeds)
        for literal in sorted(missing):
            hypothetical[literal] = _Proof()
        extended = _derive(hypothetical, rules, set())
        if extended is None or any(literal.opposite() in extended for literal in (*missing, target)):
            continue
        contested = _conflicted(extended)
        clean = _derive(hypothetical, rules, contested) if contested else extended
        if clean is None or target not in clean:
            continue
        used = set()
        evidence = _evidence(clean, target, assumptions=used)
        if used:
            key = tuple(sorted(used))
            conditions = tuple(replace(literal, label=titles[literal]) for literal in key)
            gaps.setdefault(key, RuleGap(conditions, evidence, target.negative))
    order = sorted(gaps, key=lambda labels: (len(labels), labels))
    return tuple(gaps[key] for key in order[:2])


RuleRows = Iterable[tuple[int, RuleNote]]


def _relevant_rules(kind: str, scope: str,
                    read_rules: Callable[[tuple[str, ...], str], RuleRows]
                    ) -> tuple[set[str], list[RuleNote]] | None:
    """Collect both polarities of every rule that can affect the conclusion."""
    needed = {kind}
    frontier = (kind,)
    rules = {}
    while frontier:
        next_labels = []
        for offset, note in read_rules(frontier, scope):
            key = (note.premises, note.literal)
            if key in rules:
                continue
            if len(rules) >= _MAX_RULES:
                return None
            rules[key] = (offset, note)
            for premise in note.premises:
                if not premise.location and premise.label not in needed:
                    needed.add(premise.label)
                    next_labels.append(premise.label)
        frontier = tuple(next_labels)
    return needed, [note for _, note in sorted(rules.values(), key=lambda row: row[0])]


def infer_rule(
    query: RuleQuery,
    read_subject: Callable[[str, str | None, bool], RuleRows],
    read_rules: Callable[[tuple[str, ...], str], RuleRows],
    read_location: Callable[[str, str], LocationResult | None],
    active_topic: str | None = None,
) -> RuleResult | None:
    subject, kind = rule_key(query.subject), rule_key(query.kind)
    topic = rule_key(active_topic) if active_topic else None
    first_note = None
    for _, note in read_subject(subject, topic, True):
        if first_note is None:
            first_note = note
        elif note.topic != first_note.topic:
            return RuleResult("ambiguous_topic", (first_note.text, note.text))
    if first_note is None and query.assumption is None:
        return None

    scope = first_note.topic if first_note is not None else topic or ""
    relevant = _relevant_rules(kind, scope, read_rules)
    if relevant is None:
        return RuleResult("limit")
    needed, rules = relevant
    seeds = {}
    for _, note in read_subject(subject, scope, False):
        if note.kind not in needed:
            continue
        if note.literal not in seeds and len(seeds) >= _MAX_LITERALS:
            return RuleResult("limit")
        seeds.setdefault(note.literal, _Proof(notes=(note.text,)))

    override = None
    assumption = query.assumption
    if assumption is not None and not assumption.location and rule_key(assumption.label) in needed:
        override = replace(assumption, label=rule_key(assumption.label))
        seeds.pop(override.opposite(), None)
        seeds[override] = _Proof()

    containers = sorted({premise.label for rule in rules for premise in rule.premises
                         if premise.location})
    if len(containers) > _MAX_LOCATION_CHECKS:
        return RuleResult("limit")
    locations_with_links = set()
    disputed_locations = {}
    for container in containers:
        placement = read_location(container, scope)
        if placement is None:
            continue
        if placement.status in {"found", "denied"}:
            negative = placement.status == "denied"
            source = placement.evidence if negative else placement.chain
            literal = RuleCondition(container, negative, location=True)
            seeds[literal] = _Proof(notes=tuple(note.text for note in source if note.text))
        elif placement.status == "unknown":
            if placement.chain:
                locations_with_links.add(container)
        else:
            disputed_locations[container] = tuple(
                note.text for note in (*placement.chain, *placement.evidence) if note.text)
    if len(seeds) > _MAX_LITERALS:
        return RuleResult("limit")

    known = _derive(seeds, rules, set(), override)
    if known is None:
        return RuleResult("limit")
    yes, no = RuleCondition(kind), RuleCondition(kind, negative=True)
    if yes in known and no in known:
        return RuleResult("conflict", _evidence(known, yes, no))
    target = yes if yes in known else no
    if target not in known:
        if assumption is None and first_note is not None:
            disputed = set(disputed_locations)
            positive = _gaps_for(yes, seeds, rules, known, disputed)
            negative = _gaps_for(no, seeds, rules, known, disputed)
            gaps = (positive[:1] + negative[:1]) if positive and negative else positive or negative
            if gaps:
                return RuleResult("needs_conditions", gaps=gaps, topic=first_note.source_topic,
                                  location_links_needed=frozenset(locations_with_links))
        if disputed_locations:
            return RuleResult("location_conflict", next(iter(disputed_locations.values())))
        return RuleResult("unknown", (first_note.text,) if first_note is not None else ())
    conflicted = _conflicted(known)
    if conflicted:
        clean = _derive(seeds, rules, conflicted, override)
        if clean is None or target not in clean:
            return RuleResult("conflict", _evidence(known, target, include_conflicts=True))
        known = clean
    return RuleResult("denied" if target == no else "found", _evidence(known, target))
