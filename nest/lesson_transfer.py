"""Transfer a taught source relation to a new note and subject."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache
import re

from .brain_learning import BrainLessons
from .learning_cache import register_learning_cache_clearer
from .text_signals import character_ngram_similarity, has_explicit_negation, stem_turkish_word, unfenced_lines


_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
_QUALIFIED = re.compile(r"\b(?:eğer|ise|olabilir|belki|muhtemelen|veya|dışında|ama|fakat|"
                        r"if|unless|may|might|perhaps|probably|or|except|but)\b", re.I)
_TURKISH_NOTE = re.compile(r"\bnot\s+edil(?:di|miş|miştir|iyor|ecek)\b", re.I)
_OTHER_REQUEST = re.compile(r"\b(?:neden|niçin|karşılaştır|fark|daha|why|compare|difference)\b|"
                            r"\b(?:mı|mi|mu|mü)\s*\??$|^(?:is|are|was|were|does|do|did)\b", re.I)
_TRANSLATION_REQUEST = re.compile(r"\bçeviri(?:yi|sini|sine)\b", re.I)
_CONNECTORS = frozenset({"is", "was", "are", "were", "for", "olarak", "için", "göre"})
_SUBJECT_LEAD_INS = frozenset({"the", "a", "an", "this", "that", "bir", "bu", "şu"})
_NOMINAL_ENDINGS = ("inin", "unun", "ünün", "inde", "unda", "ünde", "isine", "usuna", "üsüne",
                    "ini", "unu", "ünü", "ine", "una", "üne", "isi", "usu", "üsü",
                    "işi", "uşu", "üşü", "ni", "nu", "nü", "na", "ne", "si", "su", "sü",
                    "yi", "yu", "yü", "i", "u", "ü")
_SOUND_CHANGES = {"b": "p", "c": "ç", "d": "t", "g": "k", "ğ": "k"}
_VALUE_MARKS = " \t:'\"‘’“”"
_MAX_SUBJECT_WORDS = 4
_MAX_INDEXED_FRAMES = 1024
_MAX_INDEXED_EXAMPLES = 4096
_MAX_CHAIN_HOPS = 3
_APOSTROPHE_POSSESSIVE = re.compile(r"['’](?:s|in|ın|un|ün|nin|nın|nun|nün)$", re.I)
_APOSTROPHE_DATIVE = re.compile(r"['’](?:ya|ye|a|e)$", re.I)
_ENGLISH_QUESTION = re.compile(
    r"^(?:what|who|where)(?:\s+(?:is|are)|['’]s)\s+(?:the\s+)?", re.I)
_ENGLISH_OWNS_QUESTION = re.compile(r"^who\s+owns\s+(?:the\s+)?(.+?)\s*\??$", re.I)
_TURKISH_OWNER_QUESTION = re.compile(r"^(.+?)\s+(?:kime\s+ait|kimin)\s*\??$", re.I)
_ENGLISH_OF = re.compile(r"\s+of\s+(?:the\s+)?", re.I)
_TR_CONTINUATION = re.compile(r"^(?:peki(?:\s+ya)?|öyleyse)\b[\s,]+", re.I)
_EN_CONTINUATION = re.compile(r"^(?:(?:and|then)\b[\s,]+|so\s*,\s*)", re.I)
_TR_REFERENCE = re.compile(
    r"^(?:onun|bunun|şunun|oranın|buranın|(?:o|bu)\s+(?:kişinin|yerin|dosyanın))\s+", re.I)
_EN_REFERENCE = re.compile(r"^(?:his|her|its|their)\s+", re.I)
_EN_REFERENCE_END = re.compile(
    r"\s+of\s+(?:him|her|it|them|(?:that|this)\s+(?:person|place|city|file))\s*\??$", re.I)
_CHAIN_QUESTION_END = frozenset({"nedir", "ne", "kim", "kimdir", "neresi", "nerede", "hangisi", "kaç"})
_SINGLE_TOKEN_PERSON_ROLES = frozenset({
    "sahibi", "sorumlusu", "yazarı", "yazari", "müdürü", "muduru",
    "başkanı", "başkani", "baskani", "öğretmeni", "ogretmeni", "doktoru", "annesi",
    "babası", "babasi", "kardeşi", "kardesi", "arkadaşı", "arkadasi",
})
_ENGLISH_PERSON_ROLES = frozenset({
    "owner", "owners", "author", "authors", "manager", "managers", "person",
    "people", "doctor", "doctors", "teacher", "teachers", "mother", "mothers",
    "father", "fathers", "parent", "parents", "sibling", "siblings", "brother",
    "brothers", "sister", "sisters", "friend", "friends",
    "leader", "president", "director", "captain", "artist", "writer", "inventor",
})
_QUESTION_FUNCTION_WORDS = _CHAIN_QUESTION_END | _CONNECTORS | frozenset({
    "what", "who", "where", "which", "when", "how", "the", "of", "does", "do", "a", "an",
    "hangi", "nasil", "zaman", "bir",
})
_CURRENT_MARKER = re.compile(
    r"\s+(?:(?P<tr>artık|bundan\s+sonra)|(?P<en>from\s+now\s+on|now))(?=\s)", re.I)
_NOTE_OPENER = re.compile(
    r"^(?:please|remember|learn|forget|hatırla|öğren|unut|"
    r"aklında\s+tut|not\s+et)\b", re.I)
_ANSWER_OPENER = re.compile(r"^(?:cevap|yanıt|answer)\s*[:：]\s*", re.I)
_ANSWER_DECLINES = frozenset({
    "bilmiyorum", "bilemedim", "emin değilim", "geç", "i don't know", "i'm not sure", "not sure", "skip",
})
_BARE_ANSWER_EXCLUSIONS = _ANSWER_DECLINES | frozenset({
    "evet", "hayır", "doğru", "yanlış", "tamam", "peki", "teşekkürler", "yes", "no", "correct",
    "wrong", "ok", "okay", "thanks", "thank you",
})
MAX_RELATION_NOTE_LENGTH = 2000

_RelationForm = tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True)
class SourceTransfer:
    answer: str | None
    evidence: tuple[str, ...]
    status: str = "transfer"
    chain: tuple[str, ...] = ()
    missing_role: str | None = None
    revised_at: str = ""
    topic: str | None = None
    teaching_frame: _Frame | None = None


@dataclass(frozen=True)
class RelationFollowup:
    roles: tuple[str, ...]
    language: str
    explicit_reference: bool


@dataclass(frozen=True)
class _Frame:
    relation: tuple[str, ...]
    suffix: tuple[str, ...]
    question_forms: tuple[tuple[str, ...], ...]
    relation_cued: bool
    note_middle: str = field(compare=False)
    note_end: str = field(compare=False)
    subject_affix: str = field(compare=False)


@dataclass(frozen=True)
class RelationEvidence:
    answer: str | None
    statement: str
    topic: str = ""
    form: _RelationForm | None = None
    learned_at: str = ""
    revised_at: str = ""


@dataclass(frozen=True)
class RelationUpdate:
    entity: tuple[str, ...]
    form: _RelationForm
    statement: str
    language: str


@dataclass(frozen=True)
class _TaughtRelation:
    frame: _Frame
    subject: tuple[str, ...]
    evidence: RelationEvidence


_FrameIndex = dict[tuple[str, ...], tuple[_Frame, ...]]
_ChainQuery = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class SourceLessonIndex:
    frames: _FrameIndex | None
    examples: dict[tuple[str, ...], tuple[_TaughtRelation, ...]] | None


def _statements(passage: str):
    for line in unfenced_lines(passage):
        for part in _SENTENCES.split(line):
            text = part.strip()
            if 2 <= len(text) <= 220 and not text.endswith(("?", "!")):
                yield text


def _key(word: str) -> str:
    return word.casefold().replace("ı", "i").replace("i\u0307", "i")


def _terms(text: str) -> tuple[str, ...]:
    return tuple(_key(word.group()) for word in _WORD.finditer(text))


def _qualified(text: str) -> bool:
    return bool(_QUALIFIED.search(text) or has_explicit_negation(_TURKISH_NOTE.sub("", text)))


@lru_cache(maxsize=512)
def _cue_forms(word: str) -> frozenset[str]:
    forms = {word, stem_turkish_word(word), stem_turkish_word(word, max_suffixes=2)}
    for form in tuple(forms):
        for suffix in _NOMINAL_ENDINGS:
            if form.endswith(suffix) and len(form) - len(suffix) >= (2 if len(suffix) == 1 else 3):
                forms.add(form[:-len(suffix)])
    for form in tuple(forms):
        if len(form) >= 3 and form[-1] in _SOUND_CHANGES:
            forms.add(form[:-1] + _SOUND_CHANGES[form[-1]])
        if len(form) >= 4 and form[-2] in "iuü" and form[-1] not in "aeiouöü":
            forms.add(form[:-2] + form[-1])
    return frozenset(forms)


def _matches_cue(first: str, second: str) -> bool:
    if first == second:
        return True
    return (not _cue_forms(first).isdisjoint(_cue_forms(second))
            or character_ngram_similarity(first, second) >= 0.72)


def _name(word: str) -> str:
    return word.replace("’", "'").partition("'")[0]


def _question_form(terms: tuple[str, ...], subject: tuple[str, ...]) -> tuple[str, ...] | None:
    """Replace the explicitly named subject with slots in the question."""
    form = list(terms)
    for index, name in enumerate(subject):
        positions = [i for i, term in enumerate(form)
                     if (_name(term) == _name(name) if index == 0 else _matches_cue(name, term))]
        if len(positions) != 1:
            return None
        form[positions[0]] = "@"
    return tuple(form)


def _has_relation(terms: tuple[str, ...], relation: tuple[str, ...]) -> bool:
    cues = tuple(term for term in relation if term not in _CONNECTORS)
    query_cues = tuple(term for term in terms if term not in _CONNECTORS and term != "@")
    return bool(cues) and all(any(_matches_cue(cue, term) for term in query_cues) for cue in cues)


def _value(text: str) -> str | None:
    text = text.strip(_VALUE_MARKS).removesuffix(".").strip(_VALUE_MARKS)
    if (0 < len(text) <= 80 and 1 <= len(_terms(text)) <= 6
            and not re.search(r"[,;?!\n`]|\s[–—]\s", text)):
        return text
    return None


@lru_cache(maxsize=256)
def _compile_frame(forms: tuple[str, ...], answer: str) -> _TaughtRelation | None:
    scoped = BrainLessons.split_contextual_prompt(forms[0])
    answer = _value(answer)
    if scoped is None or answer is None:
        return None
    context, _ = scoped
    statements = tuple(_statements(context))
    if sum(statement.count(answer) for statement in statements) != 1:
        return None
    for statement in statements:
        start = statement.find(answer)
        if start < 0 or _qualified(statement):
            continue
        end = start + len(answer)
        words = list(_WORD.finditer(statement))
        if (not any(word.start() == start for word in words)
                or not any(word.end() == end for word in words)):
            return None
        prefix = _terms(statement[:start])
        suffix = _terms(statement[end:])
        if not 2 <= len(prefix) <= _MAX_SUBJECT_WORDS + 2 or len(suffix) > 3:
            return None
        relation_size = min(2, len(prefix) - 1)
        subject, relation = prefix[:-relation_size], prefix[-relation_size:]
        questions = []
        relation_cued = False
        for form in forms:
            parts = BrainLessons.split_contextual_prompt(form)
            if parts is None or parts[0] != context or _qualified(parts[1]):
                continue
            terms = _terms(parts[1])
            normalized = _question_form(terms, subject)
            if normalized is not None:
                questions.append(normalized)
                relation_cued |= _has_relation(normalized, relation)
        if questions:
            relation_form = _chain_relation(relation)
            subject_size = len(prefix) - len(relation_form)
            last_name_word = words[subject_size - 1]
            affix = _APOSTROPHE_POSSESSIVE.search(last_name_word.group())
            frame = _Frame(relation, suffix, tuple(questions), relation_cued,
                           statement[last_name_word.end():start], statement[end:],
                           affix.group() if affix is not None else "")
            entity = _entity_key(prefix[:subject_size])
            form = (relation_form, suffix)
            return _TaughtRelation(frame, entity, RelationEvidence(answer, statement, form=form))
    return None


register_learning_cache_clearer("lesson-transfer-frames", _compile_frame.cache_clear)
register_learning_cache_clearer("lesson-transfer-cues", _cue_forms.cache_clear)


def iter_taught_relations(lessons: Iterable[dict]) -> Iterator[_TaughtRelation]:
    for lesson in lessons:
        if (lesson.get("status", "active") != "active"
                or "\n" not in lesson["prompt"]
                or lesson.get("source", "human") not in {"human", "human-confirmed"}):
            continue
        example = _compile_frame(BrainLessons.question_forms(lesson), lesson["answer"])
        if example is not None:
            stamp = lesson.get("learned_at")
            if isinstance(stamp, str):
                yield replace(example, evidence=replace(example.evidence, learned_at=stamp))
            else:
                yield example


def index_source_lessons(lessons: Iterable[dict]) -> SourceLessonIndex:
    groups = defaultdict(dict)
    examples = defaultdict(dict)
    frame_count = example_count = 0
    for example in iter_taught_relations(lessons):
        frame = example.frame
        if groups is not None and frame not in groups[frame.relation]:
            if frame_count >= _MAX_INDEXED_FRAMES:
                groups = None
            else:
                groups[frame.relation][frame] = None
                frame_count += 1
        if examples is not None and example not in examples[example.subject]:
            if example_count >= _MAX_INDEXED_EXAMPLES:
                examples = None
            else:
                examples[example.subject][example] = None
                example_count += 1
        if groups is None and examples is None:
            break
    return SourceLessonIndex(
        None if groups is None else {key: tuple(items) for key, items in groups.items()},
        None if examples is None else {key: tuple(items) for key, items in examples.items()},
    )


def _source_rows(context: str):
    for statement in _statements(context):
        words = tuple(_WORD.finditer(statement))
        yield statement, words, tuple(_key(word.group()) for word in words)


def _possessive(word: str) -> bool:
    return bool(_APOSTROPHE_POSSESSIVE.search(word) or (
        len(word) >= 5 and word.endswith(("nin", "nun", "nün"))))


def _chain_question(question: str, *, min_hops: int = 2) -> _ChainQuery | None:
    english = _ENGLISH_QUESTION.match(question)
    if english is not None:
        parts = _ENGLISH_OF.split(question[english.end():].rstrip("? "))
        if len(parts) > min_hops and all(_terms(part) for part in parts):
            return parts[-1], tuple(reversed(parts[:-1]))
        question = question[english.end():]

    parts = _possessive_parts(question)
    if len(parts) <= min_hops or len(_terms(parts[0])) > _MAX_SUBJECT_WORDS:
        return None
    return parts[0], parts[1:]


def _possessive_parts(text: str) -> tuple[str, ...]:
    words = [word.group() for word in _WORD.finditer(text)]
    while words and _key(words[-1]) in _CHAIN_QUESTION_END:
        words.pop()
    if not words:
        return ()
    boundaries = [index + 1 for index, word in enumerate(words[:-1]) if _possessive(_key(word))]
    return tuple(" ".join(words[left:right])
                 for left, right in zip((0, *boundaries), (*boundaries, len(words))))


def parse_saved_chain(text: str) -> _ChainQuery | None:
    """Parse a saved relation question, including a single step."""
    question = text.strip()
    if (question.endswith((".", "!")) or "\n" in question
            or _qualified(question) or _OTHER_REQUEST.search(question) or _TRANSLATION_REQUEST.search(question)):
        return None
    owns_question = _ENGLISH_OWNS_QUESTION.match(question)
    if owns_question is not None:
        subject = owns_question.group(1).strip()
        if 1 <= len(_terms(subject)) <= _MAX_SUBJECT_WORDS:
            return subject, ("owner",)
    turkish_owner_question = _TURKISH_OWNER_QUESTION.match(question)
    if turkish_owner_question is not None:
        subject = turkish_owner_question.group(1).strip()
        if 1 <= len(_terms(subject)) <= _MAX_SUBJECT_WORDS:
            return subject, ("sahibi",)
    continuation = _TR_CONTINUATION.match(question) or _EN_CONTINUATION.match(question)
    if continuation is not None:
        question = question[continuation.end():]
    terms = _terms(question)
    if not terms or not (question.endswith("?") or terms[-1] in _CHAIN_QUESTION_END
                         or _ENGLISH_QUESTION.match(question)):
        return None
    return _chain_question(question, min_hops=1)


def parse_relation_followup(text: str) -> RelationFollowup | None:
    question = text.strip()
    if (len(question) > 220 or "\n" in question or question.endswith((".", "!"))
            or _qualified(question) or _OTHER_REQUEST.search(question) or _TRANSLATION_REQUEST.search(question)):
        return None
    for language, continuation, reference in (
            ("tr", _TR_CONTINUATION, _TR_REFERENCE), ("en", _EN_CONTINUATION, _EN_REFERENCE)):
        prefix = continuation.match(question)
        clause = question[prefix.end():] if prefix else question
        opener = _ENGLISH_QUESTION.match(clause) if language == "en" else None
        if opener:
            clause = clause[opener.end():]
        pronoun = reference.match(clause)
        trailing = _EN_REFERENCE_END.search(clause) if language == "en" else None
        if not (prefix or pronoun or trailing):
            continue
        terms = _terms(clause)
        if not terms or not (question.endswith("?") or opener
                             or (language == "tr" and terms[-1] in _CHAIN_QUESTION_END)):
            continue
        if trailing and not pronoun:
            roles = tuple(reversed(_ENGLISH_OF.split(clause[:trailing.start()])))
        else:
            role_clause = clause[pronoun.end():] if pronoun else clause
            if language == "en" and role_clause.casefold().startswith("the "):
                role_clause = role_clause[4:]
            roles = _possessive_parts(role_clause)
        explicit = bool(pronoun or trailing)
        if roles and (explicit or len(roles) == 1) and all(_terms(role) for role in roles):
            return RelationFollowup(roles, language, explicit)
    return None


def match_saved_relation_alias(text: str, find_frames) -> _ChainQuery | None:
    """Use a question wording explicitly demonstrated with a subject slot."""
    question = text.strip()
    if (len(question) > 220 or not question.endswith("?") or "\n" in question
            or _qualified(question) or _OTHER_REQUEST.search(question)):
        return None
    raw_words = tuple(word.group() for word in _WORD.finditer(question))
    words = tuple(_key(word) for word in raw_words)
    matched = None
    for frame in find_frames(None):
        relation = _chain_relation(frame.relation)
        role = " ".join(term for term in relation if term not in _CONNECTORS)
        if not role:
            continue
        for pattern in frame.question_forms:
            start = pattern.index("@")
            stop = len(pattern) - tuple(reversed(pattern)).index("@")
            prefix, suffix = pattern[:start], pattern[stop:]
            anchors = (*prefix, *suffix)
            if (any(word != "@" for word in pattern[start:stop]) or len(anchors) < 2
                    or all(word in _QUESTION_FUNCTION_WORDS for word in anchors)):
                continue
            end = len(words) - len(suffix)
            if (not 1 <= end - start <= _MAX_SUBJECT_WORDS
                    or words[:start] != prefix or words[end:] != suffix):
                continue
            subject = raw_words[start:end]
            if len(relation) < len(frame.relation):
                subject = (*subject, frame.relation[0])
            candidate = (" ".join(subject), (role,))
            if matched is not None and matched != candidate:
                return None
            matched = candidate
    return matched


def _entity_key(words: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_APOSTROPHE_POSSESSIVE.sub("", word) for word in words)


def relation_subjects(text: str) -> set[str]:
    """First entity terms for the broad fact index, before matching taught roles."""
    subjects = set()
    for statement in _statements(text):
        terms = _terms(statement)
        if terms:
            subjects.add(_entity_key(terms[:1])[0])
            offset = 0
            while offset < len(terms) and terms[offset] in _SUBJECT_LEAD_INS:
                offset += 1
            if offset < len(terms):
                subjects.add(_entity_key(terms[offset:offset + 1])[0])
        for index, term in enumerate(terms):
            if term != "of":
                if term not in {"owns", "owned"}:
                    continue
            offset = index + 1
            if offset < len(terms) and terms[offset] in _SUBJECT_LEAD_INS:
                offset += 1
            if offset < len(terms):
                subjects.add(_entity_key(terms[offset:offset + 1])[0])
    return subjects


def _chain_relation(relation: tuple[str, ...]) -> tuple[str, ...]:
    if len(relation) == 2 and _possessive(relation[0]):
        return relation[1:]
    return relation


def taught_chain_evidence(examples: Iterable[_TaughtRelation], entity: tuple[str, ...],
                          forms: Iterable[_RelationForm]) -> Iterator[RelationEvidence]:
    for example in examples:
        if example.subject == entity and example.evidence.form in forms:
            yield example.evidence


def _source_value(statement: str, words, start: int, end: int) -> str | None:
    stop = words[end].start() if end < len(words) else len(statement)
    raw = statement[words[start - 1].end():stop]
    connector = re.match(r"\s*(?:is|are|was|were)\b(?:\s+|\s*[:：]\s*)", raw, re.I)
    if connector is not None:
        raw = raw[connector.end():]
    return _value(raw)


def _matches_inflection(expected: str, actual: str) -> bool:
    return expected == actual or not _cue_forms(expected).isdisjoint(_cue_forms(actual))


def _entity_matches(expected: tuple[str, ...], actual: tuple[str, ...]) -> bool:
    return (len(expected) == len(actual)
            and all(_matches_inflection(left, right) for left, right in zip(expected, actual)))


def _subject_offsets(keys: tuple[str, ...], entity: tuple[str, ...]) -> Iterator[int]:
    if not entity:
        return
    offset = 0
    while offset + len(entity) <= len(keys):
        if _entity_matches(entity, _entity_key(keys[offset:offset + len(entity)])):
            yield offset + len(entity)
        if keys[offset] not in _SUBJECT_LEAD_INS:
            break
        offset += 1


def _inverted_chain_evidence(statement: str, words, keys: tuple[str, ...],
                             entity: tuple[str, ...], relation: tuple[str, ...],
                             suffix: tuple[str, ...], topic: str,
                             learned_at: str) -> RelationEvidence | None:
    if not relation or suffix or not words:
        return None
    starts = (0, 1) if keys[0] in _SUBJECT_LEAD_INS else (0,)
    for start in starts:
        end_relation = start + len(relation)
        if (end_relation > len(keys)
                or not all(_matches_inflection(expected, actual)
                           for expected, actual in zip(relation, keys[start:end_relation]))):
            continue
        of_index = end_relation - 1 if relation[-1] == "of" else end_relation
        if of_index >= len(keys) or keys[of_index] != "of":
            continue
        entity_start = of_index + 1
        if (entity_start < len(keys) and keys[entity_start] in _SUBJECT_LEAD_INS):
            entity_start += 1
        entity_end = entity_start + len(entity)
        if (entity_end > len(keys)
                or not _entity_matches(entity, _entity_key(keys[entity_start:entity_end]))):
            continue
        value_start = entity_end
        if value_start >= len(words):
            continue
        raw = statement[words[value_start].start():]
        connector = re.match(r"(?:is|are|was|were)\b(?:\s+|\s*[:：]\s*)", raw, re.I)
        if connector is not None:
            raw = raw[connector.end():]
        if _qualified(statement):
            return RelationEvidence(None, statement, topic, (relation, suffix), learned_at)
        value = _value(raw)
        if value is not None:
            return RelationEvidence(value, statement, topic, (relation, suffix), learned_at)
    return None


def _ownership_variant_evidence(statement: str, words, keys: tuple[str, ...],
                                entity: tuple[str, ...], relation: tuple[str, ...],
                                suffix: tuple[str, ...], topic: str,
                                learned_at: str) -> Iterator[RelationEvidence]:
    english_owner = "owner" in relation
    turkish_owner = any(term in {"sahibi", "sahip"} for term in relation)
    if (not (english_owner or turkish_owner) or suffix):
        return
    if english_owner:
        for verb_index, verb in enumerate(keys):
            if verb not in {"owns", "owned"}:
                continue
            entity_start = verb_index + 1
            if (entity_start < len(keys) and keys[entity_start] in _SUBJECT_LEAD_INS):
                entity_start += 1
            entity_end = entity_start + len(entity)
            if (entity_end <= len(keys)
                    and _entity_matches(entity, _entity_key(keys[entity_start:entity_end]))):
                raw = statement[:words[verb_index].start()].strip()
                value = None if _qualified(statement) else _value(raw)
                yield RelationEvidence(value, statement, topic, (relation, suffix), learned_at)

        for offset in _subject_offsets(keys, entity):
            cursor = offset
            if cursor < len(keys) and keys[cursor] in {"is", "are", "was", "were"}:
                cursor += 1
            if (cursor + 1 >= len(keys) or keys[cursor] != "owned"
                    or keys[cursor + 1] != "by" or cursor + 2 >= len(words)):
                continue
            raw = statement[words[cursor + 1].end():]
            value = None if _qualified(statement) else _value(raw)
            yield RelationEvidence(value, statement, topic, (relation, suffix), learned_at)

        for of_index, term in enumerate(keys):
            if term != "of" or of_index == 0 or keys[of_index - 1] != "owner":
                continue
            entity_start = of_index + 1
            if (entity_start < len(keys) and keys[entity_start] in _SUBJECT_LEAD_INS):
                entity_start += 1
            entity_end = entity_start + len(entity)
            if (entity_end > len(keys)
                    or not _entity_matches(entity, _entity_key(keys[entity_start:entity_end]))):
                continue
            owner_phrase = of_index - 1
            if owner_phrase > 0 and keys[owner_phrase - 1] in {"the", "a", "an"}:
                owner_phrase -= 1
            if owner_phrase == 0 or keys[owner_phrase - 1] not in {"is", "are", "was", "were"}:
                continue
            value_end = owner_phrase - 1
            if value_end == 0:
                continue
            raw = statement[:words[value_end].start()].strip()
            value = None if _qualified(statement) else _value(raw)
            yield RelationEvidence(value, statement, topic, (relation, suffix), learned_at)

    if turkish_owner and keys and keys[-1] in {"ait", "aittir"}:
        for offset in _subject_offsets(keys, entity):
            if offset >= len(words) - 1:
                continue
            raw = statement[words[offset - 1].end():words[-1].start()].strip(" \t,;:")
            value_words = tuple(_WORD.finditer(raw))
            if not value_words:
                continue
            final_word = value_words[-1]
            dative = _APOSTROPHE_DATIVE.search(final_word.group())
            if dative is None:
                continue
            raw = (raw[:final_word.start()]
                   + final_word.group()[:dative.start()]).strip()
            value = None if _qualified(statement) else _value(raw)
            yield RelationEvidence(value, statement, topic, (relation, suffix), learned_at)


def _matching_chain_evidence(rows, entity: tuple[str, ...], forms: Iterable[_RelationForm],
                             topic: str, learned_at: str = "") -> Iterator[RelationEvidence]:
    forms = tuple(forms)
    for statement, words, keys in rows:
        offsets = tuple(_subject_offsets(keys, entity))
        for offset in offsets:
            for relation, suffix in forms:
                start, end = offset + len(relation), len(keys) - len(suffix)
                if (end <= start or len(keys[offset:start]) != len(relation)
                        or not all(_matches_inflection(expected, actual)
                                   for expected, actual in zip(relation, keys[offset:start]))
                        or keys[end:] != suffix):
                    continue
                if _qualified(statement):
                    yield RelationEvidence(None, statement, topic, (relation, suffix), learned_at)
                else:
                    value = _source_value(statement, words, start, end)
                    if value is not None:
                        yield RelationEvidence(value, statement, topic, (relation, suffix), learned_at)
        for relation, suffix in forms:
            inverted = _inverted_chain_evidence(
                statement, words, keys, entity, relation, suffix, topic, learned_at)
            if inverted is not None:
                yield inverted
            yield from _ownership_variant_evidence(
                statement, words, keys, entity, relation, suffix, topic, learned_at)


def saved_note_evidence(source: str, entity: tuple[str, ...], forms: Iterable[_RelationForm],
                        topic: str, learned_at: str = "") -> Iterator[RelationEvidence]:
    return _matching_chain_evidence(_source_rows(source), entity, forms, topic, learned_at)


def _note_ownership_candidates(statement: str, words, keys: tuple[str, ...],
                               topic: str) -> list[tuple]:
    candidates = []

    def candidate(start: int, end: int, relation: tuple[str, ...],
                  language: str) -> tuple | None:
        while start < end and keys[start] in _SUBJECT_LEAD_INS:
            start += 1
        entity = _entity_key(keys[start:end])
        if not entity or len(entity) > _MAX_SUBJECT_WORDS:
            return None
        evidence = next((item for item in saved_note_evidence(
            statement, entity, ((relation, ()),), topic)
            if item.answer is not None), None)
        if evidence is None:
            return None
        phrase = statement[words[start].start():words[end - 1].end()].strip()
        if language == "en":
            prompt = f"Who owns {phrase}?"
            alternatives = [f"Who is the owner of {phrase}?"]
        else:
            prompt = f"{phrase} kime ait?"
            alternatives = [f"{phrase} kimin?"]
        return prompt, evidence.answer, relation, entity, alternatives

    for index, term in enumerate(keys):
        if term == "owns":
            found = candidate(index + 1, len(words), ("owner",), "en")
            if found is not None:
                candidates.append(found)
        elif (term == "owned" and index > 0 and index + 2 < len(keys)
              and keys[index - 1] in {"is", "are", "was", "were"}
              and keys[index + 1] == "by"):
            found = candidate(0, index - 1, ("owner",), "en")
            if found is not None:
                candidates.append(found)

    for index, term in enumerate(keys):
        if (term != "of" or index == 0 or keys[index - 1] != "owner"):
            continue
        copula = next((position for position in range(index + 1, len(keys) - 1)
                       if keys[position] in {"is", "are", "was", "were"}), None)
        if copula is None:
            continue
        found = candidate(index + 1, copula, ("owner",), "en")
        if found is not None:
            candidates.append(found)

    if len(words) < 3 or keys[-1] not in {"ait", "aittir"}:
        return candidates
    final_owner_word = words[-2].group()
    if _APOSTROPHE_DATIVE.search(final_owner_word) is None:
        return candidates
    for start in range(1, len(words) - 1):
        if not words[start].group()[0].isupper():
            continue
        if words[start - 1].group()[0].isupper():
            continue
        if not all(word.group()[0].isupper() for word in words[start:-1]):
            continue
        found = candidate(0, start, ("sahibi",), "tr")
        if found is not None:
            candidates.append(found)
    return candidates


def _note_statement_language(fallback: str, statement: str, words,
                             keys: tuple[str, ...]) -> str:
    english_possessive = any(
        (match := _APOSTROPHE_POSSESSIVE.search(word.group())) is not None
        and match.group().casefold() in {"'s", "’s"}
        for word in words)
    english_owner = any(term in {"owns", "owned", "owner"} for term in keys)
    if english_owner or (english_possessive and any(
            term in {"is", "are", "was", "were"} for term in keys)):
        return "en"

    turkish_possessive = any(
        _possessive(term)
        and not ((match := _APOSTROPHE_POSSESSIVE.search(word.group())) is not None
                 and match.group().casefold() in {"'s", "’s"})
        for term, word in zip(keys, words))
    if (turkish_possessive or (keys and keys[-1] in {"ait", "aittir"})
            or any(character in statement for character in "çğıöşüÇĞİÖŞÜ")):
        return "tr"
    return fallback


def note_relation_examples(notes: Iterable[dict], limit: int = 8) -> list[dict]:
    """Build a few direct Q/A rows from unambiguous possessive fact notes."""
    limit = max(0, int(limit))
    if not limit:
        return []

    by_prompt = {}
    values_by_prompt = {}
    conflicts = set()

    def matches_question(prompt: str, entity: tuple[str, ...],
                         relation: tuple[str, ...]) -> bool:
        parsed = parse_saved_chain(prompt)
        return (parsed is not None and len(parsed[1]) == 1
                and _entity_matches(entity, _entity_key(_terms(parsed[0])))
                and len(_terms(parsed[1][0])) == len(relation)
                and all(_matches_inflection(expected, actual)
                        for expected, actual in zip(
                            relation, _terms(parsed[1][0]))))

    for note in notes or ():
        if not isinstance(note, dict) or not isinstance(note.get("text"), str):
            continue
        source = note["text"]
        if (note.get("content_kind") == "code"
                or BrainLessons.looks_like_code(source)):
            continue
        language = "en" if note.get("language") == "en" else "tr"
        topic = note.get("topic") if isinstance(note.get("topic"), str) else ""
        confirmed = note.get("verification") == "human-confirmed"
        for statement, words, keys in _source_rows(source):
            if ":" in statement or _NOTE_OPENER.match(statement) or _qualified(statement):
                continue
            statement_language = _note_statement_language(
                language, statement, words, keys)
            candidates = _note_ownership_candidates(
                statement, words, keys, topic)
            subject_limit = min(_MAX_SUBJECT_WORDS, len(words) - 2)
            for possessive_index in range(subject_limit):
                if not _possessive(keys[possessive_index]):
                    continue
                entity = _entity_key(keys[:possessive_index + 1])
                if not entity or len(entity) > _MAX_SUBJECT_WORDS:
                    continue
                relation_start = possessive_index + 1
                if statement_language == "en":
                    for relation_end in range(relation_start + 1,
                                              min(len(keys) - 1, relation_start + 4)):
                        if keys[relation_end] not in {"is", "are", "was", "were"}:
                            continue
                        relation = keys[relation_start:relation_end]
                        relation = tuple(term for term in relation
                                         if term not in _SUBJECT_LEAD_INS)
                        if not relation:
                            continue
                        evidence = next((item for item in saved_note_evidence(
                            statement, entity, ((relation, ()),), topic)
                            if item.answer is not None), None)
                        if evidence is None:
                            continue
                        phrase = statement[:words[relation_end].start()].strip()
                        role_surface = " ".join(
                            words[index].group() for index in range(relation_start, relation_end)
                            if keys[index] not in _SUBJECT_LEAD_INS)
                        possessive = _APOSTROPHE_POSSESSIVE.search(
                            words[possessive_index].group())
                        entity_surface = None
                        if possessive is not None:
                            entity_surface = (
                                statement[:words[possessive_index].start()]
                                + words[possessive_index].group()[:possessive.start()]
                            ).strip()
                        alternatives = []
                        is_person_role = any(term in _ENGLISH_PERSON_ROLES
                                             for term in relation)
                        question_copula = "are" if keys[relation_end] in {"are", "were"} else "is"
                        if entity_surface and role_surface:
                            of_question = (
                                f"Who {question_copula} the {role_surface} of {entity_surface}?"
                                if is_person_role else
                                f"What {question_copula} the {role_surface} of {entity_surface}?")
                            alternatives.append(of_question)
                        if is_person_role:
                            prompt = f"Who {question_copula} {phrase}?"
                            if entity_surface and "owner" in relation:
                                alternatives.append(f"Who owns {entity_surface}?")
                        else:
                            prompt = f"What {question_copula} {phrase}?"
                        candidates.append((prompt, evidence.answer, relation, entity,
                                           alternatives))
                else:
                    person_role_value = False
                    for relation_size in (1, 2):
                        if relation_size == 2 and person_role_value:
                            continue
                        relation_end = relation_start + relation_size
                        if relation_end >= len(words):
                            continue
                        relation = keys[relation_start:relation_end]
                        if any(term in _CONNECTORS or term in _SUBJECT_LEAD_INS
                               for term in relation):
                            continue
                        evidence = next((item for item in saved_note_evidence(
                            statement, entity, ((relation, ()),), topic)
                            if item.answer is not None), None)
                        if evidence is None:
                            continue
                        phrase = statement[:words[relation_end - 1].end()].strip()
                        if any(term in _SINGLE_TOKEN_PERSON_ROLES
                               for term in relation):
                            prompt = f"{phrase} kim?"
                            alternatives = [f"{phrase} kimdir?"]
                        else:
                            prompt = f"{phrase} nedir?"
                            alternatives = [f"{phrase} ne?"]
                            location_cues = {"şehir", "sehir", "konum", "yer", "bölge",
                                             "bolge", "ülke", "ulke", "city", "location",
                                             "zone", "region"}
                            if any(not _cue_forms(term).isdisjoint(location_cues)
                                   for term in relation):
                                alternatives.append(f"{phrase} neresi?")
                        candidates.append((prompt, evidence.answer, relation, entity,
                                           alternatives))
                        if (relation_size == 1
                                and relation[0] in _SINGLE_TOKEN_PERSON_ROLES):
                            person_role_value = True

            # A short clause can have more than one plausible predicate
            # boundary. Do not teach a guessed parse if the wording is ambiguous.
            validated = []
            for prompt, answer, relation, entity, proposed in candidates:
                if not matches_question(prompt, entity, relation):
                    continue
                alternatives = []
                for alternative in proposed:
                    if (alternative.casefold() != prompt.casefold()
                            and matches_question(alternative, entity, relation)
                            and alternative.casefold() not in {
                                value.casefold() for value in alternatives}):
                        alternatives.append(alternative)
                validated.append((prompt, answer, alternatives))
            unique = {(prompt.casefold(), answer.casefold()):
                      (prompt, answer, alternatives)
                      for prompt, answer, alternatives in validated}
            if len(unique) != 1:
                continue
            prompt, answer, alternatives = next(iter(unique.values()))
            key = " ".join(prompt.split()).casefold()
            if key in conflicts:
                continue
            if confirmed:
                answer_text = (f"{answer} (sen onayladın; bağımsız doğrulanmadı)."
                               if statement_language == "tr" else
                               f"{answer} (you confirmed it; not independently verified).")
            else:
                answer_text = (f"{answer} (senden öğrenildi; henüz bağımsız doğrulanmadı)."
                               if statement_language == "tr" else
                               f"{answer} (user-taught; not independently verified).")
            try:
                confirmation_count = max(1, int(note.get("confirmation_count", 1)))
            except (TypeError, ValueError, OverflowError):
                confirmation_count = 1
            example = {
                "prompt": prompt,
                "answer": answer_text,
                "source": "human-confirmed" if confirmed else "human",
                "confirmation_count": confirmation_count if confirmed else 0,
                "correction": note.get("correction") is True,
            }
            if alternatives:
                example["alternatives"] = alternatives[:4]
            rejected = note.get("rejected_texts")
            if isinstance(rejected, list):
                rejected_answers = []
                for old in rejected[:2]:
                    if isinstance(old, str) and 2 <= len(old.strip()) <= 80:
                        rejected_answers.append(f"- {old.strip()}")
                if rejected_answers:
                    example["rejected_answers"] = rejected_answers
            previous = by_prompt.get(key)
            if previous is not None:
                if values_by_prompt[key].casefold() != answer.casefold():
                    by_prompt.pop(key, None)
                    values_by_prompt.pop(key, None)
                    conflicts.add(key)
                    continue
                previous_priority = (previous.get("source") == "human-confirmed",
                                     previous.get("correction") is True)
                example_priority = (example.get("source") == "human-confirmed",
                                    example.get("correction") is True)
                selected = dict(example if example_priority > previous_priority else previous)
                selected["correction"] = (previous.get("correction") is True
                                           or example.get("correction") is True)
                selected["confirmation_count"] = max(
                    previous.get("confirmation_count", 0),
                    example.get("confirmation_count", 0))
                old_rejected = previous.get("rejected_answers", [])
                new_rejected = example.get("rejected_answers", [])
                combined = list(dict.fromkeys([*old_rejected, *new_rejected]))
                if combined:
                    selected["rejected_answers"] = combined[:2]
                old_forms = previous.get("alternatives", [])
                new_forms = example.get("alternatives", [])
                if not isinstance(old_forms, list):
                    old_forms = []
                if not isinstance(new_forms, list):
                    new_forms = []
                forms = list(dict.fromkeys([*old_forms, *new_forms]))
                forms = [form for form in forms
                         if isinstance(form, str)
                         and form.casefold() != selected["prompt"].casefold()]
                if forms:
                    selected["alternatives"] = forms[:4]
                by_prompt[key] = selected
                continue
            by_prompt[key] = example
            values_by_prompt[key] = answer

    selected = sorted(by_prompt.values(), key=lambda item: (
        item.get("correction") is True,
        item.get("source") == "human-confirmed",
    ))[-limit:]
    return selected


def parse_relation_update(text: str, find_frames, *, language: str | None = None) -> RelationUpdate | None:
    statement = text.strip()
    if (len(statement) > 220 or "\n" in statement or ":" in statement or "：" in statement
            or _NOTE_OPENER.match(statement) or _ENGLISH_QUESTION.match(statement) or _qualified(statement)
            or _OTHER_REQUEST.search(statement)
            or (language is None and _CURRENT_MARKER.search(statement) is None)):
        return None
    row = next(_source_rows(statement), None)
    if row is None or row[0] != statement:
        return None
    _, words, keys = row
    if not keys:
        return None
    candidates = set()
    forms = {(_chain_relation(frame.relation), frame.suffix)
             for frame in find_frames(None) if frame.relation_cued}
    for offset in range(1, min(_MAX_SUBJECT_WORDS, len(words) - 2) + 1):
        if not _possessive(keys[offset - 1]):
            continue
        for relation, suffix in forms:
            start, end = offset + len(relation), len(keys) - len(suffix)
            if end <= start or keys[offset:start] != relation or keys[end:] != suffix:
                continue
            value_start = words[start - 1].end()
            stop = words[end].start() if end < len(words) else len(statement)
            raw = statement[value_start:stop]
            marker = _CURRENT_MARKER.match(raw)
            if marker is None and (language is None or _CURRENT_MARKER.search(raw) is not None):
                continue
            if marker is not None:
                raw = raw[marker.end():]
            value = _value(raw)
            if value is None or _key(value) in _CHAIN_QUESTION_END:
                continue
            updated = statement if marker is None else (
                statement[:value_start] + " " + statement[value_start + marker.end():].lstrip())
            candidates.add(RelationUpdate(
                _entity_key(keys[:offset]), (relation, suffix), updated.removesuffix("."),
                marker.lastgroup if marker is not None else language))
    return next(iter(candidates)) if len(candidates) == 1 else None


def replaces_relation_note(update: RelationUpdate, text: str) -> bool:
    """Retire standalone notes only. Other sentences in a passage stay available."""
    head = _WORD.search(text)
    if (head is None or _entity_key((_key(head.group()),))[0] != update.entity[0]
            or next(_statements(text), None) != text):
        return False
    return next(saved_note_evidence(text, update.entity, (update.form,), ""), None) is not None


def declines_relation_answer(text: str) -> bool:
    return text.strip().rstrip(".!").strip().casefold().replace("’", "'") in _ANSWER_DECLINES


def _relation_label_value(text: str, relation: tuple[str, ...]) -> str | None:
    cues = tuple(term for term in relation if term not in _CONNECTORS)
    words = tuple(_WORD.finditer(text))
    keys = tuple(_key(word.group()) for word in words)
    if not cues or len(words) <= len(cues):
        return None
    # Durable answer labels need exact or inflectional matches; a fuzzy typo
    # match could turn an unrelated phrase into a stored value.
    if any(_cue_forms(cue).isdisjoint(_cue_forms(keys[index]))
           for index, cue in enumerate(cues)):
        return None
    cursor = len(cues)
    while cursor < len(words) and keys[cursor] in _CONNECTORS:
        cursor += 1
    if cursor >= len(words):
        return None
    return _value(text[words[cursor - 1].end():])


def relation_answer_value(text: str, pending: dict | None = None) -> str | None:
    raw = text.strip()
    opener = _ANSWER_OPENER.match(raw)
    answer = raw[opener.end():] if opener else raw
    if pending is not None:
        gap = pending.get("gap")
        if (isinstance(gap, list) and len(gap) == 4 and isinstance(gap[0], str)
                and (gap[2] is None or isinstance(gap[2], str))
                and isinstance(gap[3], list) and len(gap[3]) == 2
                and all(isinstance(part, list)
                        and all(isinstance(word, str) for word in part) for part in gap[3])):
            entity = _entity_key(_terms(gap[0]))
            form = (tuple(gap[3][0]), tuple(gap[3][1]))
            evidence = next(saved_note_evidence(answer, entity, (form,), gap[2] or ""), None)
            if evidence is not None and evidence.answer is not None:
                return evidence.answer
            labelled_value = _relation_label_value(answer, form[0])
            if labelled_value is not None:
                return labelled_value

    value = _value(answer)
    if value is None or ":" in value or "：" in value or _qualified(value):
        return None
    if opener:
        return value
    if value.casefold().replace("’", "'") in _BARE_ANSWER_EXCLUSIONS:
        return None
    words = value.split()
    return value if all(_WORD.fullmatch(word) and (word[0].isupper() or word[0].isdigit())
                        for word in words) else None


def relation_gap_key(result: SourceTransfer | None) -> list | None:
    if result is None or result.teaching_frame is None:
        return None
    frame = result.teaching_frame
    return [result.chain[-1], result.missing_role, result.topic,
            [list(_chain_relation(frame.relation)), list(frame.suffix)]]


def statement_for_relation_answer(result: SourceTransfer, value: str) -> str | None:
    frame = result.teaching_frame
    subject = result.chain[-1]
    entity = _entity_key(_terms(subject))
    affix = frame.subject_affix
    if affix:
        subject = _APOSTROPHE_POSSESSIVE.sub("", subject)
        if affix[1:].casefold() != "s":
            name = subject.casefold().replace("i\u0307", "i")
            vowels = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}
            vowel = next((vowels[character] for character in reversed(name) if character in vowels), None)
            if vowel is not None:
                buffer = "n" if name[-1] in vowels else ""
                affix = f"'{buffer}{vowel}n"
    statement = f"{subject}{affix}{frame.note_middle}{value}{frame.note_end}"
    form = (_chain_relation(frame.relation), frame.suffix)
    evidence = next(saved_note_evidence(statement, entity, (form,), result.topic or ""), None)
    return statement.removesuffix(".") if evidence is not None and evidence.answer == value else None


def current_relation_evidence(revisions: Iterable[RelationEvidence],
                              evidence: Iterable[RelationEvidence]) -> Iterator[RelationEvidence]:
    """Hide pre-revision evidence for the same subject, form and topic."""
    first_revision = None
    latest = {}
    for revision in revisions:
        if first_revision is None:
            first_revision = revision
        elif revision.topic != first_revision.topic:
            # Both revisions are active evidence for the first hop.
            yield replace(first_revision, revised_at=first_revision.learned_at)
            yield replace(revision, revised_at=revision.learned_at)
            return
        newest = latest.get(revision.form)
        if newest is None or revision.learned_at >= newest.learned_at:
            latest[revision.form] = revision

    # A scope conflict may stop scanning other evidence early. Keep the
    # revision visible even when notes from several other topics come first.
    for revision in latest.values():
        yield replace(revision, revised_at=revision.learned_at)
    for edge in evidence:
        revision = latest.get(edge.form)
        cutoff = revision.learned_at if revision is not None and edge.topic == revision.topic else ""
        if edge.learned_at >= cutoff:
            yield replace(edge, revised_at=cutoff) if cutoff else edge


def _choose_chain_step(edges: Iterable[RelationEvidence]) -> tuple[SourceTransfer | None, str | None]:
    found = None
    conflict = None
    revised_at = ""
    for edge in edges:
        revised_at = max(revised_at, edge.revised_at)
        if found is None:
            found = edge
            if edge.answer is None:
                conflict = (edge.statement,)
        elif edge.topic != found.topic:
            return SourceTransfer(None, (found.statement, edge.statement), status="chain_scope",
                                  revised_at=revised_at), None
        elif conflict is None and (edge.answer is None or edge.answer.casefold() != found.answer.casefold()):
            conflict = (found.statement, edge.statement)
    if found is None:
        return None, None
    if conflict is not None:
        return SourceTransfer(None, conflict, revised_at=revised_at), found.topic
    return SourceTransfer(found.answer, (found.statement,), revised_at=revised_at), found.topic


def resolve_source_chain(query: _ChainQuery, find_frames, read_edges,
                         *, topic: str | None = None, saved: bool = False) -> SourceTransfer | None:
    subject, roles = query
    if len(roles) > _MAX_CHAIN_HOPS:
        return SourceTransfer(None, (), status="chain_limit")

    role_terms = [_entity_key(_terms(role)) for role in roles]
    forms = [dict() for _ in roles]
    for frame in find_frames(None):
        relation = _chain_relation(frame.relation)
        cues = tuple(term for term in relation if term not in _CONNECTORS)
        for requested, matches in zip(role_terms, forms):
            if len(cues) == len(requested) and all(_matches_cue(cue, term)
                                                   for cue, term in zip(cues, requested)):
                matches.setdefault((relation, frame.suffix), frame)

    if saved:
        for role, matches in zip(roles, forms):
            if not matches and (relation := _terms(role)):
                # Saved notes can answer a parsed relation without a Q/A lesson.
                frame = _Frame(relation, (), (), True, f" {role}: ", "", "")
                matches[(relation, ())] = frame
        if not any(forms):
            return None

    def step_for(name, matches, scope, since=""):
        entity = _entity_key(_terms(name))
        if not entity or not matches:
            return None, None
        edges = read_edges(entity, matches, scope)
        if since:
            edges = (edge for edge in edges if edge.learned_at >= since)
        return _choose_chain_step(edges)

    def missing(path, role, matches, scope, evidence=(), revised_at=""):
        frame = next(iter(matches.values())) if saved and len(matches) == 1 else None
        return SourceTransfer(None, tuple(evidence), status="chain_missing", chain=tuple(path),
                              missing_role=role, revised_at=revised_at, topic=scope, teaching_frame=frame)

    if len(roles) == 1:
        step, step_topic = step_for(subject, forms[0], topic)
        if step is None:
            if not saved and not forms[0]:
                return None
            return missing((subject,), roles[0], forms[0], topic)
        if step.status == "chain_scope":
            return replace(step, chain=(subject,), missing_role=roles[0])
        return replace(step, topic=step_topic)

    direct_subject = " ".join((subject, *roles[:-1]))
    path = [subject]
    evidence = []
    scope = topic
    revised_at = ""

    def explicit_answer():
        explicit, explicit_topic = step_for(direct_subject, forms[-1], scope, since=revised_at)
        if explicit is None:
            return None
        if explicit.status == "chain_scope":
            explicit = replace(explicit, chain=(subject,), missing_role=roles[-1])
        return replace(explicit, revised_at=max(explicit.revised_at, revised_at), topic=explicit_topic)

    for role, matches in zip(roles, forms):
        step, resolved_scope = step_for(path[-1], matches, scope)
        if step is None:
            explicit = explicit_answer()
            if explicit is not None:
                return explicit
            if not saved and not evidence and not matches:
                return None
            return missing(path, role, matches, scope, evidence, revised_at)
        evidence.extend(step.evidence)
        revised_at = max(revised_at, step.revised_at)
        if step.answer is None:
            status = "chain_scope" if step.status == "chain_scope" else "chain_conflict"
            return SourceTransfer(None, tuple(evidence), status=status, chain=tuple(path),
                                  missing_role=role, revised_at=revised_at)
        scope = resolved_scope
        path.append(step.answer)
    explicit = explicit_answer()
    if explicit is not None and (explicit.answer is None or explicit.answer.casefold() != path[-1].casefold()):
        return SourceTransfer(None, (*evidence, *explicit.evidence), status="chain_conflict",
                              chain=tuple(path[:-1]), missing_role=roles[-1], revised_at=explicit.revised_at)
    return SourceTransfer(path[-1], tuple(evidence), status="chain", chain=tuple(path),
                          revised_at=explicit.revised_at if explicit is not None else revised_at, topic=scope)


def infer_source_transfer(context: str, question: str,
                          find_frames: Callable[[Iterable[tuple[str, ...]] | None], Iterable[_Frame]]
                          ) -> SourceTransfer | None:
    if _qualified(question) or _OTHER_REQUEST.search(question):
        return None
    chain = _chain_question(question)
    if chain is not None:
        rows = tuple(_source_rows(context))
        return resolve_source_chain(chain, find_frames, lambda entity, forms, _: _matching_chain_evidence(
            rows, entity, forms, ""))
    terms = _terms(question)
    if len(terms) < 2:
        return None
    candidates = defaultdict(list)
    for statement, words, keys in _source_rows(context):
        for boundary in range(1, min(_MAX_SUBJECT_WORDS, len(words) - 2) + 1):
            normalized = _question_form(terms, keys[:boundary])
            if normalized is None:
                continue
            for size in (1, 2):
                value_start = boundary + size
                if value_start < len(words):
                    candidates[keys[boundary:value_start]].append(
                        (statement, words, keys, value_start, normalized))
    if not candidates:
        return None

    found = None
    for frame in find_frames(candidates):
        for statement, words, keys, start, normalized in candidates.get(frame.relation, ()):
            end = len(words) - len(frame.suffix)
            if end <= start or keys[end:] != frame.suffix:
                continue
            if normalized not in frame.question_forms and not (
                    frame.relation_cued and _has_relation(normalized, frame.relation)):
                continue
            if _qualified(statement):
                evidence = (*found.evidence, statement) if found is not None else (statement,)
                return SourceTransfer(None, evidence)
            value = _source_value(statement, words, start, end)
            if value is None:
                continue
            if found is None:
                found = SourceTransfer(value, (statement,))
            elif found.answer.casefold() != value.casefold():
                return SourceTransfer(None, (*found.evidence, statement))
    return found
