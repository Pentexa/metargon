"""Small, durable personal memory for Lora.

This personal memory stores identity and short, explicitly taught facts. It
is separate from the Academy agent's grid-world hypotheses. Offline recall
uses weighted word matching with a cached character n-gram fallback for
related context; concept links and practiced skills can be added as later
layers.
"""
from __future__ import annotations

from copy import deepcopy
from collections import OrderedDict, deque
from collections.abc import Iterator, Set as AbstractSet
from datetime import datetime, timezone
from functools import lru_cache
import heapq
from itertools import groupby
import json
import math
from pathlib import Path
import re
import shutil
import threading
import uuid

from .brain_learning import BrainLessons
from .learning_cache import clear_learning_caches
from .persistence import durable_replace
from .lesson_transfer import (
    MAX_RELATION_NOTE_LENGTH, RelationUpdate, SourceTransfer, relation_gap_key,
    replaces_relation_note, statement_for_relation_answer,
)
from .location_index import (
    PassageNotes, answer_learned_chain_from_file, answer_location_from_file,
    answer_quantity_from_file, answer_rule_from_file,
)
from .location_reasoning import (
    LocationQuery, LocationResult, active_note_text, location_key, read_location_note, replaces_location,
)
from .quantity_reasoning import QuantityQuery, QuantityResult, read_quantity_note, replaces_quantity
from .rule_reasoning import (
    RuleCondition, RuleQuery, RuleResult, parse_rule_query, read_rule_note, replaces_rule_note,
)
from .replay_policy import replay_priority, retrieval_reinforcement
from .text_signals import (
    character_ngram_similarity, has_explicit_negation, stem_turkish_word,
)


_NAME_TOKEN = r"(?P<name>[^\W\d_][\w'’\-]{0,39})"
_MAX_IDENTITY_HISTORY = 32
_NAME_STATEMENTS = (
    (re.compile(
        r"^\s*(?:(?:bundan\s+sonra|artık)\s+)?(?:senin\s+)?"
        r"(?:yeni\s+)?(?:adın|ismin)\s+"
        r"(?:(?:bundan\s+sonra|artık)\s+)?" + _NAME_TOKEN
        + r"(?:\s+(?:olsun|olacak))?\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:(?:bundan\s+sonra|artık)\s+)?(?:senin\s+)?"
        r"(?:adını|ismini)\s+" + _NAME_TOKEN
        + r"\s+(?:koyuyorum|koydum)\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:(?:bundan\s+sonra|artık)\s+)?sana\s+" + _NAME_TOKEN
        + r"\s+diyeceğim(?:\s+(?:bundan\s+sonra|artık))?\s*[.!?]*\s*$",
        re.I), "tr"),
    (re.compile(
        r"^\s*(?:(?:bundan\s+sonra|artık)\s+)?sana\s+" + _NAME_TOKEN
        + r"\s+diye\s+hitap\s+edeceğim\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:from\s+now\s+on,?\s*)?your\s+name\s+(?:is|will\s+be)\s+"
        + _NAME_TOKEN + r"\s*[.!?]*\s*$", re.I), "en"),
    (re.compile(
        r"^\s*(?:i['’]ll|i\s+will|i\s+want\s+to)\s+name\s+you\s+"
        + _NAME_TOKEN + r"\s*[.!?]*\s*$", re.I), "en"),
    (re.compile(r"^\s*call\s+yourself\s+" + _NAME_TOKEN + r"\s*[.!?]*\s*$", re.I), "en"),
    (re.compile(r"^\s*you\s+are\s+called\s+" + _NAME_TOKEN + r"\s*[.!?]*\s*$", re.I), "en"),
    (re.compile(r"^\s*you['’]re\s+called\s+" + _NAME_TOKEN + r"\s*[.!?]*\s*$", re.I), "en"),
    (re.compile(
        r"^\s*(?:(?:from\s+now\s+on|starting\s+now),?\s*)?"
        r"(?:i['’]ll|i\s+will|i\s+want\s+to)\s+call\s+you\s+"
        + _NAME_TOKEN
        + r"(?:\s+(?:from\s+now\s+on|starting\s+now))?\s*[.!?]*\s*$",
        re.I), "en"),
)
_NAME_QUESTIONS = (
    (re.compile(r"^\s*(?:senin\s+)?(?:adın|ismin)\s+ne\s*[?.!]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:sana\s+)?(?:ne\s+diye\s+hitap\s+etmeliyim|"
        r"nasıl\s+seslenmeliyim|ne\s+diyeyim)\s*[?.!]*\s*$", re.I), "tr"),
    (re.compile(r"^\s*what\s+is\s+your\s+name\s*[?.!]*\s*$", re.I), "en"),
    (re.compile(r"^\s*what['’]s\s+your\s+name\s*[?.!]*\s*$", re.I), "en"),
    (re.compile(
        r"^\s*what\s+(?:should|can)\s+i\s+call\s+you\s*[?.!]*\s*$", re.I), "en"),
)
_FACT_PREFIXES = (
    (re.compile(r"^\s*(?:bunu\s+)?(?:öğren|hatırla)\s*[:：,\-]?\s*(?P<fact>.+)$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:(?:bunu|şunu)\s+)?(?:aklında\s+tut|unutma|not\s+et)"
        r"\s*[:：,\-]?\s*(?P<fact>.+)$", re.I), "tr"),
    (re.compile(r"^\s*(?:please\s+)?(?:learn|remember)(?:\s+(?:this|that))?\s*[:：,\-]?\s*(?P<fact>.+)$", re.I), "en"),
    (re.compile(
        r"^\s*(?:please\s+)?(?:keep\s+in\s+mind|don['’]t\s+forget|"
        r"do\s+not\s+forget)(?:\s+(?:this|that))?\s*[:：,\-]?\s*"
        r"(?P<fact>.+)$", re.I), "en"),
)
_CORRECTION_PREFIXES = (
    (re.compile(
        r"^\s*(?:düzeltme|doğrusu|yanlış\s+bilgi|aslında)"
        r"\s*[:：,\-]?\s*(?P<fact>.+)$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:(?:correction|correct(?:ion)?)\s*[:：,\-]|"
        r"actually\s*[,;:]?)\s*(?P<fact>.+)$", re.I), "en"),
)
_FACT_SUFFIXES = (
    (re.compile(r"^\s*(?P<fact>.+?)\s+(?:bunu\s+)?(?:öğren|hatırla)\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?P<fact>.+?)[.!?]?\s+(?:bunu\s+)?"
        r"(?:aklında\s+tut|unutma|not\s+et)\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(r"^\s*(?P<fact>.+?)\s+(?:remember|learn)(?:\s+this)?\s*[.!?]*\s*$", re.I), "en"),
    (re.compile(
        r"^\s*(?P<fact>.+?)[.!?]?\s+(?:keep\s+in\s+mind|"
        r"don['’]t\s+forget|do\s+not\s+forget)\s*[.!?]*\s*$", re.I), "en"),
)
_PERSONAL_PREFERENCE_STATEMENTS = (
    (re.compile(
        r"^\s*(?P<fact>(?:(?:bundan\s+sonra|artık|hep|bana\s+hep)\s+)"
        r"[^.!?\n]{2,180}\b(?:cevapla|yanıtla|ver|kullan|kullanma|"
        r"yaz|açıkla|özetle|sor|sorma|olsun)\b[^.!?\n]*)"
        r"\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?P<fact>(?:ben\s+)?[^.!?\n]{2,180}\s+"
        r"(?:seviyorum|severim|sevmiyorum|sevmem|"
        r"tercih\s+ediyorum|tercih\s+ederim|"
        r"tercih\s+etmiyorum|tercih\s+etmem))\s*[.!?]*\s*$", re.I),
     "tr"),
    (re.compile(
        r"^\s*(?P<fact>(?:(?:benim\s+)?en\s+sevdiğim|"
        r"(?:benim\s+)?favorim|tercihim)\s+[^.!?\n]{3,180})"
        r"\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?P<fact>(?:(?:from\s+now\s+on|always)\s+)"
        r"(?:please\s+)?(?:answer|reply|respond|keep|use|avoid|never|"
        r"don't|do\s+not|write|explain|summarize)\b"
        r"[^.!?\n]{2,180})\s*[.!?]*\s*$", re.I), "en"),
    (re.compile(
        r"^\s*(?P<fact>(?:i\s+(?:(?:really|usually)\s+)?"
        r"(?:prefer|like|love|enjoy|dislike|hate)\s+[^.!?\n]{2,180}|"
        r"i\s+(?:do\s+not|don't|don’t)\s+"
        r"(?:prefer|like|enjoy)\s+[^.!?\n]{2,180}|"
        r"my\s+(?:favorite|favourite)\s+[^.!?\n]{3,180}\s+is\s+"
        r"[^.!?\n]{2,120}))\s*[.!?]*\s*$", re.I), "en"),
)
_FORGET_FACT_REQUESTS = (
    (re.compile(
        r"^\s*(?:please\s+)?forget(?:\s+(?:this|that))?\s*"
        r"[:：,\-]\s*(?P<query>.+?)\s*$", re.I | re.S), "en"),
    (re.compile(
        r"^\s*(?:lütfen\s+)?(?:(?:bunu|şunu)\s+)?unut\s*"
        r"[:：,\-]\s*(?P<query>.+?)\s*$", re.I | re.S), "tr"),
    (re.compile(
        r"^\s*(?:lütfen\s+)?(?:(?:bunu|şunu)\s+)?"
        r"(?:hafızandan|belleğinden)\s+sil\s*[:：,\-]\s*"
        r"(?P<query>.+?)\s*$", re.I | re.S), "tr"),
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
DIRECT_FACT_RECALL_SCORE = 0.72
RELATED_FACT_CONTEXT_SCORE = 0.48
_FUZZY_FACT_TERM_SCORE = 0.62
_FACT_SEARCH_CACHE_SIZE = 64
_PERSONAL_PREFERENCE_TOPICS = frozenset({"tercihlerim", "preferences"})
_STOPWORDS = frozenset(
    word.replace("ı", "i").replace("i\u0307", "i") for word in {
        "bir", "bu", "bunu", "bana", "ben", "da", "de", "does", "do", "how",
        "hangi", "hangisi", "hakkında", "ile", "için", "is", "işe", "mi", "mı", "mu",
        "mü", "ne", "neden", "nedir", "niçin", "kim", "kimi", "kimin", "kime",
        "kimden", "neresi", "nerede", "nereden", "nereye", "neler", "neyi", "neyin",
        "kaç", "kaçta", "kaçıncı", "tane", "zaman", "olarak", "ve", "yarar",
        "the", "a", "an", "am", "are", "was", "were", "to", "of", "for",
        "and", "what", "which",
        "who", "whom", "whose", "where", "when", "many", "much", "why", "you",
        "me", "about", "our", "their", "there", "know", "known", "remember", "taught",
        "teach", "learn", "learned", "ta", "te", "taki", "teki", "daki", "deki",
        "in", "ın", "un", "ün", "nın", "nin", "nun", "nün", "öğren",
        "öğrettin", "öğrettiğim", "öğrettiğin", "hatırla", "hatırlıyor", "bilgi",
        "bilgisi", "konusunda",
        "can", "could", "would", "will", "did", "has", "have", "had",
        "please", "tell", "explain", "describe",
        "show", "give", "i", "it", "my", "your", "this", "that", "sana",
        "bana", "sen", "senin", "benim", "lütfen", "anlat", "açıkla",
        "söyle", "göster", "ver", "verir", "verebilir", "misin", "mısın",
        "musun", "müsün", "neler",
    }
)
_FACT_QUESTION_RE = re.compile(
    r"\?|\b(?:nedir|ne|neden|niçin|ne işe yarar|nasıl|nasıl çalışır|"
    r"nasıl kullanılır|hangi|hangisi|kim|kimi|kimin|kime|kimden|mi|mı|mu|mü|"
    r"neresi|nerede|nereden|nereye|ne zaman|kaç|kaçıncı|neler|neyi|neyin|"
    r"what|who|whom|whose|where|when|how|which|why|explain|anlat)\b|"
    r"\b(?:can|could|would)\s+you\s+(?:tell|show|describe|give|explain)\b|"
    r"\b(?:bana\s+)?(?:söyler|gösterir|açıklar)\s+m[iıuü]s[iıuü]n\b|"
    r"^\s*(?:am|is|are|was|were|do|does|did|can|could|would|will|"
    r"has|have|had)\s+(?:i|you|we|they|he|she|it|this|that|there|"
    r"my|your|our|their|the|a|an)\b",
    re.I,
)
_TOPIC_MEMORY_QUESTIONS = (
    (re.compile(
        r"^\s*(?:(?:sana)\s+)?(?P<topic>.+?)"
        r"(?:\s+(?:hakkında|konusunda|ile\s+ilgili|üzerine)|"
        r"'?(?:ta|te|da|de))\s+"
        r"(?:(?:sana)\s+)?(?:(?:ne|neler)\s+"
        r"(?:öğrettim|öğretmiştim|öğrendin|öğrenmişsin|hatırlıyorsun)|"
        r"(?:öğrettiklerimi|öğrendiklerini)\s+hatırlat)"
        r"\s*[?.!]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:what\s+did\s+i\s+teach\s+you|"
        r"what\s+have\s+i\s+taught\s+you|"
        r"what\s+did\s+you\s+learn\s+from\s+me|"
        r"what\s+have\s+you\s+learned\s+from\s+me|"
        r"what\s+do\s+you\s+remember)\s+(?:about|regarding)\s+"
        r"(?P<topic>.+?)\s*[?.!]*\s*$", re.I), "en"),
)
_FULL_TOPIC_MESSAGE_REQUESTS = (
    (re.compile(
        r"^\s*(?:(?P<topic>.+?)\s+(?:hakkında|konusunda|ile\s+ilgili)\s+)?"
        r"(?:sana\s+)?(?:son\s+öğrettiğim|öğrettiğim(?:\s+son)?)\s+"
        r"(?:mesaj(?:ım|ımı|ın|ını)?|(?P<code>kod(?:u|un|unu)?)|"
        r"not(?:um|umu|un|unu)?)\s+"
        r"(?:tamamını|hepsini|tümünü)\s+(?:göster|getir|hatırlat)"
        r"\s*[?.!]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:show|display|retrieve|give)\s+(?:me\s+)?(?:the\s+)?"
        r"(?:(?:full|complete|entire)\s+)?(?:last\s+)?"
        r"(?:message|(?P<code>code)|lesson|note)\s+(?:that\s+)?i\s+taught\s+you"
        r"(?:\s+about\s+(?P<topic>.+?))?\s*[?.!]*\s*$", re.I), "en"),
)
_LESSON_START_PATTERNS = (
    (re.compile(
        r"^\s*(?:lora[,،]\s*)?(?:sana\s+)?(?P<topic>.+?)\s+"
        r"(?:öğreteceğim|öğretmek\s+istiyorum|öğretmeye\s+başlayacağım)"
        r"\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?P<topic>.+?)\s+sana\s+(?:öğreteceğim|"
        r"öğretmek\s+istiyorum)\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:i['’]ll|i\s+will|i\s+want\s+to|i\s+would\s+like\s+to|"
        r"i['’]d\s+like\s+to|i\s+am\s+going\s+to|i['’]m\s+going\s+to|"
        r"let\s+me)\s+"
        r"teach\s+you\s+(?P<topic>.+?)\s*[.!?]*\s*$", re.I), "en"),
)
_LESSON_END_PATTERNS = (
    (re.compile(
        r"^\s*(?:dersi|öğretimi|öğrenme\s+oturumunu)\s+"
        r"(?:bitir|sonlandır|durdur)\s*[.!?]*\s*$", re.I), "tr"),
    (re.compile(
        r"^\s*(?:finish|end|stop)\s+(?:the\s+)?"
        r"(?:lesson|teaching\s+session)\s*[.!?]*\s*$", re.I), "en"),
)


class LoraMemory:
    """Persist simple facts that Lora is explicitly taught."""

    VERSION = 4
    FILE_NAME = "lora_memory.json"
    FACTS_FILE_NAME = "lora_memory_facts.jsonl"
    MAX_TEACHING_CONTENT_CHARS = 20_000
    TEACHING_CONTENT_CHUNK_CHARS = 450
    MAX_SKIPPED_RULE_CONDITIONS = 8

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / self.FILE_NAME
        self.facts_path = self.root / self.FACTS_FILE_NAME
        self._lock = threading.RLock()
        self._data = self._load()
        self._personal_snapshot_cache: dict | None = None
        self._fact_search_cache: OrderedDict[tuple, list[dict]] = OrderedDict()

    def _invalidate_fact_caches(self) -> None:
        self._personal_snapshot_cache = None
        self._fact_search_cache.clear()
        type(self)._tokens.__func__.cache_clear()
        type(self)._term_trigrams.cache_clear()
        clear_learning_caches()

    def _load(self) -> dict:
        if not self.path.exists():
            if not self.facts_path.exists():
                self._write_facts([])
            return {"version": self.VERSION,
                    "identity": {"name": None, "history": []},
                    "facts_file": self.FACTS_FILE_NAME,
                    "teaching_session": None,
                    "pending_correction": None,
                    "pending_confirmation": None}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Lora's memory could not be read; the original file was kept: {self.path}"
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("identity"), dict):
            raise RuntimeError(f"Lora's memory has an unsupported format: {self.path}")
        data.setdefault("version", 1)
        if (not isinstance(data["version"], int)
                or data["version"] > self.VERSION):
            raise RuntimeError(f"Lora's memory has an unsupported version: {self.path}")
        data["identity"].setdefault("name", None)
        data["identity"].setdefault("history", [])
        history = data["identity"].get("history")
        identity_history_changed = (
            not isinstance(history, list) or len(history) > _MAX_IDENTITY_HISTORY)
        if not isinstance(history, list):
            data["identity"]["history"] = []
        elif len(history) > _MAX_IDENTITY_HISTORY:
            data["identity"]["history"] = history[-_MAX_IDENTITY_HISTORY:]
        had_teaching_session = "teaching_session" in data
        had_pending_correction = "pending_correction" in data
        had_pending_confirmation = "pending_confirmation" in data
        session = data.get("teaching_session")
        valid_teaching_session = (
            session is None
            or (isinstance(session, dict)
                and isinstance(session.get("topic"), str)
                and bool(session["topic"].strip())
                and session.get("language") in ("tr", "en"))
        )
        if not valid_teaching_session:
            data["teaching_session"] = None
        pending = data.get("pending_correction")
        valid_pending_correction = (
            pending is None
            or (isinstance(pending, dict)
                and isinstance(pending.get("prompt"), str)
                and 2 <= len(pending["prompt"].strip()) <= 4000
                and isinstance(pending.get("rejected_answer"), str)
                and 2 <= len(pending["rejected_answer"].strip()) <= 4000
                and isinstance(pending.get("is_fact"), bool)
                and ("related_prompts" not in pending
                     or (isinstance(pending["related_prompts"], list)
                         and len(pending["related_prompts"]) <= 2
                         and all(isinstance(prompt, str)
                                 and 2 <= len(prompt.strip()) <= 4000
                                 for prompt in pending["related_prompts"]))))
        )
        if not valid_pending_correction:
            data["pending_correction"] = None
        else:
            data.setdefault("pending_correction", None)
        confirmation = data.get("pending_confirmation")
        valid_pending_confirmation = (
            confirmation is None
            or (isinstance(confirmation, dict)
                and isinstance(confirmation.get("prompt"), str)
                and 2 <= len(confirmation["prompt"].strip()) <= 4000
                and isinstance(confirmation.get("answer"), str)
                and 2 <= len(confirmation["answer"].strip()) <= 4000
                and isinstance(confirmation.get("can_confirm"), bool)
                and isinstance(confirmation.get("is_fact"), bool)
                and ("source_context" not in confirmation
                     or (isinstance(confirmation["source_context"], str)
                         and 2 <= len(confirmation["source_context"].strip()) <= 1200))
                and (confirmation.get("fact_id") is None
                     or (type(confirmation.get("fact_id")) is int
                         and confirmation["fact_id"] >= 0))
                and ("related_prompts" not in confirmation
                     or (isinstance(confirmation["related_prompts"], list)
                         and len(confirmation["related_prompts"]) <= 2
                         and all(isinstance(prompt, str)
                                 and 2 <= len(prompt.strip()) <= 4000
                                 for prompt in confirmation["related_prompts"]))))
        )
        if not valid_pending_confirmation:
            data["pending_confirmation"] = None
        else:
            data.setdefault("pending_confirmation", None)
        pending_rule = data.get("pending_rule_question")
        valid_pending_rule = pending_rule is None or self._valid_pending_rule_question(pending_rule)
        if not valid_pending_rule:
            data.pop("pending_rule_question", None)
        pending_relation = data.get("pending_relation_question")
        valid_pending_relation = (pending_relation is None
                                  or self._valid_pending_relation_question(pending_relation))
        if not valid_pending_relation:
            data.pop("pending_relation_question", None)
        if self.facts_path.exists():
            needs_save = ("facts" in data
                          or data.get("version") != self.VERSION
                          or data.get("facts_file") != self.FACTS_FILE_NAME
                          or identity_history_changed
                          or not had_teaching_session
                          or not valid_teaching_session
                          or not had_pending_correction
                          or not valid_pending_correction
                          or not had_pending_confirmation
                          or not valid_pending_confirmation
                          or not valid_pending_rule
                          or not valid_pending_relation)
            if "facts" in data:
                backup_path = self.path.with_name(self.path.name + ".legacy.bak")
                try:
                    if not backup_path.exists():
                        shutil.copy2(self.path, backup_path)
                except OSError as exc:
                    raise RuntimeError(
                        f"Lora's memory backup failed; original file was kept: {self.path}"
                    ) from exc
            data.pop("facts", None)
            data["version"] = self.VERSION
            data["facts_file"] = self.FACTS_FILE_NAME
            if needs_save:
                self._save(data)
            return data
        if data.get("version", 1) >= self.VERSION or "facts_file" in data:
            raise RuntimeError(
                f"Lora's personal fact file is missing; original memory was kept: {self.facts_path}"
            )

        legacy_facts = data.get("facts", [])
        if not isinstance(legacy_facts, list):
            raise RuntimeError(f"Lora's memory has an unsupported fact list: {self.path}")
        backup_path = self.path.with_name(self.path.name + ".legacy.bak")
        try:
            if not backup_path.exists():
                shutil.copy2(self.path, backup_path)
            self._write_facts(legacy_facts)
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"Lora's personal memory migration failed; original file was kept: {self.path}"
            ) from exc
        data.pop("facts", None)
        data["version"] = self.VERSION
        data["facts_file"] = self.FACTS_FILE_NAME
        self._save(data)
        return data

    @property
    def name(self) -> str | None:
        with self._lock:
            value = self._data["identity"].get("name")
            return value if isinstance(value, str) and value else None

    def identity_snapshot(self) -> dict:
        with self._lock:
            return deepcopy(self._data["identity"])

    @staticmethod
    def name_question_language(text: str) -> str | None:
        for pattern, language in _NAME_QUESTIONS:
            if pattern.fullmatch(text):
                return language
        return None

    @staticmethod
    def is_knowledge_question(text: str) -> bool:
        return bool(_FACT_QUESTION_RE.search(text))

    def answer_location(self, query: LocationQuery) -> LocationResult | None:
        with self._lock:
            session = self.active_teaching_session()
            topic = session.get("topic") if session else None
            try:
                return answer_location_from_file(self.facts_path, query, topic, self._decode_fact)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Lora's personal facts could not be read; original file was kept: {self.facts_path}"
                ) from exc

    def answer_quantity(self, query: QuantityQuery) -> QuantityResult:
        with self._lock:
            session = self.active_teaching_session()
            topic = session.get("topic") if session else None
            try:
                return answer_quantity_from_file(self.facts_path, query, topic, self._decode_fact)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Lora's personal facts could not be read; original file was kept: {self.facts_path}"
                ) from exc

    def answer_learned_chain(self, query, lessons: BrainLessons,
                             *, reference_topic: str | None = None) -> SourceTransfer | None:
        with self._lock:
            session = self.active_teaching_session()
            topic = session.get("topic") if session else None
            if reference_topic is not None:
                if topic is not None and location_key(topic) != reference_topic:
                    return None
                topic = reference_topic
            try:
                return answer_learned_chain_from_file(
                    self.facts_path, query, lessons, topic, self._decode_fact)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Lora's personal facts could not be read; original file was kept: {self.facts_path}"
                ) from exc

    def answer_rule(self, query: RuleQuery, *, passage: PassageNotes | None = None) -> RuleResult | None:
        with self._lock:
            session = self.active_teaching_session()
            topic = session.get("topic") if session else None
            try:
                return answer_rule_from_file(self.facts_path, query, topic, self._decode_fact, passage=passage)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Lora's personal facts could not be read; original file was kept: {self.facts_path}"
                ) from exc

    @staticmethod
    def _valid_pending_relation_question(pending: object) -> bool:
        if not isinstance(pending, dict):
            return False

        def label(value, limit=220):
            return isinstance(value, str) and 0 < len(value.strip()) <= limit and "\n" not in value

        def scope(value):
            return value is None or value == "" or label(value, 100)

        subject, roles, gap = (pending.get(key) for key in ("subject", "roles", "gap"))
        if (not label(subject) or not isinstance(roles, list) or not 1 <= len(roles) <= 3
                or not all(label(role) for role in roles) or pending.get("language") not in ("tr", "en")
                or not scope(pending.get("reference_topic")) or not isinstance(gap, list) or len(gap) != 4):
            return False
        entity, role, topic, form = gap
        return (label(entity) and label(role) and scope(topic)
                and isinstance(form, list) and len(form) == 2
                and all(isinstance(part, list) and len(part) <= 3
                        and all(label(word, 80) for word in part) for part in form)
                and bool(form[0]))

    def pending_relation_question(self) -> dict | None:
        with self._lock:
            pending = self._data.get("pending_relation_question")
            return deepcopy(pending) if isinstance(pending, dict) else None

    def set_pending_relation_question(self, query, result: SourceTransfer, language: str,
                                      reference_topic: str | None) -> dict | None:
        gap = relation_gap_key(result)
        if gap is None:
            return None
        pending = {"subject": query[0], "roles": list(query[1]), "gap": gap,
                   "language": language, "reference_topic": reference_topic}
        if not self._valid_pending_relation_question(pending):
            return None
        with self._lock:
            updated = dict(self._data, pending_relation_question=pending,
                           pending_confirmation=None, pending_correction=None)
            updated.pop("pending_rule_question", None)
            self._save(updated)
            self._data = updated
        return pending

    def learn_relation_answer(self, pending: dict, value: str, lessons: BrainLessons):
        """Recheck the requested slot before storing the answer in that topic."""
        query = (pending["subject"], tuple(pending["roles"]))
        reference = pending.get("reference_topic")
        with self._lock:
            if self.pending_relation_question() != pending:
                return None
            current = self.answer_learned_chain(query, lessons, reference_topic=reference)
            if relation_gap_key(current) != pending["gap"]:
                self.clear_pending_relation_question()
                return None
            statement = statement_for_relation_answer(current, value)
            if statement is None:
                raise ValueError("the value could not be written using the taught relation")
            saved = self._store_taught_fact(statement, pending["language"], False, current.topic or None)
            self.clear_pending_relation_question()
            return saved, self.answer_learned_chain(query, lessons, reference_topic=reference)

    def clear_pending_relation_question(self) -> None:
        with self._lock:
            if "pending_relation_question" in self._data:
                updated = dict(self._data)
                updated.pop("pending_relation_question")
                self._save(updated)
                self._data = updated

    @staticmethod
    def _valid_pending_rule_question(pending: object) -> bool:
        if not isinstance(pending, dict):
            return False
        question, kind, topic = (pending.get(key) for key in ("question", "kind", "topic"))
        skipped = pending.get("skipped", [])
        query = parse_rule_query(question) if isinstance(question, str) else None
        return (query is not None and query.assumption is None
                and isinstance(kind, str) and 1 <= len(kind.strip()) <= 80
                and isinstance(pending.get("negative", False), bool)
                and isinstance(pending.get("location", False), bool)
                and isinstance(skipped, list) and len(skipped) <= LoraMemory.MAX_SKIPPED_RULE_CONDITIONS
                and all(isinstance(item, list) and len(item) == 2
                        and isinstance(item[0], str) and 1 <= len(item[0]) <= 240
                        and isinstance(item[1], bool) for item in skipped)
                and (topic is None or (isinstance(topic, str) and 1 <= len(topic.strip()) <= 100)))

    @staticmethod
    def pending_condition(pending: dict) -> RuleCondition:
        return RuleCondition(pending["kind"], pending.get("negative", False),
                             pending.get("location", False))

    @staticmethod
    def skipped_rule_conditions(pending: dict) -> frozenset[tuple[str, bool]]:
        return frozenset((label, location) for label, location in pending.get("skipped", ()))

    def pending_rule_question(self) -> dict | None:
        with self._lock:
            pending = self._data.get("pending_rule_question")
            return deepcopy(pending) if isinstance(pending, dict) else None

    def set_pending_rule_question(
        self, question: str, result: RuleResult, skipped: frozenset[tuple[str, bool]],
    ) -> RuleCondition | None:
        """Save the next condition and return exactly what the assistant should ask."""
        condition = result.next_condition(skipped)
        if condition is None:
            return None
        pending = {"question": question.strip(), "kind": condition.label,
                   "negative": condition.negative, "location": condition.location,
                   "topic": result.topic, "skipped": [list(item) for item in sorted(skipped)]}
        if not self._valid_pending_rule_question(pending):
            return None
        with self._lock:
            updated = dict(self._data, pending_rule_question=pending,
                           pending_confirmation=None, pending_correction=None)
            self._save(updated)
            self._data = updated
        return condition

    def clear_pending_rule_question(self) -> None:
        with self._lock:
            if "pending_rule_question" in self._data:
                updated = dict(self._data)
                updated.pop("pending_rule_question")
                self._save(updated)
                self._data = updated

    def recheck_rule_question(self, pending: dict) -> tuple[RuleQuery, RuleResult] | None:
        with self._lock:
            if self._data.get("pending_rule_question") != pending:
                return None
            query = parse_rule_query(pending["question"])
            if query is None:
                return None
            current = self.answer_rule(query)
            condition = self.pending_condition(pending)
            if (current is None or current.next_condition(self.skipped_rule_conditions(pending)) != condition
                    or current.topic != pending["topic"]):
                return None
            return query, current

    def learn_rule_condition(
        self, pending: dict, statement: str,
    ) -> tuple[RuleQuery, bool, RuleResult | None] | None:
        """Revalidate the question and save its matched response in the proof's lesson."""
        with self._lock:
            if self._data.get("pending_rule_question") != pending:
                return None
            checked = self.recheck_rule_question(pending)
            if checked is None:
                self.clear_pending_rule_question()
                return None
            query, current = checked

            # The stored answer changes the proof, so it cannot be applied again
            # after a restart even if clearing the pending question is interrupted.
            saved = self._store_taught_fact(statement, query.language, False, current.topic)
            self.clear_pending_rule_question()
            return query, saved["changed"], self.answer_rule(query)

    @staticmethod
    def topic_memory_question(text: str) -> dict | None:
        """Recognize direct questions about what the user taught on a topic."""
        for pattern, language in _FULL_TOPIC_MESSAGE_REQUESTS:
            match = pattern.fullmatch(text)
            if match is None:
                continue
            code_only = match.group("code") is not None
            if match.group("topic") is None:
                return {"topic": None, "language": language,
                        "full_message": True, "code_only": code_only}
            topic = re.sub(r"\s+", " ", match.group("topic").strip(
                " \t\r\n:：,.-'’\"“”"))
            if 2 <= len(topic) <= 100:
                return {"topic": topic, "language": language,
                        "full_message": True, "code_only": code_only}
        for pattern, language in _TOPIC_MEMORY_QUESTIONS:
            match = pattern.fullmatch(text)
            if match is None:
                continue
            topic = re.sub(r"\s+", " ", match.group("topic").strip(
                " \t\r\n:：,.-'’\"“”"))
            if 2 <= len(topic) <= 100:
                return {"topic": topic, "language": language}
        return None

    def start_teaching_session_from_text(self, text: str) -> dict | None:
        """Persist an explicitly announced topic for natural-language lessons."""
        for pattern, language in _LESSON_START_PATTERNS:
            match = pattern.fullmatch(text)
            if match is None:
                continue
            topic = re.sub(r"\s+", " ", match.group("topic").strip(
                " \t\r\n:：,.-'’\"“”"))
            if not topic or len(topic) > 80:
                return None
            with self._lock:
                current = self._data.get("teaching_session")
                same_topic = (isinstance(current, dict)
                              and current.get("topic", "").casefold()
                              == topic.casefold())
                if not same_topic:
                    updated = dict(self._data)
                    updated["teaching_session"] = {
                        "topic": topic,
                        "language": language,
                        "started_at": datetime.now(timezone.utc).isoformat(),
                    }
                    self._save(updated)
                    self._data = updated
                    self._personal_snapshot_cache = None
                return {"topic": topic, "language": language,
                        "changed": not same_topic,
                        "previous_topic": (current.get("topic")
                                           if isinstance(current, dict)
                                           and not same_topic else None)}
        return None

    def end_teaching_session_from_text(self, text: str) -> dict | None:
        """End the persisted topic only for an explicit finish command."""
        language = next((language for pattern, language in _LESSON_END_PATTERNS
                         if pattern.fullmatch(text)), None)
        if language is None:
            return None
        with self._lock:
            current = self._data.get("teaching_session")
            if not isinstance(current, dict):
                return {"ended": False, "topic": None, "language": language}
            updated = dict(self._data)
            updated["teaching_session"] = None
            self._save(updated)
            self._data = updated
            self._personal_snapshot_cache = None
            return {"ended": True, "topic": current.get("topic"),
                    "language": language}

    def active_teaching_session(self) -> dict | None:
        with self._lock:
            session = self._data.get("teaching_session")
            return deepcopy(session) if isinstance(session, dict) else None

    def set_pending_correction(self, prompt: str, rejected_answer: str,
                               is_fact: bool = False,
                               related_prompts: list[str] | None = None) -> bool:
        """Persist the answer awaiting an immediate user correction."""
        if not isinstance(prompt, str) or not isinstance(rejected_answer, str):
            return False
        prompt, rejected_answer = prompt.strip(), rejected_answer.strip()
        if (not 2 <= len(prompt) <= 4000
                or not 2 <= len(rejected_answer) <= 4000
                or not isinstance(is_fact, bool)):
            return False
        related = []
        if related_prompts is not None:
            if not isinstance(related_prompts, list):
                return False
            for related_prompt in related_prompts[:2]:
                if not isinstance(related_prompt, str):
                    continue
                related_prompt = related_prompt.strip()
                if (2 <= len(related_prompt) <= 4000
                        and related_prompt.casefold() != prompt.casefold()
                        and all(related_prompt.casefold() != saved.casefold()
                                for saved in related)):
                    related.append(related_prompt)
        with self._lock:
            updated = dict(self._data)
            updated["pending_correction"] = {
                "prompt": prompt,
                "rejected_answer": rejected_answer,
                "is_fact": is_fact,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            if related:
                updated["pending_correction"]["related_prompts"] = related
            self._save(updated)
            self._data = updated
        return True

    def pending_correction(self) -> dict | None:
        with self._lock:
            pending = self._data.get("pending_correction")
            return deepcopy(pending) if isinstance(pending, dict) else None

    def clear_pending_correction(self) -> bool:
        with self._lock:
            if not isinstance(self._data.get("pending_correction"), dict):
                return False
            updated = dict(self._data)
            updated["pending_correction"] = None
            self._save(updated)
            self._data = updated
        return True

    def set_pending_confirmation(self, prompt: str, answer: str,
                                 can_confirm: bool = True,
                                 is_fact: bool = False,
                                 fact_id: int | None = None,
                                 related_prompts: list[str] | None = None,
                                 source_context: str | None = None) -> bool:
        """Persist a teachable answer until the next user feedback turn."""
        if (not isinstance(prompt, str) or not isinstance(answer, str)
                or not isinstance(can_confirm, bool)
                or not isinstance(is_fact, bool)
                or (fact_id is not None
                    and (type(fact_id) is not int or fact_id < 0))
                or (source_context is not None
                    and (not isinstance(source_context, str)
                         or not 2 <= len(source_context.strip()) <= 1200))):
            return False
        prompt, answer = prompt.strip(), answer.strip()
        if not 2 <= len(prompt) <= 4000 or not 2 <= len(answer) <= 4000:
            return False
        related = []
        if related_prompts is not None:
            if not isinstance(related_prompts, list):
                return False
            for related_prompt in related_prompts[:2]:
                if not isinstance(related_prompt, str):
                    continue
                related_prompt = related_prompt.strip()
                if (2 <= len(related_prompt) <= 4000
                        and related_prompt.casefold() != prompt.casefold()
                        and all(related_prompt.casefold() != saved.casefold()
                                for saved in related)):
                    related.append(related_prompt)
        pending = {
            "prompt": prompt,
            "answer": answer,
            "can_confirm": can_confirm,
            "is_fact": is_fact,
            "fact_id": fact_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if related:
            pending["related_prompts"] = related
        if isinstance(source_context, str):
            pending["source_context"] = source_context.strip()
        with self._lock:
            updated = dict(self._data)
            updated["pending_confirmation"] = pending
            self._save(updated)
            self._data = updated
        return True

    def pending_confirmation(self) -> dict | None:
        with self._lock:
            pending = self._data.get("pending_confirmation")
            return deepcopy(pending) if isinstance(pending, dict) else None

    def clear_pending_confirmation(self) -> bool:
        with self._lock:
            if not isinstance(self._data.get("pending_confirmation"), dict):
                return False
            updated = dict(self._data)
            updated["pending_confirmation"] = None
            self._save(updated)
            self._data = updated
        return True

    def learn_from_text(self, text: str) -> dict | None:
        """Learn a directly stated name; return None for unrelated text."""
        # A name question such as "Adın ne?" also matches the permissive
        # statement pattern below (where "ne" is captured as the name).
        # Keep questions out of the teaching path so asking Lora's name can
        # never overwrite her identity.
        if any(pattern.fullmatch(text) for pattern, _ in _NAME_QUESTIONS):
            return None
        with self._lock:
            for pattern, language in _NAME_STATEMENTS:
                match = pattern.fullmatch(text)
                if not match:
                    continue
                name = match.group("name")
                if not name or len(name) > 40:
                    return None
                current = self._data["identity"].get("name") or ""
                changed = name.casefold() != current.casefold()
                if changed:
                    now = datetime.now(timezone.utc).isoformat()
                    updated = dict(self._data)
                    identity = deepcopy(self._data["identity"])
                    identity["name"] = name
                    identity["history"].append({
                        "name": name,
                        "source_text": text.strip(),
                        "learned_at": now,
                    })
                    identity["history"] = identity["history"][-_MAX_IDENTITY_HISTORY:]
                    updated["identity"] = identity
                    self._save(updated)
                    self._data = updated
                    self._personal_snapshot_cache = None
                return {"name": self._data["identity"]["name"],
                        "language": language, "changed": changed}
        return None

    def learn_fact_from_text(self, text: str,
                             rejected_texts: list[str] | None = None,
                             rejected_fact_id: int | None = None) -> dict | None:
        """Save a short, explicitly taught statement as unverified knowledge."""
        parsed = None
        correction = False
        for pattern, language in _CORRECTION_PREFIXES:
            match = pattern.fullmatch(text)
            if match:
                parsed = (match.group("fact").strip(" \t\r\n:：,.-"), language)
                correction = True
                break
        if parsed is None:
            for pattern, language in (*_FACT_PREFIXES, *_FACT_SUFFIXES):
                match = pattern.fullmatch(text)
                if match:
                    parsed = (match.group("fact").strip(" \t\r\n:：,.-"), language)
                    break
        if parsed is None:
            return None
        fact_text, language = parsed
        if len(fact_text) < 3 or len(fact_text) > 2000:
            return None
        session = self.active_teaching_session()
        topic = session.get("topic") if session else None
        return self._store_taught_fact(
            fact_text, language, correction, topic,
            rejected_texts=rejected_texts,
            rejected_fact_id=rejected_fact_id)

    def revise_relation(self, update: RelationUpdate) -> dict:
        with self._lock:
            session = self.active_teaching_session()
            topic = session.get("topic") if session else None
            return self._store_taught_fact(update.statement, update.language, True, topic,
                                          relation_update=update)

    def learn_personal_preference_from_text(self, text: str) -> dict | None:
        """Remember narrow, clearly stated first-person preferences."""
        if not isinstance(text, str) or len(text) > 2000:
            return None
        for pattern, language in _PERSONAL_PREFERENCE_STATEMENTS:
            match = pattern.fullmatch(text)
            if match is None:
                continue
            fact_text = match.group("fact").strip()
            topic = "tercihlerim" if language == "tr" else "preferences"
            learned = self._store_taught_fact(fact_text, language, False, topic)
            learned["user_preference"] = True
            return learned
        return None

    @staticmethod
    def parse_forget_request(text: str) -> dict | None:
        """Parse an explicit request to forget a note or taught lesson."""
        if not isinstance(text, str) or len(text) > BrainLessons.MAX_FIELD_CHARS + 100:
            return None
        for pattern, language in _FORGET_FACT_REQUESTS:
            match = pattern.fullmatch(text)
            if match is None:
                continue
            query = match.group("query").strip()
            if BrainLessons.split_contextual_prompt(query) is not None:
                return {"query": query, "language": language, "kind": "lesson"}
            query = query.lstrip(" \t\r\n.!?")
            kind = None
            target = re.fullmatch(r"(?:not|note)\s*[:：]\s*(.+)", query, re.I | re.S)
            if target is not None:
                kind, query = "fact", target.group(1).strip()
            else:
                target = re.fullmatch(r"(?:ders|lesson)\s*[:：]\s*(.+)", query, re.I | re.S)
                if target is not None:
                    kind, query = "lesson", target.group(1).strip()
                    if BrainLessons.split_contextual_prompt(query) is not None:
                        return {"query": query, "language": language, "kind": kind}
            query = query.strip(" \t\r\n.!?")
            if len(text) <= 2100 and "\n" not in query and 2 <= len(query) <= 2000:
                return {"query": query, "language": language, "kind": kind}
        return None

    def learn_teaching_content(self, text: str) -> dict | None:
        """Persist a plain statement as a note under the active lesson topic."""
        session = self.active_teaching_session()
        if session is None:
            return None
        fact_text = text.strip()
        if len(fact_text) < 3:
            return None
        topic = session.get("topic")
        language = session.get("language", "tr")
        if len(fact_text) > self.MAX_TEACHING_CONTENT_CHARS:
            return {"too_long": True, "topic": topic,
                    "language": language,
                    "max_chars": self.MAX_TEACHING_CONTENT_CHARS}
        chunks = self._split_teaching_content(
            fact_text, self.TEACHING_CONTENT_CHUNK_CHARS)
        return self._store_teaching_content_chunks(
            fact_text, chunks, language, topic)

    @staticmethod
    def _split_teaching_content(text: str, max_chars: int) -> list[str]:
        """Split long lesson text near line or word boundaries without dropping bytes."""
        chunks = []
        start = 0
        while start < len(text):
            end = min(len(text), start + max_chars)
            if end < len(text):
                floor = start + max_chars // 2
                line_break = text.rfind("\n", floor, end)
                if line_break >= floor:
                    end = line_break + 1
                else:
                    space = text.rfind(" ", floor, end)
                    if space >= floor:
                        end = space + 1
            chunks.append(text[start:end])
            start = end
        return chunks

    def _store_teaching_content_chunks(self, full_text: str,
                                       chunks: list[str], language: str,
                                       topic: str) -> dict:
        """Append bounded, ordered chunks for one durable teaching message."""
        topic_key = topic.casefold()
        content_kind = "code" if BrainLessons.looks_like_code(full_text) else "text"
        group_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            max_id = 0
            known = {"text": full_text, "language": language, "topic": topic,
                     "changed": False, "chunk_count": len(chunks), "stored_chunks": 0}
            # Groups are written consecutively. Compare whole active messages:
            # two code samples may share a header or differ only in case.
            for saved_group, records in groupby(
                    self._iter_facts(), key=lambda row: row.get("teaching_group_id")):
                matches = bool(saved_group)
                count = 0
                for fact in records:
                    fact_id = fact.get("id")
                    if type(fact_id) is int:
                        max_id = max(max_id, fact_id)
                    active = (fact.get("status", "active") == "active"
                              and (fact.get("topic") or "").casefold() == topic_key)
                    if not saved_group and active and fact["text"] == full_text:
                        return known
                    matches = (matches and active and count < len(chunks)
                               and fact.get("source_chunk_count") == len(chunks)
                               and fact.get("source_chunk_index") == count
                               and fact.get("chunk_count") == len(chunks)
                               and fact.get("chunk_index") == count
                               and fact["text"] == chunks[count])
                    count += 1
                if matches and count == len(chunks):
                    return known

            new_records = []
            for source_index, chunk in enumerate(chunks):
                max_id += 1
                new_records.append({
                    "id": max_id,
                    "text": chunk,
                    "source": "human",
                    "language": language,
                    "verification": "unverified",
                    "status": "active",
                    "correction": False,
                    "learned_at": now,
                    "topic": topic,
                    "content_kind": content_kind,
                    "teaching_group_id": group_id,
                    "chunk_index": source_index,
                    "chunk_count": len(chunks),
                    "source_chunk_index": source_index,
                    "source_chunk_count": len(chunks),
                })

            temporary = self._facts_temporary_path()
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for fact in self._iter_facts():
                        target.write(json.dumps(fact, ensure_ascii=False) + "\n")
                    for fact in new_records:
                        target.write(json.dumps(fact, ensure_ascii=False) + "\n")
                durable_replace(temporary, self.facts_path)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            self._invalidate_fact_caches()
            return {"text": full_text, "language": language,
                    "topic": topic, "changed": True,
                    "chunk_count": len(chunks),
                    "stored_chunks": len(new_records)}

    def mark_fact_disputed(self, fact_id: int) -> bool:
        """Remove a user-disputed fact from active recall without deleting it."""
        return self._retire_fact(fact_id)

    def forget_fact(self, fact_id: int) -> bool:
        """Delete one note, or the whole teaching message that contains it."""
        try:
            fact_id = int(fact_id)
        except (TypeError, ValueError):
            return False
        if fact_id <= 0:
            return False
        temporary = self._facts_temporary_path()
        changed = False
        with self._lock:
            teaching_group_id = None
            for fact in self._iter_facts():
                if fact.get("id") == fact_id:
                    teaching_group_id = fact.get("teaching_group_id")
                    break
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for fact in self._iter_facts():
                        same_teaching_message = (
                            isinstance(teaching_group_id, str)
                            and bool(teaching_group_id)
                            and fact.get("teaching_group_id") == teaching_group_id)
                        if fact.get("id") == fact_id or same_teaching_message:
                            changed = True
                            continue
                        target.write(json.dumps(fact, ensure_ascii=False) + "\n")
                if changed:
                    durable_replace(temporary, self.facts_path)
                    self._invalidate_fact_caches()
            finally:
                temporary.unlink(missing_ok=True)
        return changed

    def fact_group_texts(self, fact_id: int) -> list[str]:
        """Return all note chunks that will be deleted with this record."""
        try:
            fact_id = int(fact_id)
        except (TypeError, ValueError):
            return []
        if fact_id <= 0:
            return []
        with self._lock:
            group_id = None
            target_text = None
            for fact in self._iter_facts():
                if fact.get("id") == fact_id:
                    group_id = fact.get("teaching_group_id")
                    target_text = fact.get("text")
                    break
            if not isinstance(group_id, str) or not group_id:
                return [target_text] if isinstance(target_text, str) else []
            return [fact["text"] for fact in self._iter_facts()
                    if fact.get("teaching_group_id") == group_id
                    and isinstance(fact.get("text"), str)]

    def teaching_message_for_fact(self, fact_id: int) -> dict | None:
        """Reconstruct one active teaching message and report whether it is complete."""
        if type(fact_id) is not int or fact_id <= 0:
            return None
        with self._lock:
            target = next((fact for fact in self._iter_facts()
                           if fact.get("id") == fact_id
                           and fact.get("status", "active") == "active"), None)
            if target is None:
                return None
            group_id = target.get("teaching_group_id")
            if not isinstance(group_id, str) or not group_id:
                return {"text": target["text"], "complete": True,
                        "topic": target.get("topic"),
                        "language": target.get("language", "tr"),
                        "content_kind": target.get("content_kind"),
                        "verification": target.get("verification", "unverified"),
                        "confirmation_count": target.get("confirmation_count", 0)}

            items = [fact for fact in self._iter_facts()
                     if fact.get("teaching_group_id") == group_id
                     and fact.get("status", "active") == "active"
                     and isinstance(fact.get("text"), str)]
            items.sort(key=lambda fact: (
                fact.get("chunk_index") if type(fact.get("chunk_index")) is int
                else fact.get("id", 0)))
            source_count = target.get("source_chunk_count")
            source_indices = [fact.get("source_chunk_index") for fact in items]
            complete = (
                type(source_count) is int and source_count > 0
                and len(items) == source_count
                and all(type(fact.get("source_chunk_count")) is int
                        and fact["source_chunk_count"] == source_count
                        for fact in items)
                and source_indices == list(range(source_count))
                and all(type(fact.get("chunk_count")) is int
                        and fact["chunk_count"] == source_count
                        and type(fact.get("chunk_index")) is int
                        and fact["chunk_index"] == index
                        for index, fact in enumerate(items)))
            if complete:
                content = "".join(fact["text"] for fact in items)
            elif type(source_count) is int and source_count > 0 and source_indices and all(
                    type(index) is int and 0 <= index < source_count
                    for index in source_indices):
                marker = ("\n[…eksik kayıtlı parça…]\n"
                          if target.get("language") == "tr" else
                          "\n[…missing saved part…]\n")
                parts = []
                expected = 0
                for index, fact in zip(source_indices, items):
                    if index != expected:
                        parts.append(marker)
                    parts.append(fact["text"])
                    expected = index + 1
                if expected != source_count:
                    parts.append(marker)
                content = "".join(parts)
            else:
                marker = ("\n[…eksik kayıtlı parça…]\n"
                          if target.get("language") == "tr" else
                          "\n[…missing saved part…]\n")
                content = marker.join(fact["text"] for fact in items)

            all_confirmed = complete and bool(items) and all(
                fact.get("verification") == "human-confirmed" for fact in items)
            try:
                confirmation_count = (min(max(0, int(fact.get("confirmation_count", 0)))
                                          for fact in items)
                                      if all_confirmed else 0)
            except (TypeError, ValueError, OverflowError):
                confirmation_count = 0
            return {"text": content, "complete": complete,
                    "topic": target.get("topic"),
                    "language": target.get("language", "tr"),
                    "content_kind": target.get("content_kind"),
                    "verification": ("human-confirmed" if all_confirmed
                                     else "unverified"),
                    "confirmation_count": confirmation_count,
                    "chunk_count": len(items)}

    def _retire_fact(self, fact_id: int,
                     reason: str = "human_disputed",
                     superseded_by: int | None = None) -> bool:
        try:
            fact_id = int(fact_id)
        except (TypeError, ValueError):
            return False
        if fact_id <= 0:
            return False
        now = datetime.now(timezone.utc).isoformat()
        temporary = self._facts_temporary_path()
        changed = False
        with self._lock:
            teaching_group_id = next((fact.get("teaching_group_id")
                                      for fact in self._iter_facts()
                                      if fact.get("id") == fact_id), None)
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for fact in self._iter_facts():
                        same_message = (isinstance(teaching_group_id, str)
                                        and bool(teaching_group_id)
                                        and fact.get("teaching_group_id") == teaching_group_id)
                        if ((fact.get("id") == fact_id or same_message)
                                and fact.get("status", "active") != "superseded"):
                            fact["status"] = "superseded"
                            fact["superseded_reason"] = reason
                            fact["retired_at"] = now
                            if reason == "human_disputed":
                                fact["disputed_at"] = now
                            elif reason == "human_correction":
                                fact["corrected_at"] = now
                            if type(superseded_by) is int and superseded_by > 0:
                                fact["superseded_by"] = superseded_by
                            changed = True
                        target.write(json.dumps(fact, ensure_ascii=False) + "\n")
                if changed:
                    durable_replace(temporary, self.facts_path)
                    self._invalidate_fact_caches()
            finally:
                temporary.unlink(missing_ok=True)
        return changed

    def confirm_fact(self, fact_id: int) -> bool:
        """Record that the user confirmed a recalled personal fact."""
        try:
            fact_id = int(fact_id)
        except (TypeError, ValueError):
            return False
        if fact_id <= 0:
            return False
        now = datetime.now(timezone.utc).isoformat()
        temporary = self._facts_temporary_path()
        changed = False
        with self._lock:
            teaching_group_id = next((fact.get("teaching_group_id")
                                      for fact in self._iter_facts()
                                      if fact.get("id") == fact_id), None)
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for fact in self._iter_facts():
                        same_message = (isinstance(teaching_group_id, str)
                                        and bool(teaching_group_id)
                                        and fact.get("teaching_group_id") == teaching_group_id)
                        if ((fact.get("id") == fact_id or same_message)
                                and fact.get("status", "active") != "superseded"):
                            try:
                                count = max(0, int(fact.get("confirmation_count", 0)))
                            except (TypeError, ValueError):
                                count = 0
                            fact["verification"] = "human-confirmed"
                            fact["confirmation_count"] = count + 1
                            fact.setdefault("first_confirmed_at", now)
                            fact["last_confirmed_at"] = now
                            changed = True
                        target.write(json.dumps(fact, ensure_ascii=False) + "\n")
                if changed:
                    durable_replace(temporary, self.facts_path)
                    self._invalidate_fact_caches()
            finally:
                temporary.unlink(missing_ok=True)
        return changed

    def _store_taught_fact(self, fact_text: str, language: str,
                           correction: bool, topic: str | None,
                           rejected_texts: list[str] | None = None,
                           rejected_fact_id: int | None = None, *,
                           relation_update: RelationUpdate | None = None) -> dict:
        if type(rejected_fact_id) is not int or rejected_fact_id <= 0:
            rejected_fact_id = None
        explicit_rejections = []
        if isinstance(rejected_texts, list):
            for rejected_text in rejected_texts[:2]:
                if not isinstance(rejected_text, str):
                    continue
                rejected_text = rejected_text.strip()
                if (2 <= len(rejected_text) <= 2000
                        and rejected_text.casefold() != fact_text.casefold()
                        and all(rejected_text.casefold() != saved.casefold()
                                for saved in explicit_rejections)):
                    explicit_rejections.append(rejected_text)
        with self._lock:
            duplicate_example = None
            max_id = 0
            topic_key = (topic or "").casefold()
            relation_scope = location_key(topic or "") if relation_update is not None else None
            note = {"text": fact_text, "topic": topic}
            generic_correction = correction and relation_update is None
            location = read_location_note(note) if generic_correction else None
            rule = read_rule_note(note) if generic_correction else None
            quantity = read_quantity_note(note) if generic_correction else None
            has_structured_revision = False
            for fact in self._iter_facts():
                max_id = max(max_id, fact.get("id", 0))
                if (fact.get("status", "active") != "superseded"
                        and fact.get("text", "").casefold() == fact_text.casefold()
                        and (fact.get("topic") or "").casefold() == topic_key):
                    duplicate_example = fact
                elif not has_structured_revision:
                    if location is not None:
                        old_location = read_location_note(fact)
                        has_structured_revision = (old_location is not None
                                                   and replaces_location(location, old_location))
                    elif rule is not None:
                        old_rule = read_rule_note(fact)
                        has_structured_revision = (old_rule is not None
                                                   and replaces_rule_note(rule, old_rule))
                    elif quantity is not None:
                        old_quantity = read_quantity_note(fact)
                        has_structured_revision = (old_quantity is not None
                                                   and replaces_quantity(quantity, old_quantity))
            if duplicate_example is not None and not has_structured_revision and relation_update is None:
                superseded_count = 0
                duplicate_id = duplicate_example.get("id")
                if (correction and rejected_fact_id is not None
                        and duplicate_id != rejected_fact_id
                        and self._retire_fact(
                            rejected_fact_id, reason="human_correction",
                            superseded_by=(duplicate_id
                                           if type(duplicate_id) is int
                                           else None))):
                    superseded_count = 1
                return {"text": duplicate_example["text"], "language": language,
                        "topic": topic,
                        "changed": superseded_count > 0,
                        "correction": correction,
                        "superseded_count": superseded_count}
            next_id = max_id + 1
            superseded_count = 0
            new_terms = self._tokens(fact_text) if generic_correction else set()
            new_fact = {
                "id": next_id,
                "text": fact_text,
                "source": "human",
                "language": language,
                "verification": "unverified",
                "status": "active",
                "correction": correction,
                "learned_at": datetime.now(timezone.utc).isoformat(),
            }
            if topic:
                new_fact["topic"] = topic
            if relation_update is not None:
                new_fact["relation_revision"] = [list(part) for part in relation_update.form]
            temporary = self._facts_temporary_path()
            saved_rejections = list(explicit_rejections)
            try:
                with temporary.open("w", encoding="utf-8") as target:
                    for previous in self._iter_facts():
                        should_supersede = False
                        if relation_update is not None:
                            previous_note = active_note_text(previous, MAX_RELATION_NOTE_LENGTH)
                            should_supersede = (
                                previous_note is not None
                                and location_key(previous.get("topic") or "") == relation_scope
                                and replaces_relation_note(relation_update, previous_note))
                        elif (generic_correction
                                and previous.get("status", "active") != "superseded"):
                            directly_rejected = (
                                rejected_fact_id is not None
                                and previous.get("id") == rejected_fact_id)
                            old_location = read_location_note(previous)
                            old_rule = read_rule_note(previous)
                            old_quantity = read_quantity_note(previous)
                            if directly_rejected:
                                should_supersede = True
                            elif location is not None and old_location is not None:
                                should_supersede = replaces_location(location, old_location)
                            elif rule is not None and old_rule is not None:
                                should_supersede = replaces_rule_note(rule, old_rule)
                            elif quantity is not None and old_quantity is not None:
                                should_supersede = replaces_quantity(quantity, old_quantity)
                            elif all(item is None for item in (location, old_location, rule, old_rule,
                                                              quantity, old_quantity)):
                                previous_topic = previous.get("topic") or ""
                                compatible_topics = (
                                    not topic or not previous_topic
                                    or previous_topic.casefold() == topic_key)
                                old_terms = self._tokens(previous.get("text", ""))
                                shared = new_terms & old_terms
                                shorter_size = min(len(new_terms), len(old_terms))
                                should_supersede = (compatible_topics and shorter_size >= 2
                                                    and len(shared) >= 2
                                                    and len(shared) / shorter_size >= 0.5)
                        if should_supersede:
                            previous_text = previous.get("text")
                            if (isinstance(previous_text, str)
                                    and previous_text.strip()
                                    and len(saved_rejections) < 2
                                    and all(previous_text.casefold()
                                            != saved.casefold()
                                            for saved in saved_rejections)):
                                saved_rejections.append(previous_text.strip())
                            previous["status"] = "superseded"
                            previous["superseded_by"] = next_id
                            previous["superseded_reason"] = "human_correction"
                            superseded_count += 1
                        target.write(json.dumps(previous, ensure_ascii=False) + "\n")
                    new_fact["supersedes_count"] = superseded_count
                    if saved_rejections:
                        new_fact["rejected_texts"] = saved_rejections[:2]
                    target.write(json.dumps(new_fact, ensure_ascii=False) + "\n")
                durable_replace(temporary, self.facts_path)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            self._invalidate_fact_caches()
            return {"text": fact_text, "language": language, "changed": True,
                    "topic": topic, "correction": correction,
                    "relation_revision": relation_update is not None,
                    "superseded_count": superseded_count}

    @staticmethod
    def _stem(word: str) -> str:
        return stem_turkish_word(word)

    @classmethod
    @lru_cache(maxsize=512)
    def _tokens(cls, text: str) -> frozenset[str]:
        if not isinstance(text, str):
            return frozenset()
        normalized = text.casefold().replace("ı", "i").replace("i\u0307", "i")
        return frozenset(cls._stem(word) for word in _WORD_RE.findall(normalized)
                         if len(word) > 1 and word not in _STOPWORDS)

    @staticmethod
    @lru_cache(maxsize=4096)
    def _term_trigrams(term: str) -> frozenset[str]:
        if len(term) < 5:
            return frozenset()
        return frozenset(term[index:index + 3]
                         for index in range(len(term) - 2))

    @staticmethod
    def _fact_term_similarity(left: str, right: str) -> float:
        if left == right:
            return 1.0
        if min(len(left), len(right)) < 5:
            return 0.0
        return character_ngram_similarity(left, right)

    @classmethod
    def has_content_term_overlap(cls, query: str, text: str) -> bool:
        """Check for at least one meaningful word or spelling match in note text."""
        query_terms = cls._tokens(query)
        fact_terms = cls._tokens(text)
        return any(
            cls._fact_term_similarity(query_term, fact_term)
            >= _FUZZY_FACT_TERM_SCORE
            for query_term in query_terms
            for fact_term in fact_terms
        )

    @classmethod
    def _query_term_index(
            cls, query_terms: AbstractSet[str]
    ) -> tuple[tuple[str, ...], dict[str, int], dict[str, frozenset[int]]]:
        query_list = tuple(sorted(query_terms))
        exact_query_indices = {
            term: index for index, term in enumerate(query_list)
        }
        query_indices_by_trigram: dict[str, set[int]] = {}
        for query_index, query_term in enumerate(query_list):
            for trigram in cls._term_trigrams(query_term):
                query_indices_by_trigram.setdefault(trigram, set()).add(
                    query_index)
        frozen_trigram_index = {
            trigram: frozenset(indices)
            for trigram, indices in query_indices_by_trigram.items()
        }
        return query_list, exact_query_indices, frozen_trigram_index

    @classmethod
    def _matching_fact_term_candidates(
            cls,
            query_index: tuple[tuple[str, ...], dict[str, int],
                               dict[str, frozenset[int]]],
            fact_terms: AbstractSet[str]
    ) -> Iterator[tuple[float, int, int]]:
        query_list, exact_query_indices, query_indices_by_trigram = query_index
        for fact_index, fact_term in enumerate(sorted(fact_terms)):
            possible_query_indices = set()
            exact_index = exact_query_indices.get(fact_term)
            if exact_index is not None:
                possible_query_indices.add(exact_index)
            for trigram in cls._term_trigrams(fact_term):
                possible_query_indices.update(
                    query_indices_by_trigram.get(trigram, ()))
            for query_index in sorted(possible_query_indices):
                query_term = query_list[query_index]
                similarity = cls._fact_term_similarity(query_term, fact_term)
                if similarity >= _FUZZY_FACT_TERM_SCORE:
                    yield similarity, query_index, fact_index

    @classmethod
    def _weighted_fact_coverage(
            cls,
            query_index: tuple[
                tuple[str, ...], dict[str, int], dict[str, frozenset[int]]
            ],
            weights: dict[str, float],
            fact_terms: AbstractSet[str],
            total_weight: float) -> float:
        """Match terms one-to-one after indexing likely trigram matches."""
        query_list = query_index[0]
        candidates = [
            (similarity * weights[query_list[query_term_index]], similarity,
             query_term_index, fact_term_index)
            for similarity, query_term_index, fact_term_index
            in cls._matching_fact_term_candidates(query_index, fact_terms)
        ]
        candidates.sort(reverse=True)
        used_query = set()
        used_fact = set()
        matched_weight = 0.0
        for weighted_similarity, _, query_index, fact_index in candidates:
            if query_index in used_query or fact_index in used_fact:
                continue
            used_query.add(query_index)
            used_fact.add(fact_index)
            matched_weight += weighted_similarity
        return matched_weight / total_weight if total_weight else 0.0

    def _facts_signature(self) -> tuple[int, int, int, int]:
        try:
            stat = self.facts_path.stat()
            return (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size,
                    getattr(stat, "st_ino", 0))
        except OSError:
            return (0, 0, 0, 0)

    def exact_fact_matches(self, query: str) -> list[dict]:
        """Find a quoted active note or detect that the quote is ambiguous."""
        def quote_key(text: str) -> str:
            return " ".join(text.casefold().split()).rstrip(".!?")

        key = quote_key(query)
        matches = []
        with self._lock:
            for fact in self._iter_facts():
                if (fact.get("status", "active") == "active"
                        and quote_key(fact["text"]) == key):
                    matches.append(fact)
                    if len(matches) == 2:
                        break
        return matches

    def search_facts(self, query: str, limit: int = 8,
                     min_score: float = DIRECT_FACT_RECALL_SCORE) -> list[dict]:
        """Rank taught notes by weighted coverage of the question's key terms."""
        if limit <= 0:
            return []
        query_terms = self._tokens(query)
        if not query_terms:
            return []
        query_index = self._query_term_index(query_terms)
        query_list = query_index[0]
        query_negated = has_explicit_negation(query)
        query_key = " ".join(query.split()).casefold()
        with self._lock:
            cache_key = (self._facts_signature(), query_key, limit, min_score)
            if cache_key in self._fact_search_cache:
                self._fact_search_cache.move_to_end(cache_key)
                return deepcopy(self._fact_search_cache[cache_key])

            def remember(result: list[dict]) -> list[dict]:
                self._fact_search_cache[cache_key] = deepcopy(result)
                self._fact_search_cache.move_to_end(cache_key)
                while len(self._fact_search_cache) > _FACT_SEARCH_CACHE_SIZE:
                    self._fact_search_cache.popitem(last=False)
                return deepcopy(result)

            active_count = 0
            document_frequency = {term: 0 for term in query_terms}
            for fact in self._iter_facts():
                if fact.get("status", "active") == "superseded":
                    continue
                if has_explicit_negation(fact.get("text", "")) != query_negated:
                    continue
                active_count += 1
                terms = (self._tokens(fact.get("text", ""))
                         | self._tokens(fact.get("topic", "")))
                matched_query_indices = {
                    matched_index for _, matched_index, _
                    in self._matching_fact_term_candidates(query_index, terms)
                }
                for matched_query_index in matched_query_indices:
                    document_frequency[query_list[matched_query_index]] += 1
            if not active_count:
                return remember([])

            weights = {
                term: 1.0 + math.log((active_count + 1)
                                     / (document_frequency.get(term, 0) + 1))
                for term in query_terms
            }
            total_weight = sum(weights.values())
            ranked = []
            keep_count = max(2, limit)
            for fact in self._iter_facts():
                if fact.get("status", "active") == "superseded":
                    continue
                if has_explicit_negation(fact.get("text", "")) != query_negated:
                    continue
                body_terms = self._tokens(fact.get("text", ""))
                topic_terms = self._tokens(fact.get("topic", ""))
                terms = body_terms | topic_terms
                score = self._weighted_fact_coverage(
                    query_index, weights, terms, total_weight)
                if score >= min_score:
                    direct_match = (score >= DIRECT_FACT_RECALL_SCORE
                                    and bool(query_terms & body_terms))
                    boost = retrieval_reinforcement(fact)
                    ranked.append((score, boost, fact.get("learned_at", ""),
                                   fact, direct_match))
                    ranked.sort(key=lambda row: (row[0] + row[1], row[0], row[2]),
                                reverse=True)
                    del ranked[keep_count:]
            if not ranked:
                return remember([])
            if len(ranked) > 1:
                best_text = " ".join(ranked[0][3].get("text", "").casefold().split())
                next_text = " ".join(ranked[1][3].get("text", "").casefold().split())
                best_rank = ranked[0][0] + ranked[0][1]
                next_rank = ranked[1][0] + ranked[1][1]
                if (ranked[0][0] - ranked[1][0] < 0.12
                        and best_rank - next_rank < 0.12
                        and best_text != next_text):
                    best_group = ranked[0][3].get("teaching_group_id")
                    next_group = ranked[1][3].get("teaching_group_id")
                    same_teaching_message = (
                        isinstance(best_group, str) and bool(best_group)
                        and best_group == next_group)
                    if same_teaching_message:
                        return remember([
                            dict(fact, relevance=round(score, 3),
                                 direct_match=False,
                                 match_basis="same_teaching_message")
                            for score, _, _, fact, _ in ranked[:limit]
                        ])
                    return remember([])
            return remember([
                dict(fact, relevance=round(score, 3), direct_match=direct_match)
                for score, _, _, fact, direct_match in ranked[:limit]
            ])

    def search_topic_notes(self, topic_query: str,
                           limit: int = 4) -> list[dict]:
        """Return a bounded set of active user notes matching a taught topic."""
        if limit <= 0:
            return []
        query_terms = self._tokens(topic_query)
        if not query_terms:
            return []
        query_index = self._query_term_index(query_terms)
        query_weights = {term: 1.0 for term in query_terms}
        total_query_weight = float(len(query_terms))
        with self._lock:
            ranked = []
            for fact in self._iter_facts():
                if (fact.get("status", "active") == "superseded"
                        or not isinstance(fact.get("text"), str)):
                    continue
                chunk_count = fact.get("chunk_count")
                chunk_index = fact.get("chunk_index")
                if (isinstance(fact.get("teaching_group_id"), str)
                        and type(chunk_count) is int and chunk_count > limit
                        and type(chunk_index) is int):
                    if limit == 1:
                        sample_indices = {(chunk_count - 1) // 2}
                    else:
                        sample_indices = {
                            round(index * (chunk_count - 1) / (limit - 1))
                            for index in range(limit)
                        }
                    if chunk_index not in sample_indices:
                        continue
                topic_terms = self._tokens(fact.get("topic", ""))
                body_terms = self._tokens(fact.get("text", ""))
                coverage = self._weighted_fact_coverage(
                    query_index, query_weights,
                    topic_terms | body_terms, total_query_weight)
                tagged_coverage = self._weighted_fact_coverage(
                    query_index, query_weights,
                    topic_terms, total_query_weight)
                score = max(coverage, tagged_coverage)
                if score < 0.5:
                    continue
                boost = retrieval_reinforcement(fact)
                ranked.append((score, boost, fact.get("learned_at", ""), fact))
                ranked.sort(key=lambda row: (row[0] + row[1], row[0], row[2]),
                            reverse=True)
                del ranked[limit:]
            return [dict(fact, relevance=round(score, 3), direct_match=False)
                    for score, _, _, fact in ranked]

    def latest_teaching_message(self, topic_query: str, *, code_only: bool = False,
                                exact_topic: bool = False) -> dict | None:
        """Return the newest saved lesson message for a directly matching topic."""
        query_terms = self._tokens(topic_query)
        topic_key = " ".join(topic_query.split()).casefold()
        if not topic_key:
            return None
        query_index = self._query_term_index(query_terms)
        weights = {term: 1.0 for term in query_terms}
        total_weight = float(len(query_terms))
        with self._lock:
            best_key = None
            best_score = 0.0
            best_timestamp = ""
            best_fact = None
            ambiguous_topic = False
            for fact in self._iter_facts():
                if (fact.get("status", "active") == "superseded"
                        or not isinstance(fact.get("text"), str)):
                    continue
                topic = fact.get("topic")
                if not isinstance(topic, str) or not topic.strip():
                    continue
                candidate_topic = " ".join(topic.split()).casefold()
                same_topic = candidate_topic == topic_key
                if same_topic and not exact_topic:
                    # An existing named lesson wins even if it has no code yet.
                    exact_topic = True
                    best_key, best_fact = None, None
                    best_score, best_timestamp = 0.0, ""
                    ambiguous_topic = False
                if exact_topic and not same_topic:
                    continue
                if code_only:
                    kind = fact.get("content_kind")
                    if kind != "code" and (
                            kind is not None or not BrainLessons.looks_like_code(fact["text"])):
                        continue
                score = 1.0 if same_topic else self._weighted_fact_coverage(
                    query_index, weights, self._tokens(topic), total_weight)
                if score < DIRECT_FACT_RECALL_SCORE:
                    continue
                group_id = fact.get("teaching_group_id")
                fact_id = fact.get("id")
                key = ("group", group_id) if (
                    isinstance(group_id, str) and group_id) else ("fact", fact_id)
                timestamp = fact.get("learned_at", "")
                if score > best_score:
                    ambiguous_topic = False
                elif (score == best_score and best_fact is not None
                      and candidate_topic != " ".join(best_fact["topic"].split()).casefold()):
                    ambiguous_topic = True
                if (score > best_score
                        or (score == best_score and timestamp > best_timestamp)):
                    best_key = key
                    best_score = score
                    best_timestamp = timestamp
                    best_fact = fact
            if ambiguous_topic or best_key is None or best_fact is None:
                return None

            if best_key[0] == "group":
                items = [fact for fact in self._iter_facts()
                         if fact.get("teaching_group_id") == best_key[1]
                         and fact.get("status", "active") != "superseded"
                         and isinstance(fact.get("text"), str)]
                items.sort(key=lambda fact: (fact["chunk_index"]
                           if type(fact.get("chunk_index")) is int else 0))
                source_count = best_fact.get("source_chunk_count")
                source_indices = [fact.get("source_chunk_index") for fact in items]
                positions_known = (
                    type(source_count) is int and source_count > 0
                    and all(type(fact.get("source_chunk_count")) is int
                            and fact["source_chunk_count"] == source_count
                            for fact in items)
                    and all(type(index) is int and 0 <= index < source_count
                            for index in source_indices)
                    and all(a < b for a, b in zip(source_indices, source_indices[1:])))
                stored_complete = all(
                    type(fact.get("chunk_count")) is int
                    and fact["chunk_count"] == len(items)
                    and type(fact.get("chunk_index")) is int
                    and fact["chunk_index"] == index
                    for index, fact in enumerate(items))
                complete = positions_known and len(items) == source_count and stored_complete
                if complete:
                    content = "".join(fact["text"] for fact in items)
                elif positions_known:
                    marker = ("\n[…eksik kayıtlı parça…]\n"
                              if best_fact.get("language") == "tr" else
                              "\n[…missing saved part…]\n")
                    parts = []
                    expected = 0
                    for index, fact in zip(source_indices, items):
                        if index != expected:
                            parts.append(marker)
                        parts.append(fact["text"])
                        expected = index + 1
                    if expected != source_count:
                        parts.append(marker)
                    content = "".join(parts)
                else:
                    # Legacy groups counted the records left after deduplication.
                    # Even a single surviving record cannot prove completeness.
                    content = "\n[…]\n".join(fact["text"] for fact in items)
                chunk_count = len(items)
            else:
                content = best_fact["text"]
                chunk_count = 1
                complete = True
            return {"topic": best_fact.get("topic", topic_query),
                    "text": content, "language": best_fact.get("language", "tr"),
                    "complete": complete, "chunk_count": chunk_count}

    def personal_snapshot(self) -> dict:
        with self._lock:
            if self._personal_snapshot_cache is not None:
                return deepcopy(self._personal_snapshot_cache)
            recent = deque(maxlen=5)
            preferences = deque(maxlen=4)
            latest_active = None
            fact_count = 0
            for fact in self._iter_facts():
                if fact.get("status", "active") != "superseded":
                    fact_count += 1
                    latest_active = fact
                    recent.append(fact)
                    topic = (fact.get("topic") or "").casefold()
                    if topic in _PERSONAL_PREFERENCE_TOPICS:
                        preferences.append(fact)
            recent_facts = deepcopy(list(recent))
            for fact in recent_facts:
                text = fact.get("text", "")
                if len(text) > 400:
                    fact["text"] = text[:400] + "…"
            preference_facts = deepcopy(list(preferences))
            for fact in preference_facts:
                text = fact.get("text", "")
                if len(text) > 180:
                    fact["text"] = text[:180] + "…"
            latest_active = deepcopy(latest_active)
            if latest_active and len(latest_active.get("text", "")) > 400:
                latest_active["text"] = latest_active["text"][:400] + "…"
            self._personal_snapshot_cache = {
                "identity": deepcopy(self._data["identity"]),
                "teaching_session": deepcopy(
                    self._data.get("teaching_session")),
                "fact_count": fact_count,
                "recent_facts": recent_facts,
                "preferences": preference_facts,
                "latest_active_fact": latest_active,
            }
            return deepcopy(self._personal_snapshot_cache)

    def training_notes(self, limit: int = 16,
                       max_chars: int = 1024) -> list[dict]:
        with self._lock:
            return self._training_notes_locked(limit, max_chars)

    def _training_notes_locked(self, limit: int,
                               max_chars: int) -> list[dict]:
        """Select bounded, topic-diverse notes and general taught facts.

        The JSONL file is scanned twice so memory use stays proportional to
        ``limit`` even after a long teaching history. Recent distinct topics
        are represented alongside a sample spread across the full history.
        Facts without a teaching-session topic share a language-specific
        general-memory label so they can still be rehearsed by the local brain.
        """
        limit = max(1, int(limit))
        max_chars = max(32, int(max_chars))

        def training_topic(fact: dict) -> str:
            topic = fact.get("topic")
            if isinstance(topic, str) and topic.strip():
                return topic.strip()
            return ("General memories" if fact.get("language") == "en"
                    else "Genel bilgiler")

        def is_lesson_note(fact: dict) -> bool:
            topic = (fact.get("topic") or "").casefold()
            return (fact.get("status", "active") != "superseded"
                    and isinstance(fact.get("text"), str)
                    and bool(fact["text"].strip())
                    and topic not in _PERSONAL_PREFERENCE_TOPICS)

        note_count = sum(1 for fact in self._iter_facts()
                         if is_lesson_note(fact))
        if note_count == 0:
            return []

        sample_count = min(limit, note_count)
        if sample_count == 1:
            wanted = {note_count - 1}
        else:
            wanted = {
                round(index * (note_count - 1) / (sample_count - 1))
                for index in range(sample_count)
            }

        topic_budget = min(sample_count, max(1, limit // 2))
        priority_capacity = max(0, limit // 4) + topic_budget
        topic_recent = {}
        selected_by_index = {}
        priority_heap = []
        note_index = 0
        for fact in self._iter_facts():
            if not is_lesson_note(fact):
                continue
            if note_index in wanted:
                selected_by_index[note_index] = fact
            priority = replay_priority(fact)
            if priority and priority_capacity:
                candidate = (priority, note_index, fact)
                if len(priority_heap) < priority_capacity:
                    heapq.heappush(priority_heap, candidate)
                elif candidate[:2] > priority_heap[0][:2]:
                    heapq.heapreplace(priority_heap, candidate)
            topic_key = training_topic(fact).casefold()
            topic_recent.pop(topic_key, None)
            topic_recent[topic_key] = (note_index, fact)
            if len(topic_recent) > topic_budget:
                del topic_recent[next(iter(topic_recent))]
            note_index += 1

        for index, fact in topic_recent.values():
            selected_by_index[index] = fact
        topic_indices = {index for index, _ in topic_recent.values()}
        global_slots = max(0, limit - len(topic_indices))
        priority_slots = min(global_slots // 4, priority_capacity)
        priority_examples = []
        if priority_slots:
            for priority, index, fact in sorted(
                    priority_heap, key=lambda item: (item[0], item[1]),
                    reverse=True):
                if index in topic_indices:
                    continue
                priority_examples.append((index, fact))
                if len(priority_examples) >= priority_slots:
                    break
        for index, fact in priority_examples:
            selected_by_index[index] = fact
        priority_indices = {index for index, _ in priority_examples}
        global_candidates = [index for index in sorted(wanted)
                             if index not in topic_indices
                             and index not in priority_indices]
        remaining_global_slots = global_slots - len(priority_examples)
        if len(global_candidates) > remaining_global_slots:
            if remaining_global_slots == 1:
                global_candidates = [global_candidates[len(global_candidates) // 2]]
            elif remaining_global_slots == 0:
                global_candidates = []
            else:
                global_candidates = [
                    global_candidates[round(
                        index * (len(global_candidates) - 1)
                        / (remaining_global_slots - 1))]
                    for index in range(remaining_global_slots)
                ]
        chosen_indices = sorted(
            topic_indices | priority_indices | set(global_candidates))
        selected = []
        for index in chosen_indices:
            fact = selected_by_index[index]
            text = fact["text"].strip()
            if len(text) > max_chars:
                head = (max_chars - 1) // 2
                tail = max_chars - head - 1
                text = text[:head] + "…" + text[-tail:]
            rejected_texts = fact.get("rejected_texts")
            if not isinstance(rejected_texts, list):
                rejected_texts = []
            rejected_texts = [item.strip()[:max_chars]
                              for item in rejected_texts[:2]
                              if isinstance(item, str) and item.strip()]
            selected.append({"topic": training_topic(fact),
                             "general_memory": not (
                                 isinstance(fact.get("topic"), str)
                                 and bool(fact["topic"].strip())),
                             "text": text,
                             "content_kind": fact.get("content_kind"),
                             "language": fact.get("language", "tr"),
                             "verification": fact.get("verification", "unverified"),
                             "confirmation_count": fact.get("confirmation_count", 0),
                             "correction": fact.get("correction") is True,
                             "rejected_texts": rejected_texts})
        return selected

    def _facts_temporary_path(self) -> Path:
        return self.facts_path.with_name(
            f".{self.facts_path.name}.{uuid.uuid4().hex}.tmp")

    def _write_facts(self, facts) -> None:
        temporary = self._facts_temporary_path()
        try:
            with temporary.open("w", encoding="utf-8") as target:
                for fact in facts:
                    if (not isinstance(fact, dict)
                            or not isinstance(fact.get("text"), str)):
                        raise ValueError("invalid personal fact record")
                    target.write(json.dumps(fact, ensure_ascii=False) + "\n")
            durable_replace(temporary, self.facts_path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    def _decode_fact(line: str | bytes, line_number: int | None = None) -> dict:
        text = line.decode("utf-8") if isinstance(line, bytes) else line
        fact = json.loads(text)
        if (not isinstance(fact, dict) or not isinstance(fact.get("text"), str)
                or (fact.get("topic") is not None and not isinstance(fact.get("topic"), str))):
            where = f" on line {line_number}" if line_number is not None else ""
            raise ValueError(f"invalid fact record{where}")
        return fact

    def _iter_facts(self):
        """Read personal facts one JSONL record at a time."""
        if not self.facts_path.exists():
            return
        try:
            with self.facts_path.open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    yield self._decode_fact(line, line_number)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(
                f"Lora's personal facts could not be read; original file was kept: {self.facts_path}"
            ) from exc

    def _save(self, data: dict) -> None:
        temp_path = self.path.with_name(
            f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        payload = dict(data)
        payload.pop("facts", None)
        payload["version"] = self.VERSION
        payload["facts_file"] = self.FACTS_FILE_NAME
        try:
            with temp_path.open("w", encoding="utf-8") as target:
                json.dump(payload, target, ensure_ascii=False, indent=2)
                target.write("\n")
            durable_replace(temp_path, self.path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
