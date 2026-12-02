"""Shared imports, parsing helpers, and constants for conversation mixins."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .llm import (
    LOCAL_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    VALID_ACTION_INTENTS,
    _bounded_context_text,
    build_grounding,
    extract_action_tag,
)
from .brain_learning import BrainLessons, RELATED_LESSON_CONTEXT_SCORE
from .command_interpreter import interpret, memory_command
from .lora_memory import (
    DIRECT_FACT_RECALL_SCORE, RELATED_FACT_CONTEXT_SCORE,
)
from .lesson_transfer import (
    RelationFollowup, SourceTransfer, declines_relation_answer,
    parse_relation_followup, parse_saved_chain, relation_answer_value,
)
from .location_index import PassageNotes
from .location_reasoning import (
    LocationQuery, LocationResult, infer_location, parse_location_query, read_location_note,
)
from .quantity_reasoning import (
    QuantityQuery, QuantityResult, infer_quantity, parse_quantity_query, read_quantity_note,
)
from .rule_reasoning import (
    RuleCondition, RuleQuery, RuleResult, condition_note_from_answer, describe_rule_condition,
    parse_rule_query, read_rule_note,
)
from .teaching import clean_tags, extract_teaching_tags, parse_teaching_text

FALLBACK_LABEL = "command-mode (offline interpreter)"
RELATED_FACT_READER_SCORE = 0.58


def _is_short_memory_followup(text: str) -> bool:
    """Identify brief follow-ups whose subject is supplied by recent dialogue."""
    if not isinstance(text, str) or len(text) > 180:
        return False
    normalized = (text.casefold().replace("i\u0307", "i")
                  .translate(str.maketrans("çğıöşü", "cgiosu"))
                  .strip(" \t\r\n?.!,"))
    words = normalized.split()
    if not words or len(words) > 12:
        return False
    prefixes = (
        "bunu", "bunun", "buna", "bunda", "bundan", "onu", "ona", "onun",
        "ondan", "sunu", "sunun", "peki", "devam", "biraz daha",
        "bir tane daha", "daha fazla", "daha ayrintili", "daha detayli",
        "baska ornek", "ornek", "ornek ver", "and", "also", "what about",
        "what else", "how about", "how does it", "why does it", "why is that",
        "how is that", "give me an example",
        "give an example", "show me an example", "for example", "continue",
        "more", "another", "explain that", "explain it", "can you elaborate",
        "could you explain",
    )
    if any(normalized == prefix or normalized.startswith(prefix + " ")
           for prefix in prefixes):
        return True
    return (normalized in {"it", "this", "that", "these", "those", "them"}
            or normalized in {"bunu", "bunun", "buna", "onu", "ona", "sunu"}
            or (words[0] in {"why", "how", "neden", "nasil", "nicin"}
                and len(words) <= 3))


def _is_followup_chain_turn(text: str) -> bool:
    """Require clear continuation wording before skipping a turn to an older anchor."""
    if not isinstance(text, str) or len(text) > 180:
        return False
    normalized = (text.casefold().replace("i\u0307", "i")
                  .translate(str.maketrans("çğıöşü", "cgiosu"))
                  .strip(" \t\r\n?.!,"))
    if {"hatirla", "ogren", "ogret", "remember", "learn", "teach",
            "correction", "actually", "aslinda", "duzeltme"}.intersection(
                normalized.split()):
        return False
    prefixes = (
        "peki bunun", "peki buna", "peki bununla", "peki neden", "peki nasil",
        "peki ornek", "devam", "biraz daha", "bir tane daha", "daha fazla",
        "daha ayrintili", "daha detayli", "baska ornek", "ornek",
        "ornek ver", "example",
        "give me an example", "give an example", "show me an example",
        "for example", "what about", "what else", "how about", "how does it",
        "why does it", "and why", "and how", "continue", "more", "another",
        "explain that", "explain it", "can you elaborate", "could you explain",
        "bunu", "bunun", "buna", "bunda", "bundan", "onu", "ona", "onun",
        "ondan", "sunu", "sunun", "bunu acikla", "bunu anlat", "neden",
        "nasil", "nicin",
    )
    return any(normalized == prefix or normalized.startswith(prefix + " ")
               for prefix in prefixes) or normalized in {
                   "why", "how", "it", "this", "that", "daha", "peki", "bunu", "bunun", "buna",
                   "onu", "ona", "onun", "sunu", "sunun",
               }


def _asks_for_complete_code(text: str) -> bool:
    """Keep explicit whole-code requests on the complete-message recall path."""
    normalized = (text.casefold().replace("i\u0307", "i")
                  .translate(str.maketrans("çğıöşü", "cgiosu")))
    return any(phrase in normalized for phrase in (
        "tam kod", "tamamini", "tamami", "hepsini", "butun kod", "tum kod",
        "kodun tumu", "kodun tumunu",
        "full code", "complete code", "entire code", "whole code",
        "all code", "all of the code",
    ))

INTENT_LABELS = {
    "goal_open_door_d1": ("challenge", "open door D1"),
    "goal_open_door_d2": ("challenge", "open door D2"),
    "goal_reach": ("challenge", "reach the goal"),
    "challenge_easier": ("challenge", "easier challenge"),
    "challenge_harder": ("challenge", "harder challenge"),
    "challenge_new": ("challenge", "new challenge"),
    "control_start": ("control", "start"),
    "control_pause": ("control", "pause"),
    "control_continue": ("control", "continue"),
    "control_step": ("control", "single step"),
    "control_stop": ("control", "stop"),
    "control_reset": ("control", "reset episode"),
    "persistence_save": ("persistence", "save"),
    "persistence_restore": ("persistence", "restore"),
    "persistence_fresh": ("persistence", "fresh start"),
}


__all__ = [
    "json", "re", "dataclass", "field", "Optional",
    "LOCAL_SYSTEM_PROMPT", "SYSTEM_PROMPT", "VALID_ACTION_INTENTS",
    "_bounded_context_text", "build_grounding", "extract_action_tag",
    "BrainLessons", "RELATED_LESSON_CONTEXT_SCORE", "interpret",
    "memory_command", "DIRECT_FACT_RECALL_SCORE", "RELATED_FACT_CONTEXT_SCORE",
    "RelationFollowup", "SourceTransfer", "declines_relation_answer",
    "parse_relation_followup", "parse_saved_chain", "relation_answer_value",
    "PassageNotes", "LocationQuery", "LocationResult", "infer_location",
    "parse_location_query", "read_location_note", "QuantityQuery",
    "QuantityResult", "infer_quantity", "parse_quantity_query",
    "read_quantity_note", "RuleCondition", "RuleQuery", "RuleResult",
    "condition_note_from_answer", "describe_rule_condition", "parse_rule_query",
    "read_rule_note", "clean_tags", "extract_teaching_tags",
    "parse_teaching_text", "FALLBACK_LABEL", "RELATED_FACT_READER_SCORE",
    "_is_short_memory_followup", "_is_followup_chain_turn",
    "_asks_for_complete_code", "INTENT_LABELS",
]
