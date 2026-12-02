"""Composable conversation engine for METARGON NEST."""
from __future__ import annotations

from dataclasses import dataclass, field

# Preserve the helper and constant names previously exposed by this module.
from .conversation_shared import *  # noqa: F403,F405
from .conversation_memory import ConversationMemoryMixin
from .conversation_reasoning import ConversationReasoningMixin
from .conversation_runtime import ConversationRuntimeMixin
from .conversation_teaching import ConversationTeachingMixin
from .conversation_turn import ConversationTurnMixin


@dataclass
class ConversationEngine(ConversationTurnMixin, ConversationRuntimeMixin,
                         ConversationMemoryMixin, ConversationTeachingMixin,
                         ConversationReasoningMixin):
    """Coordinate turn handling with focused runtime and memory mixins."""

    session: object                       # NestSession
    client: object = None                 # local or optional remote language model
    interpreter: object = None            # deterministic interpreter (fallback)
    brain_lessons: object = None           # local human-supervised Q/A examples
    history: list = field(default_factory=list)
    max_history: int = 20
    dialogue: object = None               # optional local generator for all visible replies

    def respond(self, text: str) -> dict:
        if self.dialogue is None:
            return super().respond(text)

        history = [dict(turn) for turn in self.history[-4:]]
        result = super().respond(text)
        evidence = result.pop("_dialogue_evidence", {})
        name = (result["snapshot"].get("identity") or {}).get("name")
        if name:
            evidence["saved_name"] = name
        if result.get("intent"):
            evidence["intent"] = result["intent"]
        if result.get("reply"):
            evidence["result"] = _bounded_context_text(result["reply"], 680)
        if self.history and self.history[-1].get("confirmation_answer"):
            evidence["stored_answer"] = _bounded_context_text(
                self.history[-1]["confirmation_answer"], 400)
        if result.get("action"):
            snapshot = result["snapshot"]
            evidence["action"] = result["action"]
            evidence["task_status"] = snapshot.get("status")
            evidence["task"] = snapshot.get("challenge")
            evidence["task_complete"] = snapshot.get("episode_success")
            if result["action"].startswith("persistence_"):
                evidence["checkpoint"] = self.session.storage.checkpoint_info()

        try:
            reply = self.dialogue.reply(text, history, evidence)
        except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError):
            reply = None
            result["generation_error"] = True
        if self.history and self.history[-1]["role"] == "assistant":
            if reply is None:
                self.history.pop()
            else:
                self.history[-1]["content"] = reply
                self.history[-1].pop("compact_content", None)
        result.update(reply=reply, action_note=None, mode="local", snapshot=self.session.snapshot())
        return result

    @property
    def mode(self) -> str:
        if self.dialogue is not None:
            return "local"
        if self.client is None or not self.client.enabled:
            return "command"
        return getattr(self.client, "mode", "llm")

    @property
    def budget(self):
        return (getattr(self.client, "budget", None)
                if self.client is not None and self.client.enabled else None)

    def _append_turn(self, role: str, content: str,
                     confirmable: bool = False,
                     confirmation_answer: str | None = None,
                     confirmation_prompt: str | None = None,
                     confirmation_fact_id: int | None = None,
                     pending_correction_prompt: str | None = None,
                     pending_correction_is_fact: bool = False,
                     pending_rejected_answer: str | None = None,
                     relation_focus: tuple[str, str] | None = None,
                     confirmation_source_context: str | None = None,
                     compact_content: str | None = None):
        turn = {"role": role, "content": content}
        if compact_content is not None:
            turn["compact_content"] = compact_content
        if confirmable:
            turn["confirmable"] = True
        if isinstance(confirmation_answer, str):
            turn["confirmation_answer"] = confirmation_answer
        if isinstance(confirmation_prompt, str):
            turn["confirmation_prompt"] = confirmation_prompt
        if isinstance(confirmation_fact_id, int):
            turn["confirmation_fact_id"] = confirmation_fact_id
        if isinstance(confirmation_source_context, str):
            turn["confirmation_source_context"] = confirmation_source_context
        if isinstance(pending_correction_prompt, str):
            turn["pending_correction_prompt"] = pending_correction_prompt
        if pending_correction_is_fact:
            turn["pending_correction_is_fact"] = True
        if isinstance(pending_rejected_answer, str):
            rejected = pending_rejected_answer.strip()[:4000]
            if len(rejected) >= 2:
                turn["pending_rejected_answer"] = rejected
        if relation_focus is not None:
            turn["relation_focus"] = relation_focus
        self.history.append(turn)
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]
