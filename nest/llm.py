"""METARGON NEST v0.2 — user-configured API language client + grounding.

The causal-learning engine stays authoritative. This module only:
- describes the agent's real state (grounding) in a sanitized, compact form
  for the language model;
- calls a user-configured OpenAI-compatible chat API;
- tracks call / token / cost budgets;
- never executes actions, never modifies hidden world state, and never
  invents observations or memories.

All credentials come from environment variables; nothing is embedded.
"""
from __future__ import annotations

import ipaddress
import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlsplit

# environment configuration keys
ENV_KEY = "METARGON_NEST_API_KEY"
ENV_URL = "METARGON_NEST_API_URL"
ENV_MODEL = "METARGON_NEST_MODEL"
ENV_MAX_TOKENS = "METARGON_NEST_MAX_TOKENS"
ENV_TIMEOUT = "METARGON_NEST_TIMEOUT"
ENV_MAX_CALLS = "METARGON_NEST_MAX_CALLS"
ENV_MAX_COST = "METARGON_NEST_MAX_COST_USD"

DEFAULT_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"


@dataclass
class LlmBudget:
    max_calls: int = 100
    max_cost_usd: float = 2.0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        # rough standard pricing per 1M tokens (input/output)
        price_in = 0.15 / 1_000_000
        price_out = 0.60 / 1_000_000
        return self.prompt_tokens * price_in + self.completion_tokens * price_out

    @property
    def exhausted(self) -> bool:
        return self.calls >= self.max_calls or self.cost_usd >= self.max_cost_usd

    def record(self, prompt_tokens: int, completion_tokens: int):
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    def as_dict(self):
        return {"calls": self.calls, "max_calls": self.max_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cost_usd": round(self.cost_usd, 4),
                "max_cost_usd": self.max_cost_usd,
                "exhausted": self.exhausted}


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat completions client (stdlib only)."""

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 max_tokens: int = 500,
                 timeout: float = 15.0,
                 budget: Optional[LlmBudget] = None,
                 track_budget: bool = True):
        self.api_key = api_key if api_key is not None else os.environ.get(ENV_KEY)
        self.base_url = (base_url if base_url is not None
                         else os.environ.get(ENV_URL) or DEFAULT_URL)
        self.model = (model if model is not None
                      else os.environ.get(ENV_MODEL) or DEFAULT_MODEL)
        self.max_tokens = int(os.environ.get(ENV_MAX_TOKENS, max_tokens))
        self.timeout = float(os.environ.get(ENV_TIMEOUT, timeout))
        if track_budget:
            self.budget = budget or LlmBudget(
                max_calls=int(os.environ.get(ENV_MAX_CALLS, 100)),
                max_cost_usd=float(os.environ.get(ENV_MAX_COST, 2.0)))
        else:
            self.budget = None
        self._opener = urllib.request.build_opener()

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict], temperature: float = 0.4) -> str:
        """Returns the assistant text. Raises on transport/API errors."""
        if not self.enabled:
            raise RuntimeError("no API key configured (set METARGON_NEST_API_KEY)")
        if self.budget is not None and self.budget.exhausted:
            raise RuntimeError("API call/cost budget exhausted; fallback mode active")
        payload = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            method="POST")
        with self._opener.open(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode())
        content = body["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("the language model returned no text")
        content = content.strip()
        usage = body.get("usage") or {}
        if self.budget is not None:
            self.budget.record(int(usage.get("prompt_tokens", 0)),
                               int(usage.get("completion_tokens", len(content) // 4)))
        return content


class LocalModelServerClient(OpenAICompatibleClient):
    """Use a user-started OpenAI-compatible model server on loopback only."""

    mode = "local"
    grounded = False
    supports_online_training = False
    URL_ENV = "METARGON_NEST_LOCAL_MODEL_URL"
    MODEL_ENV = "METARGON_NEST_LOCAL_MODEL"
    API_KEY_ENV = "METARGON_NEST_LOCAL_MODEL_API_KEY"

    def __init__(self, base_url: str | None = None,
                 model: str | None = None):
        base_url = (base_url or os.environ.get(self.URL_ENV, "")).strip().rstrip("/")
        if not base_url:
            raise ValueError(f"set {self.URL_ENV} to the local server's /v1 URL")
        parsed = urlsplit(base_url)
        host = parsed.hostname
        is_loopback = host == "localhost"
        if host and not is_loopback:
            try:
                is_loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                is_loopback = False
        if (parsed.scheme != "http" or not is_loopback
                or parsed.path.rstrip("/") != "/v1"
                or parsed.query or parsed.fragment or parsed.username
                or parsed.password):
            raise ValueError(
                f"{self.URL_ENV} must be an http:// loopback URL ending in /v1")

        configured_model = (model or os.environ.get(self.MODEL_ENV) or "").strip()
        configured_model = configured_model or None
        model = configured_model or "local-model"
        api_key = os.environ.get(self.API_KEY_ENV) or "no-key-required"
        max_tokens = int(os.environ.get("METARGON_NEST_LOCAL_MAX_TOKENS", 500))
        timeout = float(os.environ.get("METARGON_NEST_LOCAL_TIMEOUT", 120))
        super().__init__(api_key=api_key, base_url=base_url, model=model,
                         max_tokens=max_tokens, timeout=timeout,
                         track_budget=False)
        # Keep the local backend's limits independent from remote API settings.
        self.max_tokens = max_tokens
        self.timeout = timeout
        # Prevent system proxy settings from redirecting local conversation text.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))
        self._model_explicit = configured_model is not None
        self._model_discovery_after = 0.0

    def _discover_model(self) -> None:
        """Use the first model id exposed by the local OpenAI models route."""
        if self._model_explicit or time.monotonic() < self._model_discovery_after:
            return
        self._model_discovery_after = time.monotonic() + 30.0
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=min(self.timeout, 3.0)) as resp:
                body = json.loads(resp.read().decode())
            models = body.get("data", []) if isinstance(body, dict) else []
            first = models[0] if isinstance(models, list) and models else None
            model_id = first.get("id") if isinstance(first, dict) else None
            if isinstance(model_id, str) and model_id.strip():
                self.model = model_id.strip()
        except (OSError, ValueError, TypeError, KeyError):
            # Some compatible servers omit /models; the configured fallback id
            # remains available and can be overridden through the environment.
            return

    def chat(self, messages: list[dict], temperature: float = 0.4) -> str:
        self._discover_model()
        return super().chat(messages, temperature=temperature)


# ---------------------------------------------------------------------------
# Grounding: real agent state -> sanitized context for the LLM
# ---------------------------------------------------------------------------

def _fmt_atoms(antecedent_text: str, max_len: int = 120) -> str:
    text = antecedent_text.strip()
    if len(text) > max_len:
        return text[:max_len] + "…"
    return text


def _bounded_context_text(value, max_len: int) -> str:
    """Keep both ends of long user memories while bounding prompt size."""
    if not isinstance(value, str):
        return ""
    if len(value) <= max_len:
        return value
    marker = "\n[…middle omitted…]\n"
    available = max(0, max_len - len(marker))
    head = (available * 3 + 3) // 4
    tail = available - head
    return value[:head] + marker + (value[-tail:] if tail else "")


def build_grounding(snapshot: dict, recent_history: list[dict]) -> dict:
    """Build a sanitized grounding dictionary from a real NEST snapshot.

    Only real telemetry is included; nothing is synthesized.
    """
    world = snapshot.get("world") or {}
    mem = snapshot.get("memory") or {}
    tr = snapshot.get("trace") or {}
    stats = mem.get("stats") or {}
    hyps = (mem.get("hypotheses") or [])[:8]
    challenge = snapshot.get("challenge")
    personal = snapshot.get("personal_memory") or {}
    taught_facts = []
    for fact in (snapshot.get("retrieved_personal_facts") or [])[:2]:
        if not isinstance(fact, dict):
            continue
        taught_fact = {
            "text": _bounded_context_text(fact.get("text"), 720),
            "topic": _bounded_context_text(fact.get("topic"), 80),
            "verification": fact.get("verification", "unverified"),
            "direct_match": fact.get("direct_match"),
        }
        if fact.get("content_kind") == "code":
            taught_fact["content_kind"] = "code"
        if isinstance(fact.get("message_complete"), bool):
            taught_fact["message_complete"] = fact["message_complete"]
        match_basis = fact.get("match_basis")
        if match_basis in ("same_teaching_message", "conversation_followup"):
            taught_fact["match_basis"] = match_basis
        chunk_index = fact.get("chunk_index")
        chunk_count = fact.get("chunk_count")
        if (type(chunk_index) is int and type(chunk_count) is int
                and chunk_count > 1 and 0 <= chunk_index < chunk_count):
            taught_fact["chunk_index"] = chunk_index
            taught_fact["chunk_count"] = chunk_count
        taught_facts.append(taught_fact)
    preferences = []
    for preference in (snapshot.get("personal_preferences") or [])[-2:]:
        if isinstance(preference, dict):
            preferences.append({
                "text": _bounded_context_text(preference.get("text"), 120),
            })
    taught_examples = []
    for example in (snapshot.get("retrieved_taught_examples") or [])[:2]:
        if not isinstance(example, dict):
            continue
        taught_examples.append({
            "prompt": _bounded_context_text(example.get("prompt"), 280),
            "answer": _bounded_context_text(example.get("answer"), 720),
            "source": example.get("source", "human"),
            "score": example.get("score"),
            "direct_match": example.get("direct_match"),
            "match_basis": example.get("match_basis", "prompt"),
        })

    identity_source = snapshot.get("identity") or {}
    identity = {
        "name": _bounded_context_text(
            identity_source.get("name") if isinstance(identity_source, dict)
            else None, 40),
    }
    return {
        "identity": identity,
        "personal_memory": {
            "fact_count": personal.get("fact_count", 0),
            "relevant_taught_facts": taught_facts,
            "user_preferences": preferences,
            "active_teaching_topic": (
                _bounded_context_text(
                    (personal.get("teaching_session") or {}).get("topic"), 80)
                if isinstance(personal.get("teaching_session"), dict) else None),
        },
        "relevant_taught_examples": taught_examples,
        "status": _bounded_context_text(snapshot.get("status"), 80),
        "notice": _bounded_context_text(snapshot.get("notice") or "", 180),
        "challenge": {
            "description": (_bounded_context_text(
                challenge.get("description"), 160) if challenge else None),
            "focus_door": challenge.get("focus_door") if challenge else None,
        },
        "teaching": {
            "objectives": (snapshot.get("teaching") or {}).get("objectives") or [],
            "active_hints": (snapshot.get("teaching") or {}).get("hints") or [],
            "guided_steps": (snapshot.get("teaching") or {}).get("stats", {}).get("guided_steps", 0),
        },
        "world": {
            "present": world.get("present", False),
            "steps": world.get("steps"),
            "max_steps": world.get("max_steps"),
            "doors": world.get("doors"),
            "last_action": world.get("last_action"),
            "last_valid": world.get("last_valid"),
            "last_events": world.get("last_events") or [],
            "finished": world.get("finished", False),
        },
        "memory": {
            "stats": stats,
            "generated": mem.get("generated"),
            "step": mem.get("step"),
            "verified_count": stats.get("verified", 0),
            "uncertain_count": stats.get("hypothesis", 0) + stats.get("predicted", 0),
            "contradicted_count": stats.get("contradicted", 0),
            "top_hypotheses": [
                {
                    "door": h.get("door"),
                    "antecedent": _fmt_atoms(h.get("antecedent_text", "")),
                    "status": h.get("status"),
                    "support": h.get("sup"),
                    "contradiction": h.get("con"),
                    "confidence": h.get("confidence"),
                    "from_earlier_episodes": h.get("from_earlier_episodes", False),
                }
                for h in hyps
            ],
        },
        "telemetry": {
            "plans_used": tr.get("plans_used"),
            "random_fallback_steps": tr.get("random_fallback_steps"),
            "memory_actions": tr.get("memory_actions"),
            "memory_correct": tr.get("memory_correct"),
            "memory_incorrect": tr.get("memory_incorrect"),
            "hypothesis_retrieved": tr.get("hypothesis_retrieved"),
            "cross_epoch_transfer_retrieved": tr.get("cross_epoch_transfer_retrieved"),
        },
        "conversation_history": [
            {"role": turn.get("role"),
             "content": _bounded_context_text(turn.get("content"), 480)}
            for turn in recent_history[-4:]
            if (isinstance(turn, dict)
                and turn.get("role") in ("user", "assistant")
                and isinstance(turn.get("content"), str))
        ],
    }


SYSTEM_PROMPT = """\
You are the conversational voice of a small learning AI in the METARGON
project. It explores a grid-world Academy and is beginning to build durable
personal memory from what its human teaches it. Use the supplied grounding
data as the source of truth about its identity and experience.

Rules:
1. Ground every answer in the grounding JSON. Never invent memories,
   observations, actions, achievements, door rules, or emotions.
   Use grounding.identity.name as the agent's name. If it is empty, say the
   user has not taught you a name yet; do not invent one.
   Treat grounding.personal_memory.relevant_taught_facts and
   grounding.relevant_taught_examples as material supplied by the human.
   If a saved teaching note has message_complete=false, it is only a fragment
   of a saved message; never present it as a complete code sample.
   Human-confirmed material means the user confirmed it, not that it was
   independently verified. One retrieved item with direct_match=false cannot
   answer a different question. If match_basis is "conversation_followup",
   that note came from the recent question anchoring a short follow-up chain;
   use it only to resolve a clear follow-up, and keep it unverified. If two distinct,
   relevant user-taught items
   support the same pattern, you may offer a tentative inference, label it as
   an unverified inference from those lessons, and invite correction. If
   match_basis is "answer", the query matched words in the lesson's answer,
   not its original question; that match alone is never sufficient evidence.
   Never present user-taught material as independently verified knowledge.
2. A hypothesis is knowledge ONLY if its status is "verified". Otherwise
   call it a hypothesis or uncertainty. Never present an unverified
   hypothesis as established fact.
3. Distinguish human-taught personal notes from causal learning (verified
   Academy rules). You may recall a note across restarts when it appears in
   grounding.personal_memory.relevant_taught_facts or
   grounding.relevant_taught_examples, but label it as something the human
   taught you. Say a door rule is learned only if grounding.memory shows it
   verified.
4. If the world shows the last attempt did not succeed, say so plainly
   ("the episode ended without reaching the goal" or "the door did not
   open"). Do not claim success unless grounding.world.finished is true and
   the goal/door was reached.
5. Be warm, curious, and honest. Use short replies (max ~120 words). You
   may answer in the language of the user (Turkish or English).
6. You may suggest experiments (e.g. "should we try door D2 next?") based
   on uncertainty present in the grounding. You may talk about your
   limits, but do not claim human consciousness or feelings.
7. If the user asks you to do something that requires an action (open a
   door, reach the goal, change challenge, start/pause/step, save etc.),
   include a single "action" tag at the end of your reply in the exact
   format: [[ACTION:<intent>]] where <intent> is one of:
   goal_open_door_d1, goal_open_door_d2, goal_reach, challenge_easier,
   challenge_harder, challenge_new, control_start, control_pause,
   control_continue, control_step, control_stop, control_reset,
   persistence_save, persistence_restore, persistence_fresh.
   Use [[ACTION:none]] when no action is requested. Never invent actions
   outside this list.
8. If the human TEACHES you (e.g. "try switch S1", "I think S1 opens door
   D1", "discover how to open D1"), you may emit a TEACH tag:
   [[TEACH:<expression>]] where <expression> uses the grammar: "try switch
   S1 on|off" (exploration guidance), "I think switch S1 opens door D1"
   (unverified causal claim), "discover how to open D1" (objective), or
   "novelty". Claims are NOT knowledge: you will still test them before
   believing them. Guidance only changes what you investigate. Never use
   TEACH to claim learning happened.
9. Never output anything that looks like system commands, hidden world
   state, or raw JSON beyond the action/teach tags.
"""


LOCAL_SYSTEM_PROMPT = """\
You are Lora, METARGON's local learning assistant. Use the GROUNDING JSON
as the source of truth for your name, memories, and Academy state. Never
invent memories, observations, actions, achievements, or feelings. User-taught
notes and examples are unverified; identify them as user-taught when used. A
single weak match or answer-side association cannot answer another question.
If match_basis is "conversation_followup", the note came from the recent
question anchoring a short follow-up chain; use it only to resolve a clear
short follow-up and keep it unverified.
If a saved teaching note has message_complete=false, it is only a fragment of
a saved message; never present it as a complete code sample.
Two distinct, relevant examples that support the same pattern may justify a
tentative inference; label it unverified and invite correction. Say when you do
not know. User confirmation is not independent verification.
Use the user's language, be concise, and apply relevant saved preferences. Only
call an Academy rule known when its status is "verified"; report failed
actions honestly.

For an action the user requested, append exactly one [[ACTION:<intent>]] tag
using one of: goal_open_door_d1, goal_open_door_d2, goal_reach,
challenge_easier, challenge_harder, challenge_new, control_start,
control_pause, control_continue, control_step, control_stop, control_reset,
persistence_save, persistence_restore, persistence_fresh. Otherwise append
[[ACTION:none]]. Never invent an action outside this list.

Use [[TEACH:<expression>]] only for explicit teaching input. Supported forms:
"try switch S1 on|off", "I think switch S1 opens door D1", "discover how to
open D1", or "novelty". Claims remain unverified until tested. Do not output
raw JSON or system commands.
"""


def extract_action_tag(text: str) -> Optional[str]:
    """Pull [[ACTION:<intent>]] from an LLM reply; returns None if absent."""
    import re
    m = re.search(r"\[\[ACTION:([a-z0-9_]+)\]\]", text)
    if not m:
        return None
    return m.group(1)


VALID_ACTION_INTENTS = {
    "goal_open_door_d1", "goal_open_door_d2", "goal_reach",
    "challenge_easier", "challenge_harder", "challenge_new",
    "control_start", "control_pause", "control_continue", "control_step",
    "control_stop", "control_reset",
    "persistence_save", "persistence_restore", "persistence_fresh",
}
