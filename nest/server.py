"""METARGON NEST — local HTTP backend (localhost by default).

The core server uses the Python standard library. A trainable local brain adds
an optional PyTorch dependency; local model servers and remote APIs use the
OpenAI-compatible HTTP interface, with remote language APIs opt-in.

Serves the browser UI and exposes a minimal JSON API:

- GET  /api/state       -> full session snapshot (world, memory, trace)
- POST /api/command      -> {"text": "..."} conversational command
- POST /api/control      -> {"op": "start|pause|continue|step|stop|reset|new_challenge|save|restore|fresh", "params": {...}}
- GET  /api/config       -> configuration info (api mode, storage, intents)
- GET  /api/checkpoint   -> storage info

Responds with JSON; all mutations are confined to the application-owned
storage directory. The server never spawns arbitrary processes.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .agent_session import (
    Challenge, NestSession, STATUS_IDLE, STATUS_PAUSED, STATUS_RUNNING,
    STATUS_STOPPED, STATUS_FINISHED,
)
from .brain_learning import BrainLessons
from .command_interpreter import HELP_TEXT, INTENTS, OpenAICompatibleAdapter, interpret
from .conversation import ConversationEngine
from .llm import LocalModelServerClient, OpenAICompatibleClient
from .local_brain_client import LocalBrainClient
from .resource_profile import find_local_checkpoint
from .storage import NestStorage

STATIC_DIR = Path(__file__).resolve().parent / "static"


class NestApp:
    """Ties session + conversation engine together."""

    def __init__(self, storage_root=None, api_adapter=None, llm_client=None, dialogue=None):
        self.storage = NestStorage(storage_root)
        self.brain_lessons = BrainLessons(self.storage.root)
        self.api_adapter = api_adapter
        if llm_client is not None:
            self.llm_client = llm_client
        else:
            configured_path = os.environ.get("METARGON_LOCAL_BRAIN_PATH")
            local_model_url = os.environ.get(LocalModelServerClient.URL_ENV)
            if configured_path:
                self.llm_client = LocalBrainClient(Path(configured_path))
            elif local_model_url:
                self.llm_client = LocalModelServerClient()
            else:
                local_checkpoint = find_local_checkpoint(self.storage.root)
                if local_checkpoint is not None:
                    self.llm_client = LocalBrainClient(local_checkpoint)
                elif os.environ.get("METARGON_NEST_ALLOW_REMOTE") == "1":
                    self.llm_client = OpenAICompatibleClient()
                else:
                    # Remote language services are opt-in. Local model servers can
                    # be selected explicitly through their loopback /v1 endpoint.
                    self.llm_client = OpenAICompatibleClient(api_key="")
        task_policy = (self.llm_client.choose_task_action
                       if isinstance(self.llm_client, LocalBrainClient)
                       and self.llm_client.has_task_policy else None)
        self.session = NestSession(storage=self.storage, task_policy=task_policy)
        self.engine = ConversationEngine(
            session=self.session,
            client=self.llm_client,
            brain_lessons=self.brain_lessons,
            interpreter=lambda text: interpret(text, api_adapter=self.api_adapter),
            dialogue=dialogue,
        )
        self._lock = threading.RLock()

    # -- conversational replies (from real state) ------------------------
    def handle_command(self, text: str) -> dict:
        # ThreadingHTTPServer can deliver concurrent turns. Keep the single
        # conversation history and its pending teaching links in turn order.
        with self._lock:
            result = self.engine.respond(text)
            return {"command": {"intent": result.get("intent") or result.get("action")
                                or "conversation",
                                "text": text},
                    "reply": result["reply"],
                    "mode": result["mode"],
                    "action": result.get("action"),
                    "action_note": result.get("action_note"),
                    "generation_error": result.get("generation_error", False),
                    "grounded": result.get("grounded", True),
                    "snapshot": result["snapshot"]}

    # -- lifecycle -------------------------------------------------------
    def config(self):
        budget = getattr(self.llm_client, "budget", None)
        return {
            "api_mode": self.engine.mode,
            "api_provider": (getattr(self.llm_client, "base_url", None)
                             if self.llm_client.enabled else None),
            "api_model": (getattr(self.llm_client, "model", None)
                          if self.llm_client.enabled else None),
            "llm_budget": (budget.as_dict() if budget is not None
                           and self.llm_client.enabled else None),
            "brain_training_examples": len(self.brain_lessons.active_examples()),
            "intents": list(INTENTS),
            "conversation_mode": self.engine.mode,
            "dialogue_model": self.engine.dialogue.model if self.engine.dialogue else None,
            "task_decision": "checkpoint" if self.session.task_policy else "academy",
            "pending_rule_prompt": self.engine.pending_rule_prompt(),
            "pending_relation_prompt": self.engine.pending_relation_prompt(),
            "storage_root": str(self.storage.root),
            "checkpoint": self.storage.checkpoint_info(),
            "max_global_steps": 4000,
        }

    def control(self, op: str, params: dict | None = None):
        with self._lock:
            params = params or {}
            if op == "start":
                self.session.start()
            elif op == "pause":
                self.session.pause()
            elif op == "continue":
                self.session.continue_running()
            elif op == "step":
                self.session.single_step()
            elif op == "stop":
                self.session.stop()
            elif op == "reset":
                self.session.reset_episode()
            elif op == "new_challenge":
                ch = (Challenge(**params) if params else
                      Challenge(description="reach the goal"))
                self.session.new_challenge(ch)
            elif op == "save":
                self.session.save()
            elif op == "restore":
                if self.session.restore() is None:
                    raise ValueError("Henüz kaydedilmiş ilerleme yok.")
            elif op == "fresh":
                self.session.fresh()
            else:
                raise ValueError(f"unknown control op: {op}")
            return self.session.snapshot()

    def teaching(self, payload: dict) -> dict:
        """Teaching endpoint: input (guidance/claim/objective) or clear."""
        with self._lock:
            kind = payload.get("kind", "input")
            text = (payload.get("text") or "").strip()
            if kind == "clear":
                self.session.teaching.clear_all()
            else:
                from .teaching import parse_teaching_text
                ti = parse_teaching_text(text)
                if ti is None:
                    raise ValueError(
                        "could not parse teaching input (e.g. 'try switch S1', "
                        "'I think S1 opens door D1', 'discover how to open D1')")
                self.session.teaching.apply(ti)
            return self.session.snapshot()


class NestHandler(BaseHTTPRequestHandler):
    app: NestApp = None

    def log_message(self, fmt, *args):
        pass  # keep console quiet

    def _send(self, code, payload, ctype="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            return self._send(200, self.app.session.snapshot())
        if parsed.path == "/api/config":
            return self._send(200, self.app.config())
        if parsed.path == "/api/checkpoint":
            return self._send(200, self.app.storage.checkpoint_info())
        # static files
        rel = parsed.path.lstrip("/") or "index.html"
        candidate = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in candidate.parents and candidate != STATIC_DIR.resolve():
            return self._send(403, {"error": "forbidden"})
        if not candidate.exists():
            return self._send(404, {"error": "not found"})
        ctype = "text/html" if candidate.suffix == ".html" else (
            "text/css" if candidate.suffix == ".css" else (
                "application/javascript" if candidate.suffix == ".js"
                else "application/octet-stream"))
        self._send(200, candidate.read_bytes(), ctype)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode() or "{}")
        except Exception:
            return self._send(400, {"error": "bad json"})
        if parsed.path == "/api/command":
            text = body.get("text", "")
            return self._send(200, self.app.handle_command(text))
        if parsed.path == "/api/control":
            try:
                return self._send(200, self.app.control(body.get("op", ""), body.get("params")))
            except Exception as exc:
                return self._send(400, {"error": str(exc)})
        if parsed.path == "/api/teaching":
            try:
                return self._send(200, self.app.teaching(body))
            except Exception as exc:
                return self._send(400, {"error": str(exc)})
        return self._send(404, {"error": "unknown endpoint"})


def make_server(host="127.0.0.1", port=8765, storage_root=None,
                api_adapter=None, llm_client=None, dialogue=None):
    app = NestApp(storage_root=storage_root, api_adapter=api_adapter,
                  llm_client=llm_client, dialogue=dialogue)
    NestHandler.app = app
    server = ThreadingHTTPServer((host, port), NestHandler)
    return server, app
