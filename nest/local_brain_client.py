"""Conversation and task access to the local METARGON Transformer."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import re
import shutil
import threading
import uuid
from tempfile import TemporaryDirectory

from academy.envs.gridworld import ACTIONS

from .announcement_summary import (
    ASK_FOR_SOURCE, SUMMARY_CHECKPOINT_NAME, Announcement, parse_summary_request,
    possible_missing_source, source_check_prompt,
)
from .dialogue_instructions import (
    INSTRUCTION_CHECKPOINT_NAME, literal_reply, plan_prompt, two_step_task, valid_two_step_plan,
)
from .persistence import durable_replace
from .task_policy import action_tokens


_CURRENT_TURN_PAYLOAD = re.compile(
    r"\w[.!?;:,\r\n]+\s*\S|[\"“«\x60][^\"”»\x60]+[\"”»\x60]|\d+\D+\d"
)


class LocalBrainClient:
    """Use trained local weights without sending conversation text to a service."""

    mode = "local"
    base_url = "local://checkpoint"
    budget = None
    grounded = False
    supports_online_training = True

    @property
    def compact_dialogue(self) -> bool:
        return (self.payload.get("training") or {}).get("compact_dialogue") is True

    @property
    def has_task_policy(self) -> bool:
        return self.brain.config.task_action_count == len(ACTIONS)

    def choose_task_action(self, observation, geometry, options, suggestion) -> str:
        import torch

        with self._lock, torch.inference_mode():
            self._reload_after_failed_update()
            tokens = action_tokens(self.tokenizer, self.brain.config.context,
                                   observation, geometry, options, suggestion)
            inputs = torch.tensor([tokens], dtype=torch.long, device=self.device)
            state = self.brain.hidden_states(inputs)[:, -1]
            scores = self.brain.task_output(state)[0]
            indices = [ACTIONS.index(action) for action in options]
            return options[int(scores[indices].argmax().item())]

    @classmethod
    def open_scratch_profile(cls, root: Path):
        """Open existing weights or publish a new micro checkpoint for a blank profile."""
        explicit = os.environ.get("METARGON_LOCAL_BRAIN_PATH")
        if explicit:
            return cls(explicit)
        from .resource_profile import find_local_checkpoint

        existing_checkpoint = find_local_checkpoint(root)
        if existing_checkpoint is not None:
            return cls(existing_checkpoint)

        from .local_brain import BrainConfig, ByteTokenizer, LocalBrain, save_checkpoint

        path = root / "lora-brain-micro.pt"
        config = BrainConfig(width=64, layers=2, heads=2, context=128)
        with TemporaryDirectory(dir=root) as temp:
            staged = Path(temp) / path.name
            save_checkpoint(staged, LocalBrain(config),
                            training={"started_from_scratch": True},
                            tokenizer=ByteTokenizer())
            try:
                # Publish a complete file without replacing another launcher's
                # checkpoint. Windows rename already fails if the target exists.
                if os.name == "nt":
                    staged.rename(path)
                else:
                    os.link(staged, path)
            except FileExistsError:
                pass
        return cls(path)

    def __init__(self, checkpoint: str | Path, max_new_tokens: int = 256,
                 *, create_base: bool = True):
        from .local_brain import (
            LocalBrain, configure_cpu_threads, tokenizer_from_state,
        )

        configure_cpu_threads()
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"local brain checkpoint not found: {self.checkpoint}")
        self.brain, self.device, payload = LocalBrain.from_checkpoint(self.checkpoint)
        self.base_checkpoint = self.checkpoint.with_name(
            f"{self.checkpoint.stem}.base{self.checkpoint.suffix}")
        self.base_checkpoint_error = None
        if create_base and not self.base_checkpoint.exists():
            if self._has_online_updates(payload):
                self.base_checkpoint_error = (
                    "checkpoint already records online user updates")
            else:
                try:
                    self._copy_checkpoint(self.checkpoint, self.base_checkpoint)
                except OSError as exc:
                    self.base_checkpoint_error = str(exc)
        payload.pop("model", None)
        payload.pop("optimizer", None)
        self.payload = payload
        self.tokenizer = tokenizer_from_state(payload.get("tokenizer"))
        if self.brain.config.span_width and (payload.get("training") or {}).get("source_reader_steps"):
            # The reader and decoder share this table. Chat updates the decoder
            # without moving the embeddings on which the reader was trained.
            self.brain.token_embedding.weight.requires_grad_(False)
        self.model = f"METARGON · {payload.get('parameter_count', self.brain.parameter_count):,} parametre"
        self.max_new_tokens = max_new_tokens
        self._lock = threading.RLock()
        self._specialist_models = {}
        self._needs_checkpoint_reload = False
        self.enabled = True

    @contextmanager
    def _checkpoint_update_guard(self):
        """Defer recovery until a failed online update has fully unwound."""
        try:
            yield
        except BaseException:
            self._needs_checkpoint_reload = True
            raise

    def _reload_after_failed_update(self) -> None:
        """Restore the last atomically saved weights after an update failure."""
        if not self._needs_checkpoint_reload:
            return
        from .local_brain import LocalBrain, tokenizer_from_state

        brain, device, payload = LocalBrain.from_checkpoint(
            self.checkpoint, device=str(self.device))
        payload.pop("model", None)
        payload.pop("optimizer", None)
        self.brain = brain
        self.device = device
        self.payload = payload
        self.tokenizer = tokenizer_from_state(payload.get("tokenizer"))
        self.model = (f"METARGON · {payload.get('parameter_count', brain.parameter_count):,} "
                      "parametre")
        self._configure_online_trainables()
        self._needs_checkpoint_reload = False

    @staticmethod
    def _has_online_updates(payload: dict) -> bool:
        training = payload.get("training")
        if not isinstance(training, dict):
            return False
        counters = (
            "online_teachings", "online_text_teachings",
            "online_training_steps", "online_text_training_steps",
            "online_note_replay_steps", "online_note_document_replay_steps",
            "online_note_answer_steps", "online_note_relation_examples",
            "online_partial_update",
            "online_cross_replay_steps",
            "online_source_reader_steps",
        )
        for key in counters:
            try:
                if int(training.get(key, 0)) > 0:
                    return True
            except (TypeError, ValueError):
                return True
        return False

    def _configure_online_trainables(self) -> tuple[bool, int]:
        """Keep an offline-trained lower stack fixed during personal updates."""
        for parameter in self.brain.parameters():
            parameter.requires_grad_(True)

        training = self.payload.get("training")
        training = training if isinstance(training, dict) else {}
        try:
            training_runs = max(0, int(training.get("training_runs", 0)))
        except (TypeError, ValueError, OverflowError):
            training_runs = 0

        if (self.brain.config.span_width
                and training.get("source_reader_steps")):
            self.brain.token_embedding.weight.requires_grad_(False)

        decoder_steps = None
        if "decoder_training_steps" in training:
            try:
                decoder_steps = max(0, int(training["decoder_training_steps"]))
            except (TypeError, ValueError, OverflowError):
                decoder_steps = 0
        else:
            decoder_steps = 0
            has_decoder_step_metadata = any(
                key in training for key in ("corpus_steps", "qa_steps"))
            for key in ("corpus_steps", "qa_steps"):
                try:
                    decoder_steps += max(0, int(training.get(key, 0)))
                except (TypeError, ValueError, OverflowError):
                    continue
            if (decoder_steps == 0 and not has_decoder_step_metadata
                    and not training.get("source_reader_steps")):
                # Older checkpoints used training_runs only for the decoder.
                decoder_steps = training_runs
        decoder_was_trained = decoder_steps > 0
        partial_update = (training_runs > 0 and decoder_was_trained
                          and len(self.brain.blocks) > 1)
        if partial_update:
            # The embedding and first half keep the corpus-trained lexical and
            # compositional basis stable. Personal lessons adapt the upper stack.
            self.brain.token_embedding.weight.requires_grad_(False)
            self.brain.position_embedding.weight.requires_grad_(False)
            freeze_count = len(self.brain.blocks) // 2
            for block in self.brain.blocks[:freeze_count]:
                for parameter in block.parameters():
                    parameter.requires_grad_(False)

        trainable_count = sum(parameter.numel() for parameter in self.brain.parameters()
                              if parameter.requires_grad)
        return partial_update, trainable_count

    @staticmethod
    def _copy_checkpoint(source: Path, target: Path) -> None:
        temporary = target.with_name(
            f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copy2(source, temporary)
            durable_replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def rebuild_from_memory(self, examples: list[dict],
                            notes: list[dict]) -> dict | None:
        """Prepare a new checkpoint before replacing the running model."""
        if not self.base_checkpoint.is_file():
            return None
        from .local_brain import CHECKPOINT_VERSION, _optimizer_sidecar_path, save_checkpoint

        with self._lock, self._checkpoint_update_guard():
            self._reload_after_failed_update()
            with TemporaryDirectory(prefix="lora-rebuild-", dir=self.checkpoint.parent,
                                    ignore_cleanup_errors=True) as directory:
                candidate = LocalBrainClient(self.base_checkpoint, self.max_new_tokens,
                                             create_base=False)
                base_training = candidate.payload.get("training") or {}
                active_training = self.payload.get("training") or {}
                training_runs_match = (
                    base_training.get("training_runs", 0) == active_training.get("training_runs", 0))
                if (candidate.brain.config != self.brain.config
                        or candidate.tokenizer.to_state_dict() != self.tokenizer.to_state_dict()
                        or not training_runs_match):
                    raise RuntimeError("the base checkpoint predates the active model's training")

                candidate.checkpoint = Path(directory) / self.checkpoint.name
                candidate.payload.pop("optimizer_generation", None)
                candidate.payload["format_version"] = CHECKPOINT_VERSION
                if examples:
                    result = candidate.learn_examples(
                        examples, notes=notes, retain_optimizer=False, cover_replay=True)
                elif notes:
                    result = candidate.learn_notes(notes, retain_optimizer=False)
                else:
                    save_checkpoint(candidate.checkpoint, candidate.brain,
                                    training=base_training, tokenizer=candidate.tokenizer)
                    result = {"trained": False, "steps": 0, "reset": True}

                # Model and metadata are published in one replacement. A fresh
                # optimizer will be initialized at the next teaching update.
                durable_replace(candidate.checkpoint, self.checkpoint)
                self.brain, self.device = candidate.brain, candidate.device
                self.payload, self.tokenizer = candidate.payload, candidate.tokenizer
                try:
                    _optimizer_sidecar_path(self.checkpoint).unlink(missing_ok=True)
                except OSError:
                    pass  # The new checkpoint has no reference to the old sidecar.
        result["rebuilt_from_base"] = True
        return result

    @staticmethod
    def _grounding(messages: list[dict]) -> dict:
        prefix = "GROUNDING (real agent state, JSON):\n"
        for message in messages:
            content = message.get("content")
            if (message.get("role") == "system" and isinstance(content, str)
                    and content.startswith(prefix)):
                try:
                    value = json.loads(content[len(prefix):])
                except (TypeError, ValueError):
                    return {}
                return value if isinstance(value, dict) else {}
        return {}

    @staticmethod
    def _preference_context_line(grounding: dict,
                                brief: bool = False) -> str:
        personal = grounding.get("personal_memory") or {}
        preferences = (personal.get("user_preferences", [])
                       if isinstance(personal, dict) else [])
        if not isinstance(preferences, list):
            return ""
        selected = list(reversed(preferences))[:1 if brief else 2]
        preference_texts = [
            preference["text"].strip()[:48 if brief else 72]
            for preference in selected
            if (isinstance(preference, dict)
                and isinstance(preference.get("text"), str)
                and preference["text"].strip())
        ]
        return ("user-stated preferences (newest first)="
                + " | ".join(preference_texts)) if preference_texts else ""

    @staticmethod
    def _context_line(grounding: dict, brief: bool = False) -> str:
        """Keep only short, decision-relevant fields from the live agent state."""
        pieces = []
        identity = grounding.get("identity") or {}
        name = identity.get("name") if isinstance(identity, dict) else None
        if isinstance(name, str) and name.strip():
            pieces.append(f"name={name.strip()[:24 if brief else 48]}")

        if not brief:
            status = grounding.get("status")
            if isinstance(status, str) and status.strip():
                pieces.append(f"status={status.strip()[:64]}")

            challenge = grounding.get("challenge") or {}
            if isinstance(challenge, dict):
                description = challenge.get("description")
                if isinstance(description, str) and description.strip():
                    pieces.append(f"challenge={description.strip()[:100]}")

        personal = grounding.get("personal_memory") or {}
        active_topic = personal.get("active_teaching_topic") if isinstance(personal, dict) else None
        if isinstance(active_topic, str) and active_topic.strip():
            pieces.append(f"active teaching topic={active_topic.strip()[:64]}")
        facts = personal.get("relevant_taught_facts", []) if isinstance(personal, dict) else []
        notes = []
        if isinstance(facts, list):
            for fact in facts[:1 if brief else 2]:
                if isinstance(fact, dict) and isinstance(fact.get("text"), str):
                    note = fact["text"].strip()
                    if note:
                        topic = fact.get("topic")
                        chunk_index = fact.get("chunk_index")
                        chunk_count = fact.get("chunk_count")
                        if (type(chunk_index) is int
                                and type(chunk_count) is int
                                and chunk_count > 1
                                and 0 <= chunk_index < chunk_count):
                            note = (f"[part {chunk_index + 1}/{chunk_count}] "
                                    + note)
                        if isinstance(topic, str) and topic.strip():
                            note = f"[{topic.strip()}] {note}"
                        same_message = (
                            fact.get("match_basis") == "same_teaching_message")
                        conversation_followup = (
                            fact.get("match_basis") == "conversation_followup")
                        if fact.get("message_complete") is False:
                            status = "incomplete saved code message; fragment only"
                            if conversation_followup:
                                status = "short-follow-up context; " + status
                        elif same_message:
                            status = ("related piece of the same user-taught message; "
                                      "unverified")
                        elif conversation_followup:
                            status = ("context from the recent question in this "
                                      "follow-up chain; "
                                      "unverified")
                        elif fact.get("verification") == "human-confirmed":
                            status = "user-confirmed; not independently verified"
                        else:
                            status = "unverified human-taught note"
                        if (fact.get("direct_match") is False and not same_message
                                and not conversation_followup):
                            status = "possible match; " + status
                        notes.append(status + ": " + note[:64 if brief else 120])
        if notes:
            pieces.append("human-taught notes (unverified)=" + " | ".join(notes))

        preference_context = LocalBrainClient._preference_context_line(
            grounding, brief=brief)
        if preference_context:
            pieces.append(preference_context)

        examples = grounding.get("relevant_taught_examples", [])
        if isinstance(examples, list):
            for example in examples[:1 if brief else 2]:
                if not isinstance(example, dict):
                    continue
                prompt = example.get("prompt")
                answer = example.get("answer")
                if isinstance(prompt, str) and isinstance(answer, str):
                    question_limit = 48 if brief else 96
                    answer_limit = 72 if brief else 144
                    answer_side = example.get("match_basis") == "answer"
                    conversation_followup = (
                        example.get("match_basis") == "conversation_followup")
                    user_confirmed = example.get("source") == "human-confirmed"
                    if answer_side and user_confirmed:
                        label = ("answer-side association only; user-confirmed, "
                                 "not independently verified")
                    elif answer_side:
                        label = "answer-side association only (unverified)"
                    elif conversation_followup and user_confirmed:
                        label = ("short-follow-up context; user-confirmed, not "
                                 "independently verified")
                    elif conversation_followup:
                        label = "short-follow-up context (unverified)"
                    elif user_confirmed:
                        label = ("possible user-confirmed Q/A; not independently "
                                 "verified")
                    else:
                        label = "possible human-taught Q/A (unverified)"
                    pieces.append(
                        label + "=Q: "
                        + prompt.strip()[:question_limit]
                        + " A: " + answer.strip()[:answer_limit]
                    )

        world = grounding.get("world") or {}
        if not brief and isinstance(world, dict) and world.get("present"):
            step, maximum = world.get("steps"), world.get("max_steps")
            progress = f"{step}/{maximum}" if step is not None and maximum is not None else str(step)
            pieces.append(f"world step={progress}, finished={bool(world.get('finished'))}")

        if not brief:
            memory = grounding.get("memory") or {}
            hypotheses = memory.get("top_hypotheses", []) if isinstance(memory, dict) else []
            verified = []
            if isinstance(hypotheses, list):
                for hypothesis in hypotheses:
                    if (isinstance(hypothesis, dict)
                            and hypothesis.get("status") == "verified"):
                        detail = " ".join(str(hypothesis.get(key) or "")
                                          for key in ("door", "antecedent"))
                        if detail.strip():
                            verified.append(detail.strip()[:100])
                    if len(verified) == 1:
                        break
            if verified:
                pieces.append("verified world rule=" + verified[0])
        return "; ".join(pieces)

    def _build_prompt(self, messages: list[dict]) -> str:
        grounding = self._grounding(messages)
        context = self._context_line(grounding)
        brief_context = self._context_line(grounding, brief=True)
        preference_context = self._preference_context_line(
            grounding, brief=True)
        turns = []
        for message in messages:
            role, content = message.get("role"), message.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                if content.strip():
                    turns.append(f"{role}: {content.strip()}")
        if not turns or not turns[-1].startswith("user: "):
            raise ValueError("local brain expects a user turn as the last message")

        instructions = (
            "You are Lora. Reply briefly in the user's language. Be honest; "
            "never invent memories, actions, or experiences. Human notes and "
            "examples are unverified. A possible match is weak context, not "
            "an answer. A conversation_followup note came from the recent "
            "question anchoring a short follow-up chain; use it only to resolve "
            "a clear short follow-up "
            "and keep it unverified. "
            "Two distinct relevant lessons that support one pattern "
            "may justify a tentative, unverified inference; invite correction. "
            "An answer-side match alone never suffices. Apply preferences "
            "when relevant; if they conflict, prefer the first listed relevant "
            "one because preferences are shown newest first. "
            "Preferences are not verified world facts. "
            "Use valid action tags only when needed.",
            "You are Lora. Reply briefly in the user's language. Be truthful; "
            "never invent memories or actions. Notes are unverified; treat "
            "one possible match as a clue, not an answer. A conversation_followup "
            "note came from the recent question anchoring a short follow-up "
            "chain; use it only to resolve a clear short follow-up and keep it "
            "unverified. "
            "Two distinct relevant lessons "
            "with the same pattern may support a tentative inference; "
            "invite correction. An answer-side match alone never suffices. "
            "Follow user-stated preferences when "
            "relevant; they are preferences, not verified facts.",
            "You are Lora. Follow relevant user-stated preferences from context; "
            "they are preferences, not verified facts.",
        )
        max_tokens = max(1, self.brain.config.context - 1)  # reserve BOS

        def compose(instruction: str, state: str, dialogue: list[str]) -> str:
            sections = [f"system: {instruction}"] if instruction else []
            if state:
                sections.append(f"context: {state}")
            sections.extend(dialogue)
            return "\n".join(sections) + "\nassistant:"

        def fits(prompt: str) -> bool:
            return len(self.tokenizer.encode(
                prompt, add_bos=False, add_eos=False
            )) <= max_tokens

        context_states = tuple(dict.fromkeys(
            (context, brief_context, preference_context, "")))
        personal = grounding.get("personal_memory")
        relevant_personal = isinstance(personal, dict) and any(personal.get(key) for key in (
            "relevant_taught_facts", "active_teaching_topic", "user_preferences"))
        tight_context = (context_states if relevant_personal or grounding.get("relevant_taught_examples")
                         else ("",))
        if self.compact_dialogue:
            # Keep complete recent turns together before adding optional context.
            dialogue = turns[-5:]
            while dialogue and not dialogue[0].startswith("user: "):
                dialogue.pop(0)
            while len(dialogue) > 1 and not fits(compose("", "", dialogue)):
                del dialogue[:2]
            for state in tight_context:
                prompt = compose("", state, dialogue)
                if fits(prompt):
                    return prompt
        for instruction in (*instructions, ""):
            for state in context_states if instruction else tight_context:
                dialogue = turns[-10:]
                while len(dialogue) > 1 and not fits(compose(instruction, state, dialogue)):
                    dialogue.pop(0)
                prompt = compose(instruction, state, dialogue)
                if fits(prompt):
                    return prompt

        # A long current message must not push the prompt past the model window.
        current_turn = turns[-1]
        current = current_turn[len("user: "):]

        def excerpt(keep_chars: int) -> str:
            if keep_chars >= len(current):
                return current
            head_count = (keep_chars + 1) // 2
            tail_count = keep_chars // 2
            head = current[:head_count]
            tail = current[-tail_count:] if tail_count else ""
            return head + " … " + tail if tail else head + "…"

        def largest_fitting_excerpt(build_prompt) -> str | None:
            low, high = 0, len(current)
            while low < high:
                middle = (low + high + 1) // 2
                if fits(build_prompt(excerpt(middle))):
                    low = middle
                else:
                    high = middle - 1
            prompt = build_prompt(excerpt(low))
            while not fits(prompt) and low > 0:
                low = max(0, low - max(1, low // 16))
                prompt = build_prompt(excerpt(low))
            return prompt if fits(prompt) else None

        prompt = largest_fitting_excerpt(
            lambda text: compose("", "", ["user: " + text]))
        if prompt is not None:
            return prompt
        prompt = largest_fitting_excerpt(lambda text: "u:" + text + "\na:")
        return prompt if prompt is not None else "u:\na:"

    @staticmethod
    def _generate_short_reply(question, brain, device, tokenizer) -> str:
        from .local_brain import format_answer_prompt

        prompt = format_answer_prompt(question)
        output = brain.generate(
            prompt, max_new_tokens=64, temperature=1.0, top_k=1, device=device,
            tokenizer=tokenizer, continuation_prompt=prompt, dialogue=False,
        )[len(prompt):]
        for boundary in ("\nuser:", "\nassistant:"):
            output = output.split(boundary, 1)[0]
        return output.strip()

    def _generate_specialist(self, question: str, checkpoint_name: str) -> str | None:
        from .local_brain import LocalBrain, tokenizer_from_state

        with self._lock:
            if self.has_task_policy:
                return None
            model = self._specialist_models.get(checkpoint_name)
            if model is None:
                path = self.checkpoint.with_name(checkpoint_name)
                if path == self.checkpoint or not path.is_file():
                    return None
                brain, device, payload = LocalBrain.from_checkpoint(path, device=str(self.device))
                model = brain, device, tokenizer_from_state(payload.get("tokenizer"))
                self._specialist_models[checkpoint_name] = model
            return self._generate_short_reply(question, *model)

    def _generate_summary_reply(self, question: str) -> str | None:
        if not self.has_task_policy:
            return self._generate_specialist(question, SUMMARY_CHECKPOINT_NAME)
        with self._lock:
            self._reload_after_failed_update()
            if not (self.payload.get("training") or {}).get("integrated_summary"):
                return None
            return self._generate_short_reply(question, self.brain, self.device, self.tokenizer)

    def ask_for_summary_source(self, text: str, history=()) -> str | None:
        """Ask for a source when the model identifies a missing passage."""
        if not possible_missing_source(text, history):
            return None
        try:
            answer = self._generate_summary_reply(source_check_prompt(text))
        except (OSError, EOFError, UnpicklingError, ValueError, KeyError, RuntimeError):
            return None
        return answer if answer == ASK_FOR_SOURCE else None

    def summarize_announcement(self, text: str) -> str | None:
        """Summarize a supported supplied notice with the profile's model."""
        announcement = parse_summary_request(text)
        return self._summarize_announcement(announcement) if announcement is not None else None

    def _summarize_announcement(self, announcement: Announcement) -> str | None:
        output = self._generate_summary_reply(announcement.prompt)
        if output is None:
            return None
        summary = announcement.restore_title(output)
        if summary is not None or self.has_task_policy:
            return summary
        return "Bu duyuruyu kaynaktaki bilgiyi koruyarak kısaltamadım."

    @property
    def instruction_enabled(self) -> bool:
        path = self.checkpoint.with_name(INSTRUCTION_CHECKPOINT_NAME)
        return not self.has_task_policy and path != self.checkpoint and path.is_file()

    def answer_instruction(self, text: str) -> tuple[str, str] | None:
        """Resolve instructions supported by the profile's optional task model."""
        if not self.instruction_enabled:
            return None
        literal = literal_reply(text)
        if literal is not None:
            return literal, "literal_reply"
        task = two_step_task(text)
        if task is not None:
            answer = self._generate_specialist(plan_prompt(task), INSTRUCTION_CHECKPOINT_NAME)
            if answer is not None and valid_two_step_plan(task, answer):
                return answer, "short_plan"
        return None

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        from .local_brain import format_answer_prompt

        question = next(
            message["content"].strip() for message in reversed(messages)
            if (message.get("role") == "user" and isinstance(message.get("content"), str)
                and message["content"].strip()))
        current_prompt = format_answer_prompt(question)
        announcement = parse_summary_request(question)
        with self._lock:
            self._reload_after_failed_update()
            prompt = self._build_prompt(messages)
            # Only score a turn in isolation if it supplies its own material
            # or there is no additional context in the dialogue prompt.
            if prompt == current_prompt or _CURRENT_TURN_PAYLOAD.search(question):
                reply = self.brain.read_grounded_reply(
                    current_prompt, tokenizer=self.tokenizer, device=self.device,
                    max_new_tokens=self.max_new_tokens)
                if reply is not None:
                    if announcement is None:
                        return reply
                    expected = announcement.title + announcement.supported_suffix
                    if reply.casefold() == expected.casefold():
                        return reply
            if announcement is not None:
                summary = self._summarize_announcement(announcement)
                if summary is not None:
                    return summary
            compact = self.compact_dialogue
            generated = self.brain.generate(
                prompt, max_new_tokens=self.max_new_tokens,
                temperature=max(0.1, min(float(temperature), 1.5)),
                top_k=1 if compact else 40,
                device=self.device, tokenizer=self.tokenizer,
                continuation_prompt=prompt if compact else current_prompt,
                use_grounded_output=False,
                dialogue=False,
            )
        continuation = generated[len(prompt):]
        for boundary in ("\nuser:", "\nassistant:"):
            continuation = continuation.split(boundary, 1)[0]
        return continuation.strip()

    def answer_from_source(self, context: str, question: str) -> str | None:
        """Read a supplied passage with a trained extractive head when available."""
        from .span_reader import read_source

        with self._lock:
            self._reload_after_failed_update()
            training = self.payload.get("training") or {}
            if not self.brain.config.span_width or not training.get("source_reader_steps"):
                return None
            return read_source(self.brain, self.tokenizer, context, question, self.device,
                               margin=2.0)

    @staticmethod
    def _note_examples(notes: list[dict] | None) -> list[dict]:
        from .brain_learning import BrainLessons

        groups = {}
        for note in notes or []:
            if not isinstance(note, dict):
                continue
            if note.get("general_memory") is True:
                continue
            topic = note.get("topic")
            answer = note.get("text")
            if not isinstance(topic, str) or not isinstance(answer, str):
                continue
            topic, answer = topic.strip(), answer.strip()
            if not topic or len(answer) < 2:
                continue
            if (note.get("content_kind") == "code"
                    or BrainLessons.looks_like_code(answer)):
                continue
            language = "en" if note.get("language") == "en" else "tr"
            key = (topic.casefold(), language)
            group = groups.setdefault(key, {
                "topic": topic, "language": language, "entries": [],
                "confirmed": True, "confirmation_counts": [],
                "correction": False, "rejected_answers": [],
            })
            user_confirmed = note.get("verification") == "human-confirmed"
            if language == "en":
                status = ("you confirmed it; not independently verified"
                          if user_confirmed else "not yet verified")
            else:
                status = ("sen onayladın; bağımsız doğrulanmadı"
                          if user_confirmed else "henüz doğrulanmadı")
            group["entries"].append(f"- [{status}] {answer}")
            group["confirmed"] = group["confirmed"] and user_confirmed
            if user_confirmed:
                try:
                    group["confirmation_counts"].append(
                        max(1, int(note.get("confirmation_count", 1))))
                except (TypeError, ValueError):
                    group["confirmation_counts"].append(1)
            group["correction"] = (group["correction"]
                                   or note.get("correction") is True)
            rejected_texts = note.get("rejected_texts")
            if isinstance(rejected_texts, list):
                for rejected in rejected_texts[:2]:
                    if (not isinstance(rejected, str)
                            or not 2 <= len(rejected.strip()) <= 1024):
                        continue
                    rejected_answer = f"- [{status}] {rejected.strip()}"
                    if rejected_answer not in group["rejected_answers"]:
                        group["rejected_answers"].append(rejected_answer)

        examples = []
        for group in groups.values():
            if group["language"] == "en":
                prompt = f"What did I teach you about {group['topic']}?"
            else:
                prompt = f"Bu derste {group['topic']} hakkında sana ne öğrettim?"
            confirmation_count = (min(group["confirmation_counts"])
                                  if group["confirmed"]
                                  and group["confirmation_counts"] else 0)
            example = {
                "prompt": prompt,
                "answer": "\n".join(group["entries"]),
                "source": ("human-confirmed" if group["confirmed"] else "human"),
                "confirmation_count": confirmation_count,
                "correction": group["correction"],
            }
            if group["rejected_answers"]:
                example["rejected_answers"] = group["rejected_answers"][:2]
            examples.append(example)
        examples.sort(key=lambda example: example.get("correction") is True)
        return examples

    @classmethod
    def _note_training_examples(cls, notes: list[dict] | None) -> tuple[list[dict], int]:
        from .lesson_transfer import note_relation_examples

        relation_examples = note_relation_examples(notes or [], limit=8)
        examples = cls._note_examples(notes)
        examples.extend(relation_examples)
        examples.sort(key=lambda example: example.get("correction") is True)
        return examples, len(relation_examples)

    @staticmethod
    def _lesson_documents(examples: list[dict], limit: int = 16) -> list[dict]:
        """Bounded next-token replay documents from recent taught dialogues."""
        from .local_brain import format_answer_prompt, read_example_context

        documents = []
        for example in examples[-limit:]:
            prompt, answer = example.get("prompt"), example.get("answer")
            grounding = read_example_context(example)
            if (not isinstance(prompt, str) or not isinstance(answer, str)
                    or len(prompt.strip()) < 2 or len(answer.strip()) < 2
                    or grounding is None):
                continue
            prompt = example.get("focus_form", prompt)
            document = {
                "topic": "taught dialogue",
                "text": f"{format_answer_prompt(prompt.strip(), grounding)} {answer.strip()}",
                "verification": ("human-confirmed"
                                 if example.get("source") == "human-confirmed"
                                 else "unverified"),
                "correction": example.get("correction") is True,
                "confirmation_count": example.get("confirmation_count", 0),
            }
            documents.append(document)
        return documents

    @staticmethod
    def _dialogue_replay_batch(dialogues: list[dict],
                               notes: list[dict] | None) -> tuple[list[dict], int]:
        """Choose up to four texts, reserving space for the latest dialogue and a note."""
        import torch

        # Both stores return bounded lists in chronological order. Select
        # records before encoding so the cost tracks the four-row batch.
        notes = [note for note in notes or [] if isinstance(note, dict)
                 and isinstance(note.get("topic"), str) and note["topic"].strip()
                 and isinstance(note.get("text"), str) and len(note["text"].strip()) >= 2]
        batch = []
        note_rows = 0
        if notes:
            batch.append(notes.pop(int(torch.randint(len(notes), ()).item())))
            note_rows = 1
        older = notes + dialogues[:-1]
        slots = 4 - len(batch) - int(bool(dialogues))
        for index in torch.randperm(len(older))[:slots].tolist():
            batch.append(older[index])
            note_rows += int(index < len(notes))
        if dialogues:
            batch.append(dialogues[-1])
        return batch, note_rows

    def _lesson_learning_rate(self) -> float:
        training = self.payload.get("training")
        if isinstance(training, dict) and training.get("started_from_scratch") is True:
            try:
                if int(training.get("training_runs", 0)) == 0:
                    steps = max(0, int(training.get("online_training_steps", 0)))
                    return max(0.00002, 0.002 / math.sqrt(max(1.0, steps / 18)))
            except (TypeError, ValueError, OverflowError):
                pass
        return 0.00002

    def learn_examples(self, examples: list[dict], steps: int = 8,
                       notes: list[dict] | None = None, *,
                       retain_optimizer: bool = True, cover_replay: bool = False) -> dict:
        """Train Q/A lessons with bounded dialogue and topic-note replay."""
        import torch
        from .local_brain import (
            CHECKPOINT_VERSION, CORPUS_REPLAY_LEARNING_RATE, CORPUS_REPLAY_ROWS_PER_STEP,
            load_optimizer_state, read_corpus_replay, save_checkpoint,
            train_on_documents, train_on_examples,
        )

        if not examples:
            raise ValueError("no active teaching examples to train on")
        applied_steps = max(1, min(int(steps), 32))
        batch_size = 4
        if cover_replay:
            examples = examples[-256:]
            older = len(examples) - 1
            replay_rows = batch_size - 1
            applied_steps = max(applied_steps, (older + replay_rows - 1) // replay_rows)
        note_examples, relation_example_count = self._note_training_examples(notes)
        lesson_documents = self._lesson_documents(examples)
        replay_documents, note_rows = self._dialogue_replay_batch(lesson_documents, notes)
        note_replay_steps = (min(2, max(1, applied_steps // 4))
                             if note_examples else 0)
        document_replay_steps = 1 if replay_documents else 0

        with self._lock, self._checkpoint_update_guard():
            self._reload_after_failed_update()
            partial_update, trainable_parameter_count = (
                self._configure_online_trainables())
            saved_training = self.payload.get("training")
            training = dict(saved_training) if isinstance(saved_training, dict) else {}
            corpus_replay = read_corpus_replay(training, self.brain.config)
            replay_offset = training.get("online_corpus_replay_rows", 0)
            if type(replay_offset) is not int or replay_offset < 0:
                replay_offset = 0
            corpus_replay_rows = (min(CORPUS_REPLAY_ROWS_PER_STEP, len(corpus_replay)) * applied_steps
                                  if corpus_replay is not None else 0)
            optimizer = torch.optim.AdamW(self.brain.parameters(), lr=0.00002)
            previous_partial_update = training.get("online_partial_update") is True
            optimizer_state = (load_optimizer_state(
                self.checkpoint, self.payload, map_location=self.device)
                if partial_update == previous_partial_update else None)
            if optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
            del optimizer_state
            for group in optimizer.param_groups:
                group["lr"] = 0.00002
            document_replay_loss = None
            if document_replay_steps:
                optimizer, document_replay_loss = train_on_documents(
                    self.brain, replay_documents, self.tokenizer,
                    steps=document_replay_steps,
                    batch_size=4, learning_rate=0.00002,
                    device=self.device, optimizer=optimizer,
                    focus_last_document=True,
                )
            lesson_rate = (CORPUS_REPLAY_LEARNING_RATE if corpus_replay_rows
                           else self._lesson_learning_rate())
            if examples[-1].get("focus_form"):
                # A new form extends an existing lesson. Take smaller weight
                # steps while rehearsing the answer under its different prompts.
                lesson_rate = max(0.00002, lesson_rate * 0.65)
            for group in optimizer.param_groups:
                group["lr"] = lesson_rate
            optimizer, loss = train_on_examples(
                self.brain, examples, self.tokenizer, steps=applied_steps,
                batch_size=batch_size, learning_rate=lesson_rate, device=self.device,
                optimizer=optimizer, log_every=0, focus_last_example=True,
                cover_replay=cover_replay, prioritize_replay=True,
                corpus_replay=corpus_replay, replay_offset=replay_offset,
            )
            note_replay_loss = None
            if note_replay_steps:
                for group in optimizer.param_groups:
                    group["lr"] = 0.00002
                optimizer, note_replay_loss = train_on_examples(
                    self.brain, note_examples, self.tokenizer,
                    steps=note_replay_steps, batch_size=4,
                    learning_rate=0.00002, device=self.device,
                    optimizer=optimizer, log_every=0,
                    focus_last_example=False,
                )
            if corpus_replay_rows:
                training["online_corpus_replay_rows"] = replay_offset + corpus_replay_rows
            reader_steps = reader_rows = 0
            if self.brain.config.span_width and training.get("source_reader_steps"):
                from .span_reader import adapt_source_reader

                reader_offset = training.get("online_source_replay_rows", 0)
                if type(reader_offset) is not int or reader_offset < 0:
                    reader_offset = 0
                reader_steps, reader_rows = adapt_source_reader(
                    self.brain, self.tokenizer, examples, self.device,
                    training.get("source_reader_replay"), reader_offset, cover_replay=cover_replay,
                    replay_logits=training.get("source_reader_replay_logits"),
                )
                if reader_steps:
                    prior_reader_steps = training.get("online_source_reader_steps", 0)
                    if type(prior_reader_steps) is not int or prior_reader_steps < 0:
                        prior_reader_steps = 0
                    training["online_source_reader_steps"] = prior_reader_steps + reader_steps
                    training["online_source_replay_rows"] = reader_offset + reader_rows
            try:
                online_teachings = int(training.get("online_teachings", 0))
            except (TypeError, ValueError):
                online_teachings = 0
            training["online_teachings"] = max(0, online_teachings) + 1
            try:
                total_steps = int(training.get(
                    "total_steps", training.get("steps", 0)))
            except (TypeError, ValueError):
                total_steps = 0
            try:
                online_steps = int(training.get("online_training_steps", 0))
            except (TypeError, ValueError):
                online_steps = 0
            total_applied_steps = (applied_steps + document_replay_steps
                                   + note_replay_steps + reader_steps)
            training["total_steps"] = max(0, total_steps) + total_applied_steps
            training["online_training_steps"] = max(0, online_steps) + total_applied_steps
            training["last_online_loss"] = loss
            training["last_online_lesson_rate"] = lesson_rate
            try:
                prior_note_replay_steps = int(
                    training.get("online_note_replay_steps", 0))
            except (TypeError, ValueError):
                prior_note_replay_steps = 0
            training["online_note_replay_steps"] = (
                max(0, prior_note_replay_steps) + note_replay_steps)
            try:
                prior_relation_examples = int(
                    training.get("online_note_relation_examples", 0))
            except (TypeError, ValueError):
                prior_relation_examples = 0
            training["online_note_relation_examples"] = (
                max(0, prior_relation_examples) + relation_example_count)
            training["last_online_note_relation_examples"] = relation_example_count
            training["last_online_trainable_parameters"] = trainable_parameter_count
            training["online_partial_update"] = partial_update
            try:
                prior_document_replay_steps = int(
                    training.get("online_note_document_replay_steps", 0))
            except (TypeError, ValueError):
                prior_document_replay_steps = 0
            training["online_note_document_replay_steps"] = (
                max(0, prior_document_replay_steps)
                + (document_replay_steps if note_rows else 0))
            try:
                prior_total_document_steps = int(
                    training.get("online_document_replay_steps", 0))
            except (TypeError, ValueError):
                prior_total_document_steps = 0
            training["online_document_replay_steps"] = (
                max(0, prior_total_document_steps) + document_replay_steps)
            try:
                prior_lesson_document_steps = int(
                    training.get("online_lesson_document_replay_steps", 0))
            except (TypeError, ValueError):
                prior_lesson_document_steps = 0
            training["online_lesson_document_replay_steps"] = (
                max(0, prior_lesson_document_steps)
                + (document_replay_steps if lesson_documents else 0))
            if document_replay_loss is not None:
                training["last_online_document_replay_loss"] = (
                    document_replay_loss)
                if note_rows == len(replay_documents):
                    training["last_online_note_document_replay_loss"] = (
                        document_replay_loss)
            if note_replay_loss is not None:
                training["last_online_note_replay_loss"] = note_replay_loss
            generation = save_checkpoint(
                self.checkpoint, self.brain, optimizer if retain_optimizer else None, training,
                tokenizer=self.tokenizer,
            )
            self.payload["format_version"] = CHECKPOINT_VERSION
            self.payload.pop("optimizer", None)
            if generation is not None:
                self.payload["optimizer_generation"] = generation
            else:
                self.payload.pop("optimizer_generation", None)
            self.payload["training"] = training
        return {"trained": True, "steps": total_applied_steps,
                "lesson_steps": applied_steps,
                "source_reader_steps": reader_steps,
                "source_replay_rows": reader_rows,
                "corpus_replay_rows": corpus_replay_rows,
                "note_replay_steps": note_replay_steps,
                "document_replay_steps": document_replay_steps,
                "note_document_replay_steps": (
                    document_replay_steps if note_rows else 0),
                "lesson_document_replay_steps": (
                    document_replay_steps if lesson_documents else 0),
                "lesson_document_count": len(lesson_documents),
                "sampled_note_documents": note_rows,
                "sampled_lesson_documents": len(replay_documents) - note_rows,
                "loss": loss, "note_replay_loss": note_replay_loss,
                "document_replay_loss": document_replay_loss,
                "relation_note_example_count": relation_example_count,
                "partial_update": partial_update,
                "trainable_parameter_count": trainable_parameter_count,
                "example_count": len(examples)}

    def learn_notes(self, notes: list[dict], steps: int = 4,
                    examples: list[dict] | None = None, *,
                    retain_optimizer: bool = True) -> dict:
        """Train note text, note questions, and a few parsed relation facts."""
        import torch
        from .local_brain import (
            CHECKPOINT_VERSION, load_optimizer_state, save_checkpoint,
            train_on_documents, train_on_examples,
        )
        if not notes:
            raise ValueError("no active teaching notes to train on")
        applied_steps = max(2, min(int(steps), 8))
        document_steps = applied_steps // 2
        answer_steps = applied_steps - document_steps
        learning_rate = 0.00001
        note_examples, relation_example_count = self._note_training_examples(notes)
        qa_replay = [example for example in (examples or [])
                     if (isinstance(example, dict)
                         and isinstance(example.get("prompt"), str)
                         and isinstance(example.get("answer"), str))][:16]
        if note_examples:
            qa_replay_steps = (min(2, max(1, answer_steps // 2))
                               if qa_replay else 0)
        else:
            answer_steps = 0
            qa_replay_steps = 1 if qa_replay else 0
            document_steps = applied_steps - qa_replay_steps

        with self._lock, self._checkpoint_update_guard():
            self._reload_after_failed_update()
            partial_update, trainable_parameter_count = (
                self._configure_online_trainables())
            optimizer = torch.optim.AdamW(
                self.brain.parameters(), lr=learning_rate)
            saved_training = self.payload.get("training")
            previous_training = (saved_training
                                 if isinstance(saved_training, dict) else {})
            previous_partial_update = (
                previous_training.get("online_partial_update") is True)
            optimizer_state = (load_optimizer_state(
                self.checkpoint, self.payload, map_location=self.device)
                if partial_update == previous_partial_update else None)
            if optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
            del optimizer_state
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer, text_loss = train_on_documents(
                self.brain, notes, self.tokenizer, steps=document_steps, batch_size=4,
                learning_rate=learning_rate, device=self.device,
                optimizer=optimizer, focus_last_document=True,
            )
            answer_loss = None
            if note_examples:
                optimizer, answer_loss = train_on_examples(
                    self.brain, note_examples, self.tokenizer, steps=answer_steps,
                    batch_size=4, learning_rate=learning_rate, device=self.device,
                    optimizer=optimizer, log_every=0, focus_last_example=True,
                )
            qa_replay_loss = None
            if qa_replay_steps:
                optimizer, qa_replay_loss = train_on_examples(
                    self.brain, qa_replay, self.tokenizer,
                    steps=qa_replay_steps, batch_size=4,
                    learning_rate=learning_rate, device=self.device,
                    optimizer=optimizer, log_every=0,
                    focus_last_example=False,
                )
            saved_training = self.payload.get("training")
            training = (dict(saved_training)
                        if isinstance(saved_training, dict) else {})
            try:
                online_teachings = int(training.get("online_text_teachings", 0))
            except (TypeError, ValueError):
                online_teachings = 0
            training["online_text_teachings"] = max(0, online_teachings) + 1
            try:
                total_steps = int(training.get(
                    "total_steps", training.get("steps", 0)))
            except (TypeError, ValueError):
                total_steps = 0
            try:
                online_steps = int(training.get("online_text_training_steps", 0))
            except (TypeError, ValueError):
                online_steps = 0
            total_applied_steps = (document_steps + answer_steps
                                   + qa_replay_steps)
            training["total_steps"] = max(0, total_steps) + total_applied_steps
            training["online_text_training_steps"] = max(0, online_steps) + document_steps
            try:
                online_total_steps = int(
                    training.get("online_training_steps", 0))
            except (TypeError, ValueError):
                online_total_steps = 0
            training["online_training_steps"] = (
                max(0, online_total_steps) + total_applied_steps)
            try:
                online_answer_steps = int(
                    training.get("online_note_answer_steps", 0))
            except (TypeError, ValueError):
                online_answer_steps = 0
            training["online_note_answer_steps"] = max(0, online_answer_steps) + answer_steps
            try:
                online_relation_examples = int(
                    training.get("online_note_relation_examples", 0))
            except (TypeError, ValueError):
                online_relation_examples = 0
            training["online_note_relation_examples"] = (
                max(0, online_relation_examples) + relation_example_count)
            training["last_online_note_relation_examples"] = relation_example_count
            training["last_online_trainable_parameters"] = trainable_parameter_count
            training["online_partial_update"] = partial_update
            training["last_online_text_loss"] = text_loss
            training["last_online_note_answer_loss"] = answer_loss
            try:
                online_cross_replay_steps = int(
                    training.get("online_cross_replay_steps", 0))
            except (TypeError, ValueError):
                online_cross_replay_steps = 0
            training["online_cross_replay_steps"] = (
                max(0, online_cross_replay_steps) + qa_replay_steps)
            if qa_replay_loss is not None:
                training["last_online_cross_replay_loss"] = qa_replay_loss
            generation = save_checkpoint(
                self.checkpoint, self.brain, optimizer if retain_optimizer else None, training,
                tokenizer=self.tokenizer,
            )
            self.payload["format_version"] = CHECKPOINT_VERSION
            self.payload.pop("optimizer", None)
            if generation is not None:
                self.payload["optimizer_generation"] = generation
            else:
                self.payload.pop("optimizer_generation", None)
            self.payload["training"] = training
        return {"trained": True, "steps": total_applied_steps,
                "note_steps": document_steps + answer_steps,
                "qa_replay_steps": qa_replay_steps,
                "text_loss": text_loss, "answer_loss": answer_loss,
                "qa_replay_loss": qa_replay_loss,
                "note_count": len(note_examples),
                "relation_note_example_count": relation_example_count,
                "partial_update": partial_update,
                "trainable_parameter_count": trainable_parameter_count,
                "qa_replay_count": len(qa_replay)}
