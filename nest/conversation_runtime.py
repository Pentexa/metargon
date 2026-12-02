"""ConversationRuntime behavior for the NEST conversation engine."""
from __future__ import annotations

# The shared module's explicit __all__ is the dependency contract for mixins.
from .conversation_shared import *  # noqa: F403,F405


class ConversationRuntimeMixin:
    def _respond_llm(self, text: str,
                     retrieved_personal_facts: list[dict] | None = None,
                     retrieved_taught_examples: list[dict] | None = None,
                     ) -> tuple[str, Optional[str]]:
        snapshot = self.session.snapshot()
        if retrieved_personal_facts is None:
            retrieved_personal_facts = self.session.lora_memory.search_facts(text)
        snapshot["retrieved_personal_facts"] = retrieved_personal_facts
        if self.mode == "local":
            personal = self.session.lora_memory.personal_snapshot()
            snapshot["personal_preferences"] = personal.get("preferences", [])
            retrieved_personal_facts = self._add_active_topic_memory(
                personal, retrieved_personal_facts)
            snapshot["retrieved_personal_facts"] = retrieved_personal_facts
        snapshot["retrieved_taught_examples"] = [
            example for example in (retrieved_taught_examples or [])
            if isinstance(example, dict)
        ][:2]
        # The same dialogue is sent below as chat messages; don't duplicate it
        # inside grounding, where it would consume a second copy of the context.
        grounding = build_grounding(snapshot, [])
        local_context = self.mode == "local"
        compact_dialogue = local_context and getattr(self.client, "compact_dialogue", False)
        history = self.history[-4:] if local_context else self.history[-10:]
        messages = [
            {"role": "system", "content": (
                LOCAL_SYSTEM_PROMPT if local_context else SYSTEM_PROMPT)},
            {"role": "system",
             "content": "GROUNDING (real agent state, JSON):\n"
                         + json.dumps(grounding, ensure_ascii=False)},
        ]
        for turn in history:
            content = turn.get("content", "")
            if compact_dialogue:
                content = turn.get("compact_content", content)
            if local_context:
                content = _bounded_context_text(content, 600)
            messages.append({"role": turn["role"], "content": content})
        messages.append({"role": "user", "content": text})
        raw = self.client.chat(messages)
        self._append_turn("user", text)
        action = extract_action_tag(raw)
        if action not in VALID_ACTION_INTENTS:
            action = None
        # teaching instructions: classified (guidance/claim/objective)
        teach_note = ""
        for tag in extract_teaching_tags(raw):
            ti = parse_teaching_text(tag)
            if ti is not None:
                self.session.teaching.apply(ti)
                teach_note = ("I'll record that teaching input. Claims remain "
                              "unverified until I test them; guidance only "
                              "changes what I investigate.")
        clean = clean_tags(raw)
        answer_for_confirmation = clean
        knowledge_answer = (
            action is None
            and memory_command(text) is None
            and self.session.lora_memory.is_knowledge_question(text)
            and bool(clean.strip())
        )
        normalized_answer = (clean.casefold().replace("ı", "i")
                             .replace("i\u0307", "i"))
        uncertain_answer = any(marker in normalized_answer for marker in (
            "i don't know", "i do not know", "i'm not sure",
            "i am not sure", "not sure", "can't answer", "cannot answer",
            "unable to answer", "don't have enough information", "bilmiyorum",
            "emin degilim", "yeterli bilgim yok", "buna dair bilgim yok",
            "cevaplayamam", "yanitlayamam", "guvenle yanitlayamam",
        ))
        if knowledge_answer:
            if uncertain_answer and self._is_turkish_text(text):
                clean += ("\n\nBu yanıtı güvenle veremiyorum. Doğru bilgiyi "
                          "normal bir cümleyle veya ‘Aslında …’ diye öğretirsen bu soruya bağlayıp "
                          "kalıcı ders hafızama kaydederim.")
            elif uncertain_answer:
                clean += ("\n\nI can't answer this reliably yet. Tell me the right "
                          "answer in a normal sentence or with ‘Actually, …’, and I'll "
                          "save it as a lesson for this question.")
            elif self._is_turkish_text(text):
                clean += ("\n\nBu yanıtı henüz doğrulanmış saymıyorum. Doğruysa "
                          "‘Doğru’, değilse ‘Aslında …’ diyerek düzelt; geri "
                          "bildirimini bu soruya bağlayıp öğreneceğim.")
            else:
                clean += ("\n\nI haven't treated this answer as verified. Reply "
                          "‘Correct’ to confirm it or ‘Actually, …’ to correct it; "
                          "I'll attach your feedback to this question and learn from it.")
            if not self._save_pending_confirmation(
                    text, answer_for_confirmation,
                    can_confirm=not uncertain_answer):
                clean += (
                    "\n\nBu geri bildirim bağını kalıcı belleğe kaydedemedim; "
                    "aynı oturumda onaylayabilir veya düzeltebilirsin."
                    if self._is_turkish_text(text) else
                    "\n\nI couldn't save this feedback link to durable memory; "
                    "you can still confirm or correct it in this session.")
        self._append_turn(
            "assistant", clean,
            confirmable=knowledge_answer and not uncertain_answer,
            confirmation_answer=(answer_for_confirmation
                                 if knowledge_answer and not uncertain_answer
                                 else None),
            pending_correction_prompt=(text
                                       if knowledge_answer and uncertain_answer
                                       else None))
        if teach_note and clean:
            clean = clean + "\n\n" + teach_note
        return clean, action

    def _respond_fallback(self, text: str) -> dict:
        command = memory_command(text)
        if command is not None:
            return self._run_command(command)
        location_query = parse_location_query(text)
        chain_query = parse_saved_chain(text)
        needs_exact_answer = ((chain_query is not None and len(chain_query[1]) > 1)
                              or parse_rule_query(text) is not None or parse_quantity_query(text) is not None
                              or (location_query is not None and location_query.target is not None))
        knowledge_question = self.session.lora_memory.is_knowledge_question(text)
        recalled_lesson = (self.brain_lessons.search(text)
                           if (knowledge_question
                               and self.brain_lessons is not None
                               and hasattr(self.brain_lessons, "search"))
                           else None)
        if (recalled_lesson is not None and recalled_lesson.get("direct_match", True)
                and (not needs_exact_answer or recalled_lesson.get("exact_match") is True)):
            answer = recalled_lesson["answer"]
            source = recalled_lesson.get("source", "human")
            if source in ("human", "human-confirmed"):
                if self._is_turkish_text(text):
                    attribution = (
                        "Bu, senden öğrendiğim bir ders örneği; bağımsız olarak doğrulamadım."
                        if source == "human" else
                        "Bu cevabı daha önce onayladın; bağımsız olarak doğrulamadım.")
                else:
                    attribution = (
                        "This is from a lesson you taught me; I haven't independently verified it."
                        if source == "human" else
                        "You previously confirmed this answer; I haven't independently verified it.")
                answer += "\n\n" + attribution
            return {"reply": answer, "action": None,
                    "intent": "lesson_recalled", "mode": "memory",
                    "grounded": True, "action_note": None,
                    "confirmation_answer": recalled_lesson["answer"],
                    "confirmation_prompt": recalled_lesson.get("prompt"),
                    "snapshot": self.session.snapshot()}

        recalled = [fact for fact in self.session.lora_memory.search_facts(text)
                    if fact.get("direct_match") is True]
        for index, fact in enumerate(recalled):
            if (fact.get("content_kind") == "code"
                    and isinstance(fact.get("teaching_group_id"), str)):
                recalled[index] = dict(fact, message_complete=False)
        if recalled and knowledge_question and not needs_exact_answer:
            fact, complete_message = self._prepare_taught_fact(recalled[0])
            if complete_message:
                answer = fact.get("text", "")
                confirmable = isinstance(answer, str) and len(answer) <= 4000
                return {"reply": self._reply_taught_fact(fact),
                        "action": None,
                        "intent": "fact_recalled" if confirmable
                        else "teaching_message_recalled",
                        "mode": "memory", "grounded": True, "action_note": None,
                        "confirmation_answer": answer if confirmable else None,
                        "confirmation_fact_id": (fact.get("id") if confirmable else None),
                        "snapshot": self.session.snapshot()}
            return {"reply": self._incomplete_code_message_reply(fact, text),
                    "action": None, "intent": "incomplete_code_message",
                    "mode": "memory", "grounded": True, "action_note": None,
                    "snapshot": self.session.snapshot()}
        cmd = self.interpreter(text)
        # teaching instructions are recognized deterministically too
        ti = parse_teaching_text(text)
        if ti is not None and cmd.intent in ("unsupported", "help", "hello"):
            self.session.teaching.apply(ti)
            kind = {"guidance": "exploration guidance",
                    "claim": "unverified causal claim",
                    "objective": "learning objective",
                    "novelty": "novelty guidance"}.get(ti.kind, ti.kind)
            reply = (f"I recorded that as {kind}. "
                     f"Claims stay unverified until I test them; guidance only "
                     f"changes what I investigate. (command-mode fallback)")
            return {"reply": reply, "action": None, "intent": "teaching",
                    "mode": "command", "grounded": True, "action_note": None,
                    "snapshot": self.session.snapshot()}
        return self._run_command(cmd)

    def _run_command(self, cmd) -> dict:
        reply, action = self._fallback_reply(cmd)
        note = self._execute_action(action) if action else None
        return {"reply": reply, "action": action, "intent": cmd.intent,
                "mode": "command", "grounded": True, "action_note": note,
                "snapshot": self.session.snapshot()}

    def _fallback_reply(self, cmd) -> tuple[str, Optional[str]]:
        intent = cmd.intent
        if intent == "hello":
            name = self.session.lora_memory.name
            english = cmd.text.lower().startswith(("hello", "hi", "hey", "greetings"))
            if english:
                who = f"I'm {name}, " if name else "I'm "
                return (f"Hello! {who}a learning AI. I'm starting with a small "
                        "memory and will build it from what you teach me."), None
            who = f"Ben {name}, " if name else "Ben "
            return (f"Merhaba! {who}öğrenen bir yapay zekâyım. Bana bir şey "
                    "öğretebilir ya da ne hatırladığımı sorabilirsin."), None
        if cmd.direct_answer:
            return cmd.direct_answer, None
        if intent == "help":
            return cmd.direct_answer or "I can open doors, reach the goal, and explain my learning.", None
        if intent == "memory_what_remember":
            normalized = (cmd.text.casefold().replace("ı", "i")
                          .replace("i\u0307", "i"))
            language = ("tr" if "ne hatirliyorsun" in normalized
                        or "ne biliyorsun" in normalized else "en")
            return self._reply_what_remember(language), None
        if intent == "memory_current_hypothesis":
            return self._reply_hypotheses("tr" if self._is_turkish_text(cmd.text) else "en"), None
        if intent == "memory_learned_today":
            return self._reply_learned_today(), None
        if intent == "goal_open_door_d1" or intent == "goal_open_door_d2":
            door = "D1" if intent.endswith("d1") else "D2"
            return None, f"goal_open_door_{door.lower()}"
        if intent == "goal_reach":
            return None, "goal_reach"
        if intent == "challenge_easier":
            return None, "challenge_easier"
        if intent == "challenge_harder":
            return None, "challenge_harder"
        if intent == "challenge_new":
            return None, "challenge_new"
        if intent == "control_start":
            return None, "control_start"
        if intent == "control_pause":
            return None, "control_pause"
        if intent == "control_continue":
            return None, "control_continue"
        if intent == "control_step":
            return None, "control_step"
        if intent == "control_stop":
            return None, "control_stop"
        if intent == "control_reset":
            return None, "control_reset"
        if intent == "persistence_save":
            return None, "persistence_save"
        if intent == "persistence_restore":
            return None, "persistence_restore"
        if intent == "persistence_fresh":
            return None, "persistence_fresh"
        if intent == "why_last_action":
            return self._reply_why_last_action("tr" if self._is_turkish_text(cmd.text) else "en"), None
        return ("I don't understand that yet — and I won't pretend I did it. "
                "Say 'help' to see what I can do."), None

    def _execute_action(self, action: str) -> Optional[str]:
        """Execute a validated intent through the session; returns a short
        status note or None. Never invents outcomes."""
        kind, label = INTENT_LABELS.get(action, (None, action))
        s = self.session
        if kind == "challenge":
            from .agent_session import Challenge
            if action == "goal_open_door_d1":
                ch = Challenge(focus_door="D1", seed=s.episode_index,
                               description="open door D1")
            elif action == "goal_open_door_d2":
                ch = Challenge(focus_door="D2", seed=s.episode_index,
                               description="open door D2")
            elif action == "goal_reach":
                ch = Challenge(seed=s.episode_index, description="reach the goal")
            elif action == "challenge_easier":
                ch = Challenge(difficulty="easy", seed=s.episode_index,
                               description="easy challenge")
            elif action == "challenge_harder":
                ch = Challenge(difficulty="hard", seed=s.episode_index,
                               description="hard challenge")
            else:
                ch = Challenge(seed=s.episode_index, description="new challenge")
            s.new_challenge(ch)
            return f"Goal accepted: {label}. Use Start/Step to execute."
        if kind == "control":
            if action == "control_start":
                s.start(); return "Started."
            if action == "control_pause":
                s.pause(); return "Paused."
            if action == "control_continue":
                s.continue_running(); return "Continuing."
            if action == "control_step":
                s.single_step(); return "One step requested."
            if action == "control_stop":
                s.stop(); return "Stopped."
            if action == "control_reset":
                s.reset_episode(); return "Episode reset (memory kept)."
            return None
        if kind == "persistence":
            if action == "persistence_save":
                info = s.save()
                return f"Saved. Checkpoint at {info['agent_state']}."
            if action == "persistence_restore":
                meta = s.restore()
                if meta is None:
                    return "No saved checkpoint found."
                return "Restored. Learned memory is intact."
            if action == "persistence_fresh":
                s.fresh()
                return "Fresh start. Academy learning cleared; core identity kept."
        return None
