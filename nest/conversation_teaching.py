"""ConversationTeaching behavior for the NEST conversation engine."""
from __future__ import annotations

# The shared module's explicit __all__ is the dependency contract for mixins.
from .conversation_shared import *  # noqa: F403,F405


class ConversationTeachingMixin:
    def _confirm_previous_answer(self, text: str, language: str,
                                 prompt: str, answer: str,
                                 fact_id: int | None = None,
                                 canonical_prompt: str | None = None,
                                 source_context: str | None = None) -> dict:
        try:
            prompts = []
            seen_prompts = set()
            for candidate in (canonical_prompt, prompt):
                if not isinstance(candidate, str) or not candidate.strip():
                    continue
                candidate = self.brain_lessons.canonical_prompt(candidate)
                normalized = BrainLessons._key(candidate)
                if normalized not in seen_prompts:
                    prompts.append(candidate.strip())
                    seen_prompts.add(normalized)
            if (isinstance(source_context, str)
                    and 2 <= len(source_context.strip()) <= 1200):
                source_context = source_context.strip()
                source_key = " ".join(source_context.split()).casefold()
                contextual_prompts = []
                for candidate in prompts[:2]:
                    scoped = BrainLessons.split_contextual_prompt(candidate)
                    if scoped is not None:
                        if " ".join(scoped[0].split()).casefold() == source_key:
                            contextual_prompts.append(candidate)
                        continue
                    contextual = BrainLessons.contextual_prompt(
                        source_context, candidate)
                    if len(contextual) <= BrainLessons.MAX_FIELD_CHARS:
                        contextual_prompts.append(contextual)
                if contextual_prompts:
                    prompts = contextual_prompts
                else:
                    raise ValueError(
                        "the confirmed answer could not fit its source-scoped prompt")
            elif prompts:
                scoped_prompts = [
                    (candidate, BrainLessons.split_contextual_prompt(candidate))
                    for candidate in prompts
                ]
                scoped_prompts = [(candidate, scope)
                                  for candidate, scope in scoped_prompts
                                  if scope is not None]
                if scoped_prompts:
                    source_key = " ".join(scoped_prompts[0][1][0].split()).casefold()
                    if all(" ".join(scope[0].split()).casefold() == source_key
                           for _, scope in scoped_prompts):
                        scoped_candidates = [candidate
                                             for candidate, _ in scoped_prompts]
                        for candidate in prompts:
                            if BrainLessons.split_contextual_prompt(candidate) is not None:
                                continue
                            contextual = BrainLessons.contextual_prompt(
                                scoped_prompts[0][1][0], candidate)
                            if len(contextual) <= BrainLessons.MAX_FIELD_CHARS:
                                scoped_candidates.append(contextual)
                        prompts = []
                        seen_scoped = set()
                        for candidate in scoped_candidates:
                            key = BrainLessons._key(candidate)
                            if key not in seen_scoped:
                                prompts.append(candidate)
                                seen_scoped.add(key)
                    else:
                        prompts = [candidate for candidate, _ in scoped_prompts]
            confirmed_alternative = None
            alias_lesson = None
            alias_status = None
            if len(prompts) == 2:
                first_scope = BrainLessons.split_contextual_prompt(prompts[0])
                second_scope = BrainLessons.split_contextual_prompt(prompts[1])
                same_scope = (
                    first_scope is None and second_scope is None
                    or first_scope is not None and second_scope is not None
                    and " ".join(first_scope[0].split()).casefold()
                    == " ".join(second_scope[0].split()).casefold()
                )
                if same_scope:
                    alias_status, alias_lesson = self.brain_lessons.add_alternative(
                        prompts[0], prompts[1])
                    if alias_status in ("added", "exists"):
                        confirmed_alternative = prompts[1]
                        prompts = prompts[:1]
                    elif alias_status == "conflict":
                        # Confirmation validates the asked wording, not a
                        # different lesson that only looked similar.
                        prompts = prompts[-1:]
                        alias_lesson = None
            confirmations = [self.brain_lessons.confirm(candidate, answer)
                             for candidate in prompts]
            focus_example = None
            if prompts:
                confirmation_count = 1
                for item in confirmations:
                    count = item.get("confirmation_count")
                    if type(count) is int and count > confirmation_count:
                        confirmation_count = count
                focus_example = (dict(alias_lesson)
                                 if isinstance(alias_lesson, dict) else {})
                focus_example.update(
                    prompt=prompts[-1],
                    answer=answer,
                    source="human-confirmed",
                    confirmation_count=confirmation_count,
                )
                if confirmed_alternative is not None:
                    alternatives = focus_example.get("alternatives", [])
                    if not isinstance(alternatives, list):
                        alternatives = []
                    if all(not isinstance(item, str)
                           or BrainLessons._key(item)
                           != BrainLessons._key(confirmed_alternative)
                           for item in alternatives):
                        alternatives = [*alternatives, confirmed_alternative]
                    focus_example["alternatives"] = alternatives
                    focus_example["focus_form"] = confirmed_alternative
            confirmed = {
                "changed": any(item.get("changed") for item in confirmations),
                "confirmation_recorded": any(
                    item.get("confirmation_recorded") for item in confirmations),
            }
            fact_confirmed = (self.session.lora_memory.confirm_fact(fact_id)
                              if isinstance(fact_id, int) else False)
            confirmation_note = (
                " Ayrıca ilgili notu senin onayladığın bilgi olarak işaretledim; "
                "bağımsız doğrulama saymıyorum."
                if language == "tr" else
                " I marked the related note as confirmed by you, not independently verified."
            ) if fact_confirmed else ""
            if not confirmed["changed"]:
                if confirmed.get("confirmation_recorded"):
                    update = None
                    update_error = None
                    if self.mode == "local":
                        try:
                            update = self._update_local_brain(focus=focus_example)
                        except Exception as exc:
                            update_error = str(exc)
                    if language == "tr":
                        reply = ("Onayını kaydettim; bu cevap ders hafızamda zaten vardı. "
                                 "Tekrar onaylanmış örnekler eğitimde daha fazla ağırlık alır.")
                        if update is not None:
                            reply += (f" Yerel ağırlıklarıma {update['steps']} güncelleme "
                                      "adımı uyguladım.")
                            if update.get("source_reader_steps", 0):
                                reply += (f" Kaynak okuyucuyu da {update['source_reader_steps']} "
                                          "adım eğittim.")
                        elif update_error is not None:
                            reply += f" Ağırlık güncellemesi tamamlanamadı: {update_error}"
                        elif self.mode == "local":
                            reply += " Bu yerel model çevrim içi ağırlık güncellemesi yapmıyor."
                    else:
                        reply = ("I recorded your confirmation; this answer was already in "
                                 "lesson memory. Reconfirmed examples receive more "
                                 "training weight.")
                        if update is not None:
                            reply += f" I updated local weights in {update['steps']} steps."
                            if update.get("source_reader_steps", 0):
                                reply += (f" I also trained the source reader for "
                                          f"{update['source_reader_steps']} steps.")
                        elif update_error is not None:
                            reply += f" The weight update did not finish: {update_error}"
                        elif self.mode == "local":
                            reply += " This local backend does not train weights online."
                else:
                    reply = ("Teşekkürler; bu soru-cevap zaten ders hafızamda."
                             if language == "tr" else
                             "Thanks; I already have this question and answer in lesson memory.")
                reply += confirmation_note
                self.session.lora_memory.clear_pending_confirmation()
                return self._memory_response(
                    text, reply, "answer_confirmation_known")

            update = None
            update_error = None
            if self.mode == "local":
                try:
                    update = self._update_local_brain(focus=focus_example)
                except Exception as exc:
                    update_error = str(exc)
            if language == "tr":
                reply = ("Onayını hemen önceki soruya bağlayıp cevabı kalıcı ders "
                         "hafızama kaydettim; bağımsız olarak doğrulanmış saymıyorum.")
                if update is not None:
                    reply += (f" Eski dersleri de tekrar ederek yerel ağırlıklarıma "
                              f"{update['steps']} güncelleme adımı uyguladım.")
                    if update.get("source_reader_steps", 0):
                        reply += (f" Kaynak okuyucuyu da {update['source_reader_steps']} "
                                  "adım eğittim.")
                elif update_error is not None:
                    reply += f" Ağırlık güncellemesi tamamlanamadı: {update_error}"
                elif self.mode == "local":
                    reply += " Bu yerel model çevrim içi ağırlık güncellemesi yapmıyor."
            else:
                reply = ("I linked your confirmation to the previous question and "
                         "saved the answer as a durable lesson; it is not "
                         "independently verified.")
                if update is not None:
                    reply += (f" I also updated local weights in {update['steps']} "
                              "steps while replaying earlier lessons.")
                    if update.get("source_reader_steps", 0):
                        reply += (f" I also trained the source reader for "
                                  f"{update['source_reader_steps']} steps.")
                elif update_error is not None:
                    reply += f" The weight update did not finish: {update_error}"
                elif self.mode == "local":
                    reply += " This local backend does not train weights online."
            reply += confirmation_note
            self.session.lora_memory.clear_pending_confirmation()
            return self._memory_response(
                text, reply, "answer_confirmed",
                mode="local" if update is not None else "memory")
        except Exception as exc:
            reply = (f"Onayını kaydederken ders güncellemesi tamamlanamadı: {exc}"
                     if language == "tr" else
                     f"I couldn't save that confirmation: {exc}")
            return self._memory_response(
                text, reply, "answer_confirmation_failed")

    def _teach_alternative(self, text: str, language: str,
                           original: str, alternative: str) -> dict:
        memory = self.session.lora_memory
        if (memory_command(alternative) is not None
                or memory.topic_memory_question(alternative) is not None
                or memory.name_question_language(alternative) is not None):
            reply = ("Bu ifade Lora’nın kendi belleğini veya adını sorguluyor."
                     if language == "tr" else
                     "This question already asks about Lora's memory or name.")
            return self._memory_response(text, reply, "brain_alternative_conflict")
        status, lesson = self.brain_lessons.add_alternative(original, alternative)
        if status != "added":
            replies = {
                "invalid": ("‘Aynı soru: eski ifade => yeni ifade’ biçimini kullan.",
                            "Use ‘Same question: original wording => new wording’."),
                "missing": ("İlk sorunun etkin bir dersini bulamadım. Kayıtlı soruyu yaz.",
                            "I couldn't find an active lesson. Use the saved question."),
                "conflict": ("Bu ifadeler farklı derslerle eşleşiyor. Bağlantı eklemedim.",
                             "These questions match different lessons. I left them separate."),
                "exists": ("Bu ifade zaten aynı derse bağlı.",
                           "This question already belongs to that lesson."),
                "limit": ("Bu derste dört alternatif soru kayıtlı.",
                          "This lesson already has four alternative questions."),
            }
            return self._memory_response(
                text, replies[status][language == "en"], "brain_alternative_" + status)

        en = language == "en"
        reply = ("I saved this as another way to ask the same question."
                 if en else "Bu ifadeyi aynı sorunun başka bir biçimi olarak kaydettim.")
        update = None
        try:
            focus = BrainLessons.question_forms(lesson)[-1]
            update = self._update_local_brain(focus=dict(lesson, focus_form=focus))
        except Exception as exc:
            reply += (f" Weight training did not finish: {exc}" if en else
                      f" Ağırlık güncellemesi tamamlanamadı: {exc}")
        if update is not None:
            steps = update["steps"]
            reply += (f" I applied {steps} local training steps." if en else
                      f" Yerel ağırlıklara {steps} eğitim adımı uyguladım.")
        return self._memory_response(text, reply, "brain_alternative_added",
                                     mode="local" if update is not None else "memory")

    def _update_local_brain(self, focus: dict | None = None):
        if self.mode != "local" or not hasattr(self.client, "learn_examples"):
            return None
        examples = self.brain_lessons.active_examples()
        if focus is not None:
            examples = [example for example in examples
                        if example["prompt"] != focus["prompt"]][-255:]
            examples.append(focus)
        notes = self.session.lora_memory.training_notes(limit=16)
        return self.client.learn_examples(examples, notes=notes)

    def _update_local_brain_after_correction(self):
        """Prefer rebuilding from the startup base after explicit correction."""
        if (self.mode != "local"
                or not hasattr(self.client, "learn_examples")):
            return None
        rebuild_error = None
        if hasattr(self.client, "rebuild_from_memory"):
            try:
                rebuilt = self._rebuild_local_brain_from_active_memory()
            except Exception as exc:
                rebuild_error = str(exc)
            else:
                if (isinstance(rebuilt, dict)
                        and rebuilt.get("rebuilt_from_base") is True):
                    return rebuilt
        update = self._update_local_brain()
        if isinstance(update, dict):
            update["correction_replayed_incrementally"] = True
            if rebuild_error:
                update["rebuild_error"] = rebuild_error
        return update

    def _update_local_note_brain(self):
        if self.mode != "local" or not hasattr(self.client, "learn_notes"):
            return None
        notes = self.session.lora_memory.training_notes()
        examples = (self.brain_lessons.active_examples(limit=16)
                    if self.brain_lessons is not None
                    and hasattr(self.brain_lessons, "active_examples") else [])
        return self.client.learn_notes(notes, examples=examples)

    def _rebuild_local_brain_from_active_memory(self):
        examples = (self.brain_lessons.active_examples()
                    if self.brain_lessons is not None
                    and hasattr(self.brain_lessons, "active_examples") else [])
        notes = self.session.lora_memory.training_notes()
        return self.client.rebuild_from_memory(examples, notes)

    def _purge_history_fact(self, fact_text: str) -> None:
        if not isinstance(fact_text, str):
            return
        normalized_fact = " ".join(fact_text.split()).casefold()
        if not normalized_fact:
            return
        for turn in self.history:
            for key, value in list(turn.items()):
                if (isinstance(value, str)
                        and normalized_fact in " ".join(value.split()).casefold()):
                    turn[key] = "[saved note removed at user's request]"
                    if key == "content":
                        turn.pop("relation_focus", None)

    def _previous_teachable_question(self) -> str | None:
        if self.history and self.history[-1].get("role") == "assistant":
            pending = self.history[-1].get("pending_correction_prompt")
            if isinstance(pending, str) and pending.strip():
                return pending
        saved_pending = self.session.lora_memory.pending_correction()
        if isinstance(saved_pending, dict):
            pending = saved_pending.get("prompt")
            if isinstance(pending, str) and pending.strip():
                return pending
        saved_confirmation = self.session.lora_memory.pending_confirmation()
        if isinstance(saved_confirmation, dict):
            pending = saved_confirmation.get("prompt")
            if isinstance(pending, str) and pending.strip():
                return pending
        for turn in reversed(self.history):
            if turn.get("role") != "user":
                continue
            candidate = turn.get("content", "").strip()
            return self._teachable_question_from_text(candidate)
        return None

    def _teachable_question_from_text(self, candidate: str) -> str | None:
        """Resolve one user turn to the question or taught pair it refers to."""
        if (not candidate or memory_command(candidate) is not None
                or BrainLessons.parse_same_question(candidate) is not None
                or self.session.lora_memory.topic_memory_question(candidate) is not None):
            return None
        parse_teaching = getattr(self.brain_lessons, "parse_teaching_text", None)
        parse_natural_pair = getattr(
            self.brain_lessons, "parse_natural_teaching_pair", None)
        parse_correction = getattr(self.brain_lessons, "parse_correction_text", None)
        taught_pair = (parse_teaching(candidate)
                       if parse_teaching is not None else None)
        if taught_pair is None and parse_natural_pair is not None:
            taught_pair = parse_natural_pair(candidate)
        if taught_pair is not None:
            prompt = taught_pair.get("prompt")
            return prompt if isinstance(prompt, str) and prompt.strip() else None
        if parse_correction is not None and parse_correction(candidate):
            return None
        if self.session.lora_memory.name_question_language(candidate):
            return None
        if BrainLessons.split_contextual_prompt(candidate) is not None:
            return candidate
        rule_question = parse_rule_query(candidate)
        if rule_question is not None and rule_question.assumption is not None:
            return None
        return (candidate if (self.session.lora_memory.is_knowledge_question(candidate)
                              or parse_location_query(candidate) is not None
                              or parse_quantity_query(candidate) is not None
                              or parse_saved_chain(candidate) is not None
                              or rule_question is not None)
                else None)

    def _parse_user_correction(self, text: str) -> str | None:
        parser = getattr(self.brain_lessons, "parse_correction_text", None)
        if not callable(parser):
            return None
        correction = parser(text)
        if correction is not None:
            normalized = text.lstrip().casefold()
            natural_prefix = normalized.startswith(("aslında", "actually"))
            active_lesson = self.session.lora_memory.active_teaching_session()
            if (natural_prefix
                    and self.session.lora_memory.pending_correction() is None
                    and self.session.lora_memory.pending_confirmation() is None
                    and self._previous_teachable_question() is None
                    and active_lesson is None):
                return None
            return correction

        pending = self.session.lora_memory.pending_correction()
        pending_confirmation = self.session.lora_memory.pending_confirmation()
        awaiting_teaching = (
            isinstance(pending, dict)
            or (self.history
                and self.history[-1].get("role") == "assistant"
                and isinstance(self.history[-1].get("pending_correction_prompt"), str)
                and bool(self.history[-1]["pending_correction_prompt"].strip()))
            or (isinstance(pending_confirmation, dict)
                and pending_confirmation.get("can_confirm") is False)
        )
        answer = text.strip()
        if not awaiting_teaching or not 2 <= len(answer) <= 4000:
            return None
        if (answer.endswith(("?", "？"))
                or self.session.lora_memory.is_knowledge_question(answer)
                or BrainLessons.parse_same_question(answer) is not None
                or self.session.lora_memory.topic_memory_question(answer)
                or self.session.lora_memory.parse_forget_request(answer)
                or self.session.lora_memory.name_question_language(answer)):
            return None
        if (self.brain_lessons.parse_confirmation_text(answer)
                or self.brain_lessons.parse_negative_feedback(answer)
                or self.brain_lessons.parse_teaching_text(answer)):
            return None
        if answer.casefold().strip(" .,!?:;") in {
                "ok", "okay", "tamam", "thanks", "thank you", "no thanks",
                "yes", "no", "correct", "wrong", "sure", "got it",
                "teşekkürler", "teşekkür ederim", "sağ ol", "gerek yok",
                "istemiyorum", "bilmiyorum", "emin değilim",
                "i don't know", "i do not know", "never mind"}:
            return None
        normalized = answer.casefold().lstrip()
        if normalized.startswith((
                "hello", "hi ", "hey ", "merhaba", "selam",
                "start ", "begin ", "run ", "başlat", "başla",
                "pause", "durdur", "continue", "devam", "stop ",
                "cancel ", "help", "yardım", "save ", "kaydet",
                "restore ", "yükle", "fresh start", "reset ")):
            return None
        if answer.casefold().strip(" .,!?:;") in {
                "start", "begin", "run", "pause", "continue", "devam",
                "stop", "cancel", "help", "yardım", "save", "kaydet",
                "restore", "yükle", "reset", "sıfırla"}:
            return None
        if normalized.startswith((
                "open door", "open the door", "kapıyı aç", "door d1",
                "door d2", "reach goal", "go to the goal", "hedefe ulaş",
                "new challenge", "yeni görev", "daha kolay", "daha zor",
                "end lesson", "dersi bitir")):
            return None
        return answer

    def _record_fallback_turn(self, text: str, result: dict) -> None:
        """Keep fallback turns available for explicit natural-language corrections."""
        reply = result.get("reply") or result.get("action_note")
        stored_reply = (self.history[-1].get("content")
                        if self.history else None)
        if (len(self.history) >= 2
                and self.history[-2].get("role") == "user"
                and self.history[-2].get("content") == text
                and self.history[-1].get("role") == "assistant"
                and reply is not None
                and (stored_reply == reply
                     or (isinstance(stored_reply, str)
                         and isinstance(reply, str)
                         and stored_reply and stored_reply in reply))):
            self.history[-1]["content"] = reply
            self.history[-1]["confirmable"] = result.get("intent") in {
                "fact_recalled", "lesson_recalled",
            }
            for key in ("confirmation_answer", "confirmation_prompt",
                        "confirmation_fact_id"):
                value = result.get(key)
                if value is not None:
                    self.history[-1][key] = value
            return
        if not (self.history and self.history[-1].get("role") == "user"
                and self.history[-1].get("content") == text):
            self._append_turn("user", text)
        if reply:
            self._append_turn(
                "assistant", reply,
                confirmable=result.get("intent") in {
                    "fact_recalled", "lesson_recalled",
                },
                confirmation_answer=result.get("confirmation_answer"),
                confirmation_prompt=result.get("confirmation_prompt"),
                confirmation_fact_id=result.get("confirmation_fact_id"))

    def _respond_to_identity_learning(self, text: str) -> dict | None:
        """Save an explicitly taught identity and update the local brain."""
        learned_identity = self.session.lora_memory.learn_from_text(text)
        if learned_identity is not None:
            name = learned_identity["name"]
            if learned_identity["language"] == "tr":
                reply = (f"Tamam, adım artık {name}. Bunu kalıcı hafızama kaydettim."
                         if learned_identity["changed"] else
                         f"Evet, adım {name}; bu bilgi zaten hafızamdaydı.")
            else:
                reply = (f"Okay, my name is {name}. I've saved that in my long-term memory."
                         if learned_identity["changed"] else
                         f"Yes, my name is {name}; I already had that in memory.")
            result_mode = "memory"
            if learned_identity["changed"] and self.brain_lessons is not None:
                question = ("Adın ne?" if learned_identity["language"] == "tr"
                            else "What is your name?")
                answer = (f"Benim adım {name}." if learned_identity["language"] == "tr"
                          else f"My name is {name}.")
                try:
                    self.brain_lessons.add(question, answer)
                    update = self._update_local_brain()
                    if update:
                        result_mode = "local"
                        reply += " Bunu yerel modelimin ağırlıklarına da öğrettim."
                    elif (self.mode == "local"
                          and not getattr(self.client,
                                          "supports_online_training", False)):
                        reply += (" Kayıtlı adı yerel modelime bağlamdan "
                                  "aktarabilirim; bu model sunucusu çevrim içi "
                                  "ağırlık güncellemesi yapmıyor.")
                    else:
                        reply += " Bu örneği yerel eğitimime de kaydettim."
                except Exception as exc:
                    reply += f" Eğitim örneği kaydedildi; ağırlık güncellemesi başarısız: {exc}"
            return self._memory_response(
                text, reply, "identity_learned", mode=result_mode)
        return None

    def _respond_to_forget_request(self, text: str) -> dict | None:
        """Forget a matched note or lesson and rebuild local weights when possible."""
        forget_request = self.session.lora_memory.parse_forget_request(text)
        if forget_request is not None:
            language = forget_request["language"]
            kind = forget_request.get("kind")
            fact_match = None
            lesson_match = None
            if kind in (None, "fact"):
                exact_notes = self.session.lora_memory.exact_fact_matches(forget_request["query"])
                if len(exact_notes) > 1:
                    reply = ("Bu metin birden fazla notta aynen geçiyor."
                             if language == "tr" else
                             "More than one note matches this quote exactly.")
                    return self._memory_response(text, reply, "fact_forget_needs_clarification")
                if exact_notes:
                    fact_match = exact_notes[0]
                else:
                    candidates = self.session.lora_memory.search_facts(
                        forget_request["query"], limit=3,
                        min_score=RELATED_FACT_CONTEXT_SCORE)
                    if candidates and candidates[0].get("direct_match") is True:
                        fact_match = candidates[0]
            if (kind in (None, "lesson") and self.brain_lessons is not None
                    and hasattr(self.brain_lessons, "search")
                    and hasattr(self.brain_lessons, "forget_prompt")):
                lesson_match = self.brain_lessons.search(
                    forget_request["query"],
                    min_score=RELATED_LESSON_CONTEXT_SCORE)
                if (lesson_match is not None
                        and lesson_match.get("direct_match") is not True):
                    lesson_match = None

            if fact_match is not None and lesson_match is not None:
                reply = ("Hem bir bilgi notu hem de soru-cevap dersi eşleşti. "
                         "Hangisini sileceğimi belirt: `Unut: not: ...` veya "
                         "`Unut: ders: ...`."
                         if language == "tr" else
                         "I found both a personal note and a taught Q/A lesson. "
                         "Specify `Forget: note: ...` or `Forget: lesson: ...`.")
                return self._memory_response(
                    text, reply, "fact_forget_needs_clarification")

            fact_group_texts = (
                self.session.lora_memory.fact_group_texts(fact_match["id"])
                if fact_match is not None
                and isinstance(fact_match.get("id"), int) else [])
            if (fact_match is not None
                    and isinstance(fact_match.get("id"), int)
                    and self.session.lora_memory.forget_fact(fact_match["id"])):
                forgotten_texts = fact_group_texts or [fact_match.get("text", "")]
                history_text = ("Kullanıcı bir notun unutulmasını istedi."
                                if language == "tr" else
                                "The user asked Lora to forget a note.")
                reply = ("İstediğin notu etkin JSONL belleğinden ve geçerli sohbet "
                         "bağlamından sildim. Eski yedeklerde veya daha önce eğitilmiş "
                         "ağırlıklarda iz kalmış olabilir."
                         if language == "tr" else
                         "I deleted that note from active JSONL memory and current "
                         "chat context. Older backups or previously trained weights "
                         "may still contain traces.")
            elif (lesson_match is not None
                    and isinstance(lesson_match.get("prompt"), str)
                    and isinstance(lesson_match.get("answer"), str)
                    and self.brain_lessons.forget_prompt(lesson_match["prompt"])):
                forgotten_texts = [lesson_match["prompt"], lesson_match["answer"]]
                history_text = ("Kullanıcı bir ders örneğinin unutulmasını istedi."
                                if language == "tr" else
                                "The user asked Lora to forget a taught lesson.")
                reply = ("Soru-cevap dersini ve aynı soruya ait eski düzeltmeleri "
                         "ders belleğinden sildim. Daha önce eğitilmiş ağırlıklarda "
                         "iz kalmış olabilir."
                         if language == "tr" else
                         "I deleted that Q/A lesson and earlier revisions for the "
                         "same question. Previously trained weights may retain traces.")
            else:
                reply = ("Tek bir not ya da dersle güvenle eşleştiremedim. İfadeyi "
                         "`Unut: ...` biçiminde daha belirgin yaz. Not ve ders "
                         "çakışıyorsa `Unut: not: ...` veya `Unut: ders: ...` kullan."
                         if language == "tr" else
                         "I couldn't match that to one note or lesson with confidence. "
                         "Quote it as `Forget: ...`; if both match, use `Forget: "
                         "note: ...` or `Forget: lesson: ...`.")
                return self._memory_response(
                    text, reply, "fact_forget_needs_clarification")

            if (self.mode == "local" and self.client is not None
                    and hasattr(self.client, "rebuild_from_memory")):
                try:
                    rebuild = self._rebuild_local_brain_from_active_memory()
                except Exception as exc:
                    rebuild = None
                    rebuild_error = str(exc)
                else:
                    rebuild_error = None
                if isinstance(rebuild, dict) and rebuild.get("rebuilt_from_base"):
                    reply += (" Kalan etkin derslerin sınırlı bir seçkisini "
                              "kullanarak yerel checkpoint’i yeniden kurdum."
                              if language == "tr" else
                              " I rebuilt the local checkpoint from its saved base "
                              "using a bounded selection of active lessons.")
                elif rebuild_error:
                    reply += (f" Yerel ağırlıkların yeniden kurulması tamamlanamadı: "
                              f"{rebuild_error}"
                              if language == "tr" else
                              f" I couldn't complete the local weight rebuild: "
                              f"{rebuild_error}")

            result = self._memory_response(
                text, reply, "fact_forgotten", history_text=history_text)
            for forgotten_text in forgotten_texts:
                self._purge_history_fact(forgotten_text)
            return result
        return None

    def _respond_to_lesson_end(self, text: str) -> dict | None:
        """Close a teaching session while keeping its saved notes."""
        ended_lesson = self.session.lora_memory.end_teaching_session_from_text(text)
        if ended_lesson is not None:
            if ended_lesson["ended"]:
                if ended_lesson["language"] == "en":
                    reply = (f"I closed the {ended_lesson['topic']} teaching session. "
                             "Its notes remain in memory.")
                else:
                    reply = (f"{ended_lesson['topic']} öğretim oturumunu kapattım. "
                             "Notları hafızamda duruyor.")
            else:
                reply = ("There is no active teaching session."
                         if ended_lesson["language"] == "en" else
                         "Şu anda açık bir öğretim oturumu yok.")
            return self._memory_response(text, reply, "teaching_session_ended")
        return None

    def _respond_to_lesson_start(self, text: str) -> dict | None:
        """Start or switch the active teaching topic."""
        started_lesson = self.session.lora_memory.start_teaching_session_from_text(text)
        if started_lesson is not None:
            topic = started_lesson["topic"]
            if not started_lesson["changed"]:
                reply = (f"The {topic} teaching session is already active."
                         if started_lesson["language"] == "en" else
                         f"{topic} öğretim oturumu zaten açık.")
            elif started_lesson["language"] == "en":
                prefix = (f"I switched from {started_lesson['previous_topic']} to {topic}. "
                          if started_lesson["previous_topic"] else "")
                if (self.mode == "local" and getattr(
                        self.client, "supports_online_training", False)):
                    learning_note = ("New notes also receive small text-prediction and "
                                     "answer-focused weight updates, which do not guarantee "
                                     "mastery. ")
                elif self.mode == "local":
                    learning_note = ("The local model can use saved notes as context, but "
                                     "this backend does not update weights online. ")
                else:
                    learning_note = ("If a trainable local brain is loaded later, the saved "
                                     "notes can be used for local updates. ")
                reply = (prefix + f"I started a teaching session about {topic}. I'll save your statements "
                         "as persistent, unverified notes. " + learning_note
                         + "In this session, 'Question? Answer.' or 'Teach: question => answer' "
                         "adds a supervised lesson. Say 'End lesson' when finished.")
            else:
                prefix = (f"{started_lesson['previous_topic']} oturumundan {topic} konusuna geçtim. "
                          if started_lesson["previous_topic"] else "")
                if (self.mode == "local" and getattr(
                        self.client, "supports_online_training", False)):
                    learning_note = ("Yeni notlar küçük metin tahmini ve cevaba odaklı ağırlık "
                                     "güncellemeleri alacak; bu, konuyu tamamen öğrendiğini "
                                     "garanti etmez. ")
                elif self.mode == "local":
                    learning_note = ("Yerel modelim notları bağlamdan kullanabilir; bu sunucu "
                                     "çevrim içi ağırlık eğitimi yapmıyor. ")
                else:
                    learning_note = ("Eğitilebilir yerel beyin daha sonra yüklenirse bu notlar "
                                     "yerel güncellemelerde kullanılabilir. ")
                reply = (prefix + f"{topic} konusunda öğretim oturumunu başlattım. Anlattıklarını "
                         "kalıcı ama doğrulanmamış notlar olarak saklayacağım. " + learning_note
                         + "Ders içindeki 'Soru? Cevap.' veya 'Öğret: soru => cevap' biçimi "
                         "denetimli ders örneği ekler. Bitirmek için 'Dersi bitir' de.")
            return self._memory_response(text, reply, "teaching_session_started")
        return None

    def _respond_to_brain_example(
            self, text: str, topic_question: dict | None,
            teaching_session: dict | None) -> dict | None:
        """Save a taught question/answer pair and train the local model."""
        brain_example = (self.brain_lessons.learn_from_text(text)
                         if self.brain_lessons is not None else None)
        if (brain_example is None and topic_question is None and teaching_session is not None
                and self.brain_lessons is not None):
            parse_natural_pair = getattr(
                self.brain_lessons, "parse_natural_teaching_pair", None)
            pair = parse_natural_pair(text) if parse_natural_pair else None
            if pair is not None:
                brain_example = self.brain_lessons.add(
                    pair["prompt"], pair["answer"])
        if brain_example is not None:
            lesson_language = (teaching_session.get("language", "tr")
                               if teaching_session else "tr")
            if not brain_example["changed"]:
                reply = ("That question and answer are already in my lesson examples."
                         if lesson_language == "en" else
                         "Bu soru ve cevabı eğitim örneklerimde zaten var.")
                return self._memory_response(text, reply, "brain_example_known")
            if self.mode == "local":
                try:
                    update = (self._update_local_brain_after_correction() if brain_example.get("superseded")
                              else self._update_local_brain())
                    if update is None:
                        reply = ("Örneği kalıcı ders hafızama kaydettim. Yerel "
                                 "model sunucum bu örneği bağlamdan kullanabilir, "
                                 "ancak çevrim içi ağırlık eğitimi desteklemiyor.")
                        return self._memory_response(
                            text, reply, "brain_taught", mode="local")
                    if lesson_language == "en":
                        reply = (f"I added the example and updated local weights with "
                                 f"{update['steps']} small steps. Older examples were replayed.")
                    else:
                        reply = (f"Örneği yerel eğitimime ekledim ve ağırlıklarımı "
                                 f"{update['steps']} küçük güncelleme adımıyla "
                                 "yeniledim. Eski örnekler de tekrar çalışıldı.")
                    if update.get("source_reader_steps", 0):
                        reply += (" I also updated my source reader." if lesson_language == "en"
                                  else " Kaynak okuyucumu da güncelledim.")
                    return self._memory_response(
                        text, reply, "brain_taught", mode="local")
                except Exception as exc:
                    reply = (("I saved the example, but the weight update did not finish: "
                              f"{exc}") if lesson_language == "en" else
                             "Örneği eğitim dosyama kaydettim; ağırlık güncellemesi "
                             f"şu an tamamlanamadı: {exc}")
                    return self._memory_response(text, reply, "brain_taught")
            reply = (("I saved the example in persistent lesson memory. A trained local brain "
                      "can use it for weight updates when loaded.")
                     if lesson_language == "en" else
                     "Örneği kalıcı yerel eğitim dosyama kaydettim. Eğitilmiş yerel "
                     "beyin yüklendiğinde bu örneklerle ağırlıklarını güncelleyebilirim.")
            return self._memory_response(text, reply, "brain_taught")
        return None

    def _respond_to_answer_feedback(
            self, text: str, confirmation_language, negative_language,
            pending_confirmation: dict | None) -> dict | None:
        """Apply confirmation or rejection to the answer currently in context."""
        if confirmation_language is not None:
            previous_question = None
            previous_answer = None
            fact_id = None
            canonical_prompt = None
            source_context = None
            if (len(self.history) >= 2
                    and self.history[-1].get("role") == "assistant"
                    and self.history[-1].get("confirmable") is True
                    and self.history[-2].get("role") == "user"):
                previous_turn = self.history[-1]
                previous_question = self._previous_teachable_question()
                previous_answer = (previous_turn.get("confirmation_answer")
                                   or previous_turn.get("content", "")).strip()
                fact_id = previous_turn.get("confirmation_fact_id")
                canonical_prompt = previous_turn.get("confirmation_prompt")
                source_context = previous_turn.get("confirmation_source_context")
            elif (isinstance(pending_confirmation, dict)
                  and pending_confirmation.get("can_confirm") is True):
                previous_question = pending_confirmation.get("prompt")
                previous_answer = pending_confirmation.get("answer")
                fact_id = pending_confirmation.get("fact_id")
                related = pending_confirmation.get("related_prompts", [])
                canonical_prompt = (related[0] if isinstance(related, list)
                                    and related else previous_question)
                source_context = pending_confirmation.get("source_context")
            if (isinstance(previous_question, str)
                    and isinstance(previous_answer, str)
                    and previous_question.strip() and previous_answer.strip()):
                if not isinstance(canonical_prompt, str) or not canonical_prompt.strip():
                    canonical_prompt = previous_question
                return self._confirm_previous_answer(
                    text, confirmation_language,
                    previous_question, previous_answer.strip(),
                    fact_id=fact_id,
                    canonical_prompt=canonical_prompt,
                    source_context=source_context)
            if isinstance(pending_confirmation, dict):
                self.session.lora_memory.clear_pending_confirmation()
                if pending_confirmation.get("can_confirm") is False:
                    reply = (
                        "Bu yanıtı güvenilir bulmadığımı belirtmiştim; onayını bilgi "
                        "dersi olarak kaydetmeyeceğim. Doğru cevabı ‘Aslında …’ diye "
                        "öğretebilirsin."
                        if confirmation_language == "tr" else
                        "I had marked that answer as uncertain, so I won't save your "
                        "confirmation as a lesson. Teach me the right answer with "
                        "‘Actually, …’.")
                    return self._memory_response(
                        text, reply, "answer_confirmation_uncertain")
            reply = ("Onayı bağlayabileceğim yakın bir sorum yok. Doğrulamamı "
                     "istediğin soruyu yeniden gönderip onayını hemen ardından yazabilirsin."
                     if confirmation_language == "tr" else
                     "I don't have a recent answer to attach this confirmation to. "
                     "Repeat the question and confirm right after my answer.")
            return self._memory_response(
                text, reply, "answer_confirmation_needs_question")

        if negative_language is not None:
            rejected = None
            retired = False
            dispute_saved = False
            previous_turn = None
            previous_question = None
            previous_answer = None
            if (len(self.history) >= 2
                    and self.history[-1].get("role") == "assistant"
                    and self.history[-1].get("confirmable") is True
                    and self.history[-2].get("role") == "user"):
                previous_turn = self.history[-1]
                previous_question = self._previous_teachable_question()
                previous_answer = (previous_turn.get("confirmation_answer")
                                   or previous_turn.get("content", "")).strip()
            elif isinstance(pending_confirmation, dict):
                related = pending_confirmation.get("related_prompts", [])
                canonical_prompt = (related[0] if isinstance(related, list)
                                    and related else None)
                previous_question = pending_confirmation.get("prompt")
                previous_answer = pending_confirmation.get("answer")
                previous_turn = {
                    "confirmable": pending_confirmation.get("can_confirm") is True,
                    "confirmation_answer": previous_answer,
                    "confirmation_prompt": canonical_prompt,
                    "confirmation_fact_id": pending_confirmation.get("fact_id"),
                    "confirmation_source_context": pending_confirmation.get("source_context"),
                    "confirmation_is_fact": pending_confirmation.get("is_fact") is True,
                }
            if previous_turn is not None:
                if (isinstance(previous_question, str)
                        and isinstance(previous_answer, str)
                        and previous_question.strip() and previous_answer.strip()):
                    previous_answer = previous_answer.strip()
                    source_question = (previous_turn.get("confirmation_prompt")
                                       or previous_question)
                    source_context = previous_turn.get("confirmation_source_context")
                    if (isinstance(source_context, str)
                            and 2 <= len(source_context.strip()) <= 1200):
                        contextual = BrainLessons.contextual_prompt(
                            source_context.strip(), previous_question)
                        if len(contextual) <= BrainLessons.MAX_FIELD_CHARS:
                            source_question = contextual
                    fact_id = previous_turn.get("confirmation_fact_id")
                    try:
                        correction_pending_saved = self.session.lora_memory.set_pending_correction(
                            previous_question, previous_answer,
                            is_fact=fact_id is not None,
                            related_prompts=([source_question]
                                             if source_question != previous_question
                                             else None))
                        if correction_pending_saved:
                            self.session.lora_memory.clear_pending_confirmation()
                        if self.brain_lessons is not None:
                            disputed_prompts = [source_question]
                            if source_question != previous_question:
                                disputed_prompts.append(previous_question)
                            for disputed_prompt in disputed_prompts:
                                rejected = self.brain_lessons.mark_disputed(
                                    disputed_prompt, previous_answer)
                                retired = bool(rejected) or retired
                            dispute_saved = (
                                all(isinstance(prompt, str)
                                    and 2 <= len(prompt.strip()) <= 4000
                                    for prompt in disputed_prompts)
                                and 2 <= len(previous_answer) <= 4000)
                        if fact_id is not None:
                            retired = (self.session.lora_memory.mark_fact_disputed(fact_id)
                                       or retired)
                    except Exception as exc:
                        rejected = f"{exc}"
                    if (self.history
                            and previous_turn is self.history[-1]):
                        previous_turn["confirmable"] = False
                    if negative_language == "tr":
                        reply = ("Yanıtı yanlış olarak işaretledim ve kayıtlıysa etkin "
                                 "hafızadan çıkardım. " if retired else
                                 "Etkin hafızada çıkaracağım bir kayıt yoktu; bu yanıtı "
                                 "reddedilmiş olarak kalıcı hafızama kaydettim. "
                                 if dispute_saved else
                                 "Yanıtı yanlış kabul ettim, ancak reddi kalıcı belleğe "
                                 "kaydedemedim. ")
                        reply += ("Doğru cevabı 'Doğrusu: ...' biçiminde ya da normal "
                                  "bir cümleyle yaz; önceki soruya bağlayayım.")
                    else:
                        reply = ("I marked the answer as wrong and removed any matching "
                                 "saved record from active recall. " if retired else
                                 "There was no saved lesson to retire; I stored this answer "
                                 "as rejected in durable memory. " if dispute_saved else
                                 "I treated that answer as wrong, but could not persist the "
                                 "rejection. ")
                        reply += ("Send the correction as 'The correct answer is: ...' "
                                  "or state it normally, and I'll attach it to the question.")
                    if isinstance(rejected, str):
                        reply += (f" Kaydedilmiş bilgiyi güncellerken sorun çıktı: {rejected}"
                                  if negative_language == "tr" else
                                  f" I couldn't update the saved memory: {rejected}")
                    return self._memory_response(
                        text, reply, "answer_rejected",
                        pending_correction_prompt=previous_question,
                        pending_correction_is_fact=(
                            previous_turn.get("confirmation_fact_id") is not None),
                        pending_rejected_answer=previous_answer)

            reply = ("Yakın konuşmada yanlış olarak işaretleyebileceğim bir yanıt yok. "
                     "Düzeltmek istediğin soruyu ve cevabı birlikte yazabilirsin."
                     if negative_language == "tr" else
                     "I don't have a recent answer to mark as wrong. You can send the "
                     "question and its correction together.")
            return self._memory_response(text, reply, "answer_rejection_needs_question")
        return None
