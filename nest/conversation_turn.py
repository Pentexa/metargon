"""ConversationTurn behavior for the NEST conversation engine."""
from __future__ import annotations

# The shared module's explicit __all__ is the dependency contract for mixins.
from .conversation_shared import *  # noqa: F403,F405
from .clarification import clarification_question
from .command_interpreter import explicit_academy_command
from .local_brain_client import LocalBrainClient


class ConversationTurnMixin:
    def respond(self, text: str) -> dict:
        """Dispatch one turn through the ordered response handlers."""
        memory = self.session.lora_memory
        pending_relation = memory.pending_relation_question()
        if pending_relation is not None and declines_relation_answer(text):
            tr = pending_relation["language"] == "tr"
            reply = ("Bu bilgiyi açık bıraktım." if tr else "I left that fact open.")
            return self._memory_response(text, reply, "relation_value_deferred")
        pending_rule = memory.pending_rule_question()
        if pending_rule is not None:
            followup = parse_rule_query(pending_rule["question"])
            if followup is not None:
                statement = condition_note_from_answer(text, followup, memory.pending_condition(pending_rule))
                if statement is not None:
                    return self._learn_rule_condition(text, pending_rule, statement, followup.language)
            response = text.strip().rstrip(".!").strip().casefold().replace("’", "'")
            if followup is not None and response in {
                    "bilmiyorum", "emin değilim", "i don't know", "i'm not sure", "not sure"}:
                return self._defer_rule_condition(text, pending_rule, followup.language)
            memory.clear_pending_rule_question()

        command = memory_command(text)
        if command is None and (self.dialogue is not None
                                or (self.mode == "local" and isinstance(self.client, LocalBrainClient))):
            command = explicit_academy_command(text)
        if command is not None:
            self.session.lora_memory.clear_pending_correction()
            self.session.lora_memory.clear_pending_confirmation()
            if self.mode == "llm" and command.intent != "persistence_save":
                return self._respond_with_model_or_fallback(text, [], [])
            result = self._run_command(command)
            self._record_fallback_turn(text, result)
            return result

        contextual = BrainLessons.split_contextual_prompt(text)
        if self.brain_lessons is not None and contextual is not None:
            return self._answer_contextual_question(text, *contextual)

        followup = parse_relation_followup(text)
        if followup is not None and hasattr(self.brain_lessons, "answer_saved_chain"):
            response = self._answer_relation_followup(text, followup)
            if response is not None:
                return response

        topic_question = self.session.lora_memory.topic_memory_question(text)
        chain_query = parse_saved_chain(text)
        location_query = parse_location_query(text)
        rule_query = parse_rule_query(text) if location_query is None else None
        quantity_query = parse_quantity_query(text) if location_query is None and rule_query is None else None
        if rule_query is not None and rule_query.assumption is not None:
            memory.clear_pending_correction()
            memory.clear_pending_confirmation()
            result = memory.answer_rule(rule_query) or RuleResult("unknown")
            return self._memory_response(text, self._reply_rule(rule_query, result), "rule_hypothetical")
        reasoning_question = any(query is not None for query in (
            chain_query, location_query, rule_query, quantity_query))
        pending_correction = self.session.lora_memory.pending_correction()
        pending_confirmation = self.session.lora_memory.pending_confirmation()
        confirmation_language = (
            self.brain_lessons.parse_confirmation_text(text)
            if (self.brain_lessons is not None
                and hasattr(self.brain_lessons, "parse_confirmation_text"))
            else None)
        negative_language = (
            self.brain_lessons.parse_negative_feedback(text)
            if (self.brain_lessons is not None
                and hasattr(self.brain_lessons, "parse_negative_feedback"))
            else None)
        is_correction = (self._parse_user_correction(text)
                         if topic_question is None and not reasoning_question else None)
        if pending_correction is not None and is_correction is None:
            self.session.lora_memory.clear_pending_correction()
        if (pending_confirmation is not None
                and is_correction is None
                and confirmation_language is None
                and negative_language is None):
            self.session.lora_memory.clear_pending_confirmation()

        alternative = BrainLessons.parse_same_question(text)
        if alternative is not None and self.brain_lessons is not None:
            language, original, form = alternative
            if original is None:
                related = ((pending_confirmation or {}).get("related_prompts") or [])
                previous = self.history[-1] if self.history else {}
                original = (related[0] if related else
                            previous.get("confirmation_prompt", ""))
                if not original:
                    reply = ("Önce kayıtlı bir dersin sorusunu sor."
                             if language == "tr" else "Ask a saved lesson question first.")
                    return self._memory_response(text, reply, "brain_alternative_missing")
            return self._teach_alternative(text, language, original, form)

        # Explicitly taught identity facts are written to disk immediately,
        # even when the optional language model is enabled.
        identity_response = self._respond_to_identity_learning(text)
        if identity_response is not None:
            return identity_response

        forget_response = self._respond_to_forget_request(text)
        if forget_response is not None:
            return forget_response

        name_response = self._respond_to_name_question(text)
        if name_response is not None:
            return name_response

        feedback_response = self._respond_to_answer_feedback(
            text, confirmation_language, negative_language, pending_confirmation)
        if feedback_response is not None:
            return feedback_response

        lesson_end_response = self._respond_to_lesson_end(text)
        if lesson_end_response is not None:
            return lesson_end_response

        lesson_start_response = self._respond_to_lesson_start(text)
        if lesson_start_response is not None:
            return lesson_start_response

        teaching_session = self.session.lora_memory.active_teaching_session()
        looks_like_code = bool(
            self.brain_lessons is not None
            and getattr(self.brain_lessons, "looks_like_code", lambda _: False)(text))
        brain_example_response = self._respond_to_brain_example(
            text, topic_question, teaching_session)
        if brain_example_response is not None:
            return brain_example_response

        correction = is_correction
        learned_fact = None
        previous_question = self._previous_teachable_question() if correction is not None else None
        contextual_question = (previous_question is not None
                               and BrainLessons.split_contextual_prompt(previous_question) is not None)
        correction_prefix = text.partition(":")[0].strip().casefold()
        explicit_fact_correction = correction_prefix in {"düzeltme", "correction"}
        parse_update = getattr(self.brain_lessons, "parse_relation_update", None)
        if parse_update is not None and topic_question is None and not looks_like_code:
            if correction is None:
                update = parse_update(text)
            elif not contextual_question and (previous_question is None or explicit_fact_correction
                                               or parse_saved_chain(previous_question) is not None):
                language = "tr" if self._is_turkish_text(text) else "en"
                update = parse_update(correction, language=language)
            else:
                update = None
            if update is not None:
                learned_fact = memory.revise_relation(update)
                memory.clear_pending_correction()
                memory.clear_pending_confirmation()
        if correction is not None and learned_fact is None:
            # In an open lesson, preserve an explicit correction as durable
            # topic memory as well as a question-specific answer when present.
            correction_note = {"text": correction}
            revises_structure = (
                not contextual_question
                and (read_location_note(correction_note) is not None
                     or read_rule_note(correction_note) is not None
                     or read_quantity_note(correction_note) is not None)
                and (explicit_fact_correction
                     or (previous_question is not None
                         and (parse_location_query(previous_question) is not None
                              or parse_rule_query(previous_question) is not None
                              or parse_quantity_query(previous_question) is not None))))
            if revises_structure:
                previous_question = None
            previous_turn = (self.history[-1] if self.history
                             and self.history[-1].get("role") == "assistant"
                             else {})
            saved_pending = self.session.lora_memory.pending_correction()
            pending_confirmation = self.session.lora_memory.pending_confirmation()
            previous_fact_id = previous_turn.get("confirmation_fact_id")
            if (type(previous_fact_id) is not int
                    and isinstance(pending_confirmation, dict)):
                previous_fact_id = pending_confirmation.get("fact_id")
            previous_rejected_answer = previous_turn.get(
                "pending_rejected_answer")
            if (not isinstance(previous_rejected_answer, str)
                    and isinstance(saved_pending, dict)):
                previous_rejected_answer = saved_pending.get("rejected_answer")
            if (not isinstance(previous_rejected_answer, str)
                    and isinstance(pending_confirmation, dict)):
                previous_rejected_answer = pending_confirmation.get("answer")
            if (not isinstance(previous_rejected_answer, str)
                    and previous_turn.get("confirmable") is True):
                previous_rejected_answer = (
                    previous_turn.get("confirmation_answer")
                    or previous_turn.get("content", ""))
            previous_rejected_answer = (
                previous_rejected_answer.strip()[:4000]
                if previous_question and isinstance(previous_rejected_answer, str)
                else "")
            if len(previous_rejected_answer) < 2:
                previous_rejected_answer = ""
            previous_answer_was_fact = bool(
                self.history
                and self.history[-1].get("role") == "assistant"
                and (self.history[-1].get("pending_correction_is_fact")
                     or self.history[-1].get("confirmation_fact_id") is not None)
                or (isinstance(saved_pending, dict)
                    and saved_pending.get("is_fact") is True)
                or (isinstance(pending_confirmation, dict)
                    and pending_confirmation.get("is_fact") is True))
            if (not contextual_question and (teaching_session is not None
                                              or previous_question is None or previous_answer_was_fact)):
                correction_fact_text = (
                    ("Düzeltme: " if self._is_turkish_text(text)
                     else "Correction: ") + correction)
                learned_fact = self.session.lora_memory.learn_fact_from_text(
                    correction_fact_text,
                    rejected_texts=([previous_rejected_answer]
                                    if previous_rejected_answer else None),
                    rejected_fact_id=(previous_fact_id
                                      if previous_answer_was_fact and not revises_structure
                                      else None))
            if previous_question is None:
                if learned_fact is None:
                    reply = ("Yakın konuşmada düzeltmeyi bağlayacağım bir soru "
                             "bulamadım. Soru-cevap düzeltmesi için soruyu yeniden "
                             "gönderip düzeltmeyi hemen ardından yaz; tek başına "
                             "bilgi düzeltmesi için 'Düzeltme: ...' biçimini kullan.")
                    return self._memory_response(
                        text, reply, "brain_correction_needs_question")
                self.session.lora_memory.clear_pending_correction()
                self.session.lora_memory.clear_pending_confirmation()
                # A standalone fact correction continues through the durable
                # fact path below instead of being attached to an older query.
            else:
                updated = self.brain_lessons.add(
                    previous_question, correction, correction=True,
                    rejected_answers=([previous_rejected_answer]
                                      if previous_rejected_answer else None))
                lesson_changed = updated["changed"]
                related_source = (saved_pending
                                  if isinstance(saved_pending, dict)
                                  else pending_confirmation)
                related_prompts = (related_source.get("related_prompts", [])
                                   if isinstance(related_source, dict) else [])
                if (saved_pending is None
                        and isinstance(pending_confirmation, dict)):
                    source_context = pending_confirmation.get("source_context")
                    if (isinstance(source_context, str)
                            and 2 <= len(source_context.strip()) <= 1200):
                        contextual = BrainLessons.contextual_prompt(
                            source_context.strip(), previous_question)
                        if (len(contextual) <= BrainLessons.MAX_FIELD_CHARS
                                and (not isinstance(related_prompts, list)
                                     or all(BrainLessons._key(contextual)
                                            != BrainLessons._key(saved)
                                            for saved in related_prompts
                                            if isinstance(saved, str)))):
                            existing = (related_prompts[:1]
                                        if isinstance(related_prompts, list) else [])
                            related_prompts = [*existing, contextual]
                if isinstance(related_prompts, list):
                    for related_prompt in related_prompts[:2]:
                        if (not isinstance(related_prompt, str)
                                or BrainLessons._key(related_prompt)
                                == BrainLessons._key(previous_question)):
                            continue
                        related_update = self.brain_lessons.add(
                            related_prompt, correction, correction=True,
                            rejected_answers=([previous_rejected_answer]
                                              if previous_rejected_answer else None))
                        lesson_changed = lesson_changed or related_update["changed"]
                if not lesson_changed and learned_fact is None:
                    self.session.lora_memory.clear_pending_correction()
                    self.session.lora_memory.clear_pending_confirmation()
                    reply = "Bu soru için aynı cevabı zaten kaydetmiştim."
                    return self._memory_response(
                        text, reply, "brain_correction_known")
                if lesson_changed:
                    self.session.lora_memory.clear_pending_correction()
                    self.session.lora_memory.clear_pending_confirmation()
                    if self.mode == "local":
                        try:
                            update = self._update_local_brain_after_correction()
                            if update is None:
                                reply = (f"Düzeltmeni '{previous_question}' sorusuna "
                                         "bağlayıp kalıcı ders hafızama kaydettim. "
                                         "Yerel model sunucum bunu bağlamdan kullanabilir, "
                                         "ancak çevrim içi ağırlık eğitimi desteklemiyor.")
                            else:
                                reply = (f"Düzeltmeni '{previous_question}' sorusuna "
                                         f"bağladım; eski dersin yerini aldı ve "
                                         f"ağırlıklarıma {update['steps']} küçük "
                                         "adımla işlendi.")
                                if update.get("correction_replayed_incrementally"):
                                    reply += (" Düzeltme artımlı işlendi; eski cevabın "
                                              "ağırlıklarda iz bırakmış olma ihtimali var.")
                            result_mode = "local"
                        except Exception as exc:
                            reply = (f"Düzeltmeyi '{previous_question}' sorusuna "
                                     f"bağlayıp kalıcı derslerime kaydettim; "
                                     f"ağırlık güncellemesi tamamlanamadı: {exc}")
                            result_mode = "memory"
                    else:
                        reply = (f"Düzeltmeni '{previous_question}' sorusuna "
                                 "bağladım ve eski dersin yerine kaydettim.")
                        result_mode = "memory"
                    if learned_fact is not None:
                        topic = learned_fact.get("topic") or "bu ders"
                        reply += (f" Ayrıca düzeltmeyi {topic} başlığı altında "
                                  "kalıcı, doğrulanmamış not olarak sakladım.")
                    return self._memory_response(
                        text, reply, "brain_corrected", mode=result_mode)
                self.session.lora_memory.clear_pending_correction()
                self.session.lora_memory.clear_pending_confirmation()
                # The Q/A answer already matches; a newly changed topic fact,
                # if any, still needs its own persistence and update below.

        if (learned_fact is None and pending_relation is not None
                and topic_question is None and not reasoning_question
                and not looks_like_code and hasattr(self.brain_lessons, "answer_saved_chain")):
            value = relation_answer_value(text, pending_relation)
            plain_value = relation_answer_value(text)
            is_contextual_value = value is not None and value != plain_value
            if value is not None and (":" in text or "：" in text
                                      or interpret(text).intent == "unsupported"
                                      or is_contextual_value):
                return self._learn_relation_value(text, pending_relation, value)

        if learned_fact is None and topic_question is None:
            learned_fact = self.session.lora_memory.learn_fact_from_text(text)
        if learned_fact is None and topic_question is None and teaching_session is None:
            learned_fact = (
                self.session.lora_memory.learn_personal_preference_from_text(text))
        if learned_fact is not None:
            note_update = None
            note_update_error = None
            note_update_unavailable = False
            if (learned_fact["changed"] and self.mode == "local"
                    and not learned_fact.get("user_preference")):
                try:
                    note_update = (self._update_local_brain_after_correction()
                                   if learned_fact.get("relation_revision")
                                   else self._update_local_note_brain())
                    if note_update is None and learned_fact.get("relation_revision"):
                        note_update = self._update_local_note_brain()
                    if note_update is None:
                        note_update_unavailable = True
                except Exception as exc:
                    note_update_error = str(exc)
            if not learned_fact["changed"]:
                reply = ("Bu bilgiyi zaten hafızamda tutuyorum."
                         if learned_fact["language"] == "tr" else
                         "I already have this in memory.")
            elif learned_fact.get("relation_revision"):
                reply = ("Bu ilişkiyi güncelledim. " if learned_fact["language"] == "tr" else
                         "I updated this relation. ")
                reply += learned_fact["text"].rstrip(".") + "."
            elif learned_fact["correction"]:
                count = learned_fact["superseded_count"]
                if learned_fact["language"] == "tr":
                    reply = (f"Düzeltmeyi kaydettim; aynı konudaki {count} eski notu "
                             "artık kullanmayacağım."
                             if count else
                             "Düzeltme notunu kaydettim. Önceki notla güvenli bir eşleşme bulamadım.")
                else:
                    reply = (f"I saved the correction and retired {count} older note(s) on that topic."
                             if count else
                             "I saved the correction, but couldn't safely match it to an older note.")
            elif learned_fact["language"] == "tr":
                reply = ("Bunu senden öğrendiğim bilgi olarak kalıcı hafızama kaydettim. "
                         "Henüz bağımsız olarak doğrulanmış saymıyorum.")
            else:
                reply = ("I've saved this as something you taught me. "
                         "I haven't independently verified it.")
            if note_update is not None:
                if learned_fact["language"] == "tr":
                    reply += (f" Yerel ağırlıklarıma {note_update['steps']} küçük "
                              "metin ve cevap öğrenme adımı da uyguladım.")
                else:
                    reply += (f" I also applied {note_update['steps']} small "
                              "text and answer updates to local weights.")
            elif note_update_error is not None:
                if learned_fact["language"] == "tr":
                    reply += f" Not kaydedildi; ağırlık güncellemesi tamamlanamadı: {note_update_error}"
                else:
                    reply += f" The note was saved, but the weight update did not finish: {note_update_error}"
            elif note_update_unavailable:
                if learned_fact["language"] == "tr":
                    reply += (" Yerel modelim bu notu hafıza bağlamından kullanabilir; "
                              "çalışan model sunucusu çevrim içi ağırlık eğitimi desteklemiyor.")
                else:
                    reply += (" The local model can use this note from memory context; "
                              "its server does not support online weight training.")
            compact_reply = None
            if learned_fact["correction"] and learned_fact["language"] == "tr":
                changed_existing = (learned_fact.get("relation_revision")
                                    or learned_fact["superseded_count"] > 0)
                compact_reply = "Düzelttim." if changed_existing else "Not ettim."
            return self._memory_response(
                text, reply, "fact_learned",
                mode="local" if self.mode == "local" else "memory", compact_reply=compact_reply)

        if (topic_question is None and not reasoning_question and teaching_session is not None
                and (not self.session.lora_memory.is_knowledge_question(text)
                     or "\n" in text or "```" in text or looks_like_code)):
            learned_note = self.session.lora_memory.learn_teaching_content(text)
            if learned_note is not None:
                if learned_note.get("too_long") is True:
                    limit = learned_note.get("max_chars", 20_000)
                    reply = (
                        f"Bu öğretim mesajı {limit:,} karakter sınırını aşıyor. "
                        "Hiçbir parçasını kaydetmedim; lütfen birkaç mesaja böl."
                        if learned_note["language"] == "tr" else
                        f"This teaching message exceeds the {limit:,}-character limit. "
                        "I did not save any part of it; please split it into messages.")
                    return self._memory_response(
                        text, reply, "lesson_content_too_long")
                chunk_note = ""
                if learned_note.get("changed") and learned_note.get("chunk_count", 1) > 1:
                    stored_chunks = learned_note.get("stored_chunks", 0)
                    chunk_note = (
                        f" Bu mesajı {stored_chunks} bağlantılı ve ayrı aranabilir "
                        "parça halinde sakladım."
                        if learned_note["language"] == "tr" else
                        f" I saved it as {stored_chunks} linked, searchable parts.")
                if not learned_note["changed"]:
                    reply = ("I already have that note in this lesson."
                             if learned_note["language"] == "en" else
                             "Bu not bu ders için zaten hafızamda.")
                elif self.mode == "local":
                    try:
                        update = self._update_local_note_brain()
                        if update is None:
                            if learned_note["language"] == "en":
                                reply = (f"I saved that under {learned_note['topic']} as an "
                                         "unverified note. The local model can use it as "
                                         "context, but this server does not train weights online.")
                            else:
                                reply = (f"Bunu {learned_note['topic']} başlığı altında "
                                         "doğrulanmamış not olarak kalıcı hafızama kaydettim. "
                                         "Yerel modelim bunu bağlamdan kullanabilir ama çalışan "
                                         "sunucu ağırlıkları çevrim içi eğitmiyor.")
                            reply += chunk_note
                            return self._memory_response(
                                text, reply, "lesson_content_learned", mode="local")
                        if learned_note["language"] == "en":
                            reply = (f"I saved that under {learned_note['topic']} as an "
                                     f"unverified note and updated local weights with "
                                     f"{update['steps']} small text and answer steps.")
                        else:
                            reply = (f"Bunu {learned_note['topic']} başlığı altında "
                                     f"doğrulanmamış not olarak kaydettim; yerel ağırlıklarımı "
                                     f"{update['steps']} küçük metin ve cevap öğrenme adımıyla "
                                     "güncelledim.")
                        reply += chunk_note
                        return self._memory_response(
                            text, reply, "lesson_content_learned", mode="local")
                    except Exception as exc:
                        if learned_note["language"] == "en":
                            reply = (f"I saved that under {learned_note['topic']} as a "
                                     "persistent, unverified note, but the weight update "
                                     f"did not finish: {exc}")
                        else:
                            reply = (f"Bunu {learned_note['topic']} başlığı altında kalıcı ve "
                                     f"doğrulanmamış not olarak kaydettim; ağırlık güncellemesi "
                                     f"tamamlanamadı: {exc}")
                elif learned_note["language"] == "en":
                    reply = (f"I saved that under {learned_note['topic']} as a note from you. "
                             "I have not independently verified it.")
                else:
                    reply = (f"Bunu {learned_note['topic']} başlığı altında senden gelen "
                             "ve henüz doğrulanmamış bir not olarak kaydettim.")
                reply += chunk_note
                return self._memory_response(
                    text, reply, "lesson_content_learned")

        topic_response = self._respond_to_topic_memory_question(
            text, topic_question, teaching_session)
        if topic_response is not None:
            return topic_response

        return self._respond_from_saved_memory(
            text, chain_query, location_query, rule_query, quantity_query,
            reasoning_question, followup)

    def _respond_to_missing_summary_source(self, text: str) -> dict | None:
        ask_for_source = getattr(self.client, "ask_for_summary_source", None)
        if not callable(ask_for_source):
            return None
        question = ask_for_source(text, self.history)
        if question is None:
            return None
        return self._memory_response(text, question, "clarification_needed", mode="local")

    def _respond_with_model_or_fallback(self, text: str,
                                        retrieved_personal_facts: list[dict],
                                        related_taught_examples: list[dict]) -> dict:
        if self.dialogue is not None:
            evidence = {}
            if retrieved_personal_facts:
                evidence["relevant_notes"] = [
                    _bounded_context_text(row.get("text"), 400)
                    for row in retrieved_personal_facts[:2]
                ]
            if related_taught_examples:
                evidence["related_lessons"] = [
                    {"question": _bounded_context_text(row.get("prompt"), 140),
                     "answer": _bounded_context_text(row.get("answer"), 260)}
                    for row in related_taught_examples[:2]
                ]
            self._append_turn("user", text)
            self._append_turn("assistant", "")
            return {"reply": None, "mode": "local", "grounded": bool(evidence),
                    "snapshot": self.session.snapshot(), "_dialogue_evidence": evidence}
        if self.mode in ("llm", "local"):
            try:
                if self.mode == "local" and not retrieved_personal_facts and not related_taught_examples:
                    answer_instruction = getattr(self.client, "answer_instruction", None)
                    instruction = answer_instruction(text) if callable(answer_instruction) else None
                    if instruction is not None:
                        answer, intent = instruction
                        return self._memory_response(text, answer, intent, mode="local")
                    source_request = self._respond_to_missing_summary_source(text)
                    if source_request is not None:
                        return source_request
                    question = clarification_question(text, self.history)
                    if question is not None:
                        return self._memory_response(text, question, "clarification_needed", mode="local")
                reply, action = self._respond_llm(
                    text, retrieved_personal_facts=retrieved_personal_facts,
                    retrieved_taught_examples=related_taught_examples)
                note = self._execute_action(action) if action else None
                snapshot = self.session.snapshot()
                return {"reply": reply, "action": action, "intent": action,
                        "mode": self.mode,
                        "grounded": getattr(self.client, "grounded", True),
                        "action_note": note,
                        "snapshot": snapshot}
            except Exception as exc:
                # provider failure: honest degradation, never fake success
                fallback = self._respond_fallback(text)
                failure = (f"(Yerel model kullanılamıyor: {exc})"
                           if self.mode == "local" else
                           f"(language model unavailable: {exc})")
                fallback_reply = (fallback.get("reply")
                                  or fallback.get("action_note")
                                  or "İstek için çevrimdışı yanıt üretilemedi.")
                result = {"reply": failure + "\n" + fallback_reply,
                          "action": fallback["action"],
                          "intent": fallback["intent"],
                          "mode": "command", "grounded": True,
                          "action_note": fallback.get("action_note"),
                          "confirmation_answer": fallback.get("confirmation_answer"),
                          "confirmation_prompt": fallback.get("confirmation_prompt"),
                          "confirmation_fact_id": fallback.get("confirmation_fact_id"),
                          "snapshot": self.session.snapshot()}
                self._record_fallback_turn(text, result)
                return result
        fallback = self._respond_fallback(text)
        self._record_fallback_turn(text, fallback)
        return fallback
