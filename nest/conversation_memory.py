"""ConversationMemory behavior for the NEST conversation engine."""
from __future__ import annotations

# The shared module's explicit __all__ is the dependency contract for mixins.
from .conversation_shared import *  # noqa: F403,F405


class ConversationMemoryMixin:
    def _memory_response(self, text: str, reply: str, intent: str,
                         mode: str = "memory",
                         confirmation_answer: str | None = None,
                         confirmation_prompt: str | None = None,
                         confirmation_fact_id: int | None = None,
                         pending_correction_prompt: str | None = None,
                         pending_correction_is_fact: bool = False,
                         pending_rejected_answer: str | None = None,
                         relation_focus: tuple[str, str] | None = None,
                         history_text: str | None = None,
                         confirmation_source_context: str | None = None,
                         compact_reply: str | None = None) -> dict:
        confirmable = intent in {"fact_recalled", "lesson_recalled"}
        if confirmable and isinstance(confirmation_answer, str):
            if self._is_turkish_text(text):
                reply += (
                    "\n\nİstersen ‘Doğru’ diyerek cevabı onayla veya "
                    "‘Aslında …’ diye düzelt. Onayın bunu bağımsız olarak "
                    "doğruladığım anlamına gelmez.")
            else:
                reply += (
                    "\n\nYou can reply ‘Correct’ to confirm this answer or "
                    "‘Actually, …’ to correct it. Your confirmation is not "
                    "independent verification.")
            if not self._save_pending_confirmation(
                    text, confirmation_answer, can_confirm=True,
                    is_fact=confirmation_fact_id is not None,
                    fact_id=confirmation_fact_id,
                    related_prompts=([confirmation_prompt]
                                     if isinstance(confirmation_prompt, str)
                                     else None),
                    source_context=confirmation_source_context):
                reply += (
                    "\n\nBu onay bağını kalıcı belleğe kaydedemedim; "
                    "aynı oturumda onaylayabilirsin."
                    if self._is_turkish_text(text) else
                    "\n\nI couldn't save this confirmation link to durable memory; "
                    "you can still confirm it in this session.")
        self._append_turn("user", text if history_text is None else history_text)
        self._append_turn(
            "assistant", reply,
            confirmable=confirmable, confirmation_answer=confirmation_answer,
            confirmation_prompt=confirmation_prompt,
            confirmation_fact_id=confirmation_fact_id,
            confirmation_source_context=confirmation_source_context,
            pending_correction_prompt=pending_correction_prompt,
            pending_correction_is_fact=pending_correction_is_fact,
            pending_rejected_answer=pending_rejected_answer,
            relation_focus=relation_focus, compact_content=compact_reply)
        return {"reply": reply, "action": None, "intent": intent,
                "mode": mode, "grounded": True, "action_note": None,
                "snapshot": self.session.snapshot()}

    def _save_pending_confirmation(self, prompt: str, answer: str,
                                   can_confirm: bool,
                                   is_fact: bool = False,
                                   fact_id: int | None = None,
                                   related_prompts: list[str] | None = None,
                                   source_context: str | None = None) -> bool:
        try:
            return self.session.lora_memory.set_pending_confirmation(
                prompt, answer, can_confirm=can_confirm, is_fact=is_fact,
                fact_id=fact_id, related_prompts=related_prompts,
                source_context=source_context)
        except Exception:
            return False

    @staticmethod
    def _is_turkish_text(text: str) -> bool:
        normalized = text.casefold().replace("ı", "i").replace("i\u0307", "i")
        if any(character in text.casefold() for character in "çğıöşü"):
            return True
        markers = {
            "bana", "hangi", "hakkinda", "hatirla", "nedir", "ne", "ogren", "soru:",
            "ogrettim", "ogrettin", "nasil", "konusunda", "sana",
        }
        words = set(re.findall(r"[a-z]+", normalized))
        return bool(markers.intersection(words))

    def _answer_contextual_question(self, text: str, context: str, question: str) -> dict:
        memory = self.session.lora_memory
        memory.clear_pending_confirmation()
        memory.clear_pending_correction()
        recalled = self.brain_lessons.search(text)
        tr = self._is_turkish_text(text)
        if recalled is None:
            inferred = self._infer_from_context(context, question)
            if inferred is not None:
                language, reply = inferred
                title = ("Bu iletideki kaynakla çıkarım" if language == "tr" else
                         "Inference using the supplied source")
                return self._memory_response(text, f"{title}\n\n{reply}", "lesson_context_reasoned")
            transfer = getattr(self.brain_lessons, "transfer_from_context", None)
            transferred = transfer(context, question) if transfer is not None else None
            if transferred is not None:
                intent, reply = self._reply_source_transfer(transferred, tr)
                return self._memory_response(text, reply, intent)
            if self.mode == "local" and hasattr(self.client, "answer_from_source"):
                selected = self.client.answer_from_source(context, question)
                if selected:
                    attribution = ("Yerel model bu ifadeyi verdiğin nottan seçti." if tr else
                                   "The local model selected this text from your source.")
                    return self._memory_response(text, f"{selected}\n\n{attribution}",
                                                 "lesson_context_extracted", mode="local")
            reply = ("Bu not ve soru için kayıtlı bir ders cevabı bulamadım. Öğretmek için `Cevap:` satırını ekle."
                     if tr else
                     "I have no lesson answer for this source and question. Add an `Answer:` line to teach it.")
            return self._memory_response(text, reply, "lesson_context_unknown")
        answer = recalled["answer"]
        attribution = ("Bu cevabı verdiğin kaynakla birlikte öğretmiştin."
                       if tr else "You taught me this answer with the supplied source.")
        return self._memory_response(text, f"{answer}\n\n{attribution}", "lesson_recalled",
                                     confirmation_answer=answer, confirmation_prompt=recalled["prompt"])

    def _answer_relation_followup(self, text: str, followup: RelationFollowup) -> dict | None:
        previous = self.history[-1] if self.history else {}
        focus = previous.get("relation_focus") if previous.get("role") == "assistant" else None
        memory = self.session.lora_memory
        tr = followup.language == "tr"
        if focus is not None:
            entity, topic = focus
            query = (entity, followup.roles)
            result = memory.answer_learned_chain(query, self.brain_lessons, reference_topic=topic)
            if result is not None:
                memory.clear_pending_correction()
                memory.clear_pending_confirmation()
                return self._saved_relation_response(text, result, tr, query=query, reference_topic=topic)
        if not followup.explicit_reference:
            return None

        memory.clear_pending_correction()
        memory.clear_pending_confirmation()
        if focus is not None:
            reply = (f"{focus[0]} için sorduğun ilişkiyi kayıtlı derslerde bulamadım." if tr else
                     f"I couldn't find that relation for {focus[0]} in saved lessons.")
            return self._memory_response(text, reply, "lesson_memory_reference_unknown")
        reply = ("Kimi ya da hangi yeri kastettiğini adıyla belirtir misin?" if tr else
                 "Please name the person or place you mean.")
        return self._memory_response(text, reply, "lesson_memory_reference_needed")

    def _saved_relation_response(self, text: str, result: SourceTransfer, tr: bool,
                                 *, query, reference_topic: str | None = None,
                                 learned: str | None = None, mode: str = "memory") -> dict:
        intent, reply = self._reply_source_transfer(result, tr, saved=True)
        if result.teaching_frame is not None:
            try:
                pending = self.session.lora_memory.set_pending_relation_question(
                    query, result, "tr" if tr else "en", reference_topic)
            except OSError:
                pending = None
            if pending is not None:
                reply = f"{reply}\n\n{self._relation_value_prompt(pending)}"
        focus = ((result.answer, result.topic)
                 if result.answer is not None and result.topic is not None else None)
        if learned is not None:
            reply = f"{learned}\n\n{reply}"
            intent = "relation_value_learned"
        return self._memory_response(text, reply, intent, mode=mode, relation_focus=focus)

    @staticmethod
    def _relation_value_prompt(pending: dict) -> str:
        entity, role, _, _ = pending["gap"]
        if pending["language"] == "tr":
            return f"{entity} için “{role}” bilgisini yazarak öğretebilirsin."
        return f"You can teach me the “{role}” value for {entity} in your next reply."

    def pending_relation_prompt(self) -> str | None:
        pending = self.session.lora_memory.pending_relation_question()
        return self._relation_value_prompt(pending) if pending is not None else None

    def _learn_relation_value(self, text: str, pending: dict, value: str) -> dict:
        tr = pending["language"] == "tr"
        try:
            learned = self.session.lora_memory.learn_relation_answer(pending, value, self.brain_lessons)
        except (OSError, ValueError):
            reply = ("Cevabı bu ilişki için kaydedemedim. Soruyu yeniden sorabilirsin." if tr else
                     "I couldn't save that answer for this relation. You can ask the question again.")
            return self._memory_response(text, reply, "relation_value_error")
        if learned is None:
            reply = ("Sorduğum bağlantının kayıtları değişti. İlk soruyu tekrar sorabilirsin." if tr else
                     "The evidence for that question changed. You can ask the original question again.")
            return self._memory_response(text, reply, "relation_value_stale")
        saved, result = learned
        reply = "Öğrettiğin bilgiyi kaydettim." if tr else "I saved the fact you taught me."
        reply += f"\n{saved['text'].rstrip('.')}."
        mode = "memory"
        if saved["changed"] and self.mode == "local":
            try:
                if self._update_local_note_brain() is not None:
                    mode = "local"
            except Exception as exc:
                reply += (f"\nAğırlık güncellemesi tamamlanamadı: {exc}" if tr else
                          f"\nThe weight update did not finish: {exc}")
        if result is None:
            return self._memory_response(text, reply, "relation_value_learned", mode=mode)
        return self._saved_relation_response(
            text, result, tr, query=(pending["subject"], tuple(pending["roles"])),
            reference_topic=pending.get("reference_topic"), learned=reply, mode=mode)

    @staticmethod
    def _reply_source_transfer(result: SourceTransfer, tr: bool, *, saved: bool = False) -> tuple[str, str]:
        prefix = "lesson_memory" if saved else "lesson_context"
        if result.status == "chain":
            title = result.answer
            intent = f"{prefix}_chain"
        elif result.status == "chain_scope":
            title = ("Bu bağlantı birden fazla ders başlığında kayıtlı. İlgili dersi açıp tekrar sor." if tr else
                     "This relation is saved under multiple lesson topics. Open the relevant lesson and ask again.")
            intent = f"{prefix}_chain_scope"
        elif result.status in {"chain_missing", "chain_conflict"}:
            entity, role = result.chain[-1], result.missing_role
            if result.status == "chain_missing":
                if saved:
                    title = (f"{entity} için “{role}” bağlantısını kayıtlı derslerde ve notlarda bulamadım." if tr else
                             f"I couldn't find the “{role}” step for {entity} in saved lessons and notes.")
                else:
                    title = (f"{entity} için “{role}” bağlantısını kurmaya notlar ve dersler yetmedi." if tr else
                             f"The notes and taught relations leave the “{role}” step for {entity} open.")
            else:
                title = (f"{entity} için “{role}” bağlantısı notlarda belirsiz." if tr else
                         f"The notes leave the “{role}” step for {entity} unclear.")
            intent = f"{prefix}_{result.status}"
        elif result.status == "chain_limit":
            title = ("Bu soruda en fazla üç ilişkiyi birleştirebilirim." if tr else
                     "I can connect up to three relations in one question.")
            intent = f"{prefix}_chain_limit"
        elif result.answer is None:
            if saved:
                title = ("Kayıtlı kaynaklar bu soruya farklı cevaplar veriyor." if tr else
                         "Saved evidence gives conflicting answers to this question.")
            else:
                title = ("Bu sorunun cevabı notlarda belirsiz." if tr else
                         "The supplied notes leave the answer unclear.")
            intent = f"{prefix}_transfer_conflict"
        else:
            if saved:
                note = ("Öğrettiğin ilişkiyi kayıtlı kaynaklarda buldum." if tr else
                        "I found a relation you taught me in saved evidence.")
            else:
                note = ("Öğrettiğin ilişkiyi bu notta eşleştirdim." if tr else
                        "I matched a relation you taught me to the current note.")
            title = f"{result.answer}\n\n{note}"
            intent = f"{prefix}_transferred"
        pieces = [title]
        if result.chain:
            pieces.append(" → ".join(result.chain))
        if result.evidence:
            if saved:
                pieces.append("Kayıtlı kaynaklar" if tr else "Saved evidence")
            pieces.append("\n".join(f"- {statement}" for statement in result.evidence))
        return intent, "\n\n".join(pieces)

    def _infer_from_context(self, context: str, question: str) -> tuple[str, str] | None:
        location = parse_location_query(question)
        classification = parse_rule_query(question) if location is None else None
        quantity = parse_quantity_query(question) if location is None and classification is None else None
        if location is None and classification is None and quantity is None:
            return None
        passage = PassageNotes.read(context)
        if quantity is not None:
            result = infer_quantity(quantity, passage.quantities, supplied=True)
            return quantity.language, self._reply_quantity(quantity, result)
        if location is not None:
            result = infer_location(location, passage.read_locations, verify_chain=True)
            if result is not None:
                return location.language, self._reply_location(location, result, supplied=True)
            return None
        if passage.statements or passage.placements:
            result = self.session.lora_memory.answer_rule(classification, passage=passage)
            if result is not None:
                return classification.language, self._reply_rule(classification, result, supplied=True)
        return None

    def _memory_followup_context(self, text: str) -> tuple[list[dict], list[dict]]:
        """Reuse one recent question's material across a bounded follow-up chain."""
        if self.mode != "local" or not _is_short_memory_followup(text):
            return [], []
        previous_prompt = None
        consecutive_followups = 0
        for turn in reversed(self.history):
            if turn.get("role") != "user":
                continue
            candidate = turn.get("content", "").strip()
            if _is_followup_chain_turn(candidate):
                consecutive_followups += 1
                if consecutive_followups >= 3:
                    return [], []
                continue
            previous_prompt = self._teachable_question_from_text(candidate)
            break
        if not previous_prompt:
            return [], []

        facts = []
        for fact in self.session.lora_memory.search_facts(
                previous_prompt, limit=1, min_score=RELATED_FACT_CONTEXT_SCORE):
            if isinstance(fact, dict):
                facts.append(dict(fact, direct_match=False,
                                  match_basis="conversation_followup"))

        lessons = []
        if (self.brain_lessons is not None
                and callable(getattr(self.brain_lessons, "search", None))):
            recalled = self.brain_lessons.search(
                previous_prompt, min_score=RELATED_LESSON_CONTEXT_SCORE)
            if isinstance(recalled, dict) and not recalled.get("context_required"):
                candidates = recalled.get("related_examples")
                if not isinstance(candidates, list):
                    candidates = [recalled]
                for example in candidates:
                    if (not isinstance(example, dict)
                            or not isinstance(example.get("prompt"), str)
                            or not isinstance(example.get("answer"), str)):
                        continue
                    lessons.append(dict(example, direct_match=False,
                                        match_basis="conversation_followup"))
                    if len(lessons) >= 2:
                        break
        return facts, lessons

    @staticmethod
    def _add_active_topic_memory(personal: dict,
                                 retrieved: list[dict]) -> list[dict]:
        """Add one recent note from the active lesson when lexical recall is weak."""
        if any(isinstance(fact, dict) and fact.get("direct_match") is True
               for fact in retrieved):
            return retrieved
        session = personal.get("teaching_session")
        topic = session.get("topic") if isinstance(session, dict) else None
        recent = personal.get("recent_facts", [])
        if (not isinstance(topic, str) or not topic.strip()
                or not isinstance(recent, list)):
            return retrieved
        known_ids = {fact.get("id") for fact in retrieved
                     if isinstance(fact, dict)}
        for fact in reversed(recent):
            if (not isinstance(fact, dict)
                    or not isinstance(fact.get("text"), str)
                    or not fact["text"].strip()
                    or not isinstance(fact.get("topic"), str)
                    or fact["topic"].casefold() != topic.casefold()
                    or fact.get("id") in known_ids):
                continue
            context_fact = dict(fact, direct_match=False,
                                match_basis="active_topic")
            if (fact.get("content_kind") == "code"
                    and isinstance(fact.get("teaching_group_id"), str)):
                context_fact["message_complete"] = False
            # Keep the strongest lexical candidate and one recent note from
            # the current lesson inside the small local prompt budget.
            return [*retrieved[:1], context_fact]
        return retrieved

    @staticmethod
    def _reply_taught_fact(fact: dict) -> str:
        text = fact.get("text", "")
        topic = fact.get("topic")
        topic_text = (f" about {topic}" if isinstance(topic, str) and topic else "")
        if fact.get("source") == "human":
            confirmed = fact.get("verification") == "human-confirmed"
            if fact.get("language") == "en":
                status = ("You previously confirmed this note; I haven't independently verified it."
                          if confirmed else
                          "I keep this as a note from you; I haven't independently verified it.")
                return (f"According to what you taught me{topic_text}: {text} "
                        + status)
            topic_text = (f" {topic} konusunda" if isinstance(topic, str) and topic else "")
            status = ("Bu notu daha önce sen onayladın; bağımsız olarak doğrulamadım."
                      if confirmed else
                      "Bunu senden öğrendiğim bir not olarak saklıyorum; henüz bağımsız doğrulamadım.")
            return (f"Bana{topic_text} öğrettiğin bilgiye göre: {text} "
                    + status)
        return f"Hatırladığım bilgi: {text}"

    def _prepare_taught_fact(self, fact: dict) -> tuple[dict, bool]:
        """Expand a teaching-message group only when its complete text is safe to use."""
        if (not isinstance(fact.get("teaching_group_id"), str)
                or not isinstance(fact.get("id"), int)):
            return fact, True
        message = self.session.lora_memory.teaching_message_for_fact(fact["id"])
        if message is None or message.get("complete") is not True:
            if fact.get("content_kind") == "code":
                return dict(fact, direct_match=False, message_complete=False), False
            return fact, True
        message_text = message.get("text")
        if (fact.get("content_kind") != "code"
                and (not isinstance(message_text, str) or len(message_text) > 1200)):
            # Keep the established bounded-chunk recall for long prose notes.
            return fact, True
        expanded = dict(
            fact,
            text=message_text,
            verification=message["verification"],
            confirmation_count=message["confirmation_count"],
            message_complete=True,
        )
        return expanded, True

    def _answer_saved_source_lesson(self, question: str,
                                   source: str | None) -> dict | None:
        """Prefer a user-corrected answer tied to this exact saved passage."""
        search = getattr(self.brain_lessons, "search_in_context", None)
        if not callable(search) or not isinstance(source, str):
            return None
        try:
            lesson = search(source, question)
        except Exception:
            return None
        if isinstance(lesson, dict) and lesson.get("status") == "ambiguous":
            reply = (
                "Aynı kaynak pasajı ve benzer soru için çelişen ders cevaplarım "
                "var; birini seçip tahmin etmeyeceğim. Doğru cevabı Not:, "
                "Soru: ve Cevap: başlıklarıyla yeniden öğret."
                if self._is_turkish_text(question) else
                "I have conflicting taught answers for this passage and a similar "
                "question, so I won't guess which one is right. Please reteach the "
                "correct answer with Context:, Question:, and Answer:."
            )
            return self._memory_response(
                question, reply, "lesson_answer_conflict")
        if lesson is None:
            try:
                rejected = search(source, question, include_disputed=True)
            except Exception:
                rejected = None
            rejected_answer = (rejected.get("answer")
                               if isinstance(rejected, dict)
                               and rejected.get("status") == "human_disputed"
                               else None)
            rejected_prompt = (rejected.get("prompt")
                               if isinstance(rejected, dict)
                               and isinstance(rejected.get("prompt"), str)
                               else None)
            if not isinstance(rejected_answer, str) or not rejected_answer.strip():
                return None
            saved = self.session.lora_memory.set_pending_correction(
                question, rejected_answer,
                related_prompts=([rejected_prompt]
                                 if isinstance(rejected_prompt, str) else None))
            if self._is_turkish_text(question):
                reply = (
                    "Bu kaynak ve soru için daha önce reddettiğin cevabı tekrar "
                    "etmeyeceğim. Lütfen doğru cevabı öğret."
                    if not rejected.get("ambiguous") else
                    "Bu kaynak ve soru için birden fazla reddedilmiş cevabım var. "
                    "Tahmin yürütmek yerine doğru cevabı öğretmeni bekliyorum."
                )
                if not saved:
                    reply += " Düzeltme bağlantısını kalıcı kaydedemedim."
            else:
                reply = (
                    "I won't repeat an answer you previously rejected for this "
                    "source and question. Please teach me the correct answer."
                    if not rejected.get("ambiguous") else
                    "I have multiple rejected answers for this source and question. "
                    "I'll wait for you to teach me the correct one instead of guessing."
                )
                if not saved:
                    reply += " I couldn't persist the correction link."
            return self._memory_response(
                question, reply, "answer_rejection_recalled",
                pending_correction_prompt=(question if saved
                                           else rejected_prompt),
                pending_rejected_answer=rejected_answer.strip())
        answer = lesson.get("answer") if isinstance(lesson, dict) else None
        if not isinstance(answer, str) or not answer.strip():
            return None
        if self._is_turkish_text(question):
            attribution = (
                "Bu, aynı kaynak not ve soru için daha önce onayladığın dersim; "
                "bağımsız olarak doğrulanmadı."
                if lesson.get("source") == "human-confirmed" else
                "Bu, aynı kaynak not ve soru için kaydettiğim dersim; "
                "bağımsız olarak doğrulanmadı."
            )
        else:
            attribution = (
                "This is the lesson you previously confirmed for this source "
                "and question; it is not independently verified."
                if lesson.get("source") == "human-confirmed" else
                "This is the lesson I saved for this source and question; "
                "it is not independently verified."
            )
        return self._memory_response(
            question, answer.strip() + "\n\n" + attribution,
            "lesson_recalled", mode="local" if self.mode == "local" else "memory",
            confirmation_answer=answer.strip(),
            confirmation_prompt=lesson.get("prompt"),
        )

    def _read_taught_fact_answer(self, question: str, fact: dict) -> str | None:
        """Extract a supported answer span from an eligible saved note."""
        source = fact.get("text")
        reader = getattr(self.client, "answer_from_source", None)
        direct_match = fact.get("direct_match") is True
        relevance = fact.get("relevance")
        complete_message = fact.get("message_complete") is True
        if not direct_match and isinstance(source, str):
            has_body_overlap = self.session.lora_memory.has_content_term_overlap(
                question, source)
        else:
            has_body_overlap = True
        if (self.mode != "local" or not callable(reader)
                or (fact.get("content_kind") == "code" and not complete_message)
                or (isinstance(fact.get("teaching_group_id"), str)
                    and not complete_message)
                or (not direct_match
                    and (not isinstance(relevance, (int, float))
                         or relevance < RELATED_FACT_READER_SCORE
                         or not has_body_overlap))
                or not isinstance(source, str) or not source.strip()
                or len(source) > 1200):
            return None
        try:
            answer = reader(source, question)
        except Exception:
            # If the optional trained reader is unavailable, the exact saved
            # note remains usable by the existing memory-recall path.
            return None
        if (not isinstance(answer, str) or not answer.strip()
                or answer not in source):
            return None
        return answer.strip()

    def _reply_extracted_code(self, fact: dict, question: str) -> str:
        """Label a reader-selected code excerpt without claiming completeness."""
        code = fact.get("text", "")
        if self._is_turkish_text(question):
            return ("Bana öğrettiğin tam mesajdan soruyla ilgili kod bölümünü "
                    "seçtim. Bu alıntı tek başına tam veya çalıştırılabilir bir "
                    "örnek olmayabilir; bağımsız olarak doğrulanmadı.\n\n"
                    f"```\n{code}\n```")
        return ("I selected the code section relevant to your question from "
                "the complete message you taught me. This excerpt may not be a "
                "complete or runnable example; it is not independently verified.\n\n"
                f"```\n{code}\n```")

    def _incomplete_code_message_reply(self, fact: dict, query: str) -> str:
        text = fact.get("text", "")
        index, count = fact.get("chunk_index"), fact.get("chunk_count")
        position = (f" (parça {index + 1}/{count})"
                    if type(index) is int and type(count) is int
                    and count > 1 and 0 <= index < count else "")
        if self._is_turkish_text(query):
            return ("Kaydedilmiş kod mesajının yalnızca eksik bir parçasını buldum"
                    f"{position}; bunu tam veya çalıştırılabilir örnek diye sunamam.\n\n"
                    f"{text}\n\nTam örneği yeniden öğretirsen saklayabilirim.")
        position = (f" (part {index + 1}/{count})"
                    if type(index) is int and type(count) is int
                    and count > 1 and 0 <= index < count else "")
        return ("I found only an incomplete part of the saved code message"
                f"{position}; I can't present it as a complete or runnable example.\n\n"
                f"{text}\n\nTeach the full example again and I can save it.")

    @staticmethod
    def _topic_note_line(note: dict, language: str) -> str:
        confirmed = note.get("verification") == "human-confirmed"
        if language == "tr":
            status = ("sen onayladın; bağımsız doğrulanmadı" if confirmed
                      else "henüz doğrulanmadı")
            piece_label = "parça"
        else:
            status = ("you confirmed it; not independently verified" if confirmed
                      else "not yet verified")
            piece_label = "part"
        excerpt = ConversationMemoryMixin._topic_memory_excerpt(note["text"], 700)
        chunk_index = note.get("chunk_index")
        chunk_count = note.get("chunk_count")
        if (isinstance(note.get("teaching_group_id"), str)
                and type(chunk_index) is int and type(chunk_count) is int
                and chunk_count > 1 and 0 <= chunk_index < chunk_count):
            status += f" · {piece_label} {chunk_index + 1}/{chunk_count}"
        return f"- [{status}] {excerpt}"

    @staticmethod
    def _topic_example_status(example: dict, language: str) -> str:
        confirmed = example.get("source") == "human-confirmed"
        if language == "tr":
            return ("sen onayladın; bağımsız doğrulanmadı" if confirmed
                    else "senden öğrenildi; bağımsız doğrulanmadı")
        return ("you confirmed it; not independently verified" if confirmed
                else "human-taught; not independently verified")

    @staticmethod
    def _topic_memory_excerpt(text: str, limit: int) -> str:
        text = " ".join(text.split())
        if len(text) <= limit:
            return text
        head = (limit - 1) // 2
        tail = limit - head - 1
        return text[:head] + "…" + text[-tail:]

    def _reply_what_remember(self, language: str = "en"):
        mem = self._mem()
        name = self.session.lora_memory.name
        if language == "tr":
            identity = (f"Benim adım {name}. " if name else
                        "Bana henüz bir isim öğretilmedi. ")
        else:
            identity = (f"My name is {name}. " if name else
                        "I haven't been taught a name yet. ")
        personal = self.session.lora_memory.personal_snapshot()
        lesson_memory = ({"example_count": 0, "recent_examples": []})
        if (self.brain_lessons is not None
                and hasattr(self.brain_lessons, "memory_snapshot")):
            lesson_memory = self.brain_lessons.memory_snapshot(recent_limit=3)
        fact_count = personal["fact_count"]
        example_count = lesson_memory.get("example_count", 0)
        active_session = personal.get("teaching_session") or {}
        active_topic = active_session.get("topic") if isinstance(active_session, dict) else None
        if isinstance(active_topic, str) and active_topic:
            if language == "tr":
                identity += f"{active_topic} konusunda açık bir öğretim oturumumuz var. "
            else:
                identity += f"I currently have an open teaching session about {active_topic}. "
        if fact_count:
            recent_notes = []
            for fact in personal.get("recent_facts", []):
                if fact.get("status", "active") == "superseded":
                    continue
                note = fact.get("text", "")
                if not isinstance(note, str) or not note:
                    continue
                topic = fact.get("topic")
                label = f"[{topic}] " if isinstance(topic, str) and topic else ""
                excerpt = note[:160] + ("…" if len(note) > 160 else "")
                recent_notes.append(f"- {label}{excerpt}")
            if recent_notes:
                if language == "tr":
                    identity += (f"Bana öğrettiğin {fact_count} etkin notu hatırlıyorum. "
                                 "Son notlarım şunlar; daha fazlası için konu sorabilirsin:\n"
                                 + "\n".join(recent_notes) + "\n")
                else:
                    identity += (f"I remember {fact_count} active note(s) you taught me. "
                                 "Here are the latest notes; ask about a topic for more:\n"
                                 + "\n".join(recent_notes) + "\n")
        recent_examples = lesson_memory.get("recent_examples", [])
        if example_count and recent_examples:
            lesson_lines = []
            for example in recent_examples:
                prompt = example.get("prompt", "")
                answer = example.get("answer", "")
                if not isinstance(prompt, str) or not isinstance(answer, str):
                    continue
                prompt = prompt[:120] + ("…" if len(prompt) > 120 else "")
                answer = answer[:160] + ("…" if len(answer) > 160 else "")
                if language == "tr":
                    lesson_lines.append(f"- S: {prompt} C: {answer}")
                else:
                    lesson_lines.append(f"- Q: {prompt} A: {answer}")
            if lesson_lines:
                if language == "tr":
                    identity += (f"Ayrıca {example_count} etkin soru-cevap dersim var "
                                 "(henüz doğrulanmadı). Son örnekler:\n"
                                 + "\n".join(lesson_lines) + "\n")
                else:
                    identity += (f"I also have {example_count} active taught Q/A lesson(s) "
                                 "(not independently verified). Recent examples:\n"
                                 + "\n".join(lesson_lines) + "\n")
        stats = mem["stats"]
        verified = stats.get("verified", 0)
        contradicted = stats.get("contradicted", 0)
        pending = stats.get("hypothesis", 0) + stats.get("predicted", 0)
        hv = [h for h in mem["hypotheses"] if h["status"] == "verified"]
        if hv:
            h = max(hv, key=lambda x: x["confidence"])
            if language == "tr":
                return (identity + f"{verified} doğrulanmış kuralım var "
                        f"({contradicted} çürütülmüş, {pending} belirsiz). "
                        f"En güçlü doğrulanmış kuralım: {h['door']} kapısı "
                        f"{self._atoms(h['antecedent_text'])} koşulunda açılıyor.")
            return (identity + f"I remember {verified} verified rule{'s' if verified != 1 else ''} "
                    f"(and {contradicted} contradicted, {pending} uncertain). "
                    f"My strongest verified belief: door {h['door']} opens when "
                    f"{self._atoms(h['antecedent_text'])}. I only say this because "
                    f"the evidence supports it.")
        if contradicted:
            if language == "tr":
                return (identity + f"{contradicted} çürütülmüş ve {pending} belirsiz "
                        "varsayımım var. Henüz doğrulanmış bir kapı kuralım yok.")
            return (identity + f"I remember {contradicted} contradicted hypotheses and {pending} uncertain. "
                    f"None are verified yet — so I can't claim I know a door rule.")
        if language == "tr":
            return identity + "Henüz doğrulanmış bir Akademi kuralım yok; araştırmaya devam ediyorum."
        return identity + "I don't remember any verified Academy rules yet. I'm still exploring."

    def _reply_hypotheses(self, language: str = "en"):
        mem = self._mem()
        hs = mem["hypotheses"]
        if language == "tr":
            if not hs:
                return "Henüz bir hipotezim yok. Görevi başlatınca kapı kurallarını araştıracağım."
            return (f"{len(hs)} kapı hipotezim var. "
                    f"Şu ana kadar {mem['stats'].get('verified', 0)} tanesini doğruladım. "
                    "Ayrıntıları Öğrenme ve Hafıza panelinde görebilirsin.")
        if not hs:
            return "I have no hypotheses yet — I haven't observed enough."
        lines = []
        for h in hs[:8]:
            lines.append(f"- door {h['door']} opens when {self._atoms(h['antecedent_text'])} "
                         f"[{h['status']}, support {h['sup']}, contradiction {h['con']}]")
        tail = f" … and {len(hs)-8} more" if len(hs) > 8 else ""
        return "Current hypotheses:\n" + "\n".join(lines) + tail

    def _reply_learned_today(self):
        mem = self._mem()
        stats = mem["stats"]
        s = self.session
        return (f"This session so far: {s.episode_index} episodes, "
                f"{s.episode_successes} successful. Memory: "
                f"{stats.get('verified', 0)} verified, {stats.get('contradicted', 0)} "
                f"contradicted, {mem['generated']} generated total.")

    def _reply_why_last_action(self, language: str = "en"):
        s = self.session
        if language == "tr":
            if s.last_action is None:
                return "Henüz bir hamle yapmadım. Başlat’a basabilir veya bir adım deneyebilirsin."
            if s.task_policy is not None:
                return f"Son hamlem {s.last_action}. Yerel model bunu ızgaradaki geçerli hamleler arasından seçti."
            return f"Son hamlem {s.last_action}. Bu hamleyi ızgaradaki gözlemlerime dayanarak seçtim."
        if s.last_action is None:
            return "I haven't acted yet."
        tr = s.trace_snapshot()
        src = None
        for key, count in tr.items():
            if key.startswith("source_") and count:
                src = key.replace("source_", "")
                break
        reason = s.last_action_reason or (f"source: {src}" if src else
                                          "I picked an action from my planner/probe logic.")
        return (f"My last action was {s.last_action} ({reason}). "
                f"It came from my actual planning/learning loop, not from a script.")

    @staticmethod
    def _atoms(text: str) -> str:
        return text.replace(" ∧ ", ", ") if text else "(empty)"

    def _respond_to_name_question(self, text: str) -> dict | None:
        """Answer a direct question about Lora's saved identity."""
        question_language = self.session.lora_memory.name_question_language(text)
        if question_language is not None:
            name = self.session.lora_memory.name
            if question_language == "tr":
                reply = (f"Benim adım {name}. Bunu kalıcı hafızamda saklıyorum."
                         if name else
                         "Henüz bir adım yok. Bana ‘Adın Lora’ diyerek öğretebilirsin.")
            else:
                reply = (f"My name is {name}. I keep that in my long-term memory."
                         if name else
                         "I don't have a name yet. You can teach me by saying, ‘Your name is Lora.’")
            return self._memory_response(text, reply, "identity_question")
        return None

    def _respond_to_topic_memory_question(
            self, text: str, topic_question: dict | None,
            teaching_session: dict | None) -> dict | None:
        """Retrieve saved notes, lessons, or a complete teaching message."""
        if topic_question is not None:
            topic = topic_question["topic"] or (teaching_session or {}).get("topic")
            if topic is None:
                reply = ("Hangi dersteki mesajı getireyim? Örneğin, "
                         "‘Rust hakkında sana öğrettiğim son mesajın tamamını getir.’"
                         if topic_question["language"] == "tr" else
                         "Which lesson should I look in? For example, "
                         "‘Show me the full message I taught you about Rust.’")
                return self._memory_response(text, reply, "teaching_topic_needed")
            full_message_request = topic_question.get("full_message") is True
            if full_message_request:
                code_only = topic_question.get("code_only") is True
                saved_message = self.session.lora_memory.latest_teaching_message(
                    topic, code_only=code_only, exact_topic=topic_question["topic"] is None)
                if saved_message is None and code_only:
                    reply = (f"I couldn't match a saved code sample to a single lesson about {topic}."
                             if topic_question["language"] == "en" else
                             f"{topic} için tek bir dersle eşleştirebildiğim kayıtlı kod örneği yok.")
                    return self._memory_response(text, reply, "teaching_message_unavailable")
                if saved_message is None and topic_question["topic"] is None:
                    reply = (f"I don't have a saved message in the {topic} lesson yet."
                             if topic_question["language"] == "en" else
                             f"{topic} dersinde henüz kayıtlı bir mesaj yok.")
                    return self._memory_response(text, reply, "teaching_message_unavailable")
                if saved_message is not None:
                    if topic_question["language"] == "en":
                        if saved_message["complete"]:
                            reply = (
                                f"The latest saved teaching message from you about {topic} "
                                "(not independently verified):\n\n"
                                + saved_message["text"])
                        else:
                            reply = (
                                f"I can't confirm that the latest saved message about "
                                f"{topic} is complete. Here are the available parts "
                                "(not independently verified):\n\n"
                                + saved_message["text"])
                    elif saved_message["complete"]:
                        reply = (
                            f"{topic} hakkında bana öğrettiğin son kayıtlı mesaj "
                            "(bağımsız doğrulanmadı):\n\n"
                            + saved_message["text"])
                    else:
                        reply = (
                            f"{topic} hakkındaki son kayıtlı mesajın eksiksiz olduğunu "
                            "doğrulayamıyorum. Elimdeki parçalar "
                            "(bağımsız doğrulanmadı):\n\n"
                            + saved_message["text"])
                    return self._memory_response(
                        text, reply, "teaching_message_recalled")

            notes = self.session.lora_memory.search_topic_notes(topic, limit=3)
            examples = []
            if (self.brain_lessons is not None
                    and hasattr(self.brain_lessons, "search_topic_examples")):
                examples = self.brain_lessons.search_topic_examples(topic, limit=3)
            if notes or examples:
                lines = []
                if topic_question["language"] == "en":
                    if full_message_request:
                        lines.append(
                            "I couldn't reconstruct a complete saved message; "
                            "these are matching notes and examples instead.")
                    if notes:
                        lines.append("Notes:\n" + "\n".join(
                            self._topic_note_line(note, "en")
                            for note in notes))
                    if examples:
                        lines.append("Taught question/answer examples:\n" + "\n".join(
                            f"- [{self._topic_example_status(item, 'en')}] Q: "
                            + self._topic_memory_excerpt(item["prompt"], 240)
                            + "\n  A: " + self._topic_memory_excerpt(item["answer"], 700)
                            for item in examples))
                    reply = (f"What I saved from you about {topic}:\n"
                             + "\n".join(lines))
                else:
                    if full_message_request:
                        lines.append(
                            "Tam bir kayıtlı mesajı yeniden kuramadım; aşağıdakiler "
                            "eşleşen notlar ve örneklerdir.")
                    if notes:
                        lines.append("Notlar:\n" + "\n".join(
                            self._topic_note_line(note, "tr")
                            for note in notes))
                    if examples:
                        lines.append("Öğretilmiş soru-cevaplar:\n" + "\n".join(
                            f"- [{self._topic_example_status(item, 'tr')}] S: "
                            + self._topic_memory_excerpt(item["prompt"], 240)
                            + "\n  C: " + self._topic_memory_excerpt(item["answer"], 700)
                            for item in examples))
                    reply = (f"{topic} hakkında senden kaydettiklerim:\n"
                             + "\n".join(lines))
            elif topic_question["language"] == "en":
                reply = (f"I don't have a saved note or lesson about {topic} yet."
                         if not full_message_request else
                         f"I don't have a saved teaching message or note about "
                         f"{topic} that I can retrieve yet.")
            else:
                reply = (f"{topic} hakkında senden kaydettiğim bir not veya ders henüz yok."
                         if not full_message_request else
                         f"{topic} hakkında geri getirebileceğim kayıtlı bir öğretim "
                         "mesajı veya not henüz yok.")
            return self._memory_response(
                text, reply, "topic_memory_recalled")
        return None

    def _respond_from_saved_memory(
            self, text: str, chain_query, location_query, rule_query,
            quantity_query, reasoning_question: bool, followup) -> dict:
        """Resolve taught knowledge and notes before using model fallback."""
        memory = self.session.lora_memory
        related_taught_examples = []
        recalled_lesson = None
        lesson_context_required = False
        relation_focus = None
        match_alias = getattr(self.brain_lessons, "match_saved_relation_alias", None)
        if not reasoning_question and match_alias is not None:
            chain_query = match_alias(text)
        knowledge_question = (reasoning_question or chain_query is not None
                              or self.session.lora_memory.is_knowledge_question(text))
        needs_exact_answer = ((chain_query is not None and len(chain_query[1]) > 1)
                              or rule_query is not None or quantity_query is not None
                              or (location_query is not None and location_query.target is not None))
        if (self.brain_lessons is not None
                and hasattr(self.brain_lessons, "search")
                and knowledge_question):
            if self.mode == "local":
                recalled_lesson = self.brain_lessons.search(
                    text, min_score=RELATED_LESSON_CONTEXT_SCORE, report_context_missing=True)
            else:
                recalled_lesson = self.brain_lessons.search(text, report_context_missing=True)
        lesson_is_exact = recalled_lesson is not None and recalled_lesson.get("exact_match") is True
        retrieved_personal_facts = None
        if chain_query is not None and hasattr(self.brain_lessons, "answer_saved_chain"):
            conclusion = memory.answer_learned_chain(chain_query, self.brain_lessons)
            if (reasoning_question and len(chain_query[1]) == 1 and match_alias is not None
                    and (conclusion is None or conclusion.status == "chain_missing")):
                phrased_query = match_alias(text)
                if phrased_query is not None and phrased_query != chain_query:
                    phrased_conclusion = memory.answer_learned_chain(phrased_query, self.brain_lessons)
                    if phrased_conclusion is not None:
                        conclusion = phrased_conclusion
                        chain_query = phrased_query
            lesson_time = recalled_lesson.get("learned_at") if lesson_is_exact else ""
            specialist_question = any(query is not None for query in (location_query, rule_query, quantity_query))
            unresolved_single = (conclusion is not None and len(chain_query[1]) == 1
                                 and conclusion.status == "chain_missing" and specialist_question)
            if (self.mode == "local" and conclusion is not None
                    and conclusion.status == "chain_missing"
                    and len(chain_query[1]) == 1 and not specialist_question):
                # A broad possessive question can parse as a one-step relation
                # even when a human-taught note already answers it directly.
                # Reuse that retrieval below before reporting a missing chain.
                retrieved_personal_facts = self.session.lora_memory.search_facts(
                    text, limit=2, min_score=RELATED_FACT_CONTEXT_SCORE)
                unresolved_single = any(
                    fact.get("direct_match") is True
                    for fact in retrieved_personal_facts
                    if isinstance(fact, dict))
                if not retrieved_personal_facts and recalled_lesson is None:
                    source_request = self._respond_to_missing_summary_source(text)
                    if source_request is not None:
                        return source_request
            if (conclusion is not None and not unresolved_single
                    and (not lesson_is_exact or conclusion.revised_at >
                         (lesson_time if isinstance(lesson_time, str) else ""))):
                return self._saved_relation_response(
                    text, conclusion, self._is_turkish_text(text), query=chain_query)
            if (lesson_is_exact and conclusion is not None and conclusion.answer is not None
                    and conclusion.topic is not None
                    and recalled_lesson["answer"].rstrip(".").casefold() == conclusion.answer.casefold()):
                relation_focus = (conclusion.answer, conclusion.topic)
        if location_query is not None and not lesson_is_exact:
            conclusion = self.session.lora_memory.answer_location(location_query)
            if conclusion is not None:
                return self._memory_response(
                    text, self._reply_location(location_query, conclusion), "location_reasoned")
        if rule_query is not None and not lesson_is_exact:
            conclusion = self.session.lora_memory.answer_rule(rule_query)
            if conclusion is not None:
                reply = self._rule_reply_with_followup(text, rule_query, conclusion)
                return self._memory_response(
                    text, reply, "rule_reasoned")
        if quantity_query is not None and not lesson_is_exact:
            result = self.session.lora_memory.answer_quantity(quantity_query)
            return self._memory_response(text, self._reply_quantity(quantity_query, result), "quantity_reasoned")
        if recalled_lesson is not None:
            if recalled_lesson.get("context_required"):
                lesson_context_required = True
            elif (recalled_lesson.get("direct_match", True)
                    and (not needs_exact_answer or recalled_lesson.get("exact_match") is True)):
                reply = recalled_lesson["answer"]
                if recalled_lesson.get("source", "human") in (
                        "human", "human-confirmed"):
                    if self._is_turkish_text(text):
                        attribution = (
                            "Bu, senden öğrendiğim bir ders örneği; bağımsız olarak doğrulamadım."
                            if recalled_lesson.get("source") == "human" else
                            "Bu cevabı daha önce onayladın; bağımsız olarak doğrulamadım.")
                    else:
                        attribution = (
                            "This is from a lesson you taught me; I haven't independently verified it."
                            if recalled_lesson.get("source") == "human" else
                            "You previously confirmed this answer; I haven't independently verified it.")
                    reply += "\n\n" + attribution
                return self._memory_response(
                    text, reply, "lesson_recalled",
                    confirmation_answer=recalled_lesson["answer"],
                    confirmation_prompt=recalled_lesson.get("prompt"),
                    relation_focus=relation_focus)
            elif not recalled_lesson.get("context_required"):
                related_taught_examples = recalled_lesson.get("related_examples")
                if not isinstance(related_taught_examples, list):
                    related_taught_examples = []
                related_taught_examples = [
                    example for example in related_taught_examples
                    if isinstance(example, dict)
                ][:2]
                if not related_taught_examples:
                    related_taught_examples = [recalled_lesson]

        if self.mode == "local":
            # Keep one retrieval pass. Knowledge questions also retain nearby
            # notes as context when no strong note can answer directly.
            if retrieved_personal_facts is None:
                min_score = (RELATED_FACT_CONTEXT_SCORE if knowledge_question
                             else DIRECT_FACT_RECALL_SCORE)
                retrieved_personal_facts = self.session.lora_memory.search_facts(
                    text, limit=2, min_score=min_score)
        else:
            retrieved_personal_facts = self.session.lora_memory.search_facts(text)
        for index, fact in enumerate(retrieved_personal_facts):
            if (fact.get("content_kind") == "code"
                    and isinstance(fact.get("teaching_group_id"), str)):
                retrieved_personal_facts[index] = dict(
                    fact, message_complete=False)
        if self.mode == "local":
            # A retrieved code chunk is only an excerpt until a complete
            # teaching message is reconstructed for a direct answer.
            recalled = [fact for fact in retrieved_personal_facts
                        if fact.get("direct_match") is True]
        else:
            recalled = [fact for fact in retrieved_personal_facts
                        if fact.get("direct_match", True)]
        if recalled and knowledge_question and not needs_exact_answer:
            fact, complete_message = self._prepare_taught_fact(recalled[0])
            if complete_message:
                if not (fact.get("content_kind") == "code"
                        and _asks_for_complete_code(text)):
                    saved_source_answer = self._answer_saved_source_lesson(
                        text, fact.get("text"))
                    if saved_source_answer is not None:
                        return saved_source_answer
                extracted = (None if fact.get("content_kind") == "code"
                             and _asks_for_complete_code(text)
                             else self._read_taught_fact_answer(text, fact))
                answer = extracted or fact.get("text", "")
                answer_fact = dict(fact, text=answer) if extracted else fact
                confirmable = isinstance(answer, str) and len(answer) <= 4000
                reply = (self._reply_extracted_code(answer_fact, text)
                         if extracted and fact.get("content_kind") == "code"
                         else self._reply_taught_fact(answer_fact))
                return self._memory_response(
                    text, reply,
                    "fact_recalled" if confirmable else "teaching_message_recalled",
                    confirmation_answer=answer if confirmable else None,
                    confirmation_source_context=(fact.get("text")
                                                 if extracted else None),
                    confirmation_fact_id=(fact.get("id")
                                          if confirmable and not extracted else None))
            recalled_id = recalled[0].get("id")
            for index, saved_fact in enumerate(retrieved_personal_facts):
                if saved_fact.get("id") == recalled_id:
                    retrieved_personal_facts[index] = fact
                    break
            recalled = []

        if (knowledge_question and self.brain_lessons is not None
                and hasattr(self.brain_lessons, "search_disputed")):
            disputed = self.brain_lessons.search_disputed(text)
            if disputed is not None and disputed.get("direct_match") is True:
                rejected_answer = disputed.get("answer")
                rejected_prompt = disputed.get("prompt")
                pending_saved = False
                if isinstance(rejected_answer, str):
                    try:
                        pending_saved = self.session.lora_memory.set_pending_correction(
                            text, rejected_answer,
                            related_prompts=([rejected_prompt]
                                             if isinstance(rejected_prompt, str)
                                             and rejected_prompt != text else None))
                    except Exception:
                        pending_saved = False
                if self._is_turkish_text(text):
                    reply = ("Bu soruya verdiğim önceki yanıtı yanlış olarak "
                             "işaretlemiştin. Doğru cevabı henüz kaydetmedim; "
                             "yeniden tahmin etmek yerine senden düzeltme isteyeceğim. "
                             "Doğru cevabı normal bir cümleyle ya da ‘Aslında …’ diye yaz.")
                else:
                    reply = ("You previously marked my answer to this question as "
                             "wrong. I don't have a correction saved yet, so please "
                             "teach me the right answer in a normal sentence or with "
                             "‘Actually, …’.")
                if not pending_saved:
                    reply += (
                        " Bu düzeltme bağını kalıcı belleğe yazamadım; aynı oturumda "
                        "cevap verebilirsin."
                        if self._is_turkish_text(text) else
                        " I couldn't persist the correction link, but you can answer "
                        "in this session.")
                return self._memory_response(
                    text, reply, "answer_rejection_recalled",
                    pending_correction_prompt=text,
                    pending_rejected_answer=(rejected_answer
                                             if isinstance(rejected_answer, str)
                                             else None))

        if (self.mode == "local" and knowledge_question
                and not needs_exact_answer):
            for fact in retrieved_personal_facts:
                if not isinstance(fact, dict) or fact.get("direct_match") is True:
                    continue
                candidate, complete_message = self._prepare_taught_fact(fact)
                if not complete_message:
                    continue
                if (candidate.get("content_kind") == "code"
                        and _asks_for_complete_code(text)):
                    continue
                saved_source_answer = self._answer_saved_source_lesson(
                    text, candidate.get("text"))
                if saved_source_answer is not None:
                    return saved_source_answer
                extracted = self._read_taught_fact_answer(text, candidate)
                if extracted is None:
                    continue
                answer_fact = dict(candidate, text=extracted)
                reply = (self._reply_extracted_code(answer_fact, text)
                         if candidate.get("content_kind") == "code"
                         else self._reply_taught_fact(answer_fact))
                if self._is_turkish_text(text):
                    reply = ("İlgili ama tam eşleşmeyen notumdan olası bir yanıt "
                             "çıkardım; bağımsız doğrulanmadı.\n\n" + reply)
                else:
                    reply = ("I extracted a possible answer from a related, "
                             "non-direct note match; it is not independently "
                             "verified.\n\n" + reply)
                return self._memory_response(
                    text, reply, "fact_recalled", mode="local",
                    confirmation_answer=extracted,
                    confirmation_source_context=fact.get("text"),
                    confirmation_fact_id=None)

        if lesson_context_required:
            reply = ("Bu soru için kaynak notunu bulamadım. Notu `Not:` ve soruyu `Soru:` satırına yaz."
                     if self._is_turkish_text(text) else
                     "I couldn't find the source note for this question. Include it on a `Context:` line followed by a `Question:` line.")
            return self._memory_response(text, reply, "lesson_context_needed")

        followup_facts, followup_lessons = self._memory_followup_context(text)
        if followup_facts:
            current_facts = retrieved_personal_facts[:1]
            current_ids = {fact.get("id") for fact in current_facts
                           if isinstance(fact, dict)}
            retrieved_personal_facts = [
                *current_facts,
                *(fact for fact in followup_facts
                  if fact.get("id") not in current_ids),
            ][:2]
        if followup_lessons:
            current_lessons = related_taught_examples[:1]
            current_keys = {
                (BrainLessons._key(item.get("prompt", "")),
                 BrainLessons._key(item.get("answer", "")))
                for item in current_lessons if isinstance(item, dict)
            }
            related_taught_examples = [
                *current_lessons,
                *(item for item in followup_lessons
                  if (BrainLessons._key(item.get("prompt", "")),
                      BrainLessons._key(item.get("answer", "")))
                  not in current_keys),
            ][:2]

        return self._respond_with_model_or_fallback(
            text, retrieved_personal_facts, related_taught_examples)
