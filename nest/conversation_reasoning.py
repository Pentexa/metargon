"""ConversationReasoning behavior for the NEST conversation engine."""
from __future__ import annotations

# The shared module's explicit __all__ is the dependency contract for mixins.
from .conversation_shared import *  # noqa: F403,F405


class ConversationReasoningMixin:
    def _mem(self):
        return self.session.memory_snapshot()

    @staticmethod
    def _condition_question(query: RuleQuery, condition: RuleCondition) -> str:
        kind = condition.label
        if condition.location:
            if query.language == "en":
                return f"Is {query.subject} inside {kind}? You can answer yes or no."
            return f"{query.subject}, {kind} içinde mi? Evet ya da hayır diyebilirsin."
        if query.language == "en":
            return f"Does {query.subject} belong to the class {kind}? You can answer yes or no."
        return f"{query.subject}, {kind} sınıfına giriyor mu? Evet ya da hayır diyebilirsin."

    def pending_rule_prompt(self) -> str | None:
        memory = self.session.lora_memory
        pending = memory.pending_rule_question()
        if pending is not None:
            query = parse_rule_query(pending["question"])
            if query is not None:
                previous = "Your previous question" if query.language == "en" else "Önceki sorun"
                return (f"{previous}\n{pending['question']}\n\n"
                        f"{self._condition_question(query, memory.pending_condition(pending))}")
        return None

    def _rule_reply_with_followup(self, question: str,
                                  query: RuleQuery, result: RuleResult,
                                  skipped: frozenset[tuple[str, bool]] = frozenset()) -> str:
        reply = self._reply_rule(query, result)
        prompt = self._ask_rule_condition(question, query, result, skipped)
        return f"{reply}\n\n{prompt}" if prompt else reply

    def _ask_rule_condition(self, question: str, query: RuleQuery, result: RuleResult,
                            skipped: frozenset[tuple[str, bool]]) -> str | None:
        try:
            condition = self.session.lora_memory.set_pending_rule_question(question, result, skipped)
        except OSError:
            return None
        return self._condition_question(query, condition) if condition else None

    def _defer_rule_condition(self, text: str, pending: dict, language: str) -> dict:
        memory = self.session.lora_memory
        checked = memory.recheck_rule_question(pending)
        memory.clear_pending_rule_question()
        reply = ("I'll leave that condition open." if language == "en" else
                 "Bu koşulu belirsiz bıraktım.")
        if checked is not None:
            query, result = checked
            skipped = memory.skipped_rule_conditions(pending) | {memory.pending_condition(pending).question_key}
            prompt = self._ask_rule_condition(pending["question"], query, result, skipped)
            if prompt:
                reply += f"\n\n{prompt}"
        return self._memory_response(text, reply, "rule_condition_deferred")

    def _learn_rule_condition(self, text: str, pending: dict,
                              statement: str, language: str) -> dict:
        en = language == "en"
        memory = self.session.lora_memory
        try:
            learned = memory.learn_rule_condition(pending, statement)
        except OSError:
            reply = ("There was a storage error while recording the condition. Ask the question again."
                     if en else
                     "Koşulu işlerken hafıza dosyasına yazma hatası oluştu. İlk soruyu tekrar sor.")
            return self._memory_response(text, reply, "rule_condition_error")
        if learned is None:
            reply = ("The rule or its context changed. Ask the original question again."
                     if en else
                     "Kural veya dersin kayıtları değişti. İlk soruyu tekrar sor.")
            return self._memory_response(text, reply, "rule_condition_stale")

        query, changed, result = learned
        reply = ("I saved this as a note from you." if en else "Bu bilgiyi senden gelen not olarak kaydettim.")
        reply += "\n" + (statement if statement.endswith(".") else f"{statement}.")
        mode = "memory"
        if changed and self.mode == "local":
            try:
                update = self._update_local_note_brain()
            except Exception as exc:
                reply += (f"\nThe weight update did not finish: {exc}" if en else
                          f"\nAğırlık güncellemesi tamamlanamadı: {exc}")
            else:
                if update is not None:
                    mode = "local"
        if result is not None:
            skipped = memory.skipped_rule_conditions(pending)
            reply += "\n\n" + self._rule_reply_with_followup(pending["question"], query, result, skipped)
        return self._memory_response(text, reply, "rule_condition_learned", mode=mode)

    @staticmethod
    def _reply_quantity(query: QuantityQuery, result: QuantityResult) -> str:
        en = query.language == "en"
        amount = f"{result.value} {query.unit}"
        if result.status == "found":
            if query.operation == "sum":
                reply = f"The listed counts total {amount}." if en else f"Verilen sayıların toplamı {amount}."
            elif query.operation == "difference":
                reply = f"The difference is {amount}." if en else f"Aradaki fark {amount}."
            elif query.operation == "compare":
                if result.winner is not None:
                    reply = (f"{result.winner} has more {query.unit}." if en else
                             f"{result.winner} daha çok {query.unit} içeriyor.")
                else:
                    reply = f"Both have {amount}." if en else f"İki sayı eşit. Her birinde {amount} var."
            else:
                subject = query.subjects[0]
                reply = f"The notes list {amount} for {subject}." if en else f"Notlarda {subject} için {amount} yazıyor."
        elif result.status == "missing":
            missing = ", ".join(result.missing)
            if missing:
                reply = (f"I need the {query.unit} count for {missing}." if en else
                         f"{missing} için {query.unit} sayısı gerekiyor.")
            else:
                reply = (f"The source has no stated counts for {query.unit}." if en else
                         f"Kaynakta {query.unit} için bir sayı bulamadım.")
        else:
            messages = {
                "ambiguous_topic": ("Sayılar farklı derslerde geçiyor. İlgili dersi açıp tekrar sor.",
                                    "The counts appear in different lessons. Open the intended lesson and ask again."),
                "conflict": ("Aynı nesne için farklı sayılar verilmiş. Önce hangi sayının geçerli olduğunu belirt.",
                             "The notes give conflicting counts for one item. Specify which count applies."),
                "needs_subjects": ("Toplamını istediğin nesnelerin adlarını belirt veya sayıları kaynak olarak paylaş.",
                                   "Name the items to sum or provide the counts as a source."),
                "duplicate_subject": ("Aynı nesne soruda birden fazla kez geçiyor.",
                                      "The same item appears more than once in the question."),
                "limit": ("Bir hesapta en fazla sekiz nesnenin sayısını kullanabiliyorum.",
                          "One calculation can use the counts of up to eight items."),
            }
            reply = messages[result.status][en]
        if result.evidence:
            title = "Counts from notes, unverified" if en else "Notlardaki sayılar, doğrulanmadı"
            reply += f"\n\n{title}\n" + "\n".join(f"- {line}" for line in result.evidence)
        return reply

    @staticmethod
    def _reply_location(query: LocationQuery, result: LocationResult, *, supplied: bool = False) -> str:
        en = query.language == "en"
        if result.status == "found":
            if query.target:
                if supplied:
                    reply = "Yes, based on the supplied notes." if en else "Evet, verdiğin notlara göre."
                else:
                    reply = ("Yes, based on the notes you taught me." if en else
                             "Evet, öğrettiğin notlara göre.")
            else:
                reply = ("Here is the location chain from your notes." if en else
                         "Notlarından çıkardığım yer zinciri şöyle.")
        elif result.status == "denied":
            reply = ("Your note explicitly says it is outside that container." if en else
                     "Bir notun, aradığın eşyanın burada olmadığını açıkça söylüyor.")
        elif result.status == "unknown":
            reply = ("I can't determine the requested location from your notes." if en else
                     "Kayıtlı notlarından bu konumu çıkaramıyorum.")
            if supplied:
                reply = ("The supplied notes don't establish that location." if en else
                         "Verdiğin notlardan bu konumu çıkaramıyorum.")
        elif result.status == "ambiguous_topic":
            reply = ("I found this name in different lessons. Open the intended lesson and ask again."
                     if en else
                     "Bu ad birden fazla derste geçiyor. İlgili dersi açıp tekrar sor.")
        else:
            reply = ("I couldn't establish a consistent chain from these notes." if en else
                     "Bu notlardan tutarlı bir yer zinciri kuramadım.")

        if result.chain:
            labels = [result.chain[0].subject, *(note.target for note in result.chain)]
            reply += "\n\n" + " → ".join(labels)
        notes = (*result.chain, *result.evidence)
        if notes:
            label = ("Supplied notes, unverified" if en else "Verdiğin notlar, doğrulanmadı") if supplied else (
                "Your notes, unverified" if en else "Öğrettiğin notlar, doğrulanmadı")
            reply += f"\n\n{label}\n" + "\n".join(f"- {note.text}" for note in notes)
        return reply

    @staticmethod
    def _reply_rule(query: RuleQuery, result: RuleResult, *, supplied: bool = False) -> str:
        unknown = ("Verdiğin kaynak ve geçerli kurallar bu sınıflandırmayı çıkarmaya yetmiyor.",
                   "The supplied source and applicable rules don't establish that classification.") if supplied else (
                       "Kayıtlı notlar bu sınıflandırmayı çıkarmaya yetmiyor.",
                       "Your notes don't establish that classification.")
        messages = {
            "found": (f"Evet. Notlarına göre {query.subject}, {query.kind} sınıfına giriyor.",
                      f"Yes. Your notes support classifying {query.subject} as {query.kind}."),
            "denied": (f"Hayır. Notlarına göre {query.subject}, {query.kind} sınıfına girmiyor.",
                       f"No. Your notes rule out that classification for {query.subject}."),
            "unknown": unknown,
            "needs_conditions": (
                unknown[0] + " Aşağıdaki seçenekler hangi koşulların hangi sonuca götüreceğini gösteriyor.",
                unknown[1] + " Each option shows what would follow if all its conditions applied."),
            "conflict": ("İlgili not ve kurallar çelişiyor. Kesin bir sonuç çıkaramıyorum.",
                         "The relevant notes and rules conflict, so I can't draw a conclusion."),
            "location_conflict": ("Konum notlarından bu kural için tutarlı bir dayanak çıkaramıyorum.",
                                  "The location notes don't give a consistent basis for this rule."),
            "ambiguous_topic": ("Bu ad birden fazla derste geçiyor. İlgili dersi açıp tekrar sor.",
                                "This name appears in several lessons. Open the intended lesson and ask again."),
            "limit": ("Kural çıkarımı bu soru için çalışma sınırına ulaştı.",
                      "Reasoning reached its working limit for this question."),
        }
        en = query.language == "en"
        reply = messages[result.status][en]
        if query.assumption is not None:
            assumption = query.assumption
            condition = describe_rule_condition(query, assumption, applies=not assumption.negative)
            title = "Assumption for this question" if en else "Bu sorunun varsayımı"
            hypothetical_outcomes = {
                "found": (f"Bu varsayım altında evet. {query.subject}, {query.kind} sınıfına girer.",
                          f"Under this assumption, yes. {query.subject} would qualify as {query.kind}."),
                "denied": (f"Bu varsayım altında hayır. {query.subject}, {query.kind} sınıfına girmez.",
                           f"Under this assumption, no. {query.subject} would not qualify as {query.kind}."),
                "unknown": ("Bu varsayım ve kayıtlı kurallar sonucu belirlemeye yetmiyor.",
                            "This assumption and the recorded rules leave the result unknown."),
            }
            if result.status in hypothetical_outcomes:
                reply = hypothetical_outcomes[result.status][en]
            reply = f"{title}\n{condition}.\n\n{reply}"
        if result.gaps:
            label = "Rule options and their unverified sources" if en else (
                "Kural seçenekleri ve doğrulanmamış dayanakları")
            outcomes = ("Yes", "No") if en else ("Evet", "Hayır")
            lines = [label]
            for number, gap in enumerate(result.gaps, 1):
                labels = []
                for condition in gap.missing:
                    kind = condition.label
                    if condition.location:
                        kind = f"inside {kind}" if en else f"{kind} içinde"
                    if condition.negative:
                        kind = f"not {kind}" if en else f"{kind} değil"
                    labels.append(kind)
                lines.append(f"{number}. {query.subject} → {' + '.join(labels)} → {outcomes[gap.denies]}")
                lines.extend(f"   - {note}" for note in gap.evidence)
            return reply + "\n\n" + "\n".join(lines)
        if result.evidence:
            title = "Your notes and rules, unverified" if en else "Notların ve kuralların, doğrulanmadı"
            reply += f"\n\n{title}\n" + "\n".join(f"- {note}" for note in result.evidence)
        return reply
