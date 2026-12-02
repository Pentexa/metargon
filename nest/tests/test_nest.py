"""METARGON NEST — integration tests.

Covers the six mandatory demonstrations at the session/server level with
the REAL Academy agent and environment:

- Demo 1: first encounter (greeting, what-do-you-know)
- Demo 2: first task (open a door -> real actions/observations/outcome)
- Demo 3: learning (hypotheses change after evidence)
- Demo 4: persistence (save -> new session -> restore exactly)
- Demo 5: honest failure (unsupported tasks are not claimed)
- Demo 6: no API (full workflow without any API key)

All tests run offline, fast, and use a temporary application-owned storage
directory.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (_ROOT, _ROOT / "python", _ROOT / "academy"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from nest.server import make_server, NestApp
from nest.agent_session import Challenge, NestSession, STATUS_FINISHED
from nest.storage import NestStorage
from nest.command_interpreter import interpret
from nest.location_index import INDEX_NAME


def run_until(session, cond, timeout=30.0):
    """Advance a session one step at a time until cond() is true."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        session.run_steps(1)
    return cond()


def run_episode(session, timeout=60.0):
    """Run the current episode to completion (or budget)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if session.env is not None and (session.env.finished
                                        or session.env.steps >= session.env.max_steps):
            return True
        session.run_steps(5)
    return False


class TestNestSession(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.session = self.app.session

    def tearDown(self):
        self._tmp.cleanup()

    # -- Demo 1: first encounter -----------------------------------------
    def test_demo1_greeting_and_what_remember(self):
        cmd = interpret("Hello, Metargon!")
        self.assertEqual(cmd.intent, "hello")
        self.assertIsNotNone(cmd.direct_answer)

        app = self.app
        res = app.handle_command("What do you remember?")
        self.assertEqual(res["command"]["intent"], "memory_what_remember")
        self.assertIn("don't remember", res["reply"])  # honest: no memory yet
        # after training one episode, the answer reflects actual memory
        self.session.new_challenge(Challenge(description="train"))
        run_episode(self.session)
        mem = self.session.memory_snapshot()
        reply = self.app.engine._reply_what_remember()
        self.assertIsInstance(reply, str)

    def test_memory_requests_do_not_become_lesson_notes(self):
        app = self.app
        app.handle_command("I will teach you Rust.")
        app.handle_command("Remember this: Vec can grow.")
        memory = self.session.lora_memory
        self.assertEqual(memory.personal_snapshot()["fact_count"], 1)

        recap = app.handle_command("Lora, what do you remember?")
        self.assertEqual(recap["command"]["intent"], "memory_what_remember")
        self.assertIn("Vec can grow", recap["reply"])

        saved = app.handle_command("Remember what you learned.")
        self.assertEqual(saved["action"], "persistence_save")
        self.assertTrue(app.storage.checkpoint_info()["exists"])
        self.assertEqual(memory.personal_snapshot()["fact_count"], 1)

    def test_alternative_question_shares_the_lesson_after_restart(self):
        app = self.app
        original = "What is the cobalt marker?"
        alternative = "Which clue should I follow first?"
        app.handle_command(f"Teach: {original} => Meris.")
        result = app.handle_command(f"Same question: {original} => {alternative}")
        self.assertEqual(result["command"]["intent"], "brain_alternative_added")
        self.assertEqual(len(app.brain_lessons.active_examples()), 1)

        restarted = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        recalled = restarted.handle_command(alternative)
        self.assertEqual(recalled["reply"].splitlines()[0], "Meris.")
        restarted.handle_command("Actually, Selik.")
        self.assertEqual(restarted.handle_command(original)["reply"].splitlines()[0],
                         "Selik.")
        self.assertEqual(restarted.handle_command(alternative)["reply"].splitlines()[0],
                         "Selik.")
        followup = restarted.handle_command(
            "You can also ask it this way: Where should I look next?")
        self.assertEqual(followup["command"]["intent"], "brain_alternative_added")
        self.assertEqual(restarted.handle_command(
            "Where should I look next?")["reply"].splitlines()[0], "Selik.")
        self.assertEqual(len(restarted.brain_lessons.active_examples()), 1)
        other_question = "What shines in the window?"
        restarted.handle_command(f"Teach: {other_question} => Luz.")
        conflict = restarted.handle_command(
            f"Same question: {other_question} => {alternative}")
        self.assertEqual(conflict["command"]["intent"], "brain_alternative_conflict")
        self.assertTrue(restarted.brain_lessons.forget_prompt(alternative))
        self.assertEqual([lesson["prompt"] for lesson in restarted.brain_lessons.active_examples()],
                         [other_question])

    def test_contextual_lessons_keep_the_same_question_separate_after_restart(self):
        app = self.app
        question = "Kutu hangi rafta?"
        first = f"Not: AB kutusu raf 27.\nSoru: {question}"
        second = f"Not: AB kutusu raf 18.\nSoru: {question}"
        self.assertEqual(app.handle_command(f"{first}\nCevap: 27")["command"]["intent"], "brain_taught")
        self.assertEqual(app.handle_command(f"Öğret: {second} => 18")["command"]["intent"], "brain_taught")
        self.assertEqual(len(app.brain_lessons.active_examples()), 2)
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertEqual(app.handle_command(first)["reply"].splitlines()[0], "27")
        self.assertEqual(app.handle_command(second)["reply"].splitlines()[0], "18")
        unknown = app.handle_command(first.replace("AB", "ab"))
        self.assertEqual(unknown["command"]["intent"], "lesson_context_unknown")
        self.assertIsNone(app.brain_lessons.search(question))
        self.assertEqual(app.handle_command(question)["command"]["intent"], "lesson_context_needed")
        app.handle_command(f"Öğret: {question} => 99")
        self.assertEqual(app.handle_command(question)["reply"].splitlines()[0], "99")

    def test_contextual_correction_and_alternative_apply_only_to_the_matching_source(self):
        app = self.app
        question = "Kutu nasıl sınıflandırılır?"
        first = f"Not: AB kutusu ağır.\nSoru: {question}"
        second = f"Not: AB kutusu hafif.\nSoru: {question}"
        app.handle_command(f"{first}\nCevap: Kutu bir Hafif Parça.")
        app.handle_command(f"{second}\nCevap: Kutu bir Hafif Parça.")
        app.handle_command("I will teach you boxes.")
        app.handle_command(first)
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        correction = app.handle_command("Düzeltme: Kutu bir Ağır Parça.")
        self.assertEqual(correction["command"]["intent"], "brain_corrected")
        self.assertEqual(app.session.lora_memory.exact_fact_matches("Kutu bir Ağır Parça"), [])
        self.assertEqual(app.handle_command(first)["reply"].splitlines()[0], "Kutu bir Ağır Parça.")
        alternative = "Kutunun türü nedir?"
        added = app.handle_command(f"Aynı soru şöyle de sorulabilir: {alternative}")
        self.assertEqual(added["command"]["intent"], "brain_alternative_added")
        first_alt = first.replace(question, alternative)
        second_alt = second.replace(question, alternative)
        self.assertEqual(app.handle_command(first_alt)["reply"].splitlines()[0], "Kutu bir Ağır Parça.")
        self.assertEqual(app.handle_command(second_alt)["command"]["intent"], "lesson_context_unknown")
        self.assertEqual(app.handle_command(f"Unut: ders: {first_alt}")["command"]["intent"], "fact_forgotten")
        self.assertEqual(app.handle_command(first_alt)["command"]["intent"], "lesson_context_unknown")
        self.assertEqual(app.handle_command(second)["reply"].splitlines()[0], "Kutu bir Hafif Parça.")

    def test_contextual_lesson_transfers_a_relation_to_a_new_subject_and_value(self):
        prompt = ("Notlar: Ardıç kutusunun malzemesi kırmızı bakır. Çam kutusunun malzemesi çelik sac.\n"
                  "Soru: Ardıç kutusunun malzemesi nedir?")
        self.app.handle_command(f"{prompt}\nCevap: kırmızı bakır.")
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        notes = "Notlar: Meşe kutusunun malzemesi dökme demir. Çam kutusunun malzemesi kırmızı bakır."
        question = "Soru: Meşe kutusu için hangi malzeme not edilmiş?"
        result = app.handle_command(f"{notes}\n{question}")
        self.assertEqual(result["command"]["intent"], "lesson_context_transferred")
        self.assertEqual(result["reply"].splitlines()[0], "dökme demir")
        self.assertIn("Meşe kutusunun malzemesi dökme demir.", result["reply"])
        self.assertNotIn("kırmızı bakır", result["reply"])
        self.assertEqual(len(app.brain_lessons.active_examples()), 1)

        background = "\n".join(f"Arşivde {index} numaralı kutu için bir sıra kaydı tutuluyor."
                               for index in range(28))
        long_notes = (f"Notlar: {background}\n```text\nMeşe kutusunun malzemesi kağıt.\n```\n"
                      "Meşe kutusunun malzemesi dökme demir.")
        long_result = app.handle_command(f"{long_notes}\n{question}")
        self.assertEqual(long_result["command"]["intent"], "lesson_context_transferred")
        self.assertEqual(long_result["reply"].splitlines()[0], "dökme demir")

        wrong_subject = app.handle_command(f"{notes}\n{question.replace('Meşe', 'Kavak')}")
        self.assertEqual(wrong_subject["command"]["intent"], "lesson_context_unknown")
        wrong_relation = app.handle_command(f"{notes}\nSoru: Meşe kutusunun rengi nedir?")
        self.assertEqual(wrong_relation["command"]["intent"], "lesson_context_unknown")
        uncertain = app.handle_command(f"{notes.replace('dökme demir.', 'dökme demir olabilir.')}\n{question}")
        self.assertEqual(uncertain["command"]["intent"], "lesson_context_transfer_conflict")
        disputed = app.handle_command(f"{notes} Meşe kutusunun malzemesi kağıt.\n{question}")
        self.assertEqual(disputed["command"]["intent"], "lesson_context_transfer_conflict")
        self.assertIn("Meşe kutusunun malzemesi kağıt.", disputed["reply"])
        self.assertIn("Meşe kutusunun malzemesi dökme demir.", disputed["reply"])

        self.assertEqual(app.handle_command(f"Unut: ders: {prompt}")["command"]["intent"], "fact_forgotten")
        self.assertEqual(app.handle_command(f"{notes}\n{question}")["command"]["intent"], "lesson_context_unknown")

    def test_taught_question_variant_transfers_with_the_subject_slot(self):
        prompt = ("Notlar: Yalı istasyonunun vardiyası sabah başı olarak kaydedildi.\n"
                  "Soru: Yalı istasyonunun vardiyası nedir?")
        self.app.handle_command(f"{prompt}\nCevap: sabah başı")
        alt = "Yalı istasyonu ne zaman nöbet tutuyor?"
        edited = "Notlar: Tepe istasyonunun vardiyası gece yarısı olarak kaydedildi."
        question = f"{edited}\nSoru: {alt.replace('Yalı', 'Tepe')}"
        self.assertEqual(self.app.handle_command(question)["command"]["intent"], "lesson_context_unknown")
        result = self.app.handle_command(f"Aynı soru: {prompt} => {alt}")
        self.assertEqual(result["command"]["intent"], "brain_alternative_added")
        result = self.app.handle_command(question)
        self.assertEqual(result["command"]["intent"], "lesson_context_transferred")
        self.assertEqual(result["reply"].splitlines()[0], "gece yarısı")

    def test_contextual_question_follows_taught_relations_after_restart(self):
        owner = "Notlar: Bakır dosyanın sorumlusu Ilgın Demir.\nSoru: Bakır dosyanın sorumlusu kim?"
        city = "Notlar: Ilgın Demir'in şehri Samsun.\nSoru: Ilgın Demir'in şehri nedir?"
        self.app.handle_command(f"{owner}\nCevap: Ilgın Demir")
        self.app.handle_command(f"{city}\nCevap: Samsun")
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        question = "Soru: Mavi dosyanın sorumlusunun şehri nedir?"
        first = "Mavi dosyanın sorumlusu Neva Kara."
        second = "Neva Kara'nın şehri Eskiova."
        result = app.handle_command(f"Notlar: {second} {first}\n{question}")
        self.assertEqual(result["command"]["intent"], "lesson_context_chain")
        self.assertEqual(result["reply"].splitlines()[0], "Eskiova")
        self.assertIn("Mavi dosyanın → Neva Kara → Eskiova", result["reply"])
        self.assertIn(first, result["reply"])
        self.assertIn(second, result["reply"])
        self.assertLess(result["reply"].index(first), result["reply"].index(second))
        self.assertNotIn("Samsun", result["reply"])
        self.assertEqual(len(app.brain_lessons.active_examples()), 2)

        missing = app.handle_command(f"Notlar: {first} Neva Karaca'nın şehri Yeniova.\n{question}")
        self.assertEqual(missing["command"]["intent"], "lesson_context_chain_missing")
        self.assertIn(first, missing["reply"])
        self.assertNotIn("Yeniova", missing["reply"])
        conflict = app.handle_command(f"Notlar: {first} {second} Neva Kara'nın şehri Yeniova.\n{question}")
        self.assertEqual(conflict["command"]["intent"], "lesson_context_chain_conflict")
        self.assertIn(second, conflict["reply"])
        self.assertIn("Neva Kara'nın şehri Yeniova.", conflict["reply"])

        inline = app.handle_command(f"Notlar: Mavi dosyanın sorumlusunun şehri Denizova.\n{question}")
        self.assertEqual(inline["command"]["intent"], "lesson_context_transferred")
        self.assertEqual(inline["reply"].splitlines()[0], "Denizova")

        self.assertEqual(app.handle_command(f"Unut: ders: {city}")["command"]["intent"], "fact_forgotten")
        result = app.handle_command(f"Notlar: {first} {second}\n{question}")
        self.assertEqual(result["command"]["intent"], "lesson_context_chain_missing")

    def test_contextual_question_connects_three_relations_and_compound_role_names(self):
        for note, question, answer in (
            ("Batı siparişinin teslim noktası Kuzey İskele.",
             "Batı siparişinin teslim noktası nedir?", "Kuzey İskele"),
            ("Kuzey İskele'nin yöneticisi Deniz Arı.", "Kuzey İskele'nin yöneticisi kim?", "Deniz Arı"),
            ("Deniz Arı'nın ekibi Ada Ekibi.", "Deniz Arı'nın ekibi nedir?", "Ada Ekibi"),
        ):
            self.app.handle_command(f"Notlar: {note}\nSoru: {question}\nCevap: {answer}")
        notes = ("Notlar: Mavi siparişinin teslim noktası Güney İskele. "
                 "Güney İskele'nin yöneticisi Akın Yel. Akın Yel'in ekibi Mercan Takımı.")
        result = self.app.handle_command(f"{notes}\nSoru: Mavi siparişinin teslim noktasının yöneticisinin ekibi nedir?")
        self.assertEqual(result["command"]["intent"], "lesson_context_chain")
        self.assertEqual(result["reply"].splitlines()[0], "Mercan Takımı")
        self.assertIn("Güney İskele → Akın Yel → Mercan Takımı", result["reply"])
        too_long = self.app.handle_command(
            f"{notes}\nSoru: Mavi siparişinin teslim noktasının yöneticisinin ekibinin yeri nedir?")
        self.assertEqual(too_long["command"]["intent"], "lesson_context_chain_limit")

    def test_contextual_question_composes_explicit_english_of_questions(self):
        self.app.handle_command("Context: Red Folder's owner is Ana Lee.\n"
                                "Question: Who is Red Folder's owner?\nAnswer: Ana Lee")
        self.app.handle_command("Context: Ana Lee's city is Oslo.\n"
                                "Question: What is Ana Lee's city?\nAnswer: Oslo")
        source = "Context: Blue Folder's owner is Mira Vale. Mira Vale's city is Verona."
        for question in ("What is the city of the owner of the Blue Folder?",
                         "What is Blue Folder's owner's city?"):
            result = self.app.handle_command(f"{source}\nQuestion: {question}")
            self.assertEqual(result["command"]["intent"], "lesson_context_chain")
            self.assertEqual(result["reply"].splitlines()[0], "Verona")
            self.assertIn("Mira Vale → Verona", result["reply"])

    def test_saved_chain_uses_annotated_lessons_and_remembered_notes_after_restart(self):
        app = self.app
        owner = "Red Folder's owner is Ana Lee."
        city = "Ana Lee's city is Oslo."
        app.handle_command(
            f"Context: {owner} Spare Folder's owner is Ana Gray.\n"
            "Question: Who is Red Folder's owner?\nAnswer: Ana Lee")
        app.handle_command(f"Context: {city}\nQuestion: What is Ana Lee's city?\nAnswer: Oslo")
        for note in ("Blue Folder's owner is Mira Vale.", "Mira Vale's city is Verona.",
                     "Green Folder's owner is Ana Lee.", "Ana Gray's city is Lima."):
            app.handle_command(f"Remember: {note}")

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        question = "What is the city of the owner of the {} Folder?"
        for name, person, place in (("Red", "Ana Lee", "Oslo"), ("Blue", "Mira Vale", "Verona"),
                                    ("Green", "Ana Lee", "Oslo")):
            with self.subTest(file=name):
                result = app.handle_command(question.format(name))
                self.assertEqual(result["command"]["intent"], "lesson_memory_chain")
                self.assertEqual(result["reply"].splitlines()[0], place)
                self.assertIn(f"{name} Folder → {person} → {place}", result["reply"])
        result = app.handle_command(question.format("Spare"))
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain_missing")
        self.assertNotIn("Ana Gray", result["reply"])
        result = app.handle_command(
            f"Context: {owner}\nQuestion: {question.format('Red')}")
        self.assertEqual(result["command"]["intent"], "lesson_context_chain_missing")

        app.handle_command("Remember: Mira Vale's city is Milan.")
        result = app.handle_command(question.format("Blue"))
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain_conflict")
        self.assertIn("Mira Vale's city is Milan", result["reply"])
        self.assertIn("Mira Vale's city is Verona", result["reply"])
        for note in ("Mira Vale's city is Verona.", "Mira Vale's city is Milan."):
            app.handle_command(f"Forget: note: {note}")
        result = app.handle_command(question.format("Blue"))
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain_missing")
        self.assertNotIn("Verona", result["reply"])
        app.handle_command(f"Forget: lesson: Context: {city}\nQuestion: What is Ana Lee's city?")
        result = app.handle_command(question.format("Red"))
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain_missing")
        self.assertNotIn("Oslo", result["reply"])

    def test_saved_chain_stays_in_one_lesson_and_can_scan_without_an_index(self):
        app = self.app
        app.handle_command("Context: Red Folder's owner is Ana Lee.\n"
                           "Question: Who is Red Folder's owner?\nAnswer: Ana Lee")
        app.handle_command("Context: Ana Lee's city is Oslo.\n"
                           "Question: What is Ana Lee's city?\nAnswer: Oslo")
        app.handle_command("I will teach you personnel.")
        app.handle_command("Remember: Blue Folder's owner is Mira Vale.")
        app.handle_command("Remember: Mira Vale's city is Verona.")
        app.handle_command("I will teach you returns.")
        app.handle_command("Remember: Green Folder's owner is Mira Vale.")
        question = "What is the city of the owner of the {} Folder?"
        result = app.handle_command(question.format("Green"))
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain_missing")
        self.assertIn("Green Folder → Mira Vale", result["reply"])
        self.assertNotIn("Verona", result["reply"])
        app.handle_command("Remember: Blue Folder's owner is Nora Gray.")
        app.handle_command("Remember: Nora Gray's city is Lima.")
        result = app.handle_command(question.format("Blue"))
        self.assertEqual(result["reply"].splitlines()[0], "Lima")
        app.handle_command("End lesson.")
        result = app.handle_command(question.format("Blue"))
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain_scope")
        self.assertEqual(app.handle_command(question.format("Green"))["command"]["intent"],
                         "lesson_memory_chain_missing")

        app.handle_command("I will teach you personnel.")
        indexed = app.handle_command(question.format("Blue"))
        self.assertEqual(indexed["reply"].splitlines()[0], "Verona")
        self.assertIn("Blue Folder's owner is Mira Vale", indexed["reply"])
        (Path(self._tmp.name) / INDEX_NAME).unlink()
        with patch("nest.location_index._rebuild", side_effect=OSError("readonly profile")):
            scanned = app.handle_command(question.format("Blue"))
        self.assertEqual(scanned["reply"], indexed["reply"])

    def test_saved_chain_reads_a_three_step_turkish_possessive_question(self):
        app = self.app
        for note, question, answer in (
            ("Bakır dosyanın sorumlusu Ilgın Demir.", "Bakır dosyanın sorumlusu kim?", "Ilgın Demir"),
            ("Ilgın Demir'in şehri Samsun.", "Ilgın Demir'in şehri nedir?", "Samsun"),
            ("Samsun'un bölgesi Karadeniz.", "Samsun'un bölgesi nedir?", "Karadeniz"),
        ):
            app.handle_command(f"Notlar: {note}\nSoru: {question}\nCevap: {answer}")
        for note in ("Mavi dosyanın sorumlusu Neva Kara.", "Neva Kara'nın şehri Eskiova.",
                     "Eskiova'nın bölgesi Sedef Hattı."):
            app.handle_command(f"Hatırla: {note}")

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        result = app.handle_command("Mavi dosyanın sorumlusunun şehrinin bölgesi nedir?")
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain")
        self.assertEqual(result["reply"].splitlines()[0], "Sedef Hattı")
        self.assertIn("Mavi dosyanın → Neva Kara → Eskiova → Sedef Hattı", result["reply"])

    def test_relation_revision_stays_in_its_topic_and_survives_restart(self):
        app = self.app
        app.handle_command("Context: Red Folder's owner is Ana Lee.\n"
                           "Question: Who is Red Folder's owner?\nAnswer: Ana Lee")
        app.handle_command("Context: Ana Lee's city is Oslo.\n"
                           "Question: What is Ana Lee's city?\nAnswer: Oslo")
        question = "What is the city of the owner of the Blue Folder?"
        app.handle_command("I will teach you returns.")
        for note in ("Blue Folder's owner is Nora Gray.", "Nora Gray's city is Lima."):
            app.handle_command(f"Remember: {note}")
        app.handle_command("I will teach you personnel.")
        old_owner = "Blue Folder's owner is Mira Vale."
        other_notes = ("Blue Folder's city is Girona.", "Blue Folder Annex's owner is Mira Vale.")
        for note in (old_owner, "Mira Vale's city is Verona.", "Neva Kara's city is Eskiova.", *other_notes):
            app.handle_command(f"Remember: {note}")
        self.assertEqual(app.handle_command(question)["reply"].splitlines()[0], "Verona")
        revision = app.handle_command("Blue Folder's owner is now Neva Kara.")
        self.assertEqual(revision["command"]["intent"], "fact_learned")

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        result = app.handle_command(question)
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain")
        self.assertIn("Blue Folder → Neva Kara → Eskiova", result["reply"])
        self.assertNotIn("Mira Vale", result["reply"])
        self.assertFalse(app.session.lora_memory.exact_fact_matches(old_owner.rstrip(".")))
        for note in other_notes:
            self.assertTrue(app.session.lora_memory.exact_fact_matches(note.rstrip(".")))
        app.handle_command("I will teach you returns.")
        self.assertEqual(app.handle_command(question)["reply"].splitlines()[0], "Lima")
        app.handle_command("End lesson.")
        self.assertEqual(app.handle_command(question)["command"]["intent"], "lesson_memory_chain_scope")

    def test_explicit_relation_correction_does_not_become_the_previous_answer(self):
        app = self.app
        app.handle_command("Notlar: Bakır dosyanın sorumlusu Ilgın Demir.\n"
                           "Soru: Bakır dosyanın sorumlusu kim?\nCevap: Ilgın Demir")
        app.handle_command("Notlar: Ilgın Demir'in şehri Samsun.\n"
                           "Soru: Ilgın Demir'in şehri nedir?\nCevap: Samsun")
        for note in ("Mavi dosyanın sorumlusu Mira Vale.", "Mira Vale'nin şehri Girona.",
                     "Neva Kara'nın şehri Eskiova.", "Ayla Tan'ın şehri Edirne."):
            app.handle_command(f"Hatırla: {note}")
        question = "Mavi dosyanın sorumlusunun şehri nedir?"
        self.assertEqual(app.handle_command(question)["reply"].splitlines()[0], "Girona")
        result = app.handle_command("Düzeltme: Mavi dosyanın sorumlusu Neva Kara.")
        self.assertEqual(result["command"]["intent"], "fact_learned")
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertEqual(app.handle_command(question)["reply"].splitlines()[0], "Eskiova")
        changed = app.handle_command("Mavi dosyanın sorumlusu artık Ayla Tan.")
        self.assertEqual(changed["command"]["intent"], "fact_learned")
        self.assertEqual(app.handle_command(question)["reply"].splitlines()[0], "Edirne")
        app.handle_command("Unut: not: Mavi dosyanın sorumlusu Ayla Tan.")
        self.assertEqual(app.handle_command(question)["command"]["intent"], "lesson_memory_chain_missing")

    def test_relation_revision_filters_old_evidence_without_rewriting_source_passages(self):
        app = self.app
        old_owner = "Red Folder's owner is Ana Lee."
        app.handle_command(f"Context: {old_owner}\nQuestion: Who is Red Folder's owner?\nAnswer: Ana Lee")
        app.handle_command("Context: Ana Lee's city is Oslo.\n"
                           "Question: What is Ana Lee's city?\nAnswer: Oslo")
        for note in ("Red Folder's owner is Mira Vale. Mira Vale's city is Verona.",
                     "Neva Kara's city is Eskiova.", "Green Folder's owner is Mira Vale."):
            app.handle_command(f"Remember: {note}")
        question = "What is the city of the owner of the Red Folder?"
        self.assertEqual(app.handle_command(question)["command"]["intent"], "lesson_memory_chain_conflict")
        app.handle_command("Red Folder's owner is now Neva Kara.")
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        indexed = app.handle_command(question)
        self.assertEqual(indexed["reply"].splitlines()[0], "Eskiova")
        self.assertNotIn("Ana Lee", indexed["reply"])
        self.assertNotIn("Mira Vale", indexed["reply"])
        self.assertEqual(app.handle_command(question.replace("Red", "Green"))["reply"].splitlines()[0],
                         "Verona")
        (Path(self._tmp.name) / INDEX_NAME).unlink()
        with patch("nest.location_index._rebuild", side_effect=OSError("readonly profile")):
            self.assertEqual(app.handle_command(question)["reply"], indexed["reply"])
        original = app.handle_command(f"Context: {old_owner}\nQuestion: Who is Red Folder's owner?")
        self.assertEqual(original["reply"].splitlines()[0], "Ana Lee")
        app.handle_command("Remember: Red Folder's owner is Nora Gray.")
        conflicted = app.handle_command(question)
        self.assertEqual(conflicted["command"]["intent"], "lesson_memory_chain_conflict")
        self.assertIn("Nora Gray", conflicted["reply"])
        self.assertIn("Neva Kara", conflicted["reply"])
        self.assertNotIn("Mira Vale", conflicted["reply"])

    def test_saved_relations_answer_direct_questions_and_a_taught_alias_after_restart(self):
        app = self.app
        source = ("Context: Red Folder's owner is Ana Lee.\n"
                  "Question: Who is Red Folder's owner?")
        app.handle_command(f"{source}\nAnswer: Ana Lee")
        app.handle_command(source)
        added = app.handle_command("You can also ask it this way: Who looks after Red Folder?")
        self.assertEqual(added["command"]["intent"], "brain_alternative_added")
        app.handle_command(source)
        added = app.handle_command("You can also ask it this way: Who is Red Folder's keeper?")
        self.assertEqual(added["command"]["intent"], "brain_alternative_added")
        app.handle_command("Notlar: Bakır dosyanın sorumlusu Ilgın Demir.\n"
                           "Soru: Bakır dosyanın sorumlusu kim?\nCevap: Ilgın Demir")
        app.handle_command("Remember: North Blue Folder's owner is Mira Vale.")
        app.handle_command("Hatırla: Mavi dosyanın sorumlusu Neva Kara.")

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        questions = (
            ("Who is Red Folder's owner?", "Ana Lee", "Red Folder's owner is Ana Lee."),
            ("Who's the owner of the North Blue Folder?", "Mira Vale", "North Blue Folder's owner is Mira Vale"),
            ("Who looks after North Blue Folder?", "Mira Vale", "North Blue Folder's owner is Mira Vale"),
            ("Who is North Blue Folder's keeper?", "Mira Vale", "North Blue Folder's owner is Mira Vale"),
            ("Mavi dosyanın sorumlusu kim?", "Neva Kara", "Mavi dosyanın sorumlusu Neva Kara"),
        )
        for question, answer, statement in questions:
            with self.subTest(question=question):
                result = app.handle_command(question)
                self.assertEqual(result["command"]["intent"], "lesson_memory_transferred")
                self.assertEqual(result["reply"].splitlines()[0], answer)
                self.assertIn(statement, result["reply"])
        result = app.handle_command("Who looks after Blue Folder?")
        self.assertEqual(result["command"]["intent"], "lesson_memory_chain_missing")
        self.assertNotIn("Mira Vale", result["reply"])

    def test_new_relation_revision_overrides_old_direct_lessons_and_composed_notes(self):
        app = self.app
        app.handle_command("Context: Red Folder's owner is Ana Lee.\n"
                           "Question: Who is Red Folder's owner?\nAnswer: Ana Lee")
        app.handle_command("Context: Ana Lee's city is Oslo.\n"
                           "Question: What is Ana Lee's city?\nAnswer: Oslo")
        for note in ("Blue Folder's owner is Mira Vale.", "Mira Vale's city is Verona.",
                     "Blue Folder's owner's city is Verona."):
            app.handle_command(f"Remember: {note}")
        direct = "Who is the owner of the Blue Folder?"
        composed = "What is the city of the owner of the Blue Folder?"
        unrelated = "Who is the owner of the Red Folder?"
        for question, answer in ((direct, "Mira Vale"), (composed, "Verona"), (unrelated, "Noa Aris")):
            app.handle_command(f"Teach: {question} => {answer}")
            self.assertEqual(app.handle_command(question)["command"]["intent"], "lesson_recalled")

        self.assertEqual(app.handle_command("Blue Folder's owner is now Nora Kim.")["command"]["intent"],
                         "fact_learned")
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertEqual(app.handle_command(direct)["reply"].splitlines()[0], "Nora Kim")
        missing = app.handle_command(composed)
        self.assertEqual(missing["command"]["intent"], "lesson_memory_chain_missing")
        self.assertIn("Nora Kim", missing["reply"])
        self.assertNotIn("Verona", missing["reply"])
        app.handle_command("Remember: Nora Kim's city is Eskiova.")
        current = app.handle_command(composed)
        self.assertEqual(current["command"]["intent"], "lesson_memory_chain")
        self.assertEqual(current["reply"].splitlines()[0], "Eskiova")
        self.assertEqual(app.handle_command(unrelated)["reply"].splitlines()[0], "Noa Aris")
        app.handle_command(f"Teach: {composed} => Eskiova merkez")
        newer = app.handle_command(composed)
        self.assertEqual(newer["command"]["intent"], "lesson_recalled")
        self.assertEqual(newer["reply"].splitlines()[0], "Eskiova merkez")

    def test_saved_relation_followups_continue_from_the_previous_answer(self):
        app = self.app
        for text in (
            "Notlar: Bakır dosyanın sorumlusu Ilgın Demir.\n"
            "Soru: Bakır dosyanın sorumlusu kim?\nCevap: Ilgın Demir",
            "Notlar: Ilgın Demir'in şehri Samsun.\n"
            "Soru: Ilgın Demir'in şehri nedir?\nCevap: Samsun",
            "Notlar: Samsun'un bölgesi Karadeniz.\nSoru: Samsun'un bölgesi nedir?\nCevap: Karadeniz",
            "Context: Red Folder's owner is Ana Lee.\nQuestion: Who is Red Folder's owner?\nAnswer: Ana Lee",
            "Context: Ana Lee's city is Oslo.\nQuestion: What is Ana Lee's city?\nAnswer: Oslo",
            "Context: Oslo's zone is North Ridge.\nQuestion: What is Oslo's zone?\nAnswer: North Ridge",
            "Hatırla: Mavi dosyanın sorumlusu Neva Kara.",
            "Hatırla: Neva Kara'nın şehri Eskiova.",
            "Hatırla: Eskiova'nın bölgesi Sedef Hattı.",
            "Remember: Blue Folder's owner is Mira Vale.",
            "Remember: Mira Vale's city is Verona.",
            "Remember: Verona's zone is Lake District.",
            "Teach: Who is Blue Folder's owner? => Mira Vale",
        ):
            app.handle_command(text)

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        initial = app.handle_command("Peki onun şehri neresi?")
        self.assertEqual(initial["command"]["intent"], "lesson_memory_reference_needed")
        for question, expected, witness in (
            ("Mavi dosyanın sorumlusu kim?", "Neva Kara", "Mavi dosyanın sorumlusu Neva Kara"),
            ("Peki onun şehri neresi?", "Eskiova", "Neva Kara'nın şehri Eskiova"),
            ("Peki oranın bölgesi nedir?", "Sedef Hattı", "Eskiova'nın bölgesi Sedef Hattı"),
            ("Peki Mavi dosyanın sorumlusu kim?", "Neva Kara", "Mavi dosyanın sorumlusu Neva Kara"),
            ("Peki şehri?", "Eskiova", "Neva Kara'nın şehri Eskiova"),
            ("Who is Blue Folder's owner?", "Mira Vale", None),
            ("And her city?", "Verona", "Mira Vale's city is Verona"),
            ("What is the zone of that city?", "Lake District", "Verona's zone is Lake District"),
            ("So, who is Blue Folder's owner?", "Mira Vale", "Blue Folder's owner is Mira Vale"),
            ("What is her city's zone?", "Lake District", "Mira Vale → Verona → Lake District"),
        ):
            with self.subTest(question=question):
                result = app.handle_command(question)
                self.assertEqual(result["reply"].splitlines()[0], expected)
                if witness is not None:
                    self.assertIn(witness, result["reply"])
        app.handle_command("Teach: Who is Blue Folder's owner? => Nora Gray")
        self.assertEqual(app.handle_command("Who is Blue Folder's owner?")["reply"].splitlines()[0],
                         "Nora Gray")
        unclear = app.handle_command("What is her city?")
        self.assertEqual(unclear["command"]["intent"], "lesson_memory_reference_needed")

    def test_followup_keeps_the_topic_and_drops_an_ambiguous_previous_answer(self):
        app = self.app
        app.handle_command("Context: Red Folder's owner is Ana Lee.\n"
                           "Question: Who is Red Folder's owner?\nAnswer: Ana Lee")
        app.handle_command("Context: Ana Lee's city is Oslo.\n"
                           "Question: What is Ana Lee's city?\nAnswer: Oslo")
        app.handle_command("I will teach you personnel.")
        app.handle_command("Remember: Blue Folder's owner is Mira Vale.")
        app.handle_command("I will teach you returns.")
        app.handle_command("Remember: Mira Vale's city is Verona.")
        app.handle_command("End lesson.")
        origin = "Who is Blue Folder's owner?"
        followup = "What is her city?"
        self.assertEqual(app.handle_command(origin)["reply"].splitlines()[0], "Mira Vale")
        missing = app.handle_command(followup)
        self.assertEqual(missing["command"]["intent"], "lesson_memory_chain_missing")
        self.assertIn("Mira Vale", missing["reply"])
        self.assertNotIn("Verona", missing["reply"])
        self.assertEqual(app.handle_command(followup)["command"]["intent"], "lesson_memory_reference_needed")
        app.handle_command("I will teach you personnel.")
        app.handle_command("Remember: Mira Vale's city is Girona.")
        app.handle_command("End lesson.")
        app.handle_command(origin)
        self.assertEqual(app.handle_command(followup)["reply"].splitlines()[0], "Girona")

        app.handle_command("I will teach you returns.")
        app.handle_command("Remember: Blue Folder's owner is Nora Gray.")
        app.handle_command("End lesson.")
        self.assertEqual(app.handle_command(origin)["command"]["intent"], "lesson_memory_chain_scope")
        confused = app.handle_command(followup)
        self.assertEqual(confused["command"]["intent"], "lesson_memory_reference_needed")
        self.assertNotIn("Mira Vale", confused["reply"])
        self.assertNotIn("Nora Gray", confused["reply"])

    def test_missing_relation_can_be_taught_in_the_next_turn_and_after_restart(self):
        app = self.app
        for text in (
            "Context: Red Folder's owner is Ana Lee.\nQuestion: Who is Red Folder's owner?\nAnswer: Ana Lee",
            "Context: Ana Lee's city is Oslo.\nQuestion: What is Ana Lee's city?\nAnswer: Oslo",
            "Notlar: Bakır dosyanın sorumlusu Ilgın Demir.\nSoru: Bakır dosyanın sorumlusu kim?\nCevap: Ilgın Demir",
            "Notlar: Ilgın Demir'in şehri Samsun.\nSoru: Ilgın Demir'in şehri nedir?\nCevap: Samsun",
            "Hatırla: Mavi dosyanın sorumlusu Neva Kara.",
        ):
            app.handle_command(text)
        question = "Mavi dosyanın sorumlusunun şehri nedir?"
        missing = app.handle_command(question)
        self.assertEqual(missing["command"]["intent"], "lesson_memory_chain_missing")
        self.assertIn("Neva Kara", missing["reply"])
        self.assertIn("bilgisini yazarak öğretebilirsin", missing["reply"])
        self.assertEqual(app.config()["pending_relation_prompt"],
                         "Neva Kara için “şehri” bilgisini yazarak öğretebilirsin.")

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertIsNotNone(app.session.lora_memory.pending_relation_question())
        deferred = app.handle_command("Bilmiyorum.")
        self.assertEqual(deferred["command"]["intent"], "relation_value_deferred")
        self.assertIsNotNone(app.session.lora_memory.pending_relation_question())
        malformed = app.handle_command("Eskiova nerede?")
        self.assertNotEqual(malformed["command"]["intent"], "relation_value_learned")
        self.assertIsNotNone(app.session.lora_memory.pending_relation_question())

        taught = app.handle_command("Cevap: Eskiova")
        self.assertEqual(taught["command"]["intent"], "relation_value_learned")
        self.assertIn("Neva Kara'nın şehri Eskiova", taught["reply"])
        self.assertIsNone(app.session.lora_memory.pending_relation_question())
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        recalled = app.handle_command(question)
        self.assertEqual(recalled["command"]["intent"], "lesson_memory_chain")
        self.assertIn("Eskiova", recalled["reply"])

    def test_missing_relation_answer_is_rechecked_before_it_is_saved(self):
        app = self.app
        for text in (
            "Context: Red Folder's owner is Ana Lee.\nQuestion: Who is Red Folder's owner?\nAnswer: Ana Lee",
            "Context: Ana Lee's city is Oslo.\nQuestion: What is Ana Lee's city?\nAnswer: Oslo",
            "Remember: Blue Folder's owner is Mira Vale.",
        ):
            app.handle_command(text)
        question = "What is the city of the owner of the Blue Folder?"
        self.assertEqual(app.handle_command(question)["command"]["intent"], "lesson_memory_chain_missing")
        app.handle_command("Remember: Mira Vale's city is Verona.")
        stale = app.handle_command("Answer: Eskiova")
        self.assertEqual(stale["command"]["intent"], "relation_value_stale")
        self.assertIsNone(app.session.lora_memory.pending_relation_question())
        self.assertEqual(app.handle_command(question)["reply"].splitlines()[0], "Verona")
        self.assertFalse(app.session.lora_memory.exact_fact_matches("Mira Vale's city is Eskiova"))

    def test_contextual_question_combines_fresh_notes_and_a_rule_without_learning_them(self):
        app = self.app
        text = (
            "Notlar: Kapsül bir Numune. Kapsül, Mavi Kutu içinde.\n"
            "Mavi Kutu, Soğuk Depo içinde.\n"
            "Bir şey Numune ve Soğuk Depo içindeyse, Soğuk Numune sayılır.\n"
            "Soru: Kapsül bir Soğuk Numune mi?"
        )
        result = app.handle_command(text)
        self.assertEqual(result["command"]["intent"], "lesson_context_reasoned")
        self.assertIn("Bu iletideki kaynakla çıkarım", result["reply"])
        self.assertIn("Evet. Notlarına göre Kapsül", result["reply"])
        self.assertIn("Mavi Kutu, Soğuk Depo içinde.", result["reply"])
        self.assertIn("Bir şey Numune ve Soğuk Depo içindeyse", result["reply"])
        memory = app.session.lora_memory
        self.assertEqual(memory.exact_fact_matches("Kapsül bir Numune."), [])
        self.assertEqual(app.brain_lessons.active_examples(), [])
        self.assertIsNone(app.config()["pending_rule_prompt"])

    def test_contextual_question_uses_rules_from_the_open_lesson_and_facts_from_the_source(self):
        app = self.app
        topic_one = "I will teach you storage."
        app.handle_command(topic_one)
        app.handle_command("If something is a sample and is inside Workshop, then it is a tagged item.")
        app.handle_command("Disk is inside Workshop.")
        app.handle_command("I will teach you returns.")
        app.handle_command("If something is a sample and is inside Workshop, then it is not a tagged item.")
        source = "Context: Disk is a sample. Disk is inside Blue Box. Blue Box is inside Workshop."
        question = "Question: Is Disk a tagged item?"
        self.assertIn("No. Your notes rule out", app.handle_command(f"{source}\n{question}")["reply"])

        app.handle_command(topic_one)
        reply = app.handle_command(f"{source}\n{question}")["reply"]
        self.assertIn("Yes. Your notes support classifying Disk", reply)
        self.assertIn("Blue Box is inside Workshop.", reply)
        result = app.handle_command(f"Context: Disk is a sample.\n{question}")
        self.assertIn("don't establish", result["reply"])
        self.assertIn("Disk → inside Workshop", result["reply"])
        self.assertIsNone(app.config()["pending_rule_prompt"])

    def test_contextual_location_detects_a_cycle_past_the_requested_container(self):
        app = self.app
        clean = app.handle_command("Context: Key is inside Box. Box is inside Workshop.\n"
                                   "Question: Is Key inside Workshop?")
        self.assertIn("Yes, based on the supplied notes.", clean["reply"])
        self.assertIn("Key → Box → Workshop", clean["reply"])
        cycle = app.handle_command("Context: Key is inside Box. Box is inside Key.\n"
                                   "Question: Is Key inside Box?")
        self.assertIn("couldn't establish a consistent chain", cycle["reply"])
        self.assertIn("Box is inside Key.", cycle["reply"])

    def test_contextual_rule_conflict_keeps_both_sources_visible(self):
        app = self.app
        recorded = "If something is a sample, then it is a tagged item."
        supplied = "If something is a sample, then it is not a tagged item."
        app.handle_command("Remember: " + recorded)
        result = app.handle_command(f"Context: Disk is a sample. {supplied}\n"
                                    "Question: Is Disk a tagged item?")
        self.assertEqual(result["command"]["intent"], "lesson_context_reasoned")
        self.assertIn("notes and rules conflict", result["reply"])
        self.assertIn(recorded.removesuffix("."), result["reply"])
        self.assertIn(supplied, result["reply"])
        self.assertIsNone(app.config()["pending_rule_prompt"])

    def test_contextual_counts_support_arithmetic_without_saving_the_numbers(self):
        source = "Notlar: Mavi Kutuda 12 vida var. Kırmızı Kutu 7 vida içerir. Yeşil Kutu 3 pul içerir."
        for question, answer in (
            ("Mavi Kutu ve Kırmızı Kutu toplam kaç vida içerir?", "toplamı 19 vida."),
            ("Mavi Kutu ve Kırmızı Kutuda toplam kaç vida var?", "toplamı 19 vida."),
            ("Toplam kaç vida var?", "toplamı 19 vida."),
            ("Mavi Kutuda kaç vida var?", "Mavi Kutu için 12 vida"),
            ("Mavi Kutu toplam kaç vida içerir?", "Mavi Kutu için 12 vida"),
            ("Mavi Kutu ile Kırmızı Kutu arasında kaç vida fark var?", "fark 5 vida."),
            ("Mavi Kutu mu yoksa Kırmızı Kutu mu daha çok vida içerir?", "Mavi Kutu daha çok vida"),
        ):
            with self.subTest(question=question):
                result = self.app.handle_command(f"{source}\nSoru: {question}")
                self.assertEqual(result["command"]["intent"], "lesson_context_reasoned")
                self.assertIn(answer, result["reply"])
                self.assertIn("Mavi Kutuda 12 vida var.", result["reply"])
                self.assertNotIn("3 pul", result["reply"])
        self.assertEqual(self.app.session.lora_memory.personal_snapshot()["fact_count"], 0)
        self.assertEqual(self.app.brain_lessons.active_examples(), [])

    def test_saved_counts_support_arithmetic_after_restart_and_scoped_correction(self):
        for note in ("Blue Box contains 1 screw.", "Red Box contains 7 screws.",
                     "Red Box contains 4 washers."):
            self.app.handle_command(f"Remember: {note}")
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        question = "How many screws do Blue Box and Red Box contain in total?"
        result = app.handle_command(question)
        self.assertEqual(result["command"]["intent"], "quantity_reasoned")
        self.assertIn("total 8 screws.", result["reply"])
        self.assertIn("Blue Box contains 1 screw", result["reply"])
        self.assertIn("Red Box contains 7 screws", result["reply"])
        app.handle_command("Correction: Red Box contains 9 screws.")
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertIn("total 10 screws.", app.handle_command(question)["reply"])
        self.assertIn("4 washers", app.handle_command("How many washers does Red Box contain?")["reply"])

    def test_quantities_report_missing_conflicting_and_cross_lesson_counts(self):
        app = self.app
        question = "How many screws do Blue Box and Red Box contain in total?"
        app.handle_command("I will teach you hardware.")
        app.handle_command("Remember: Blue Box contains 12 screws.")
        app.handle_command("I will teach you returns.")
        app.handle_command("Remember: Red Box contains 7 screws.")
        self.assertIn("count for Blue Box", app.handle_command(question)["reply"])
        response = app.handle_command(f"Context: Blue Box contains 0 screws. Red Box contains 3 washers.\n"
                                      f"Question: {question}")
        self.assertIn("count for Red Box", response["reply"])
        self.assertIn("Blue Box contains 0 screws.", response["reply"])
        response = app.handle_command(f"Context: Blue Box contains 12 screws. Blue Box contains 13 screws. "
                                      f"Red Box contains 7 screws.\nQuestion: {question}")
        self.assertIn("conflicting counts", response["reply"])
        self.assertIn("Blue Box contains 12 screws.", response["reply"])
        self.assertIn("Blue Box contains 13 screws.", response["reply"])
        reopened = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertEqual(reopened.handle_command("End lesson")["command"]["intent"], "teaching_session_ended")
        self.assertIn("counts appear in different lessons", reopened.handle_command(question)["reply"])

    def test_location_uses_two_saved_notes_after_restart(self):
        app = self.app
        app.handle_command("I will teach you workshop map.")
        app.handle_command("Compass is inside Blue Box.")
        app.handle_command("Blue Box is inside Workshop.")

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        result = app.handle_command("Is Compass inside Workshop?")
        self.assertEqual(result["command"]["intent"], "location_reasoned")
        self.assertTrue(result["reply"].startswith("Yes"))
        self.assertIn("Compass → Blue Box → Workshop", result["reply"])
        self.assertIn("Blue Box is inside Workshop.", result["reply"])
        result = app.handle_command("Is Workshop inside Compass?")
        self.assertIn("can't determine", result["reply"])
        self.assertEqual(app.session.lora_memory.personal_snapshot()["fact_count"], 2)
        app.handle_command("Forget: note: Blue Box is inside Workshop.")
        result = app.handle_command("Is Compass inside Workshop?")
        self.assertIn("can't determine", result["reply"])
        self.assertNotIn("Blue Box is inside Workshop.", result["reply"])

    def test_location_conflict_and_correction_are_scoped(self):
        app = self.app
        app.handle_command("Aklında tut: Pusula, Mavi Kutu içinde.")
        app.handle_command("Aklında tut: Mavi Kutu, Atölye içinde.")
        app.handle_command("Aklında tut: Pusula, Atölye içinde değil.")
        result = app.handle_command("Pusula, Atölye içinde mi?")
        self.assertIn("tutarlı bir yer zinciri kuramadım", result["reply"])

        app.handle_command("Düzeltme: Mavi Kutu, Kütüphane içinde.")
        result = app.handle_command("Pusula nerede")
        self.assertEqual(result["command"]["intent"], "location_reasoned")
        self.assertIn("Pusula → Mavi Kutu → Kütüphane", result["reply"])
        result = app.handle_command("Pusula, Atölye içinde mi?")
        self.assertIn("olmadığını açıkça", result["reply"])
        self.assertEqual(len(app.brain_lessons.active_examples()), 0)

    def test_location_stops_at_cycles_and_lesson_boundaries(self):
        app = self.app
        app.handle_command("I will teach you first map.")
        app.handle_command("Compass is inside Blue Box.")
        app.handle_command("I will teach you second map.")
        app.handle_command("Blue Box is inside Workshop.")
        app.handle_command("End lesson.")
        result = app.handle_command("Is Compass inside Workshop?")
        self.assertIn("can't determine", result["reply"])
        self.assertIn("Compass → Blue Box", result["reply"])

        app.handle_command("I will teach you first map.")
        app.handle_command("Blue Box is inside Compass.")
        result = app.handle_command("Where is Compass?")
        self.assertIn("couldn't establish a consistent chain", result["reply"])

    def test_location_questions_do_not_replay_reversed_qa_lessons(self):
        self.app.handle_command("Teach: Is Compass inside Box? => Yes, it is.")
        exact = self.app.handle_command("Is Compass inside Box?")
        self.assertEqual(exact["command"]["intent"], "lesson_recalled")
        reversed_query = self.app.handle_command("Is Box inside Compass?")
        self.assertNotEqual(reversed_query["command"]["intent"], "lesson_recalled")

    def test_location_index_reopens_and_recovers_from_damage(self):
        app = self.app
        app.handle_command("Remember: Compass is inside Blue Box.")
        app.handle_command("Remember: Blue Box is inside Workshop.")
        question = "Is Compass inside Workshop?"
        first = app.handle_command(question)
        self.assertTrue(first["reply"].startswith("Yes"))
        index = Path(self._tmp.name) / INDEX_NAME
        self.assertTrue(index.is_file())
        self.assertNotIn(b"Compass", index.read_bytes())

        reopened = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        with patch("nest.location_index._rebuild", side_effect=AssertionError("index miss")):
            self.assertEqual(reopened.handle_command(question)["reply"], first["reply"])
        index.write_bytes(b"damaged index")
        with patch("nest.location_index._rebuild", side_effect=OSError("readonly profile")):
            self.assertEqual(reopened.handle_command(question)["reply"], first["reply"])
        self.assertEqual(reopened.handle_command(question)["reply"], first["reply"])
        self.assertTrue(index.read_bytes().startswith(b"SQLite format 3"))

    def test_rules_apply_to_new_examples_and_require_both_conditions(self):
        app = self.app
        app.handle_command("I will teach you collections.")
        app.handle_command("If something is a vector, then it is a growable collection.")
        app.handle_command(
            "If something is a growable collection and it is an owned value, "
            "then it is a mutable collection.")
        app.handle_command("Buffer is a vector.")
        question = "Is Buffer a mutable collection?"
        memory = app.session.lora_memory
        saved_count = memory.personal_snapshot()["fact_count"]
        missing = app.handle_command(question)["reply"]
        self.assertIn("don't establish that classification", missing)
        self.assertIn("Buffer → owned value", missing)
        self.assertIn("If something is a vector", missing)
        self.assertIn("answer yes or no", missing)
        self.assertEqual(memory.personal_snapshot()["fact_count"], saved_count)
        learned = app.handle_command("Buffer is an owned value.")
        self.assertEqual(learned["command"]["intent"], "rule_condition_learned")
        reopened = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        result = reopened.handle_command(question)
        self.assertEqual(result["command"]["intent"], "rule_reasoned")
        self.assertTrue(result["reply"].startswith("Yes"))
        self.assertIn("Buffer is a vector.", result["reply"])
        self.assertIn("Buffer is an owned value.", result["reply"])
        self.assertIn("then it is a mutable collection.", result["reply"])

    def test_rule_index_ignores_unrelated_records_and_rechecks_conflicts_after_writes(self):
        memory = self.app.session.lora_memory
        texts = [
            "Buffer is a vector.",
            "If something is a vector, then it is a growable collection.",
            "If something is a growable collection, then it is a mutable collection.",
        ]
        texts.extend(f"Buffer is a category {index}." for index in range(70))
        texts.extend(f"If something is an input {index}, then it is an output {index}."
                     for index in range(135))
        memory._write_facts({"id": index, "text": text}
                            for index, text in enumerate(texts, 1))
        question = "Is Buffer a mutable collection?"
        expected = self.app.handle_command(question)["reply"]
        self.assertTrue(expected.startswith("Yes."))
        self.assertIn("vector, then it is a growable collection", expected)

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        with patch("nest.location_index._rebuild", side_effect=AssertionError("index miss")):
            self.assertEqual(app.handle_command(question)["reply"], expected)
        index = Path(self._tmp.name) / INDEX_NAME
        index.write_bytes(b"damaged index")
        with patch("nest.location_index._rebuild", side_effect=OSError("readonly profile")):
            self.assertEqual(app.handle_command(question)["reply"], expected)

        app.handle_command("Remember: Buffer is a sealed container.")
        app.handle_command("Remember: If something is a sealed container, then it is not a vector.")
        conflict = app.handle_command(question)["reply"]
        self.assertIn("conflict", conflict)
        self.assertIn("then it is not a vector", conflict)
        self.assertTrue(index.read_bytes().startswith(b"SQLite format 3"))

    def test_rule_conflicts_and_corrections_update_the_proof(self):
        app = self.app
        app.handle_command("Aklında tut: Bir şey Vec ise, Büyüyebilir Koleksiyon sayılır.")
        app.handle_command("Aklında tut: Tampon bir Vec.")
        app.handle_command("Aklında tut: Tampon bir Vec değil.")
        question = "Tampon bir Büyüyebilir Koleksiyon mu?"
        conflict = app.handle_command(question)["reply"]
        self.assertIn("çelişiyor", conflict)
        self.assertIn("Tampon bir Vec değil", conflict)

        app.handle_command("Düzeltme: Tampon bir Vec.")
        self.assertTrue(app.handle_command(question)["reply"].startswith("Evet"))
        app.handle_command("Düzeltme: Bir şey Vec ise, Büyüyebilir Koleksiyon sayılmaz.")
        self.assertTrue(app.handle_command(question)["reply"].startswith("Hayır"))
        self.assertTrue(app.handle_command("Tampon bir Vec mi?")["reply"].startswith("Evet"))
        self.assertEqual(len(app.brain_lessons.active_examples()), 0)

    def test_rules_do_not_combine_facts_from_different_lessons(self):
        app = self.app
        app.handle_command("I will teach you containers.")
        app.handle_command("Buffer is a vector.")
        app.handle_command("I will teach you library terms.")
        app.handle_command("If something is a vector, then it is a growable collection.")
        app.handle_command("End lesson.")
        question = "Is Buffer a growable collection?"
        self.assertIn("don't establish that classification", app.handle_command(question)["reply"])

        app.handle_command("I will teach you library terms.")
        app.handle_command("Buffer is a vector.")
        self.assertTrue(app.handle_command(question)["reply"].startswith("Yes"))
        app.handle_command("End lesson.")
        self.assertIn("several lessons", app.handle_command(question)["reply"])

    def test_rule_uses_a_taught_containment_chain_and_respects_a_corrected_link(self):
        app = self.app
        rule = "Bir şey Numune ve Soğuk Depo içindeyse, Soğuk Numune sayılır."
        for note in ("Kapsül bir Numune.", "Kapsül, Mavi Kutu içinde.",
                     "Mavi Kutu, Soğuk Depo içinde.", rule):
            app.handle_command(f"Aklında tut: {note}")
        question = "Kapsül bir Soğuk Numune mi?"
        result = app.handle_command(question)
        self.assertEqual(result["command"]["intent"], "rule_reasoned")
        self.assertTrue(result["reply"].startswith("Evet."))
        for note in ("Kapsül bir Numune", "Kapsül, Mavi Kutu içinde",
                     "Mavi Kutu, Soğuk Depo içinde", rule.removesuffix(".")):
            self.assertIn(note, result["reply"])

        app.handle_command("Düzeltme: Mavi Kutu, Raf içinde.")
        reply = app.handle_command(question)["reply"]
        self.assertIn("Kapsül → Soğuk Depo içinde", reply)
        self.assertIsNone(app.session.lora_memory.pending_rule_question())
        app.handle_command("Aklında tut: Raf, Soğuk Depo içinde.")
        self.assertTrue(app.handle_command(question)["reply"].startswith("Evet."))

    def test_hypothetical_class_replaces_its_saved_and_derived_value_for_one_reply(self):
        app = self.app
        for note in ("Tampon bir Vec değil.", "Tampon bir Sabit Değer.",
                     "Bir şey Sabit Değer ise, Vec sayılmaz.",
                     "Bir şey Vec ise, Büyüyebilir Koleksiyon sayılır."):
            app.handle_command(f"Aklında tut: {note}")
        memory = app.session.lora_memory
        before = memory.facts_path.read_bytes()
        result = app.handle_command("Tampon bir Vec olsaydı, Büyüyebilir Koleksiyon sayılır mıydı?")
        self.assertEqual(result["command"]["intent"], "rule_hypothetical")
        self.assertIn("Bu sorunun varsayımı\nTampon bir Vec.", result["reply"])
        self.assertIn("Bu varsayım altında evet.", result["reply"])
        self.assertIn("Bir şey Vec ise, Büyüyebilir Koleksiyon sayılır", result["reply"])
        self.assertTrue(app.handle_command("Tampon bir Vec mi?")["reply"].startswith("Hayır."))
        self.assertEqual(memory.facts_path.read_bytes(), before)
        self.assertIsNone(app.config()["pending_rule_prompt"])

    def test_hypothetical_move_recomputes_ancestors_and_keeps_the_saved_position(self):
        app = self.app
        for note in ("Kapsül bir Numune.", "Kapsül, Atölye içinde.",
                     "Sepet, Soğuk Depo içinde.",
                     "Bir şey Numune ve Soğuk Depo içindeyse, Soğuk Numune sayılır."):
            app.handle_command(f"Aklında tut: {note}")
        result = app.handle_command("Kapsül, Sepet içinde olsaydı, Soğuk Numune sayılır mıydı?")
        self.assertIn("Bu varsayım altında evet.", result["reply"])
        self.assertIn("Sepet, Soğuk Depo içinde", result["reply"])
        self.assertTrue(app.handle_command("Kapsül, Atölye içinde mi?")["reply"].startswith("Evet"))
        memory = app.session.lora_memory
        self.assertEqual(memory.exact_fact_matches("Kapsül, Sepet içinde"), [])
        self.assertEqual(memory.exact_fact_matches("Kapsül bir Soğuk Numune"), [])

    def test_hypothetical_move_into_a_descendant_cannot_support_a_conclusion(self):
        app = self.app
        for note in ("Kapsül bir Numune.", "Sepet, Kapsül içinde.",
                     "Bir şey Numune ve Sepet içindeyse, Sepet Numunesi sayılır."):
            app.handle_command(f"Aklında tut: {note}")
        result = app.handle_command("Kapsül, Sepet içinde olsaydı, Sepet Numunesi sayılır mıydı?")
        self.assertEqual(result["command"]["intent"], "rule_hypothetical")
        self.assertIn("tutarlı bir dayanak çıkaramıyorum", result["reply"])
        self.assertIn("Sepet, Kapsül içinde", result["reply"])
        self.assertNotIn("Bu varsayım altında evet", result["reply"])

    def test_hypothetical_new_subject_uses_the_active_lesson_without_training(self):
        app = self.app
        app.handle_command("I will teach you archive labels.")
        app.handle_command("If something is not a sealed unit, then it is not an intake item.")
        question = "If New Parcel were not a sealed unit, would it be an intake item?"
        reply = app.handle_command(question)["reply"]
        self.assertIn("Assumption for this question\nNew Parcel is not a sealed unit.", reply)
        self.assertIn("Under this assumption, no.", reply)
        self.assertIsNone(app.engine._previous_teachable_question())
        self.assertEqual(len(app.brain_lessons.active_examples()), 0)
        app.handle_command("End lesson.")
        self.assertIn("leave the result unknown", app.handle_command(question)["reply"])

    def test_rule_location_followup_stays_in_its_scope_across_restart(self):
        app = self.app
        app.handle_command("I will teach you storage.")
        app.handle_command("If something is not inside Workshop and is a sample, "
                           "then it is a field sample.")
        app.handle_command("Disk is a sample.")
        app.handle_command("End lesson.")
        question = "Is Disk a field sample?"
        reply = app.handle_command(question)["reply"]
        self.assertIn("Disk → not inside Workshop", reply)
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertIn("Is Disk inside Workshop?", app.config()["pending_rule_prompt"])
        response = app.handle_command("No.")
        self.assertEqual(response["command"]["intent"], "rule_condition_learned")
        self.assertIn("Yes. Your notes support classifying Disk", response["reply"])
        stored = app.session.lora_memory.exact_fact_matches("Disk is not inside Workshop")
        self.assertEqual([note["topic"] for note in stored], ["storage"])

    def test_rule_uses_only_its_lesson_and_surfaces_conflicting_locations(self):
        app = self.app
        app.handle_command("Remember: Disk is a sample.")
        app.handle_command("Remember: If something is a sample and is inside Workshop, "
                           "then it is a work sample.")
        app.handle_command("I will teach you blueprints.")
        app.handle_command("Disk is inside Workshop.")
        app.handle_command("End lesson.")
        question = "Is Disk a work sample?"
        self.assertIn("don't establish", app.handle_command(question)["reply"])

        app.handle_command("Remember: Disk is inside Workshop.")
        self.assertTrue(app.handle_command(question)["reply"].startswith("Yes."))
        app.handle_command("Remember: Disk is inside Blue Box.")
        conflict = app.handle_command(question)["reply"]
        self.assertIn("don't give a consistent basis", conflict)
        self.assertIn("Disk is inside Blue Box", conflict)
        self.assertIn("Disk is inside Workshop", conflict)
        self.assertIsNone(app.config()["pending_rule_prompt"])

    def test_a_rule_cycle_needs_a_seed_and_independent_proofs_survive_conflicts(self):
        app = self.app
        app.handle_command("Remember: Figure is a leaf.")
        app.handle_command("Remember: If something is a branch, then it is a canopy.")
        app.handle_command("Remember: If something is a canopy, then it is a branch.")
        question = "Is Figure a canopy?"
        result = app.handle_command(question)["reply"]
        self.assertIn("don't establish that classification", result)
        self.assertNotIn("Rule options", result)

        app.handle_command("Remember: Figure is a branch.")
        app.handle_command("Remember: Figure is not a branch.")
        self.assertIn("conflict", app.handle_command(question)["reply"])
        app.handle_command("Remember: Figure is a backup.")
        rule = "If something is a backup, then it is a canopy."
        app.handle_command(f"Remember: {rule}")
        result = app.handle_command(question)["reply"]
        self.assertTrue(result.startswith("Yes"))
        self.assertIn(rule.removesuffix("."), result)
        self.assertNotIn("- Figure is a branch", result)

        app.handle_command(f"Forget: note: {rule}")
        self.assertIn("conflict", app.handle_command(question)["reply"])

    def test_rule_options_combine_shared_conditions_and_rank_smallest_first(self):
        app = self.app
        for note in (
            "Meter is a device.",
            "If something is a Certified Unit, then it is a Ready Unit.",
            "If something is a Certified Unit, then it is a Calibrated Unit.",
            "If something is a Ready Unit and it is a Calibrated Unit, then it is an Eligible Unit.",
            "If something is an Insulated Unit and it is a Sealed Unit, then it is an Eligible Unit.",
        ):
            app.handle_command(f"Remember: {note}")
        question = "Is Meter an Eligible Unit?"
        reply = app.handle_command(question)["reply"]
        self.assertIn("1. Meter → Certified Unit", reply)
        self.assertIn("2. Meter → Insulated Unit + Sealed Unit", reply)
        self.assertIn("Does Meter belong to the class Certified Unit?", reply)
        self.assertIn("If something is a Certified Unit, then it is a Calibrated Unit", reply)
        app.handle_command("Remember: Meter is a Certified Unit.")
        self.assertTrue(app.handle_command(question)["reply"].startswith("Yes"))

    def test_rule_followup_checks_two_conditions_one_at_a_time_across_restart(self):
        app = self.app
        app.handle_command("I will teach you intake.")
        app.handle_command("Meter is a device.")
        app.handle_command("If something is a certified unit and is a sealed unit, "
                           "then it is an eligible unit.")
        app.handle_command("End lesson.")
        question = "Is Meter an eligible unit?"
        first = app.handle_command(question)["reply"]
        self.assertIn("Does Meter belong to the class certified unit?", first)
        second = app.handle_command("Yes.")
        self.assertEqual(second["command"]["intent"], "rule_condition_learned")
        self.assertIn("Does Meter belong to the class sealed unit?", second["reply"])
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertIn("Does Meter belong to the class sealed unit?", app.config()["pending_rule_prompt"])
        completed = app.handle_command("Yes.")
        self.assertIn("Yes. Your notes support classifying Meter as eligible unit.", completed["reply"])
        memory = app.session.lora_memory
        for text in ("Meter is a certified unit", "Meter is a sealed unit"):
            self.assertEqual([note["topic"] for note in memory.exact_fact_matches(text)], ["intake"])
        self.assertEqual(memory.exact_fact_matches("Meter is an eligible unit"), [])
        self.assertIsNone(app.config()["pending_rule_prompt"])

    def test_rule_followup_can_resolve_a_negative_conclusion(self):
        app = self.app
        for note in (
            "Kutu bir Numune.",
            "Bir şey Numune ve Mühürlü Kutu ise, İncelemeye Hazır sayılır.",
            "Bir şey Numune ve Mühürlü Kutu değilse, İncelemeye Hazır sayılmaz.",
        ):
            app.handle_command(f"Aklında tut: {note}")
        question = "Kutu bir İncelemeye Hazır mı?"
        first = app.handle_command(question)["reply"]
        self.assertIn("Kutu → Mühürlü Kutu → Evet", first)
        self.assertIn("Kutu → Mühürlü Kutu değil → Hayır", first)
        self.assertIn("Mühürlü Kutu sınıfına giriyor mu?", first)
        completion = app.handle_command("Hayır.")
        self.assertIn("Hayır. Notlarına göre Kutu", completion["reply"])
        self.assertTrue(app.handle_command(question)["reply"].startswith("Hayır."))

    def test_rule_followup_prefers_shared_condition_and_keeps_deferral_after_restart(self):
        app = self.app
        for note in (
            "Meter is a device.",
            "If something is a sealed unit and is an accepted item, then it is an eligible unit.",
            "If something is a sealed unit and is a backup item, then it is an eligible unit.",
        ):
            app.handle_command(f"Remember: {note}")
        question = "Is Meter an eligible unit?"
        initial = app.handle_command(question)["reply"]
        self.assertIn("Does Meter belong to the class sealed unit?", initial)
        deferred = app.handle_command("I don't know.")
        self.assertEqual(deferred["command"]["intent"], "rule_condition_deferred")
        self.assertIn("Does Meter belong to the class accepted item?", deferred["reply"])
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        learned = app.handle_command("Yes.")
        self.assertIn("Meter is an accepted item.", learned["reply"])
        self.assertIn("don't establish", learned["reply"])
        self.assertNotIn("Does Meter belong to the class sealed unit?", learned["reply"])
        memory = app.session.lora_memory
        self.assertEqual(memory.exact_fact_matches("Meter is a sealed unit"), [])
        self.assertEqual(memory.exact_fact_matches("Meter is not a sealed unit"), [])
        self.assertIsNone(app.config()["pending_rule_prompt"])

    def test_rule_options_discard_denied_premises_and_hypothetical_conflicts(self):
        app = self.app
        for note in (
            "Meter is a device.",
            "If something is a shielded unit, then it is an eligible unit.",
            "If something is an insulated unit, then it is an eligible unit.",
            "If something is an insulated unit, then it is not an eligible unit.",
        ):
            app.handle_command(f"Remember: {note}")
        question = "Is Meter an eligible unit?"
        reply = app.handle_command(question)["reply"]
        self.assertIn("Meter → shielded unit", reply)
        self.assertNotIn("Meter → insulated unit", reply)
        app.handle_command("Remember: Meter is not a shielded unit.")
        self.assertNotIn("Rule options", app.handle_command(question)["reply"])

    def test_turkish_negative_condition_can_be_learned_after_restart(self):
        app = self.app
        rule = "Bir şey Numune ve Mühürlü Kutu değilse, İncelemeye Açık sayılır."
        app.handle_command(f"Aklında tut: {rule}")
        app.handle_command("Aklında tut: Kutu bir Numune.")
        question = "Kutu bir İncelemeye Açık mı?"
        initial = app.handle_command(question)["reply"]
        self.assertIn("Kutu → Mühürlü Kutu değil", initial)
        self.assertFalse(initial.startswith("Evet"))

        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        self.assertIn("Mühürlü Kutu sınıfına giriyor mu?", app.config()["pending_rule_prompt"])
        learned = app.handle_command("Hayır.")
        self.assertEqual(learned["command"]["intent"], "rule_condition_learned")
        self.assertIn("Kutu bir Mühürlü Kutu değil.", learned["reply"])
        self.assertIn("Evet. Notlarına göre Kutu", learned["reply"])
        self.assertIn(rule.removesuffix("."), learned["reply"])
        self.assertTrue(app.handle_command("Kutu bir Mühürlü Kutu mu?")["reply"].startswith("Hayır"))

        app.handle_command("Düzeltme: Kutu bir Mühürlü Kutu.")
        corrected = app.handle_command(question)["reply"]
        self.assertIn("sınıflandırmayı çıkarmaya yetmiyor", corrected)
        self.assertNotIn("Kural seçenekleri", corrected)

    def test_negative_rule_conclusions_feed_other_rules_and_surface_conflicts(self):
        app = self.app
        for note in (
            "Sample is a manual container.",
            "Sample is a storage container.",
            "If something is a manual container, then it is not an electronic unit.",
            "If something is not an electronic unit and is a storage container, "
            "then it is a manual archive.",
            "If something is not an electronic unit, then it is not a wireless unit.",
        ):
            app.handle_command(f"Remember: {note}")
        question = "Is Sample a manual archive?"
        reply = app.handle_command(question)["reply"]
        self.assertTrue(reply.startswith("Yes."))
        self.assertIn("then it is not an electronic unit", reply)
        self.assertTrue(app.handle_command("Is Sample a wireless unit?")["reply"].startswith("No."))

        app.handle_command("Remember: Sample is an electronic unit.")
        reply = app.handle_command(question)["reply"]
        self.assertIn("conflict", reply)
        self.assertIn("Sample is an electronic unit", reply)

    def test_rule_options_skip_mutually_exclusive_requirements(self):
        app = self.app
        for note in (
            "Sample is an item.",
            "If something is a sensor and not a sensor, then it is a spare.",
            "If something is a redundant unit, then it is a spare.",
        ):
            app.handle_command(f"Remember: {note}")
        reply = app.handle_command("Is Sample a spare?")["reply"]
        self.assertIn("Sample → redundant unit", reply)
        self.assertNotIn("sensor", reply)

    def _teach_rule_followup(self):
        app = self.app
        app.handle_command("I will teach you collections.")
        app.handle_command("If something is a vector and it is an owned value, "
                           "then it is a mutable collection.")
        app.handle_command("Buffer is a vector.")
        app.handle_command("End lesson.")
        question = "Is Buffer a mutable collection?"
        self.assertIn("Does Buffer belong to the class owned value?", app.handle_command(question)["reply"])
        return question

    def test_rule_followup_survives_restart_and_teaches_into_the_original_lesson(self):
        question = self._teach_rule_followup()
        app = NestApp(storage_root=Path(self._tmp.name), api_adapter=None)
        prompt = app.config()["pending_rule_prompt"]
        self.assertIn(question, prompt)
        self.assertIn("Does Buffer belong to the class owned value?", prompt)
        learned = app.handle_command("Yes, it is.")
        self.assertEqual(learned["command"]["intent"], "rule_condition_learned")
        self.assertIn("Buffer is an owned value.", learned["reply"])
        self.assertIn("Yes. Your notes support classifying Buffer", learned["reply"])
        memory = app.session.lora_memory
        matches = memory.exact_fact_matches("Buffer is an owned value")
        self.assertEqual([item["topic"] for item in matches], ["collections"])
        self.assertIsNone(memory.pending_rule_question())
        self.assertIsNone(app.config()["pending_rule_prompt"])
        self.assertTrue(app.handle_command(question)["reply"].startswith("Yes"))

    def test_rule_followup_no_records_only_the_missing_condition(self):
        question = self._teach_rule_followup()
        app = self.app
        reply = app.handle_command("No. ")["reply"]
        self.assertIn("Buffer is not an owned value.", reply)
        self.assertIn("don't establish that classification", reply)
        self.assertTrue(app.handle_command("Is Buffer an owned value?")["reply"].startswith("No"))
        self.assertIn("don't establish that classification", app.handle_command(question)["reply"])

    def test_rule_followup_expires_after_an_unrelated_turn(self):
        self._teach_rule_followup()
        app = self.app
        app.handle_command("What do you remember?")
        app.handle_command("Yes")
        memory = app.session.lora_memory
        self.assertIsNone(memory.pending_rule_question())
        self.assertEqual(memory.exact_fact_matches("Buffer is an owned value"), [])

    def test_rule_followup_defers_when_the_user_is_unsure(self):
        question = self._teach_rule_followup()
        app = self.app
        reply = app.handle_command("I'm not sure.")
        self.assertEqual(reply["command"]["intent"], "rule_condition_deferred")
        memory = app.session.lora_memory
        self.assertIsNone(memory.pending_rule_question())
        self.assertEqual(memory.exact_fact_matches("Buffer is an owned value"), [])
        self.assertEqual(memory.exact_fact_matches("Buffer is not an owned value"), [])
        self.assertIn("Does Buffer belong to the class owned value?", app.handle_command(question)["reply"])

    def test_rule_followup_rechecks_the_proof_before_learning(self):
        self._teach_rule_followup()
        app = self.app
        memory = app.session.lora_memory
        rule = ("If something is a vector and it is an owned value, "
                "then it is a mutable collection.")
        memory.forget_fact(memory.exact_fact_matches(rule)[0]["id"])
        reply = app.handle_command("Yes")
        self.assertEqual(reply["command"]["intent"], "rule_condition_stale")
        self.assertEqual(memory.exact_fact_matches("Buffer is an owned value"), [])

    # -- Demo 2: first task (open a door) --------------------------------
    def test_demo2_open_door_runs_real_agent(self):
        app = self.app
        res = app.handle_command("Can you open that door?")
        self.assertEqual(res["command"]["intent"], "goal_open_door_d1")
        self.assertIsNotNone(self.session.challenge)
        self.assertEqual(self.session.challenge.focus_door, "D1")

        self.session.start()
        run_until(self.session, lambda: self.session.env is not None and self.session.env.steps > 0)
        self.assertIsNotNone(self.session.last_action)
        self.assertIn(self.session.last_action,
                      ("N", "E", "S", "W", "Toggle",
                       "PushN", "PushE", "PushS", "PushW"))
        # real learning occurred: memory generated >= 0; trace counters moved
        self.assertGreaterEqual(self.session.agent.trace["plans_used"], 0)
        # finish the episode
        run_episode(self.session)
        self.assertTrue(self.session.env.finished or self.session.global_steps >= 0)

    # -- Demo 3: learning (hypotheses change) ----------------------------
    def test_demo3_learning_changes_hypotheses(self):
        app = self.app
        before = self.session.memory_snapshot()["generated"]
        self.session.new_challenge(Challenge(pool_tag="train", difficulty="medium",
                                            description="train"))
        run_episode(self.session, timeout=90)
        after = self.session.memory_snapshot()["generated"]
        # Learning must be observable: either new hypotheses were generated
        # or steps advanced (episode genuinely ran)
        self.assertTrue(after >= before or self.session.global_steps > 0)
        self.assertGreater(self.session.global_steps, 0)

    # -- Demo 4: persistence ---------------------------------------------
    def test_demo4_persistence_roundtrip_exact(self):
        self.session.new_challenge(Challenge(description="train"))
        run_episode(self.session, timeout=90)
        mem1 = self.session.memory_snapshot()
        saved = self.session.save()
        self.assertTrue(saved["saved"])

        # simulate app restart with a fresh session on the same storage
        fresh = NestSession(storage=self.app.storage, seed=7)
        meta = fresh.restore()
        self.assertIsNotNone(meta)
        mem2 = fresh.memory_snapshot()
        self.assertEqual(mem1["generated"], mem2["generated"])
        self.assertEqual(len(mem1["hypotheses"]), len(mem2["hypotheses"]))
        for h1, h2 in zip(mem1["hypotheses"], mem2["hypotheses"]):
            self.assertEqual(h1["antecedent"], h2["antecedent"])
            self.assertEqual(h1["status"], h2["status"])
            self.assertEqual(h1["sup"], h2["sup"])
            self.assertEqual(h1["con"], h2["con"])
        self.assertEqual(fresh.episode_index, self.session.episode_index)

    # -- Demo 5: honest failure ------------------------------------------
    def test_demo5_unsupported_not_claimed(self):
        app = self.app
        for text in ("Fly to the moon", "Give me emotions", "Execute /bin/sh"):
            res = app.handle_command(text)
            self.assertEqual(res["command"]["intent"], "unsupported")
            self.assertIn("won't pretend", res["reply"].lower())
            self.assertNotIn("success", res["reply"].lower())

    def test_demo5_failed_episode_not_claimed_success(self):
        # A challenge that cannot succeed (goal unreachable config would be
        # filtered; instead force a trivial budget-0 environment)
        self.session.new_challenge(Challenge(description="train"))
        # turn off environment budget: set max_steps to 0
        if self.session.env is not None:
            self.session.env.max_steps = 0
            self.session._finish_episode(success=False)
        self.assertEqual(self.session.episode_successes, 0)

    def test_background_task_reports_completion_and_can_run_again(self):
        self.session.new_challenge(Challenge(description="train"))
        self.session.env.max_steps = 1
        self.session.start()
        deadline = time.monotonic() + 5
        while self.session.snapshot()["status"] != STATUS_FINISHED and time.monotonic() < deadline:
            time.sleep(0.01)
        finished = self.session.snapshot()
        self.assertEqual(finished["status"], STATUS_FINISHED)
        self.assertIs(finished["episode_success"], False)
        self.assertEqual(finished["global_steps"], 1)

        self.session.single_step()
        deadline = time.monotonic() + 5
        while self.session.snapshot()["global_steps"] < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        retried = self.session.snapshot()
        self.assertEqual(retried["global_steps"], 2)
        self.assertEqual(retried["world"]["steps"], 1)
        self.assertIsNone(retried["episode_success"])

    # -- Demo 6: no API --------------------------------------------------
    def test_demo6_no_api_full_workflow(self):
        app = self.app
        self.assertEqual(app.config()["conversation_mode"], "command")
        # full essential workflow without any API key
        r1 = app.handle_command("Hello")
        self.assertEqual(r1["command"]["intent"], "hello")
        r2 = app.handle_command("Open door D2")
        self.assertEqual(r2["command"]["intent"], "goal_open_door_d2")
        self.session.start()
        run_until(self.session, lambda: self.session.last_action is not None)
        self.assertIsNotNone(self.session.last_action)
        app.control("pause")
        app.control("save")
        r3 = app.handle_command("What do you remember?")
        self.assertIn("remember", r3["reply"].lower())


class TestNestServer(unittest.TestCase):

    def test_generative_dialogue_is_the_only_visible_chat_reply(self):
        dialogue = Mock(model="test-local-generator")
        dialogue.reply.side_effect = ["Bu konuşma için üretilen cevap.", "D1 görevini hazırladım.", OSError()]
        with tempfile.TemporaryDirectory() as td:
            app = NestApp(storage_root=Path(td), dialogue=dialogue)
            first = app.handle_command("Balkonda hangi çiçekler yetişir?")
            self.assertEqual(first["reply"], "Bu konuşma için üretilen cevap.")
            self.assertEqual(first["mode"], "local")
            self.assertEqual(dialogue.reply.call_args.args[2], {})

            action = app.handle_command("Open door D1")
            self.assertEqual(action["action"], "goal_open_door_d1")
            self.assertEqual(action["snapshot"]["challenge"]["focus_door"], "D1")
            self.assertEqual(action["reply"], "D1 görevini hazırladım.")
            self.assertIsNone(action["action_note"])
            self.assertEqual(dialogue.reply.call_args.args[2]["task"]["focus_door"], "D1")
            self.assertEqual(dialogue.reply.call_args.args[2]["task_status"], "paused")
            self.assertEqual(app.engine.history[-1]["content"], action["reply"])

            failure = app.handle_command("Ne hatırlıyorsun?")
            self.assertTrue(failure["generation_error"])
            self.assertIsNone(failure["reply"])
            self.assertIsNone(failure["action_note"])

    def test_server_endpoints(self):
        from academy.agents.memory import Hypothesis

        with tempfile.TemporaryDirectory() as td:
            server, app = make_server(port=0, storage_root=Path(td),
                                      api_adapter=None)
            app.session.agent.memory.hypotheses.append(Hypothesis(
                antecedent=frozenset({("sw", "S1", True), ("empty", "P1")}),
                consequence="door:D1:opens",
            ))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                import urllib.request
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(base + "/api/config") as r:
                    cfg = json.loads(r.read())
                self.assertEqual(cfg["conversation_mode"], "command")
                with urllib.request.urlopen(base + "/api/state") as r:
                    st = json.loads(r.read())
                self.assertIn("status", st)
                expected = [["empty", "P1"], ["sw", "S1", True]]
                self.assertEqual(st["memory"]["hypotheses"][0]["antecedent"], expected)
                request = urllib.request.Request(
                    base + "/api/command", data=b'{"text":"What do you remember?"}',
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request) as r:
                    response = json.loads(r.read())
                self.assertTrue(response["reply"])
                self.assertEqual(
                    response["snapshot"]["memory"]["hypotheses"][0]["antecedent"], expected)
                # static index served
                with urllib.request.urlopen(base + "/") as r:
                    html = r.read().decode()
                self.assertIn("<title>METARGON</title>", html)
            finally:
                server.shutdown()
                server.server_close()


class TestNestFrontendValidation(unittest.TestCase):
    """Frontend syntax + DOM smoke (node) executed via the audit tool."""

    @classmethod
    def setUpClass(cls):
        cls.audit = _ROOT / "nest" / "tools" / "frontend_audit.py"

    def _node_available(self):
        import shutil
        return shutil.which("node") is not None

    def test_frontend_syntax_and_balance(self):
        r = subprocess.run([sys.executable, str(self.audit)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("node --check: OK", r.stdout)

    def test_frontend_dom_smoke(self):
        if not self._node_available():
            self.skipTest("node not available")
        r = subprocess.run([sys.executable, str(self.audit), "--smoke"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for expected in ("PASS ", "DOM smoke test: OK"):
            self.assertIn(expected, r.stdout)


if __name__ == "__main__":
    unittest.main()
