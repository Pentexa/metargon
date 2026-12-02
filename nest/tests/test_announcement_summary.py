import unittest

from nest.announcement_summary import (
    ASK_FOR_SOURCE, parse_summary_request, possible_missing_source, source_check_prompt,
)
from nest.tools.build_announcement_curriculum import build
from nest.tools.build_color_curriculum import _normalize
from nest.tools.build_dialogue_curriculum import _rows


class TestAnnouncementSummary(unittest.TestCase):
    def test_copies_the_title_from_the_source(self):
        notice = parse_summary_request(
            "Ana mesajı söyler misin?\nMetin: Kış Şenliği-2 iptal oldu. Yeni tarih netleşmedi."
        )
        self.assertIsNotNone(notice)
        self.assertIn("Etkinlik iptal oldu.", notice.prompt)
        self.assertNotIn("Kış Şenliği-2", notice.prompt)
        self.assertEqual(notice.restore_title("Etkinlik iptal edildi; yeni tarih yok."),
                         "Kış Şenliği-2 iptal edildi; yeni tarih yok.")

    def test_checks_the_status_and_day_against_the_source(self):
        notice = parse_summary_request(
            "Şunu özetle: Gökbilim buluşması PAZARA ertelendi. Saat değişmedi."
        )
        self.assertIsNotNone(notice)
        self.assertEqual(notice.restore_title("Etkinlik pazar günü yapılacak."),
                         "Gökbilim buluşması pazar günü yapılacak.")
        self.assertIsNone(notice.restore_title("Etkinlik cuma günü yapılacak."))
        self.assertIsNone(notice.restore_title("Etkinlik iptal edildi; yeni tarih yok."))

    def test_leaves_other_requests_to_the_regular_dialogue_model(self):
        for request in (
            "Kısa bir özet verir misin?",
            "Şunu İngilizce özetle: Gökbilim buluşması pazara ertelendi.",
            "Şunu özetle: Kış Şenliği iptal oldu. Yeni tarih cuma günü belli olacak.",
            "Şunu özetle: Kış Şenliği iptal oldu. Yeni tarih yok. Sergi cumaya ertelendi.",
            "Şunu özetle: Kış Şenliği pazardan cumaya ertelendi.",
            "Şunu özetle: Şenlik iptal edildi ve Sergi cuma günü yapılacak.",
        ):
            with self.subTest(request=request):
                self.assertIsNone(parse_summary_request(request))

    def test_reserved_notices_do_not_appear_in_training_after_masking(self):
        training = {_normalize(row["prompt"]) for row in build()}
        evaluation = (_rows("lora_dialogue_pilot_v1_eval.jsonl")
                      + _rows("lora_dialogue_followup_v2_eval.jsonl")
                      + _rows("lora_summary_pairs_v1_eval.jsonl"))
        reserved = {_normalize(notice.prompt) for row in evaluation
                    if (notice := parse_summary_request(row["prompt"])) is not None}
        self.assertTrue(reserved)
        self.assertFalse(training & reserved)

    def test_source_check_defers_to_inline_material_or_recent_conversation(self):
        self.assertTrue(possible_missing_source("Bu tutanağın özünü anlatır mısın?"))
        self.assertFalse(possible_missing_source("Şunu özetle: Ebru toplantısı salıya ertelendi."))
        self.assertFalse(possible_missing_source("Şunu İngilizce özetler misin?"))
        self.assertFalse(possible_missing_source("Bir inceleme özeti yazarken hangi adımları izlemeliyim?"))
        history = [{"role": "assistant", "content": "Sergi cuma günü kapalı."}]
        self.assertFalse(possible_missing_source("Bunu kısaltır mısın?", history))

    def test_source_request_curriculum_replays_notices_and_holds_out_eval(self):
        rows = build(with_source_requests=True)
        training = {row["prompt"]: row["answer"] for row in rows}
        for row in build():
            self.assertEqual(training[row["prompt"]], row["answer"])
        examples = _rows("lora_summary_pairs_v1_eval.jsonl") + _rows("lora_dialogue_pilot_v1_eval.jsonl")
        normalized = {_normalize(prompt) for prompt in training}
        for row in examples:
            self.assertNotIn(_normalize(source_check_prompt(row["prompt"])), normalized)
        source_checks = {row["answer"] for row in rows if row["category"] == "summary_source_check"}
        self.assertIn(ASK_FOR_SOURCE, source_checks)
        self.assertEqual(len(source_checks), 2)
