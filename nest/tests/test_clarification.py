import tempfile
import unittest
from pathlib import Path

from nest.clarification import clarification_question
from nest.server import NestApp


class _LocalClient:
    enabled = True
    mode = "local"
    grounded = False

    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "Yerel model yanıtı."


class TestClarification(unittest.TestCase):
    def test_recognizes_distinct_missing_inputs(self):
        cases = (
            ("Şu ifadeyi benim için çevirebilir misin?", "Çevirmem için metni paylaşır mısın?"),
            ("Bu yazıdan bir paragraflık özet çıkar lütfen.", "Özetlemem için metni paylaşır mısın?"),
            ("Betiğim çalıştırılınca hata verip duruyor.", "İlgili kodu ve hata mesajını paylaşır mısın?"),
            ("Şu iki seçeneğin farklarını karşılaştır.", "Hangi seçenekleri karşılaştırmamı istiyorsun?"),
            ("Bana uygulanabilir bir çalışma takvimi hazırlar mısın?", "Planı hangi hedef için hazırlayalım?"),
        )
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(clarification_question(prompt), expected)

    def test_passes_through_complete_and_unrelated_requests(self):
        for prompt in (
                "Dünya neden dönüyor?", "Bir soru sorabilir miyim?",
                "Güneş battı cümlesini İngilizceye çevirir misin?",
                "Bu kod neden hata veriyor: len(5)",
                "Bir metnin özetini nasıl yazabilirim?",
                "Trenle otobüsü şehir içi ulaşım açısından kıyaslar mısın?",
                "Açık ve koyu griyi karşılaştırır mısın?",
                "Bir hafta içinde balkonumu temizlemek için çalışma planı çıkar."):
            with self.subTest(prompt=prompt):
                self.assertIsNone(clarification_question(prompt))

    def test_followup_uses_normal_path_when_previous_turn_has_material(self):
        history = [{"role": "user", "content": "Duyuru: Servis cumartesi çalışacak."}]
        self.assertIsNone(clarification_question("Bunu özetler misin?", history))

    def test_local_turn_asks_before_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            client = _LocalClient()
            app = NestApp(storage_root=Path(directory), llm_client=client)
            result = app.handle_command("Raporu kısa bir özet halinde verir misin?")
            self.assertEqual(result["command"]["intent"], "clarification_needed")
            self.assertEqual(result["reply"], "Özetlemem için metni paylaşır mısın?")
            self.assertEqual(len(client.calls), 0)

    def test_supplied_input_still_reaches_the_local_model(self):
        with tempfile.TemporaryDirectory() as directory:
            client = _LocalClient()
            app = NestApp(storage_root=Path(directory), llm_client=client)
            app.handle_command("Bu kod neden hata veriyor: len(5)")
            self.assertEqual(len(client.calls), 1)

    def test_translation_request_is_not_a_reference_to_a_person_or_place(self):
        with tempfile.TemporaryDirectory() as directory:
            app = NestApp(storage_root=Path(directory), llm_client=_LocalClient())
            result = app.handle_command("Bunun İtalyanca çevirisini verir misin?")
            self.assertEqual(result["command"]["intent"], "clarification_needed")
            self.assertEqual(result["reply"], "Çevirmem için metni paylaşır mısın?")

    def test_uses_trained_source_question_before_generic_clarification(self):
        for prompt in ("Bir metnin ana mesajını kısaca aktarabilir misin?",
                       "Belgenin ana hatlarını birkaç cümleyle toparlar mısın?"):
            with self.subTest(prompt=prompt), tempfile.TemporaryDirectory() as directory:
                client = _LocalClient()
                client.ask_for_summary_source = lambda text, history: (
                    "Paylaşacağın metni bekliyorum." if text == prompt and not history else None)
                app = NestApp(storage_root=Path(directory), llm_client=client)
                result = app.handle_command(prompt)
                self.assertEqual(result["command"]["intent"], "clarification_needed")
                self.assertEqual(result["reply"], "Paylaşacağın metni bekliyorum.")
                self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
