import json
import tempfile
import unittest
from pathlib import Path

from nest.tools.build_color_curriculum import _user_turns
from nest.tools.build_dialogue_curriculum import DATA, _rows
from nest.tools.build_summary_curriculum import _ASK_FOR_SOURCE, _ASK_FOR_TRANSLATION, build


class TestSummaryCurriculum(unittest.TestCase):
    def test_held_out_summary_is_filtered_even_from_replay(self):
        examples = _rows("lora_summary_pairs_v1_eval.jsonl")
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / "replay.jsonl"
            replay.write_text("\n".join(json.dumps(row) for row in examples), encoding="utf-8")
            reserved = {_user_turns(row) for row in examples}
            self.assertFalse(reserved & {_user_turns(row) for row in build(replay)})

    def test_same_request_is_taught_with_and_without_a_passage(self):
        rows = build(DATA / "lora_dialogue_pilot_v1_train.jsonl")
        prefix = "Kısa bir yönetici özeti hazırlar mısın?"
        missing = next(row for row in rows if row["prompt"] == prefix)
        supplied = [row for row in rows if row["prompt"].startswith(prefix + "\n")
                    or row["prompt"].startswith(prefix + " ")]
        self.assertEqual(missing["answer"], _ASK_FOR_SOURCE)
        self.assertIn(_ASK_FOR_TRANSLATION, missing["rejected_answers"])
        self.assertEqual(len(supplied), 6)
        self.assertTrue(all(row["category"] == "summary_supplied" for row in supplied))
        self.assertEqual(len({row["answer"] for row in supplied}), 6)

    def test_long_title_stays_in_the_summary_for_different_outcomes(self):
        rows = build(DATA / "lora_dialogue_pilot_v1_train.jsonl", source_variety=True)
        prefix = "Okul tanışma buluşması "
        examples = [row for row in rows if row["answer"].startswith(prefix)]
        self.assertEqual(len(examples), 4)
        self.assertTrue(all(prefix in row["prompt"] for row in examples))
        self.assertEqual(sum("iptal edildi" in row["answer"] for row in examples), 2)
        self.assertEqual(sum("günü yapılacak" in row["answer"] for row in examples), 2)
