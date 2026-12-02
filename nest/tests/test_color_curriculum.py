import json
import tempfile
import unittest
from pathlib import Path

from nest.tools.build_color_curriculum import _user_turns, build
from nest.tools.build_dialogue_curriculum import COLORS, DATA, _rows


class TestColorCurriculum(unittest.TestCase):
    def test_replay_cannot_reintroduce_a_held_out_dialogue_with_a_different_ack(self):
        held = _rows("lora_dialogue_followup_v2_eval.jsonl")[0]
        changed = dict(held, history=[held["history"][0], ["assistant", "Peki."]])
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / "replay.jsonl"
            seed = (DATA / "lora_dialogue_pilot_v1_train.jsonl").read_text(encoding="utf-8")
            replay.write_text(seed.rstrip() + "\n" + json.dumps(changed, ensure_ascii=False) + "\n",
                              encoding="utf-8")
            self.assertNotIn(_user_turns(held), {_user_turns(row) for row in build(replay)})

    def test_each_color_is_taught_after_both_correction_acknowledgements(self):
        replay = DATA / "lora_dialogue_pilot_v1_train.jsonl"
        corrections = [row for row in build(replay) if row["category"] == "correction"]
        for color in COLORS:
            with self.subTest(color=color):
                rows = [row for row in corrections if row["answer"] == color.capitalize() + "."]
                self.assertEqual({row["history"][-1][1] for row in rows},
                                 {"Not ettim.", "Düzelttim."})
                self.assertTrue(any(row.get("rejected_answers") for row in rows))
