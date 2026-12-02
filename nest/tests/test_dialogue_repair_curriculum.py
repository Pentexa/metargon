import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from nest.dialogue_instructions import literal_reply, plan_prompt, two_step_task, valid_two_step_plan
from nest.tools.build_color_curriculum import _normalize, _user_turns
from nest.tools.build_dialogue_curriculum import _rows
from nest.tools.build_dialogue_repair_curriculum import build, build_plans


class TestDialogueRepairCurriculum(unittest.TestCase):
    def test_excludes_evaluation_turns_and_replay_alternatives(self):
        held_out = (_rows("lora_dialogue_pilot_v1_eval.jsonl")
                    + _rows("lora_dialogue_followup_v2_eval.jsonl")
                    + _rows("lora_summary_pairs_v1_eval.jsonl"))
        replay_row = {"prompt": "Yeni bir sözü aynen aktar: Umut", "answer": "Umut",
                      "category": "answerable", "alternatives": [held_out[0]["prompt"],
                                                               "Şu sözü aynen aktar: Umut"]}
        with TemporaryDirectory() as directory:
            replay = Path(directory) / "replay.jsonl"
            replay.write_text("\n".join(json.dumps(row) for row in [*held_out, replay_row]), encoding="utf-8")
            training = build(replay)
        kept = next(row for row in training if row["prompt"] == replay_row["prompt"])
        self.assertEqual(kept["alternatives"], ["Şu sözü aynen aktar: Umut"])
        known = {_user_turns(dict(row, prompt=prompt)) for row in training
                 for prompt in (row["prompt"], *row.get("alternatives", ()))}
        self.assertFalse(known & {_user_turns(row) for row in held_out})

    def test_plan_curriculum_leaves_out_the_normalized_evaluation_task(self):
        tasks = (two_step_task(row["prompt"]) for row in _rows("lora_dialogue_pilot_v1_eval.jsonl"))
        held_out = {_normalize(plan_prompt(task)) for task in tasks if task is not None}
        self.assertTrue(held_out)
        self.assertFalse(held_out & {_normalize(row["prompt"]) for row in build_plans()})

    def test_literal_reply_preserves_case_punctuation_and_value(self):
        self.assertEqual(literal_reply("Şu ifadeyi aynen gönder: Deniz-B38!"), "Deniz-B38!")
        self.assertIsNone(literal_reply("Tek sözcükle yaz: iki sözcük"))
        self.assertIsNone(literal_reply("Yalnız sonucu ver: 6 + 2"))

    def test_plan_must_use_the_named_subject_and_two_steps(self):
        task = two_step_task("Bir kupaya içme suyu doldurmak için iki kısa adım yaz.")
        self.assertIsNotNone(task)
        self.assertTrue(valid_two_step_plan(task, "Kupayı al. Su doldur."))
        self.assertFalse(valid_two_step_plan(task, "Bardağı al. Su doldur."))
        self.assertFalse(valid_two_step_plan(task, "Kupayı suyla doldur."))
