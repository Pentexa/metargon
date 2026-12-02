"""Regression coverage for publishing a rebuilt local checkpoint."""
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") is not None, "optional PyTorch dependency is missing")
class TestLocalBrainRebuild(unittest.TestCase):
    def setUp(self):
        import torch
        from nest.local_brain import _optimizer_sidecar_path
        from nest.local_brain_client import LocalBrainClient

        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", {"METARGON_LOCAL_BRAIN_THREADS": "1"}))
        os.environ.pop("METARGON_LOCAL_BRAIN_PATH", None)
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.client = LocalBrainClient.open_scratch_profile(Path(directory))
        self.corrected = [{"prompt": "What color is the marker?", "answer": "Blue."}]
        self.client.learn_examples(
            [{"prompt": "What color is the marker?", "answer": "Green."}], steps=1)
        self.optimizer_path = _optimizer_sidecar_path(self.client.checkpoint)

    def _assert_rebuild_failure_preserves_active(self, failure, message):
        before = self.client.checkpoint.read_bytes()
        optimizer = self.optimizer_path.read_bytes()
        brain = self.client.brain
        with failure, self.assertRaisesRegex(RuntimeError, message):
            self.client.rebuild_from_memory(self.corrected, [])
        self.assertIs(self.client.brain, brain)
        self.assertEqual(self.client.checkpoint.read_bytes(), before)
        self.assertEqual(self.optimizer_path.read_bytes(), optimizer)

    def test_replay_failure_cannot_replace_the_active_model(self):
        from nest.local_brain_client import LocalBrainClient

        learn_examples = LocalBrainClient.learn_examples

        def fail_after_training(candidate, *args, **kwargs):
            learn_examples(candidate, *args, **kwargs)
            raise RuntimeError("injected replay error")

        failure = patch.object(LocalBrainClient, "learn_examples", fail_after_training)
        self._assert_rebuild_failure_preserves_active(failure, "injected replay error")

    def test_publish_failure_cannot_replace_the_active_model(self):
        path = self.client.checkpoint
        replace = os.replace

        def fail_publish(source, target):
            if target == path:
                raise RuntimeError("injected publish error")
            return replace(source, target)

        failure = patch("nest.persistence.os.replace", side_effect=fail_publish)
        self._assert_rebuild_failure_preserves_active(failure, "injected publish error")

    def test_successful_replay_publishes_a_reopenable_checkpoint(self):
        from nest.local_brain_client import LocalBrainClient

        previous_brain = self.client.brain
        outcome = self.client.rebuild_from_memory(self.corrected, [])
        self.assertTrue(outcome["rebuilt_from_base"])
        self.assertIsNot(self.client.brain, previous_brain)
        reopened = LocalBrainClient(self.client.checkpoint)
        self.assertEqual(reopened.payload["training"]["online_training_steps"], outcome["steps"])
        self.assertNotIn("optimizer_generation", reopened.payload)

    def test_rebuild_gives_each_selected_lesson_a_training_row(self):
        from nest import local_brain

        examples = [{"prompt": f"What is marker {index}?", "answer": "Blue."}
                    for index in range(34)]
        observed = set()
        answer_losses = local_brain._answer_losses

        def observe(brain, windows, device):
            for window in windows:
                prefix = self.client.tokenizer.decode(window.stream[:window.first_target])
                observed.add(prefix.removeprefix("user: ").split("\nassistant:", 1)[0])
            return answer_losses(brain, windows, device)

        with patch.object(local_brain, "_answer_losses", observe):
            self.client.rebuild_from_memory(examples, [])
        self.assertEqual(observed, {example["prompt"] for example in examples})

    def test_online_replay_surveys_the_older_lessons_before_prioritizing_one(self):
        import torch
        from nest import local_brain

        examples = [{"prompt": f"What is marker {index}?", "answer": "Blue."}
                    for index in range(9)]
        hardest = examples[0]["prompt"]
        newest = examples[-1]["prompt"]
        batches = []
        answer_losses = local_brain._answer_losses

        def observe(brain, windows, device):
            prompts = [self.client.tokenizer.decode(window.stream[:window.first_target])
                       .removeprefix("user: ").split("\nassistant:", 1)[0]
                       for window in windows]
            batches.append(prompts)
            sums, counts = answer_losses(brain, windows, device)
            extra = torch.tensor([100.0 if prompt == hardest else 0.0 for prompt in prompts],
                                 device=device)
            return sums + counts * extra, counts

        with patch.object(local_brain, "_answer_losses", observe):
            self.client.learn_examples(examples, steps=4)

        self.assertEqual(len(batches), 4)
        for batch in batches:
            self.assertEqual(batch[0], newest)
            self.assertEqual(len(set(batch)), 4)
        surveyed = {prompt for batch in batches[:3] for prompt in batch[1:]}
        self.assertEqual(surveyed, {example["prompt"] for example in examples[:-1]})
        self.assertEqual(batches[-1][1], hardest)

    def test_older_corpus_snapshot_is_rejected(self):
        from nest.local_brain import save_checkpoint
        from nest.local_brain_client import LocalBrainClient

        save_checkpoint(self.client.checkpoint, self.client.brain,
                        training={"training_runs": 1}, tokenizer=self.client.tokenizer)
        self.client = LocalBrainClient(self.client.checkpoint)
        # Rebuilding from the original random weights would discard the corpus run.
        with self.assertRaisesRegex(RuntimeError, "predates"):
            self.client.rebuild_from_memory(self.corrected, [])
        self.assertEqual(self.client.payload["training"]["training_runs"], 1)

    def test_corpus_replay_rotates_across_checkpoint_reopens(self):
        import torch
        from nest import local_brain
        from nest.local_brain_client import LocalBrainClient

        path = self.client.checkpoint.with_name("corpus.pt")
        tokenizer = self.client.tokenizer
        rows = torch.tensor([[local_brain.BOS_ID, letter, local_brain.EOS_ID, -1]
                             for letter in b"ABC"], dtype=torch.int32)
        local_brain.save_checkpoint(path, self.client.brain, tokenizer=tokenizer,
                                    training={"training_runs": 1, "corpus_replay": rows})
        used = []
        answer_losses = local_brain._answer_losses

        def observe(brain, windows, device):
            used.extend(tokenizer.decode(window.stream) for window in windows if window.first_target == 1)
            return answer_losses(brain, windows, device)

        with patch.object(local_brain, "_answer_losses", observe):
            first = LocalBrainClient(path).learn_examples(self.corrected, steps=1)
            reopened = LocalBrainClient(path)
            second = reopened.learn_examples(self.corrected, steps=1)
        self.assertEqual(used, ["A", "B", "C", "A"])
        self.assertEqual(first["steps"], second["steps"])
        self.assertEqual(second["corpus_replay_rows"], 2)
        training = LocalBrainClient(path).payload["training"]
        self.assertEqual(training["online_corpus_replay_rows"], 4)
        self.assertEqual(training["last_online_lesson_rate"], 0.0005)
        torch.testing.assert_close(training["corpus_replay"], rows)
