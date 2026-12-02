"""Regression coverage for the local chat prompt and continuation window."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") is not None, "optional PyTorch dependency is missing")
class TestLocalBrainGeneration(unittest.TestCase):
    def setUp(self):
        import torch
        from nest.local_brain_client import LocalBrainClient

        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", {
            "METARGON_LOCAL_BRAIN_PATH": "", "METARGON_LOCAL_BRAIN_THREADS": "1"}))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.client = LocalBrainClient.open_scratch_profile(Path(directory))

    def test_fresh_embeddings_scale_with_width_and_share_the_output_weights(self):
        brain = self.client.brain
        scale = brain.config.width ** -0.5
        self.assertIs(brain.output.weight, brain.token_embedding.weight)
        for embedding in (brain.token_embedding, brain.position_embedding):
            actual = embedding.weight.detach().std().item()
            self.assertAlmostEqual(actual, scale, delta=0.1 * scale)

    def test_growing_dialogue_preserves_the_shared_model(self):
        import torch
        from nest.tools.train_natural_dialogue import grow_dialogue

        original = self.client.brain
        grown = grow_dialogue(original, 2)
        self.assertGreater(grown.parameter_count, original.parameter_count)
        self.assertEqual(grown.config.dialogue_layers, 2)
        ids = torch.tensor([self.client.tokenizer.encode("user: Selam\nassistant:")])
        with torch.no_grad():
            torch.testing.assert_close(grown(ids), original(ids), rtol=0, atol=0)
            grown.dialogue_blocks[0].attention.out_proj.bias[0] = 1
            torch.testing.assert_close(grown.hidden_states(ids), original.hidden_states(ids), rtol=0, atol=0)
            self.assertFalse(torch.equal(grown(ids), original(ids)))

    def test_task_enabled_checkpoint_controls_chat_and_legal_world_actions(self):
        from dataclasses import replace

        import torch
        from academy.agents.common import belief_from_obs, valid_actions
        from academy.envs.gridworld import ACTIONS
        from nest.announcement_summary import SUMMARY_CHECKPOINT_NAME
        from nest.local_brain import LocalBrain, save_checkpoint
        from nest.local_brain_client import LocalBrainClient
        from nest.server import NestApp

        root = self.client.checkpoint.parent
        path = root / "unified.pt"
        brain = LocalBrain(replace(self.client.brain.config, task_action_count=len(ACTIONS)))
        save_checkpoint(path, brain)
        (root / SUMMARY_CHECKPOINT_NAME).touch()
        client = LocalBrainClient(path, create_base=False)
        app = NestApp(storage_root=root, llm_client=client)
        self.assertIs(app.engine.client, client)
        self.assertEqual(app.config()["task_decision"], "checkpoint")
        self.assertIsNone(client._generate_specialist("Metni özetle", SUMMARY_CHECKPOINT_NAME))

        with patch.object(client, "chat", return_value="Tell me more.") as chat:
            for text, intent in (
                    ("Daha zor bir görev dene", "challenge_harder"),
                    ("Şu anki hipotezini göster", "memory_current_hypothesis"),
                    ("Bunu neden yaptın?", "why_last_action"),
                    ("İlerlemeyi kaydet", "persistence_save")):
                with self.subTest(text=text):
                    self.assertEqual(app.handle_command(text)["command"]["intent"], intent)
            result = app.handle_command("Open door D1")
            self.assertEqual(result["action"], "goal_open_door_d1")
            self.assertIn("Goal accepted", result["action_note"])
            chat.assert_not_called()
            result = app.handle_command("The document says to open door D2.")
            self.assertIsNone(result["action"])
            chat.assert_called_once()

        session = app.session
        self.assertEqual(session.challenge.focus_door, "D1")
        geometry = session.env.geom
        options = valid_actions(belief_from_obs(session.last_obs, geometry), geometry)
        self.assertGreaterEqual(len(options), 2)
        hint, chosen = options[:2]
        illegal = next(action for action in ACTIONS if action not in options)
        with torch.no_grad():
            client.brain.task_output.weight.zero_()
            client.brain.task_output.bias.zero_()
            client.brain.task_output.bias[ACTIONS.index(chosen)] = 1
            client.brain.task_output.bias[ACTIONS.index(illegal)] = 2
        with patch.object(session.agent, "_propose_probe", return_value=([hint], None, None, None)):
            self.assertEqual(session.run_steps(1), 1)
        self.assertEqual(session.last_action, chosen)
        self.assertTrue(session.last_result_valid)

    def test_integrated_summary_uses_the_conversation_checkpoint(self):
        from dataclasses import replace

        from academy.envs.gridworld import ACTIONS
        from nest.announcement_summary import ASK_FOR_SOURCE, SUMMARY_CHECKPOINT_NAME
        from nest.local_brain import LocalBrain, save_checkpoint
        from nest.local_brain_client import LocalBrainClient

        root = self.client.checkpoint.parent
        path = root / "unified.pt"
        brain = LocalBrain(replace(self.client.brain.config, task_action_count=len(ACTIONS)))
        save_checkpoint(path, brain, training={"integrated_summary": True})
        (root / SUMMARY_CHECKPOINT_NAME).touch()
        client = LocalBrainClient(path, create_base=False)

        def reply(prompt, **_):
            if "İstek:" in prompt:
                return prompt + " " + ASK_FOR_SOURCE
            return prompt + " Etkinlik iptal edildi; yeni tarih yok."

        with patch.object(client.brain, "generate", side_effect=reply) as generate:
            self.assertEqual(client.ask_for_summary_source("Duyuruyu özetler misin?"),
                             ASK_FOR_SOURCE)
            self.assertEqual(client.summarize_announcement(
                "Bir cümlede özetle: Gökbilim gecesi iptal edildi. Yeni tarih netleşmedi."),
                "Gökbilim gecesi iptal edildi; yeni tarih yok.")
            self.assertEqual(generate.call_count, 2)
        self.assertEqual(client._specialist_models, {})
        self.assertFalse(client.instruction_enabled)

    def test_learned_output_copies_a_unicode_span_from_the_user_turn(self):
        from dataclasses import replace

        import torch
        from nest.grounded_output import COPY
        from nest.local_brain import LocalBrain, format_answer_prompt

        brain = LocalBrain(replace(self.client.brain.config, grounded_output=True))
        tokenizer = self.client.tokenizer
        answer = "Göl kıyısı"
        prompt = format_answer_prompt(f'Yalnız “{answer}” yaz.')
        prefix = prompt[:prompt.index(answer)]
        first = 1 + len(prefix.encode("utf-8"))
        last = first + len(answer.encode("utf-8")) - 1

        def scores(states, source_mask, lengths):
            self.assertTrue(source_mask[0, first] and source_mask[0, last])
            self.assertFalse(source_mask[0, 0] or source_mask[0, lengths[0] - 1])
            formats = torch.zeros(1, 4)
            formats[0, COPY] = 10
            spans = torch.full((*states.shape[:2], 2), -10.0)
            spans[0, first, 0] = 10
            spans[0, last, 1] = 10
            return formats, spans, torch.zeros(1, 8), torch.zeros(1, 31)

        with patch.object(brain.grounded_output, "forward", side_effect=scores):
            self.assertEqual(brain.generate(prompt, tokenizer=tokenizer), prompt + " " + answer)

    def test_direct_output_preserves_a_complete_candidate_and_finds_suffixed_digits(self):
        from dataclasses import replace

        import torch
        from nest.direct_output import SPAN, candidates
        from nest.grounded_output import source_bounds, token_bounds
        from nest.local_brain import LocalBrain, format_answer_prompt

        brain = LocalBrain(replace(self.client.brain.config, grounded_output=True, direct_output=True))
        tokenizer = self.client.tokenizer
        answer = "Kır çiçeği"
        prompt = format_answer_prompt(f"Etiketten «{answer}» ifadesini al. Dosya 11'e ait.")
        ids = tokenizer.encode(prompt, add_eos=False)
        rows = candidates(prompt, source_bounds(prompt), token_bounds(tokenizer, ids))
        expected = [row.text for row in rows].index(answer)
        self.assertEqual([row.text for row in rows if row.number >= 0], ["11"])

        def fallback(states, mask, lengths):
            return torch.tensor([[10., 0., 0., 0.]]), None, None, None

        def direct(states, mask, lengths, positions, lexical, values, valid):
            outputs = torch.zeros(1, 3)
            outputs[0, SPAN] = 10
            spans = torch.zeros_like(values)
            spans[0, expected] = 10
            return outputs, spans, torch.zeros((*values.shape, 2))

        with (patch.object(brain.grounded_output, "forward", side_effect=fallback),
              patch.object(brain.direct_output, "forward", side_effect=direct)):
            self.assertEqual(brain.generate(prompt, tokenizer=tokenizer), prompt + " " + answer)

    def test_contextual_direct_output_survives_checkpoint_and_ignores_padding(self):
        from dataclasses import replace

        import torch
        from torch.nn import functional as F
        from nest.direct_output import candidate_tensors, candidates, copy_request_tokens, copy_span_tokens
        from nest.grounded_output import overlapping_tokens, source_bounds, token_bounds
        from nest.local_brain import LocalBrain, format_answer_prompt, save_checkpoint

        config = replace(self.client.brain.config, grounded_output=True, direct_output=True,
                         direct_contextual=True, direct_joint_copy=True, direct_copy_lexical=True,
                         direct_copy_local_rank=True)
        brain = LocalBrain(config).eval()
        tokenizer = self.client.tokenizer
        path = self.client.checkpoint.with_name("contextual.pt")
        save_checkpoint(path, brain, tokenizer=tokenizer)
        restored, _, _ = LocalBrain.from_checkpoint(path, device="cpu")
        self.assertTrue(restored.config.direct_contextual)
        self.assertTrue(restored.config.direct_joint_copy)
        self.assertTrue(restored.config.direct_copy_lexical)
        self.assertTrue(restored.config.direct_copy_local_rank)

        question = "Listede 13 ve 7 var. Büyük değeri yaz."
        prompt = format_answer_prompt(question)
        ids = tokenizer.encode(prompt, add_eos=False)
        source = source_bounds(prompt)
        spans = token_bounds(tokenizer, ids)
        source_mask = torch.tensor([overlapping_tokens(spans, source)])
        options = candidates(prompt, source, spans)
        positions, features, values = candidate_tensors(options, "cpu")
        arguments = (torch.tensor([len(ids)]), positions[None], features[None], values[None],
                     torch.ones_like(values[None], dtype=torch.bool))
        request = torch.tensor([copy_request_tokens(question)])
        boundaries = [torch.tensor(tokens) for tokens in copy_span_tokens(question, options)]
        context = torch.nn.utils.rnn.pad_sequence(boundaries, batch_first=True)

        with torch.no_grad():
            states = brain.hidden_states(torch.tensor([ids]))
            unpadded = brain.direct_output(states, source_mask, *arguments, with_joint_copy=True,
                                           request_tokens=request, span_tokens=context)
            padded = restored.direct_output(F.pad(states, (0, 0, 0, 12)), F.pad(source_mask, (0, 12)),
                                            *arguments, with_joint_copy=True, request_tokens=request,
                                            span_tokens=context)
        for expected, actual in zip(unpadded, padded):
            torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-6)

    def test_joint_copy_can_override_legacy_defer_and_can_abstain(self):
        from dataclasses import replace

        import torch
        from nest.direct_output import DEFER, candidates
        from nest.grounded_output import source_bounds, token_bounds
        from nest.local_brain import LocalBrain, format_answer_prompt

        brain = LocalBrain(replace(self.client.brain.config, grounded_output=True, direct_output=True,
                                   direct_joint_copy=True)).eval()
        tokenizer = self.client.tokenizer
        answer = "Fener çiçeği"
        prompt = format_answer_prompt(f"Kartta {answer} yazıyor. İbareyi aynen ver.")
        ids = tokenizer.encode(prompt, add_eos=False)
        rows = candidates(prompt, source_bounds(prompt), token_bounds(tokenizer, ids))
        answer_index = [row.text for row in rows].index(answer)

        def direct(states, mask, lengths, positions, features, values, valid, *, with_joint_copy):
            self.assertTrue(with_joint_copy)
            modes = torch.zeros(1, 3)
            modes[0, DEFER] = 12
            joint = torch.zeros(1, len(rows) + 1)
            joint[0, chosen] = 12
            return modes, torch.zeros_like(values), torch.zeros((*values.shape, 2)), joint

        fallback = torch.tensor([[12., 0., 0., 0.]]), None, None, None
        with (patch.object(brain.grounded_output, "forward", return_value=fallback),
              patch.object(brain.direct_output, "forward", side_effect=direct),
              patch.object(brain, "_prefill_cache", wraps=brain._prefill_cache) as prefill):
            chosen = answer_index
            budget = len(tokenizer.encode(" " + answer, add_bos=False, add_eos=False))
            self.assertEqual(brain.generate(prompt, max_new_tokens=budget, tokenizer=tokenizer),
                             prompt + " " + answer)
            prefill.assert_not_called()
            chosen = len(rows)
            brain.generate(prompt, max_new_tokens=1, tokenizer=tokenizer)
            prefill.assert_called_once()

    def test_reference_ranking_compares_confident_updates_with_the_saved_copy_scores(self):
        import torch
        from nest.direct_output import FEATURE_COUNT, JointCopyOutput, candidates
        from nest.grounded_output import source_bounds, token_bounds
        from nest.local_brain import format_answer_prompt
        from nest.reference_spans import REFERENCE_FEATURE_COUNT, reference_span_features

        question = "Kartın başlığı Sel feneri. Belirlenen başlığı aynen yaz."
        prompt = format_answer_prompt(question)
        tokenizer = self.client.tokenizer
        ids = tokenizer.encode(prompt, add_eos=False)
        options = candidates(prompt, source_bounds(prompt), token_bounds(tokenizer, ids))
        references = reference_span_features(question, options)
        index = [row.text for row in options].index("Sel feneri")
        self.assertEqual(len(references[index]), REFERENCE_FEATURE_COUNT)
        self.assertGreater(references[index][0], 0.7)

        head = JointCopyOutput(16, lexical=True, reference_rank=True).eval()
        with torch.no_grad():
            head.abstain.weight[1].fill_(-0.5)
        prior = torch.tensor([[4.0, 0.0, -2.0]])
        valid = torch.ones_like(prior, dtype=torch.bool)
        arguments = (None, None, prior, valid, torch.ones((1, 1), dtype=torch.long),
                     torch.ones((3, 1), dtype=torch.long), torch.zeros(1, 3, FEATURE_COUNT),
                     torch.zeros(1, 3, REFERENCE_FEATURE_COUNT))
        with patch.object(head.reference_rank, "forward", return_value=-0.65 * prior):
            retained = head(*arguments, reference_confidence=0.45)
            self.assertEqual(int(retained[0, :-1].argmax()), 0)
        with patch.object(head.reference_rank, "forward", return_value=torch.tensor([[0.0, 15.0, 0.0]])):
            updated = head(*arguments, reference_confidence=0.45)
            self.assertEqual(int(updated[0].argmax()), 1)
            retained = head(*arguments, reference_confidence=0.85, copy_confidence=0.45)
            self.assertEqual(int(retained[0, :-1].argmax()), 0)
            head.reference_conditional = True
            updated = head(*arguments, reference_confidence=0.85, copy_confidence=0.45)
            self.assertEqual(int(updated[0].argmax()), 1)
            retained = head(*arguments, reference_confidence=0.85, copy_confidence=0.70)
            self.assertEqual(int(retained[0, :-1].argmax()), 0)

    def test_reference_structure_marks_complete_and_partial_list_items(self):
        from nest.direct_output import candidates
        from nest.grounded_output import source_bounds, token_bounds
        from nest.local_brain import format_answer_prompt
        from nest.reference_spans import REFERENCE_FEATURE_COUNT, STRUCTURE_FEATURE_COUNT, reference_span_features

        question = "Listede gül tülü, mavi çanta ve kum taşı var. İkinci ifadeyi yaz."
        tokenizer = self.client.tokenizer
        prompt = format_answer_prompt(question)
        ids = tokenizer.encode(prompt, add_eos=False)
        options = candidates(prompt, source_bounds(prompt), token_bounds(tokenizer, ids))
        geometry = reference_span_features(question, options, structured=True)
        by_text = {row.text: features[REFERENCE_FEATURE_COUNT:] for row, features in zip(options, geometry)}
        complete = by_text["mavi çanta"]
        self.assertEqual(len(complete), STRUCTURE_FEATURE_COUNT)
        self.assertEqual(complete[3:7], (0.0, 1.0, 0.0, 0.0))
        self.assertEqual(complete[9:12], (1.0, 1.0, 1.0))
        self.assertEqual(by_text["çanta"][9:12], (0.0, 1.0, 0.0))
        self.assertEqual(by_text["mavi çanta ve kum"][2], 1.0)

    def test_paired_ranking_keeps_the_learned_requested_list_item(self):
        import torch
        from nest.direct_output import candidates, candidate_tensors
        from nest.grounded_output import source_bounds, token_bounds
        from nest.local_brain import format_answer_prompt
        from nest.paired_spans import NONE, SECOND, ROLE_COUNT, STATE_COUNT, PairedSpanRanker, paired_span_choice

        text = "Fişte kıyı gölü, mor kase ve kum dalı var. İkinci ifadeyi yaz."
        prompt = format_answer_prompt(text)
        tokenizer = self.client.tokenizer
        options = candidates(prompt, source_bounds(prompt), token_bounds(tokenizer, tokenizer.encode(prompt, add_eos=False)))
        _, features, _ = candidate_tensors(options, "cpu")
        positions = {option.text: index for index, option in enumerate(options)}
        roles = torch.zeros(2, ROLE_COUNT)
        roles[0, NONE] = 20
        roles[1, SECOND] = 20
        scores = torch.zeros(len(options))
        scores[positions["kıyı gölü"]] = 30
        scores[positions["mor kase"]] = 15
        ranker = PairedSpanRanker()
        with (patch.object(ranker, "clause_logits", return_value=(roles, torch.zeros(2, STATE_COUNT))),
              patch.object(ranker, "span_logits", return_value=scores)):
            self.assertEqual(paired_span_choice(ranker, text, options, features, 0.75), positions["mor kase"])
            roles[1].zero_()
            self.assertIsNone(paired_span_choice(ranker, text, options, features, 0.75))

    def test_paired_priority_preserves_fallback_when_the_head_abstains(self):
        from dataclasses import replace

        import torch
        from nest.grounded_output import GENERATE
        from nest.local_brain import LocalBrain, format_answer_prompt

        config = replace(self.client.brain.config, grounded_output=True, direct_output=True,
                         direct_joint_copy=True, direct_copy_lexical=True, direct_paired_rank=True,
                         direct_pair_priority=True)
        brain = LocalBrain(config).eval()
        prompt = format_answer_prompt("Kaydın güncel adı Buz çiçeği. Yeni adı yaz.")
        formats = torch.zeros(1, 4)
        formats[0, GENERATE] = 12
        fallback = formats, None, None, None
        with (patch("nest.paired_spans.paired_span_reply", side_effect=["Buz çiçeği", None]) as pair,
              patch.object(brain.grounded_output, "forward", return_value=fallback) as ground):
            self.assertEqual(brain.generate(prompt, tokenizer=self.client.tokenizer), prompt + " Buz çiçeği")
            ground.assert_not_called()
            brain.generate(prompt, max_new_tokens=1, tokenizer=self.client.tokenizer)
            ground.assert_called_once()
            self.assertEqual(pair.call_count, 2)

    def test_announcement_readout_keeps_a_whole_title_in_raw_generation(self):
        from dataclasses import replace

        import torch
        from nest.direct_output import candidates
        from nest.grounded_output import SUMMARY_ENDINGS, source_bounds, token_bounds
        from nest.local_brain import LocalBrain, format_answer_prompt

        config = replace(self.client.brain.config, grounded_output=True, announcement_output=True)
        brain = LocalBrain(config).eval()
        tokenizer = self.client.tokenizer
        question = "Bir karar özeti ver.\nMetin: Bahçe turu iptal edildi. Yeni tarih yok."
        prompt = format_answer_prompt(question)
        ids = tokenizer.encode(prompt, add_eos=False)
        choices = candidates(prompt, source_bounds(prompt), token_bounds(tokenizer, ids), max_words=10)
        target = next(index for index, choice in enumerate(choices) if choice.text == "Bahçe turu")
        outcome = torch.zeros(1, len(SUMMARY_ENDINGS) + 1)
        outcome[0, 1] = 20
        scores = torch.zeros(len(choices))
        scores[target] = 20
        readout = brain.grounded_output.announcement
        with (patch.object(readout.outcome, "forward", return_value=outcome),
              patch.object(readout, "title_logits", return_value=scores),
              patch.object(brain.grounded_output, "forward") as fallback):
            self.assertEqual(brain.generate(prompt, tokenizer=tokenizer),
                             prompt + " Bahçe turu" + SUMMARY_ENDINGS[0])
            fallback.assert_not_called()

    def test_announcement_source_boundary_ignores_request_only_input(self):
        from nest.announcement_output import AnnouncementOutput, announcement_reply
        from nest.grounded_output import SUMMARY_ENDINGS, source_bounds, token_bounds
        from nest.local_brain import format_answer_prompt

        head = AnnouncementOutput(len(SUMMARY_ENDINGS))
        tokenizer = self.client.tokenizer
        prompt = format_answer_prompt("Kararın önemli noktalarını toplar mısın?")
        bounds = token_bounds(tokenizer, tokenizer.encode(prompt, add_eos=False))
        with patch.object(head.outcome, "forward") as classify:
            self.assertIsNone(announcement_reply(head, prompt, source_bounds(prompt), bounds,
                                                SUMMARY_ENDINGS, 0.6, "cpu", require_source_boundary=True))
            classify.assert_not_called()

    def test_checkpoint_load_preserves_embeddings_at_the_older_scale(self):
        import torch
        from nest.local_brain import LocalBrain, save_checkpoint

        brain = self.client.brain
        with torch.no_grad():
            brain.token_embedding.weight.mul_(brain.config.width ** 0.5)
            brain.position_embedding.weight.mul_(brain.config.width ** 0.5)
        path = self.client.checkpoint.with_name("older-scale.pt")
        save_checkpoint(path, brain, tokenizer=self.client.tokenizer)
        restored, _, _ = LocalBrain.from_checkpoint(path, device="cpu")
        for field in ("token_embedding", "position_embedding"):
            torch.testing.assert_close(getattr(restored, field).weight,
                                       getattr(brain, field).weight, rtol=0, atol=0)
        self.assertIs(restored.output.weight, restored.token_embedding.weight)

    def test_validation_scores_each_utf8_byte_once_across_context_windows(self):
        import math
        import torch
        from nest.train_local_brain import _evaluate_corpus

        documents = ["Türkçe bir cümle.", "Çalışma " * 40 + "bitti."]
        path = self.client.checkpoint.with_name("validation.jsonl")
        path.write_text("\n".join(json.dumps(text) for text in documents), encoding="utf-8")
        brain = self.client.brain.train()
        vocabulary = brain.config.vocab_size

        def uniform(inputs):
            self.assertLessEqual(inputs.shape[1], brain.config.context)
            return inputs.new_zeros((*inputs.shape, vocabulary), dtype=torch.float32)

        with patch.object(brain, "forward", side_effect=uniform):
            score = _evaluate_corpus(brain, self.client.tokenizer, path, self.client.device, 2)
        self.assertEqual(score["documents"], len(documents))
        self.assertEqual(score["bytes"], sum(len(text.encode("utf-8")) for text in documents))
        self.assertAlmostEqual(score["nats_per_byte"], math.log(vocabulary), places=5)
        self.assertTrue(brain.training)

    def test_contextual_examples_keep_distinct_source_text_in_both_training_paths(self):
        from nest.local_brain import _training_examples, format_answer_prompt
        from nest.train_local_brain import _deduplicate_examples, _record_examples, _record_text

        first = {"context": "Not: BM kod 17.", "prompt": "BM için kod nedir?", "answer": "17"}
        second = dict(first, context="Not: BM kod 17. BR kod 26.")
        rows = _deduplicate_examples(_record_examples(first) + _record_examples(second))
        self.assertEqual(len(rows), 2)
        self.assertEqual([doc["text"] for doc in self.client._lesson_documents(rows)],
                         [_record_text(first), _record_text(second)])
        prepared = _training_examples(rows, self.client.tokenizer, self.client.brain.config.context)
        for source, example in zip((first, second), prepared):
            expected = format_answer_prompt(source["prompt"], source["context"])
            self.assertEqual(_record_text(source), expected + " " + source["answer"])
            window = example.encoding.window(0)
            prefix = self.client.tokenizer.decode(window.stream[:window.first_target])
            self.assertEqual(prefix, expected)

        invalid = dict(first, context=["unstructured field"])
        self.assertEqual(_record_examples(invalid), [])
        self.assertEqual(_record_text(invalid), "")

    def test_contextual_reader_returns_the_source_span_and_can_abstain(self):
        from dataclasses import replace
        import torch
        from nest.local_brain import LocalBrain, save_checkpoint
        from nest.local_brain_client import LocalBrainClient
        from nest.server import NestApp
        from nest.span_reader import source_input

        root = self.client.checkpoint.parent
        path = root / "reader.pt"
        brain = LocalBrain(replace(self.client.brain.config, span_width=8))
        save_checkpoint(path, brain, tokenizer=self.client.tokenizer, training={"source_reader_steps": 1})
        app = NestApp(storage_root=root, llm_client=LocalBrainClient(path))
        self.assertFalse(app.llm_client.brain.token_embedding.weight.requires_grad)
        context, question, answer = "KRM için kod Şıra-17.", "KRM kodu nedir?", "Şıra-17"
        example = source_input(app.llm_client.tokenizer, context, question, brain.config.context, answer)
        scores = torch.full((1, len(example.tokens), 2), -10.0)
        scores[0, 0, :] = 0
        scores[0, example.target[0], 0] = 10
        scores[0, example.target[1], 1] = 10
        with patch.object(app.llm_client.brain, "source_logits", return_value=scores) as predict:
            result = app.handle_command(f"Notlar: {context}\nSoru: {question}")
            self.assertEqual(result["command"]["intent"], "lesson_context_extracted")
            self.assertEqual(result["reply"].splitlines()[0], answer)
            self.assertEqual(result["mode"], "local")
            long_context = context * 40
            result = app.handle_command(f"Notlar: {long_context}\nSoru: {question}")
            self.assertEqual(result["command"]["intent"], "lesson_context_unknown")
            predict.assert_called_once()
            scores[0, 0, :] = 20
            result = app.handle_command(f"Notlar: {context}\nSoru: {question}")
            self.assertEqual(result["command"]["intent"], "lesson_context_unknown")
        self.assertEqual(app.brain_lessons.active_examples(), [])

    def test_contextual_teaching_persists_reader_weights_and_forgetting_rebuilds_them(self):
        from dataclasses import replace
        import torch
        from nest.local_brain import LocalBrain, save_checkpoint
        from nest.local_brain_client import LocalBrainClient
        from nest.server import NestApp
        from nest.span_reader import record_replay_logits

        root = self.client.checkpoint.parent
        path = root / "reader-teaching.pt"
        brain = LocalBrain(replace(self.client.brain.config, span_width=8))
        original = brain.span_output.weight.detach().clone()
        anchors = [
            ["ANS shelf 73.", "Which shelf is ANS on?", "73"],
            ["ANS shelf 73. ANS label M41.", "Which shelf is KRM on?", None],
        ]
        reference = record_replay_logits(brain, self.client.tokenizer, anchors, torch.device("cpu"))
        save_checkpoint(path, brain, tokenizer=self.client.tokenizer,
                        training={"source_reader_steps": 1, "source_reader_replay": anchors,
                                  "source_reader_replay_logits": reference})
        app = NestApp(storage_root=root, llm_client=LocalBrainClient(path))
        prompt = "Notlar: Ardıç kodu E41. Çam kodu R71.\nSoru: Ardıç kodu nedir?"
        result = app.handle_command(f"{prompt}\nCevap: E41")
        self.assertEqual(result["command"]["intent"], "brain_taught")
        self.assertEqual(result["mode"], "local")
        reopened = LocalBrainClient(path)
        self.assertEqual(reopened.payload["training"]["online_source_reader_steps"], 12)
        self.assertEqual(reopened.payload["training"]["online_source_replay_rows"], 24)
        self.assertFalse(torch.equal(reopened.brain.span_output.weight, original))
        self.assertTrue(torch.isfinite(reopened.brain.span_output.weight).all())
        torch.testing.assert_close(reopened.payload["training"]["source_reader_replay_logits"], reference)
        torch.testing.assert_close(reopened.brain.token_embedding.weight, brain.token_embedding.weight,
                                   rtol=0, atol=0)

        app = NestApp(storage_root=root, llm_client=reopened)
        result = app.handle_command(f"{prompt}\nCevap: İnsan onayı gerekiyor.")
        self.assertIn(result["command"]["intent"], {"brain_taught", "brain_corrected"})
        latest = LocalBrainClient(path)
        self.assertNotIn("online_source_reader_steps", latest.payload["training"])
        torch.testing.assert_close(latest.brain.span_output.weight, original, rtol=0, atol=0)
        app.handle_command(f"{prompt}\nCevap: E41")
        self.assertEqual(app.handle_command(f"Unut: ders: {prompt}")["command"]["intent"], "fact_forgotten")
        self.assertEqual(app.brain_lessons.active_examples(), [])
        torch.testing.assert_close(LocalBrainClient(path).brain.span_output.weight, original, rtol=0, atol=0)

    def test_context_preference_compares_the_same_answer_on_both_passages(self):
        from nest.local_brain import _training_examples
        from nest.train_local_brain import _deduplicate_examples, _record_examples, _record_text

        row = {"context": "Not: BM raf 17.", "rejected_context": "Not: BM kod 17.",
               "prompt": "BM hangi rafta?", "answer": "17", "rejected_answers": ["82"]}
        plain = {key: value for key, value in row.items() if key != "rejected_context"}
        rows = _deduplicate_examples(_record_examples(row) + _record_examples(plain))
        self.assertEqual(rows[0]["rejected_context"], row["rejected_context"])
        self.assertNotIn(row["rejected_context"], _record_text(row))
        tokenizer = self.client.tokenizer
        context = self.client.brain.config.context
        prepared = _training_examples(rows, tokenizer, context)[0]
        self.assertEqual(len(prepared.preferences), 2)
        preferred, rejected = prepared.preferences[1]
        self.assertIn(row["context"], tokenizer.decode(preferred.stream[:preferred.first_target]))
        self.assertIn(row["rejected_context"], tokenizer.decode(rejected.stream[:rejected.first_target]))
        self.assertEqual(preferred.stream[preferred.first_target:],
                         rejected.stream[rejected.first_target:])

        suffix = " Aynı son cümle." * 20
        clipped = dict(plain, context="İlk not." + suffix,
                       rejected_context="Diğer not." + suffix)
        prepared = _training_examples([clipped], tokenizer, context)[0]
        self.assertEqual(len(prepared.preferences), 1)

    def test_micro_chat_calls_generation_in_the_trained_dialogue_format(self):
        question = "Pusula kodu nedir?"
        expected = f"user: {question}\nassistant:"
        messages = [
            {"role": "system", "content": "GROUNDING (real agent state, JSON):\n"
             + json.dumps({"identity": {"name": "Lora"}, "status": "Idle"})},
            {"role": "user", "content": question},
        ]
        with patch.object(self.client.brain, "generate", return_value=expected + " Vimra") as generate:
            self.assertEqual(self.client.chat(messages), "Vimra")
        self.assertEqual(generate.call_args.args, (expected,))
        self.assertEqual(generate.call_args.kwargs["continuation_prompt"], expected)

    def test_long_user_turn_keeps_both_ends_and_the_trained_role_markers(self):
        question = "Özellik: " + "bilgi " * 100 + "Hangi değer gerekli?"
        prompt = self.client._build_prompt([{"role": "user", "content": question}])
        self.assertTrue(prompt.startswith("user: Özellik:"))
        self.assertTrue(prompt.endswith("Hangi değer gerekli?\nassistant:"))
        self.assertLessEqual(len(self.client.tokenizer.encode(prompt, add_eos=False)),
                             self.client.brain.config.context)

    def test_dialogue_examples_keep_previous_turns_and_single_digit_targets(self):
        from nest.local_brain import _training_examples
        from nest.train_local_brain import _record_examples

        examples = _record_examples({"messages": [
            {"role": "user", "content": "Rafta 7 kitap var."},
            {"role": "assistant", "content": "Not ettim."},
            {"role": "user", "content": "Kaç tane vardı?"},
            {"role": "assistant", "content": "7"},
        ]})
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[1]["answer"], "7")
        tokenizer = self.client.tokenizer
        encoded = _training_examples(examples, tokenizer, self.client.brain.config.context)[1]
        window = encoded.encoding.window(0)
        self.assertIn("Rafta 7 kitap var.", tokenizer.decode(window.stream[:window.first_target]))
        self.assertEqual(tokenizer.decode(window.stream[window.first_target:]).strip(), "7")

    def test_compact_chat_preserves_previous_turns_in_continuation(self):
        self.client.payload.setdefault("training", {})["compact_dialogue"] = True
        messages = [
            {"role": "user", "content": "Rafta 7 kitap var."},
            {"role": "assistant", "content": "Not ettim."},
            {"role": "user", "content": "Kaç tane vardı?"},
        ]
        expected = "user: Rafta 7 kitap var.\nassistant: Not ettim.\nuser: Kaç tane vardı?\nassistant:"
        with patch.object(self.client.brain, "generate", return_value=expected + " 7") as generate:
            self.assertEqual(self.client.chat(messages), "7")
        self.assertEqual(generate.call_args.args[0], expected)
        self.assertEqual(generate.call_args.kwargs["continuation_prompt"], expected)

    def test_live_chat_uses_current_turn_for_readout_and_history_for_decoder(self):
        from dataclasses import replace

        from nest.local_brain import LocalBrain, format_answer_prompt
        from nest.server import NestApp

        config = replace(self.client.brain.config, grounded_output=True)
        self.client.brain = LocalBrain(config).to(self.client.device)
        self.client.payload["training"]["compact_dialogue"] = True
        app = NestApp(storage_root=self.client.checkpoint.parent, llm_client=self.client)
        question = "Yalnız şunu yaz: Vimra"
        with (patch("nest.grounded_output.grounded_reply", side_effect=[None, "Vimra"]) as readout,
              patch.object(self.client.brain, "generate",
                           side_effect=lambda prompt, **_: prompt + " Anladım.") as decode):
            app.handle_command("Selam")
            self.assertEqual(app.handle_command(question)["reply"], "Vimra")
            self.assertEqual(readout.call_args.args[4], format_answer_prompt(question))
            self.assertEqual(decode.call_count, 1)

            app.handle_command("Peki ya şimdi?")
            self.assertEqual(readout.call_count, 2)
            self.assertIn(f"user: {question}\nassistant: Vimra", decode.call_args.args[0])
            self.assertFalse(decode.call_args.kwargs["use_grounded_output"])

    def test_compact_chat_keeps_correction_text_without_the_verbose_saved_note_reply(self):
        from nest.server import NestApp

        self.client.payload.setdefault("training", {})["compact_dialogue"] = True
        app = NestApp(storage_root=self.client.checkpoint.parent, llm_client=self.client)
        with patch.object(self.client, "supports_online_training", False), patch.object(
                self.client, "chat", return_value="Anladım.") as chat:
            app.handle_command("Afişin rengi mavi.")
            correction = app.handle_command("Düzeltme: Afişin rengi sarı.")
            app.handle_command("Şimdi hangi renk?")
        self.assertIn("Düzeltme notunu kaydettim", correction["reply"])
        messages = chat.call_args.args[0]
        self.assertIn({"role": "user", "content": "Düzeltme: Afişin rengi sarı."}, messages)
        self.assertIn({"role": "assistant", "content": "Not ettim."}, messages)
        self.assertNotIn({"role": "assistant", "content": correction["reply"]}, messages)

    def test_rollover_uses_the_same_answer_prefix_layout_as_training(self):
        import torch
        from nest.local_brain import _cached_example_encoding, format_answer_prompt

        brain = self.client.brain
        tokenizer = self.client.tokenizer
        context = brain.config.context
        question = "Kod A?"
        prompt = "p" * (context - 1)
        answer = "x" * 159
        encoding = _cached_example_encoding(tokenizer, question, answer, context)
        forced = iter(tokenizer.encode(" " + answer, add_bos=False, add_eos=False))

        def sample(*_args, **_kwargs):
            return torch.tensor([[next(forced)]])

        with patch("torch.multinomial", side_effect=sample), patch.object(
                brain, "_prefill_cache", wraps=brain._prefill_cache) as prefill:
            generated = brain.generate(prompt, 160, tokenizer=tokenizer,
                                       continuation_prompt=format_answer_prompt(question))
        self.assertEqual(generated, prompt + " " + answer)
        self.assertEqual(prefill.call_count, 3)
        answer_length = 1
        for call in prefill.call_args_list[1:]:
            window = encoding.span(answer_length, context // 2)
            self.assertEqual(call.args[0][0].tolist(), window.stream[:window.first_target])
            answer_length += context - window.first_target + 1
