"""Measure note selection with held-out names, values, and Turkish questions."""

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory


_FORMS = {
    "kod": (
        "{} için kod nedir?", "{} hangi kodu taşıyor?", "Hangi kod {} için geçerli?",
        "Bana {} kodunu söyle.", "{} kod bilgisini verebilir misin?", "Aradığım kod {} için.",
        "{} varlığının kodu kaç?", "Notlara göre kod ne, {} için?",
    ),
    "raf": (
        "{} için raf numarası nedir?", "{} hangi rafta?", "Hangi raf {} için geçerli?",
        "Bana {} rafını söyle.", "{} raf bilgisini verebilir misin?", "Aradığım raf {} için.",
        "{} varlığının rafı kaç?", "Notlara göre raf ne, {} için?",
    ),
}
_HELD_FORMS = {
    "kod": ("{} kodunu söyler misin?", "{} için hangi kod not edilmiş?"),
    "raf": ("{} raf bilgisini söyler misin?", "{} için hangi raf not edilmiş?"),
}
_ANSWERS = ("Evet", "Hayır")
_CASES = 48
_BLOCKS = 6
_STEPS_PER_BLOCK = 125


def _groups(count, names, values, rng, forms):
    for index in range(count):
        subjects = rng.sample(names, 2)
        selected_values = rng.sample(values, 4)
        subject_index = index % 2
        attribute_index = (index // 2) % 2
        attribute = ("kod", "raf")[attribute_index]
        question = rng.choice(forms[attribute]).format(subjects[subject_index])
        notes = [f"Not: {subject} {name} {selected_values[2 * offset + position]}."
                 for offset, subject in enumerate(subjects)
                 for position, name in enumerate(("kod", "raf"))]
        correct = 2 * subject_index + attribute_index
        choices = [(note, position == correct) for position, note in enumerate(notes)]
        rng.shuffle(choices)
        yield question, choices


def _without_support(cases, names):
    rng = random.Random(271)
    for question, choices in cases:
        used_names = {note.split()[1] for note, _ in choices}
        distractor = rng.choice([name for name in names if name not in used_names])
        unsupported = []
        for note, correct in choices:
            if correct:
                _, _, attribute, value = note.split()
                note = f"Not: {distractor} {attribute} {value}"
            unsupported.append((note, False))
        yield question, unsupported


def _selection_counts(brain, tokenizer, cases, device):
    import torch
    from nest.local_brain import _answer_losses, _cached_example_encoding

    correct = accepted_correct = accepted_wrong = abstained = 0
    with torch.inference_mode():
        for question, choices in cases:
            windows = [_cached_example_encoding(tokenizer, question, answer,
                                                brain.config.context, note).window(0)
                       for note, _ in choices for answer in _ANSWERS]
            sums, counts = _answer_losses(brain, windows, device)
            losses = (sums / counts).view(-1, len(_ANSWERS))
            scores = losses[:, 1] - losses[:, 0]
            best = int(scores.argmax())
            is_correct = choices[best][1]
            accepted = float(scores[best]) > 0
            correct += is_correct
            accepted_correct += accepted and is_correct
            accepted_wrong += accepted and not is_correct
            abstained += not accepted
    return {"top_choice_correct": correct, "accepted_correct": accepted_correct,
            "accepted_wrong": accepted_wrong, "abstained": abstained}


def _training_rows(groups, contrast_context):
    for question, choices in groups:
        for note, correct in choices:
            row = {"context": note, "prompt": question, "answer": "Evet" if correct else "Hayır"}
            if contrast_context and correct:
                subject = note.split()[1]
                row["rejected_context"] = next(
                    other for other, valid in choices if not valid and other.split()[1] == subject)
            yield row


def measure(seed, *, contrast_context=False):
    import torch
    from nest.local_brain import (
        BPEByteTokenizer, BrainConfig, LocalBrain, format_answer_prompt,
        save_checkpoint, train_on_examples,
    )

    rng = random.Random(107)
    torch.manual_seed(seed)
    train_names, held_names = [], []
    for left_index, left in enumerate("BCDFGH"):
        for right_index, right in enumerate("LMNPRST"):
            split = held_names if (left_index + right_index) % 3 == 0 else train_names
            split.append(left + right)
    train_values = [str(value) for value in range(10, 100) if value % 4]
    held_values = [str(value) for value in range(10, 100) if value % 4 == 0]
    familiar = list(_groups(_CASES, held_names, held_values, rng, _FORMS))
    novel = list(_groups(_CASES, held_names, held_values, rng, _HELD_FORMS))
    unsupported = list(_without_support(novel, held_names))

    # Learn merges from the training form skeletons, never the evaluation names,
    # values, or phrasing. Names and values are filled in after tokenization setup.
    templates = [format_answer_prompt(form.format("XX"), f"Not: XX {attribute} VV.")
                 + " " + answer
                 for attribute, forms in _FORMS.items() for form in forms for answer in _ANSWERS]
    tokenizer = BPEByteTokenizer.train(templates * 20, vocab_size=396)
    device = torch.device("cpu")
    brain = LocalBrain(BrainConfig(64, 2, 2, 128, vocab_size=tokenizer.vocab_size)).eval()

    def evaluate(model):
        familiar_counts = _selection_counts(model, tokenizer, familiar, device)
        novel_counts = _selection_counts(model, tokenizer, novel, device)
        unsupported_counts = _selection_counts(model, tokenizer, unsupported, device)
        return {"familiar_phrasing": familiar_counts["top_choice_correct"],
                "unseen_phrasing": novel_counts["top_choice_correct"],
                "unseen_accepted_correct": novel_counts["accepted_correct"],
                "unseen_accepted_wrong": novel_counts["accepted_wrong"],
                "without_support_abstained": unsupported_counts["abstained"]}

    baseline = evaluate(brain)
    optimizer = None
    for _ in range(_BLOCKS):
        groups = _groups(64, train_names, train_values, rng, _FORMS)
        examples = list(_training_rows(groups, contrast_context))
        optimizer, _ = train_on_examples(brain, examples, tokenizer, steps=_STEPS_PER_BLOCK,
                                         batch_size=8, learning_rate=0.0015,
                                         device=device, optimizer=optimizer)

    with TemporaryDirectory(prefix="lora-grounding-") as temp:
        checkpoint = Path(temp) / "study.pt"
        save_checkpoint(checkpoint, brain, tokenizer=tokenizer)
        reloaded, _, _ = LocalBrain.from_checkpoint(checkpoint, device="cpu")
        after = evaluate(reloaded.eval())
    return {"seed": seed, "parameters": brain.parameter_count, "steps": _BLOCKS * _STEPS_PER_BLOCK,
            "cases_per_form_split": _CASES, "options_per_case": 4,
            "contrast_context": contrast_context, "baseline": baseline, "reloaded": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[107])
    parser.add_argument("--contrast-context", action="store_true",
                        help="also contrast the true note with a different attribute of the same item")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({"device": "cpu", "threads": 1, "torch": str(torch.__version__),
                      "runs": [measure(seed, contrast_context=args.contrast_context)
                               for seed in args.seeds]}, indent=2))


if __name__ == "__main__":
    main()
