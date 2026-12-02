"""Train and evaluate extractive answers on synthetic Turkish notes."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random


_FORMS = {
    "kod": ("{} için kod nedir?", "{} hangi kodu taşıyor?", "Bana {} kodunu söyle."),
    "raf": ("{} hangi rafta?", "{} için raf numarası nedir?", "Bana {} rafını söyle."),
    "etiket": ("{} etiketi nedir?", "{} hangi etiketi taşıyor?", "Bana {} etiketini söyle."),
}
_NEW_FORMS = {
    "kod": ("{} kodunu söyler misin?", "{} için hangi kod not edilmiş?"),
    "raf": ("{} raf bilgisini söyler misin?", "{} için hangi raf not edilmiş?"),
    "etiket": ("{} için hangi etiket not edilmiş?", "{} etiketini söyler misin?"),
}
_LABELS = {"kod": "kodu", "raf": "raf numarası", "etiket": "etiketi"}
_OTHER_FORMS = ("{} kime ait?", "{} ne zaman teslim edildi?", "{} hangi renkte?",
                "{} kim tarafından yapıldı?", "{} neden burada?", "{} için tutar nedir?")


def cases(count, names, values, rng, forms, *, only_answerable=False, varied=False):
    labels = tuple(forms)
    for index in range(count):
        names_in_notes = rng.sample(names, 2)
        facts = [(name, label) for name in names_in_notes for label in rng.sample(labels, 2)]
        rng.shuffle(facts)
        subject, attribute = rng.choice(facts)
        case_type = 0 if only_answerable else index % 4
        if case_type == 2:
            subject = rng.choice([name for name in names if name not in names_in_notes])
        if case_type == 3:
            attribute = next(label for label in labels if (subject, label) not in facts)
        rows = dict(zip(facts, rng.sample(values, len(facts))))
        notes = []
        for (name, label), value in rows.items():
            description = _LABELS[label]
            style = rng.randrange(3 if varied else 2)
            if style == 2:
                notes.append(f"{name} için {label} olarak {value} yazılmış.")
            elif style == 1:
                notes.append(f"{name} {description} {value}.")
            else:
                notes.append(f"{name} için {label}: {value}.")
        unrelated = varied and case_type == 3 and rng.randrange(2) == 0
        question = rng.choice(_OTHER_FORMS if unrelated else forms[attribute]).format(subject)
        yield " ".join(notes), question, None if unrelated else rows.get((subject, attribute))


def _pools(seed):
    rng = random.Random(seed)
    names = [a + b + c for a in "BCDFGH" for b in "LMNR" for c in "AEI"]
    values = [f"{letter}{n}" for letter in "FHJKLMNPRSV" for n in range(10, 100)]
    rng.shuffle(names)
    rng.shuffle(values)
    return names[:48], names[48:], values[:780], values[780:]


def _compound_names(seed):
    names = [f"{first} {second}" for first in (
        "Yeşil", "Altın", "Uzun", "Kısa", "Çizgili", "Batı", "Doğu", "Mor", "Kara", "Küçük", "Taş")
        for second in ("Çanta", "Kutu", "Sepet", "Çerçeve", "Harita", "Zarf", "Dosya", "Defter")]
    random.Random(seed).shuffle(names)
    return names[:64], names[64:]


def reader_replay_records():
    from nest.span_reader import SOURCE_REPLAY_LIMIT

    names, _, values, _ = _pools(17)
    compounds, _ = _compound_names(59)
    return list(cases(SOURCE_REPLAY_LIMIT, names + compounds, values, random.Random(1789),
                      _FORMS, varied=True))


def evaluate(brain, tokenizer, dataset, device, margin):
    from nest.span_reader import read_source

    stats = dict(answerable=0, exact=0, wrong_answer=0, missed=0,
                 unsupported=0, abstained=0, false_answer=0)
    for context, question, expected in dataset:
        answer = read_source(brain, tokenizer, context, question, device, margin=margin)
        if expected is None:
            stats["unsupported"] += 1
            stats["abstained" if answer is None else "false_answer"] += 1
        else:
            stats["answerable"] += 1
            stats["exact" if answer == expected else "missed" if answer is None else "wrong_answer"] += 1
    return stats


def _load_extra_reader_rows(paths: list[Path] | None, tokenizer, limit: int) -> list[tuple]:
    from nest.span_reader import _SENTENCE_BOUNDARY, source_input

    if not paths:
        return []
    rows = []
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    continue
                context = item.get("context")
                prompt = item.get("prompt")
                answer = item.get("answer")
                if not (isinstance(context, str) and isinstance(prompt, str) and isinstance(answer, str)):
                    continue
                context, prompt, answer = context.strip(), prompt.strip(), answer.strip()
                if not context or not prompt or not answer or context.count(answer) != 1:
                    continue
                try:
                    pos = source_input(tokenizer, context, prompt, limit, answer)
                except ValueError:
                    continue
                if pos is None:
                    continue
                neg = None
                rejected_ctx = item.get("rejected_context")
                if isinstance(rejected_ctx, str) and rejected_ctx.strip() and answer not in rejected_ctx:
                    try:
                        neg = source_input(tokenizer, rejected_ctx.strip(), prompt, limit)
                    except ValueError:
                        neg = None
                if neg is None:
                    reduced = " ".join(s for s in _SENTENCE_BOUNDARY.split(context) if answer not in s).strip()
                    if reduced:
                        try:
                            neg = source_input(tokenizer, reduced, prompt, limit)
                        except ValueError:
                            neg = None
                rows.append((pos, neg))
    return rows


def train(base: Path, output: Path, steps: int, seed: int, heldout: Path | None,
          span_width: int | None = None, extra_data: list[Path] | None = None):
    import torch
    from nest.local_brain import LocalBrain, save_checkpoint, tokenizer_from_state
    from nest.span_reader import record_replay_logits, source_input, source_loss
    from nest.train_local_brain import _evaluate_corpus

    torch.manual_seed(seed)
    original, device, payload = LocalBrain.from_checkpoint(base, device="cpu")
    if original.config.span_width:
        raise ValueError("start from a checkpoint without a source reader")
    resolved_span_width = span_width if span_width is not None else min(16, original.config.width)
    config = replace(original.config, span_width=min(resolved_span_width, original.config.width))
    brain = LocalBrain(config)
    keys = brain.load_state_dict(original.state_dict(), strict=False)
    reader_keys = {name for name in brain.state_dict() if name.startswith("span_")}
    if set(keys.missing_keys) != reader_keys or keys.unexpected_keys:
        raise RuntimeError("the new reader could not reuse the base weights")
    del original
    tokenizer = tokenizer_from_state(payload["tokenizer"])
    training = dict(payload.get("training") or {})
    del payload
    extra_rows = _load_extra_reader_rows(extra_data, tokenizer, config.context)
    train_names, test_names, train_values, test_values = _pools(17)
    train_compounds, test_compounds = _compound_names(59)
    dev_rng = random.Random(2209)
    test_data = {
        "familiar": list(cases(128, test_names, test_values, dev_rng, _FORMS)),
        "unseen": list(cases(128, test_names, test_values, dev_rng, _NEW_FORMS)),
        "unseen_compounds": list(cases(128, test_compounds, test_values, dev_rng, _NEW_FORMS, varied=True)),
    }
    before = _evaluate_corpus(brain, tokenizer, heldout, device, 8) if heldout else None
    for name, parameter in brain.named_parameters():
        parameter.requires_grad_(name.startswith("span_"))
    reader_parameters = [parameter for parameter in brain.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(reader_parameters, lr=0.003)
    train_rng = random.Random(seed)
    brain.train()
    combined_names = train_names + train_compounds
    name_pools = (train_names, train_compounds, combined_names, combined_names)
    for step in range(1, steps + 1):
        examples = []
        names = name_pools[step % len(name_pools)]
        for context, question, answer in cases(16, names, train_values, train_rng, _FORMS, varied=True):
            try:
                example = source_input(tokenizer, context, question, config.context, answer)
            except ValueError:
                continue
            if example is not None:
                examples.append(example)
        if extra_rows:
            for pos, neg in train_rng.sample(extra_rows, min(6, len(extra_rows))):
                examples.append(pos)
                if neg is not None:
                    examples.append(neg)
        if not examples:
            raise ValueError("no source examples fit the checkpoint context")
        loss = source_loss(brain, examples, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader_parameters, 1.0)
        optimizer.step()
        if step % 300 == 0:
            print(json.dumps({"step": step, "span_loss": loss.item()}), flush=True)

    brain.eval()
    training["source_reader_steps"] = steps
    replay = reader_replay_records()
    training["source_reader_replay"] = replay
    training["source_reader_replay_logits"] = record_replay_logits(brain, tokenizer, replay, device)
    training["training_runs"] = training.get("training_runs", 0) + 1
    training["total_steps"] = training.get("total_steps", 0) + steps
    training.pop("validation", None)
    if before is not None:
        after = _evaluate_corpus(brain, tokenizer, heldout, device, 8)
        training["validation"] = {"before": before, "after": after}
    save_checkpoint(output, brain, training=training, tokenizer=tokenizer)
    restored, _, _ = LocalBrain.from_checkpoint(output, device="cpu")
    return {"checkpoint": str(output.resolve()), "parameters": restored.parameter_count,
            "steps": steps, "validation": training.get("validation"),
            "scores": {str(margin): {label: evaluate(restored, tokenizer, rows, device, margin)
                                    for label, rows in test_data.items()}
                       for margin in (0, 1, 2, 4)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--span-width", type=int, default=None)
    parser.add_argument("--extra-data", type=Path, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists() or not args.base.is_file():
        parser.error("use an existing base checkpoint and a new output path")
    if args.steps < 1 or args.threads < 1:
        parser.error("--steps and --threads must be positive")
    import torch

    torch.set_num_threads(args.threads)
    result = train(args.base, args.output, args.steps, args.seed, args.validation_data,
                   span_width=args.span_width, extra_data=args.extra_data)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
