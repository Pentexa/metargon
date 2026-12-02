"""Measure sequential teaching on synthetic facts using isolated CPU profiles.

Run from the repository root with python -m nest.tools.measure_teaching.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory


LESSONS = (("Pusula kodu nedir?", "Vimra"), ("Fener kodu nedir?", "Zunel"))
EXTENDED = (
    ("Kum saati nerede?", "Mavikent", "Kum saatinin yeri neresi?"),
    ("Rüzgar oyununun kazananı kim?", "Olena", "Rüzgar oyununu kim kazandı?"),
    ("Bakır kutuda ne var?", "Yaprak", "Bakır kutunun içindeki şey ne?"),
    ("Nar treninin numarası kaç?", "27", "Nar trenine hangi numara verilmiş?"),
    ("Mavi kaptan hangi taşta bekliyor?", "Garnit", "Mavi kaptanın beklediği taş hangisi?"),
    ("Kuzey haritasının kodu nedir?", "Herva", "Kuzey haritası hangi kodu taşıyor?"),
)
SECOND_SET = (
    ("Mor bahcenin bekcisi kim?", "Nerin", "Mor bahceyi kim koruyor?"),
    ("Gumus nehir hangi koyden gecer?", "Tamur", "Gumus nehrin gectigi koy hangisi?"),
    ("Ay kulesinin sifresi nedir?", "Falzu", "Ay kulesini acan sifre ne?"),
    ("Yesil biletin numarasi kac?", "83", "Yesil bilete hangi numara verilmis?"),
    ("Tas sandigi nerede?", "Tepelik", "Tas sandiginin yeri neresi?"),
    ("Yel festivalinin odulu ne?", "Sisli cam", "Yel festivalinde ne kazaniyorsun?"),
)
ALTERNATIVE_STUDY = (
    ("Ay kulesinin sifresi nedir?", "Falzu", "Hangi kelimeyle acilir?",
     "Kuleyi acan kod ne?"),
    ("Gumus nehir hangi koyden gecer?", "Tamur", "Bu akarsu hangi yerlesime ugrar?",
     "Suyun yolu hangi koyden gecer?"),
)


def probe_weights(client, lessons):
    """Score both possible answers for each question without supplying memory."""
    import torch

    brain, tokenizer = client.brain.eval(), client.tokenizer
    rows = []
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        for index, (question, answer) in enumerate(lessons):
            prompt = f"user: {question}\nassistant:"
            prefix = tokenizer.encode(prompt, add_eos=False)
            losses = []
            for candidate in (answer, lessons[(index + 1) % len(lessons)][1]):
                target = tokenizer.encode(f" {candidate}", add_bos=False, add_eos=True)
                sequence = torch.tensor([prefix + target], dtype=torch.long)
                logits = brain(sequence[:, :-1])[0, len(prefix) - 1:]
                losses.append(torch.nn.functional.cross_entropy(
                    logits, sequence[0, len(prefix):]).item())
            generated = brain.generate(
                prompt, max_new_tokens=16, top_k=1, device="cpu", tokenizer=tokenizer)
            rows.append({
                "taught_nll": losses[0], "swapped_nll": losses[1],
                "greedy_exact": generated[len(prompt):].strip() == answer,
            })
    return rows


def measure(root, seed, lessons=LESSONS, scratch=False, paraphrases=()):
    import torch
    from nest.local_brain import BrainConfig, ByteTokenizer, LocalBrain, save_checkpoint
    from nest.local_brain_client import LocalBrainClient
    from nest.server import NestApp

    torch.manual_seed(seed)
    if scratch:
        client = LocalBrainClient.open_scratch_profile(root)
    else:
        path = root / "lora-brain.pt"
        model = LocalBrain(BrainConfig(width=64, layers=2, heads=2, context=128))
        save_checkpoint(path, model, tokenizer=ByteTokenizer())
        del model
        client = LocalBrainClient(path)
    path, parameter_count = client.checkpoint, client.brain.parameter_count
    app = NestApp(storage_root=root, llm_client=client)
    del client
    if app.llm_client.device.type != "cpu":
        raise RuntimeError("The teaching measurement requires a CPU checkpoint.")

    probes = {"baseline": probe_weights(app.llm_client, lessons)}
    rates = []
    for index, (question, answer) in enumerate(lessons, 1):
        result = app.handle_command(f"Öğret: {question} => {answer}")
        if result["mode"] != "local" or result["command"]["intent"] != "brain_taught":
            raise RuntimeError(f"Lesson {index} failed to train: {result['reply']}")
        probes[f"after_{index}"] = probe_weights(app.llm_client, lessons)
        rates.append(app.llm_client.payload["training"]["last_online_lesson_rate"])
    del app

    app = NestApp(storage_root=root, llm_client=LocalBrainClient(path))
    probes["reloaded"] = probe_weights(app.llm_client, lessons)
    if paraphrases:
        probes["reloaded_paraphrases"] = probe_weights(app.llm_client, paraphrases)
    recalls = []
    for question, answer in lessons:
        reply = app.handle_command(question)
        recalls.append(reply["mode"] == "memory"
                       and reply["command"]["intent"] == "lesson_recalled"
                       and reply["reply"].splitlines()[:1] == [answer])
    return {
        "seed": seed, "parameters": parameter_count,
        "saved_steps": app.llm_client.payload["training"]["online_training_steps"],
        "probes": probes, "memory_exact_after_reload": recalls, "lesson_rates": rates,
    }


def summarize(runs):
    summary = {}
    for stage in runs[0]["probes"]:
        rows = [row for run in runs for row in run["probes"][stage]]
        summary[stage] = {
            "mean_taught_nll": mean(row["taught_nll"] for row in rows),
            "mean_first_lesson_nll": mean(
                run["probes"][stage][0]["taught_nll"] for run in runs),
            "taught_beats_swapped": sum(row["taught_nll"] < row["swapped_nll"] for row in rows),
            "greedy_exact": sum(row["greedy_exact"] for row in rows),
            "cases": len(rows),
        }
    summary["memory_exact_after_reload"] = sum(
        sum(run["memory_exact_after_reload"]) for run in runs)
    immediate = []
    earlier = []
    learned = lost = regained = 0
    for run in runs:
        probes = run["probes"]
        lesson_count = len(probes["reloaded"])
        for index, reloaded in enumerate(probes["reloaded"]):
            timeline = [probes[f"after_{turn}"][index]["greedy_exact"]
                        for turn in range(index + 1, lesson_count + 1)]
            exact = reloaded["greedy_exact"]
            immediate.append((timeline[0], exact))
            if index < lesson_count * 2 // 3:
                earlier.append(exact)
            timeline.append(exact)
            dipped = any(before and not after for before, after in zip(timeline, timeline[1:]))
            learned += any(timeline)
            lost += dipped
            regained += dipped and exact
    summary["greedy_exact_right_after_teaching"] = sum(taught for taught, _ in immediate)
    summary["greedy_exact_at_teaching_and_reload"] = sum(
        taught and reloaded for taught, reloaded in immediate)
    summary["earlier_lessons_after_reload"] = {"greedy_exact": sum(earlier), "cases": len(earlier)}
    summary["learning_trajectory"] = {
        "ever_exact": learned, "lost_exact": lost, "exact_after_loss": regained,
    }
    return summary


def measure_alternatives(root, seed, teach_forms):
    """Compare original-only replay and alternative teaching at equal step counts."""
    import torch
    from nest.local_brain_client import LocalBrainClient
    from nest.server import NestApp

    torch.manual_seed(seed)
    app = NestApp(storage_root=root, llm_client=LocalBrainClient.open_scratch_profile(root))
    seen_prompts = []
    transitions = []
    for question, answer, alternative, _ in ALTERNATIVE_STUDY:
        result = app.handle_command(f"Öğret: {question} => {answer}")
        if result["mode"] != "local":
            raise RuntimeError(result["reply"])
        seen_prompts.append((question, answer))
        before = [row["greedy_exact"] for row in probe_weights(app.llm_client, seen_prompts)]
        if teach_forms:
            result = app.handle_command(f"Aynı soru: {question} => {alternative}")
            if result["mode"] != "local":
                raise RuntimeError(result["reply"])
        else:
            app.engine._update_local_brain()
        after = [row["greedy_exact"] for row in probe_weights(app.llm_client, seen_prompts)]
        transitions.append({
            "known_before": sum(before),
            "kept_correct": sum(old and new for old, new in zip(before, after)),
            "lost": sum(old and not new for old, new in zip(before, after)),
            "newly_correct": sum(not old and new for old, new in zip(before, after)),
        })
        seen_prompts.append((alternative, answer))
    path = app.llm_client.checkpoint
    del app
    client = LocalBrainClient(path)
    counts = {}
    for label, column in (("original", 0), ("alternative", 2), ("unseen", 3)):
        prompts = [(row[column], row[1]) for row in ALTERNATIVE_STUDY]
        counts[label] = sum(row["greedy_exact"] for row in probe_weights(client, prompts))
    return {"seed": seed, "saved_steps": client.payload["training"]["online_training_steps"],
            "exact": counts, "replay_transitions": transitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--scratch", action="store_true",
                        help="use the bootstrapped scratch model and its teaching schedule")
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--extended", action="store_true",
                          help="teach six lessons and also probe alternate phrasings")
    datasets.add_argument("--second-set", action="store_true",
                          help="repeat the six-lesson protocol with a separate set")
    datasets.add_argument("--archive", action="store_true",
                          help="teach both six-lesson sets in one profile and measure retention")
    datasets.add_argument("--alternative-study", action="store_true",
                          help="compare teaching alternative forms with replaying the originals")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["METARGON_LOCAL_BRAIN_THREADS"] = "1"
    os.environ.pop("METARGON_LOCAL_BRAIN_PATH", None)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.alternative_study:
        runs = {}
        for label, teach_forms in (("original_only", False), ("teach_alternatives", True)):
            runs[label] = []
            for seed in args.seeds or [317, 331, 337]:
                with TemporaryDirectory(prefix="lora-forms-") as directory:
                    runs[label].append(measure_alternatives(Path(directory), seed, teach_forms))
        print(json.dumps({"torch": str(torch.__version__), "device": "cpu", "threads": 1,
                          "lessons": ALTERNATIVE_STUDY, "runs": runs}, indent=2))
        return
    lessons, paraphrases, seeds = LESSONS, (), [17, 23, 41]
    if args.extended or args.second_set or args.archive:
        dataset = EXTENDED
        if args.second_set:
            dataset = SECOND_SET
        elif args.archive:
            dataset = EXTENDED + SECOND_SET
        lessons = tuple((prompt, answer) for prompt, answer, _ in dataset)
        paraphrases = tuple((variant, answer) for _, answer, variant in dataset)
        seeds = [317, 331, 337] if args.second_set or args.archive else [211, 223, 227]
    runs = []
    for seed in args.seeds or seeds:
        with TemporaryDirectory(prefix="lora-teaching-") as directory:
            runs.append(measure(Path(directory), seed, lessons, args.scratch, paraphrases))
    print(json.dumps({
        "torch": str(torch.__version__), "device": "cpu", "threads": 1,
        "lessons": lessons, "paraphrases": paraphrases, "scratch": args.scratch,
        "summary": summarize(runs), "runs": runs,
    }, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
