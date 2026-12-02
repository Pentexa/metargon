"""Compare local checkpoints on unseen Turkish dialogue prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from nest.announcement_summary import SUMMARY_CHECKPOINT_NAME, parse_summary_request, source_check_prompt
from nest.clarification import clarification_question
from nest.dialogue_instructions import INSTRUCTION_CHECKPOINT_NAME, plan_prompt, two_step_task
from nest.local_brain import format_answer_prompt, read_example_history
from nest.local_brain_client import LocalBrainClient


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training_data"
EVALUATION = DATA / "lora_dialogue_pilot_v1_eval.jsonl"
TRAINING = DATA / "lora_dialogue_pilot_v1_train.jsonl"
FOLLOWUPS = DATA / "lora_dialogue_followup_v2_eval.jsonl"
SUMMARY_PAIRS = DATA / "lora_summary_pairs_v1_eval.jsonl"


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace("i\u0307", "i").split()).strip(" .!?\"'“”")


def _generate(client: LocalBrainClient, question: str, history=()) -> str:
    messages = [{"role": role, "content": content} for role, content in history]
    messages.append({"role": "user", "content": question})
    prompt = client._build_prompt(messages)
    output = client.brain.generate(
        prompt, continuation_prompt=prompt if client.compact_dialogue else format_answer_prompt(question),
        max_new_tokens=64, temperature=1.0, top_k=1, device=client.device,
        tokenizer=client.tokenizer,
    )[len(prompt):]
    for boundary in ("\nuser:", "\nassistant:"):
        output = output.split(boundary, 1)[0]
    return output.strip()


def measure(checkpoint: Path, rows: list[dict], *, without_history: bool = False,
            summary_model: bool = False, instruction_model: bool = False) -> dict:
    client = LocalBrainClient(checkpoint, create_base=False)
    clarification_answers = {_normalize(row["answer"]) for row in rows
                             if row["kind"] == "clarification"}
    counts = defaultdict(lambda: {"correct": 0, "total": 0})
    results = []
    unnecessary_questions = 0
    instruction_enabled = instruction_model and client.instruction_enabled
    for row in rows:
        history = () if without_history else read_example_history(row)
        if history is None:
            raise ValueError("invalid evaluation history")
        question = row["prompt"]
        actual, generator = None, "dialogue"
        messages = [{"role": role, "content": text} for role, text in history]
        if instruction_enabled:
            instruction = client.answer_instruction(question)
            if instruction is not None:
                actual, generator = instruction
        if summary_model and actual is None:
            actual = client.ask_for_summary_source(question, messages)
            if actual is not None:
                generator = "summary_source"
            else:
                actual = client.summarize_announcement(question)
                if actual is not None:
                    generator = "announcement"
        if instruction_enabled and actual is None:
            actual = clarification_question(question, messages, categories=("translation", "comparison"))
            if actual is not None:
                generator = "clarification_needed"
        if actual is None:
            actual = _generate(client, question, history)
        normalized = _normalize(actual)
        correct = normalized == _normalize(row["answer"])
        for key in dict.fromkeys((row["kind"], row["category"])):
            counts[key]["total"] += 1
            counts[key]["correct"] += int(correct)
        if row["kind"] == "answerable" and normalized in clarification_answers:
            unnecessary_questions += 1
        results.append({**row, "actual": actual, "correct": correct,
                        "generator": generator})
    return {
        "checkpoint": str(checkpoint.resolve()),
        "parameters": client.brain.parameter_count,
        "decode": "greedy, 64 new tokens",
        "history_enabled": not without_history,
        "scores": dict(counts),
        "known_clarification_on_answerable": unnecessary_questions,
        "rows": results,
    }


def measure_live(checkpoint: Path, rows: list[dict], group: str) -> dict:
    """Use actual app turns, with a throwaway copy of the weights per dialogue."""
    from nest.server import NestApp

    sources = {"lora-brain.pt": checkpoint}
    for name in (SUMMARY_CHECKPOINT_NAME, INSTRUCTION_CHECKPOINT_NAME):
        specialist = checkpoint.with_name(name)
        if specialist != checkpoint and specialist.is_file():
            sources[name] = specialist
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    counts = defaultdict(lambda: {"correct": 0, "total": 0})
    results = []
    with TemporaryDirectory(prefix="lora-live-eval-") as directory:
        for index, row in enumerate(rows):
            history = read_example_history(row)
            if history is None:
                raise ValueError("invalid evaluation history")
            root = Path(directory) / str(index)
            root.mkdir()
            for name, path in sources.items():
                copyfile(path, root / name)
            client = LocalBrainClient(root / "lora-brain.pt", max_new_tokens=64, create_base=False)
            app = NestApp(storage_root=root, llm_client=client)
            prior_replies = []
            for role, text in history:
                if role == "user":
                    prior_replies.append(app.handle_command(text)["reply"])
            reply = app.handle_command(row["prompt"])["reply"]
            # The application may append a separate confirmation invitation.
            actual = reply.split("\n\n", 1)[0].strip()
            correct = _normalize(actual) == _normalize(row["answer"])
            for key in (group, row["category"]):
                counts[key]["total"] += 1
                counts[key]["correct"] += int(correct)
            results.append({**row, "actual": actual, "correct": correct, "prior_replies": prior_replies})
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name] for name, path in sources.items()):
        raise RuntimeError("the live evaluation checkpoint changed")
    return {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": hashes["lora-brain.pt"],
            "summary_checkpoint_sha256": hashes.get(SUMMARY_CHECKPOINT_NAME),
            "instruction_checkpoint_sha256": hashes.get(INSTRUCTION_CHECKPOINT_NAME),
            "scores": dict(counts), "rows": results}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, help="also save all prompt-level results")
    parser.add_argument("--followups", action="store_true", help="also evaluate the separate dialogue set")
    parser.add_argument("--without-history", action="store_true", help="ablate earlier dialogue turns")
    live = parser.add_mutually_exclusive_group()
    live.add_argument("--live-followups", action="store_true", help="evaluate follow-ups through the local app")
    live.add_argument("--live-summaries", action="store_true", help="evaluate supplied notices through the local app")
    live.add_argument("--live-source-requests", action="store_true",
                      help="evaluate missing summary sources through the local app")
    parser.add_argument("--summary-pairs", action="store_true",
                        help="also test the same summary requests with and without a supplied passage")
    parser.add_argument("--summary-model", action="store_true",
                        help="enable the sibling summary model in the direct evaluation")
    parser.add_argument("--instruction-model", action="store_true",
                        help="enable profile instruction handling in the direct evaluation")
    parser.add_argument("--training-data", type=Path, help="check the actual curriculum for overlap")
    args = parser.parse_args(argv)
    pilot_size = 0
    if args.live_followups or args.live_summaries or args.live_source_requests:
        if args.followups or args.without_history or args.summary_pairs or args.summary_model or args.instruction_model:
            parser.error("the live evaluations are separate modes")
        if args.live_followups:
            rows = _read_rows(FOLLOWUPS)
            live_group = "live_followup"
        else:
            category, live_group = (("summary_missing", "live_source_request") if args.live_source_requests
                                    else ("summary_supplied", "live_summary"))
            rows = [row for row in _read_rows(SUMMARY_PAIRS) if row["category"] == category]
    else:
        live_group = None
        rows = _read_rows(EVALUATION)
        pilot_size = len(rows)
        if args.followups:
            rows += _read_rows(FOLLOWUPS)
        if args.summary_pairs:
            rows += _read_rows(SUMMARY_PAIRS)
    training = (_read_rows(args.training_data) if args.training_data is not None else
                _read_rows(TRAINING) + _read_rows(DATA / "lora_turkish_seed_v1.jsonl"))
    known = {(read_example_history(row), _normalize(text)) for row in training
             for text in (row["prompt"], *row.get("alternatives", ()))}
    if any((read_example_history(row), _normalize(row["prompt"])) in known for row in rows):
        parser.error("training and evaluation contain the same prompt")
    if args.summary_model or args.live_summaries:
        for row in rows:
            announcement = parse_summary_request(row["prompt"])
            if announcement is not None and ((), _normalize(announcement.prompt)) in known:
                parser.error("training and evaluation contain the same title-masked notice")
    if args.summary_model or args.live_source_requests:
        if any(((), _normalize(source_check_prompt(row["prompt"]))) in known for row in rows):
            parser.error("training and evaluation contain the same summary source request")
    if args.instruction_model:
        for row in rows:
            task = two_step_task(row["prompt"])
            if task is not None and ((), _normalize(plan_prompt(task))) in known:
                parser.error("training and evaluation contain the same normalized two-step task")
    reports = []
    for checkpoint in args.checkpoint:
        report = (measure_live(checkpoint, rows, live_group) if live_group else
                  measure(checkpoint, rows, without_history=args.without_history,
                          summary_model=args.summary_model, instruction_model=args.instruction_model))
        if pilot_size:
            report["scores"]["dialogue_pilot"] = {
                "correct": sum(row["correct"] for row in report["rows"][:pilot_size]),
                "total": pilot_size,
            }
        reports.append(report)
        print(checkpoint, flush=True)
        for kind, score in report["scores"].items():
            print(f"  {kind}: {score['correct']}/{score['total']}", flush=True)
        if args.summary_pairs:
            paired = defaultdict(list)
            for row in report["rows"]:
                if "pair" in row:
                    paired[row["pair"]].append(row["correct"])
            score = {"correct": sum(len(flags) == 2 and all(flags) for flags in paired.values()),
                     "total": len(paired)}
            report["scores"]["complete_summary_pairs"] = score
            print(f"  complete summary pairs: {score['correct']}/{score['total']}", flush=True)
        if "known_clarification_on_answerable" in report:
            print(f"  known clarification on answerable: {report['known_clarification_on_answerable']}",
                  flush=True)
    if args.json is not None:
        args.json.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
