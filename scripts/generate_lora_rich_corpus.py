"""Generate a multi-category Turkish distillation corpus via EVREN teachers.

Runs sequentially with ``auto`` routing (with fallbacks) and QuotaGuard bounds,
saving valid JSONL rows incrementally to
``training_data/lora_evren_distilled_v2.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import certifi
except ImportError:
    certifi = None
if certifi is not None:
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from academy.evren.provider import EvrenProvider, ProviderConfig, QuotaGuard  # noqa: E402
from scripts.generate_lora_teacher_corpus import _salvage_example_objects  # noqa: E402


CATEGORIES: list[tuple[str, str, str]] = [
    (
        "chat_honesty_1",
        "casual Turkish conversation and polite greetings",
        "Create 12 natural Turkish chat Q/A pairs for a compact local assistant named Lora. "
        "Include greetings, asking for clarification, admitting uncertainty ('Bunu kesin olarak bilmiyorum; öğretirsen kaydederim'), "
        "and concise helpful replies. Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "chat_honesty_2",
        "honest boundaries on live or unknowable questions",
        "Create 12 Turkish Q/A pairs where the user asks about today's weather, live sports scores, future predictions, "
        "or unverified private details, and Lora politely states what it cannot know without inventing facts. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "science_nature_1",
        "earth science and physics in clear Turkish",
        "Create 12 accurate Turkish Q/A pairs explaining natural science and physics concepts "
        "(yağmur nasıl oluşur, fotosentez nedir, yerçekimi nedir, ses nasıl yayılır, mevsimler nasıl oluşur, "
        "buharlaşma nedir, elektrik akımı nedir, mıknatıs neden çeker, ışık kırılması, atmosfer, su döngüsü, yıldırım). "
        "Keep answers 1-2 crisp sentences. Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "science_math_2",
        "biology, chemistry, astronomy, and math",
        "Create 12 accurate Turkish Q/A pairs on biology, chemistry, astronomy, and math "
        "(hücre nedir, DNA ne işe yarar, oksijen, atom ve molekül farkı, Güneş sistemi, ay tutulması, "
        "asal sayı nedir, çevre ve alan farkı, yüzde nasıl hesaplanır, ortalama nedir, olasılık nedir, ekosistem). "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "general_knowledge_1",
        "everyday science, geography, and reasoning",
        "Create 12 concise factual Turkish Q/A pairs on everyday explanations and general knowledge "
        "(gökyüzü neden mavidir, pusula nasıl çalışır, buz neden suyun üstünde yüzer, aşı ne işe yarar, "
        "enflasyon nedir, algoritma nedir, harita ölçeği nedir, deprem nasıl ölçülür, rüzgar nasıl oluşur, "
        "tuzlu su neden daha geç donar, gökkuşağı nasıl oluşur, basınç nedir). "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "turkish_language_1",
        "Turkish grammar, vocabulary, and writing help",
        "Create 12 concise Turkish Q/A pairs explaining Turkish grammar rules and practical writing "
        "(bağlaç olan de/da ile hal eki farkı, ki yazımı, özne-yüklem uyumu, eş anlamlı sözcükler, "
        "zıt anlamlı sözcükler, mecaz anlam, noktalama işaretleri, paragraf özeti nasıl çıkarılır). "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "context_grounding_1",
        "grounded reading with contrastive rejected_context",
        "Create 12 short Turkish reading-comprehension examples with 'context' (2 short sentences), "
        "'rejected_context' (altered distractor where the entity or value changed), 'prompt', and verbatim "
        "short 'answer' (1-4 words appearing once in 'context'). Cover schedules, prices, cities, tools, measurements. "
        "Schema: {\"examples\":[{\"context\":\"Not: ...\",\"rejected_context\":\"Not: ...\",\"prompt\":\"...\",\"answer\":\"...\"}]}",
    ),
    (
        "context_grounding_2",
        "multi-sentence grounded notes with contrast",
        "Create 12 short Turkish note-reading examples with 'context', 'rejected_context', 'prompt', and "
        "short verbatim 'answer' appearing once in 'context'. Cover inventory, labs, books, routes, sensor logs. "
        "Schema: {\"examples\":[{\"context\":\"Notlar: ...\",\"rejected_context\":\"Notlar: ...\",\"prompt\":\"...\",\"answer\":\"...\"}]}",
    ),
    (
        "context_grounding_3",
        "causal and conditional context reading",
        "Create 12 Turkish passage-based Q/A examples with 'context', 'rejected_context', 'prompt', and concise "
        "'answer'. The passage states a condition or rule, and 'rejected_context' reverses that condition. "
        "Schema: {\"examples\":[{\"context\":\"Not: ...\",\"rejected_context\":\"Not: ...\",\"prompt\":\"...\",\"answer\":\"...\"}]}",
    ),
    (
        "logic_reasoning_1",
        "syllogisms, negation, and step-by-step deduction",
        "Create 12 Turkish logical reasoning Q/A pairs testing deduction, ordering, negation ('değil', 'hariç'), "
        "and short arithmetic word problems. Give a concise 1-2 sentence reasoning and final answer. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "logic_reasoning_2",
        "cause-effect, comparison, and multi-step arithmetic",
        "Create 12 Turkish reasoning Q/A pairs on comparisons (daha büyük/küçük, önce/sonra), if-then rules, "
        "finding contradictions, and 2-step arithmetic word problems in Turkish. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "logic_reasoning_3",
        "critical thinking and problem decomposition",
        "Create 12 Turkish Q/A pairs on breaking problems into steps, distinguishing correlation vs causation, "
        "checking assumptions, and simple probability/ratio reasoning. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "coding_rust_python_1",
        "Python and Rust fundamentals in Turkish",
        "Create 12 concise Turkish Q/A pairs teaching Python and Rust fundamentals "
        "(list vs tuple, dict, list comprehension, try/except, Rust ownership, borrowing, Vec, String vs &str, "
        "Option, Result, match, Cargo). 1-2 crisp sentences each. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "coding_algorithms_2",
        "algorithms, data structures, and debugging in Turkish",
        "Create 12 concise Turkish Q/A pairs on binary search, hash map, stack vs queue, Big-O complexity, "
        "unit testing, git commit/branch, JSON format, SQL SELECT/WHERE, and debugging steps. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "science_tech_3",
        "AI, machine learning, and computing concepts",
        "Create 12 concise Turkish Q/A pairs on neural networks, tokens, BPE, transformer attention, "
        "memory vs model weights, overfitting, validation loss, CPU vs GPU, and quantization. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "lora_identity_1",
        "METARGON Lora honest identity and teaching workflow",
        "Create 12 Turkish Q/A pairs about METARGON Lora: named Lora, runs locally with PyTorch, learns from "
        "user notes ('Hatırla:', 'Öğret:', 'Düzeltme:', 'Aynı soru:'), marks user notes as unverified, "
        "has no human emotions, and admits uncertainty instead of guessing. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "everyday_turkish_3",
        "practical reasoning, planning, and daily questions",
        "Create 12 concise Turkish Q/A pairs on practical planning, note-taking, summarizing text, comparing options, "
        "time/unit conversions (saat-dakika, km-metre, kg-gram), and clear everyday guidance. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"alternatives\":[\"...\"]}]}",
    ),
    (
        "heldout_style_qa_eval",
        "varied Turkish evaluation-style general & logic questions",
        "Create 12 varied Turkish Q/A pairs (3 science, 3 logic/math, 3 coding, 3 context reading with 'context' and "
        "'rejected_context') with completely fresh topics not in standard textbooks. "
        "Schema: {\"examples\":[{\"prompt\":\"...\",\"answer\":\"...\",\"context\":\"(optional)\",\"rejected_context\":\"(optional)\"}]}",
    ),
]


def _parse_batch(content: str, category: str, model: str) -> list[dict]:
    raw = content.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        data = json.loads(raw)
        values = data.get("examples") if isinstance(data, dict) else (data if isinstance(data, list) else None)
    except json.JSONDecodeError:
        values = _salvage_example_objects(raw)
    if not isinstance(values, list):
        return []

    output: list[dict] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        prompt = item.get("prompt")
        answer = item.get("answer")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        prompt, answer = " ".join(prompt.split()), " ".join(answer.split())
        if not (4 <= len(prompt) <= 400 and 2 <= len(answer) <= 700):
            continue
        row: dict = {
            "prompt": prompt,
            "answer": answer,
            "source": "evren-teacher",
            "teacher_model": model,
            "category": category,
        }
        ctx = item.get("context")
        if isinstance(ctx, str) and 8 <= len(ctx.strip()) <= 800:
            row["context"] = " ".join(ctx.split())
            rctx = item.get("rejected_context")
            if isinstance(rctx, str) and 8 <= len(rctx.strip()) <= 800 and rctx.strip() != row["context"]:
                row["rejected_context"] = " ".join(rctx.split())
        alts = item.get("alternatives")
        if isinstance(alts, list):
            clean_alts = [" ".join(a.split()) for a in alts if isinstance(a, str) and 4 <= len(a.strip()) <= 300]
            clean_alts = [a for a in clean_alts if a.casefold() != prompt.casefold()][:3]
            if clean_alts:
                row["alternatives"] = clean_alts
        output.append(row)
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "training_data" / "lora_evren_distilled_v2.jsonl",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        default=ROOT / "training_data" / "lora_eval_turkish_v1.jsonl",
    )
    parser.add_argument("--max-calls", type=int, default=22)
    parser.add_argument("--max-tokens", type=int, default=1600)
    args = parser.parse_args(argv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.eval_output.parent.mkdir(parents=True, exist_ok=True)
    done_categories: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()
    existing_count = 0
    for path in (args.output, args.eval_output):
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                existing_count += 1
                if isinstance(row.get("category"), str):
                    done_categories.add(row["category"])
                seen_keys.add((row.get("context", "").casefold(), row["prompt"].casefold()))

    provider = EvrenProvider(
        ProviderConfig(timeout=50, max_retries=1, max_tokens=args.max_tokens),
        QuotaGuard(max_calls=args.max_calls, max_total_tokens=90000, run_id="lora-distill-v2"),
        seed=29,
    )
    models_to_try = ("auto", "qwen3-vl-30b", "qwen3.8-flash-next", "deepseek-v4.1-flash")
    added_train = 0
    added_eval = 0

    for category, theme, instruction in CATEGORIES:
        if category in done_categories:
            print(f"skip existing category: {category}", flush=True)
            continue
        if provider.quota.remaining() == 0:
            break
        system_msg = (
            "You are an offline Turkish dataset teacher preparing concise supervised training pairs "
            "for a compact local AI named Lora. Return valid JSON ONLY with schema "
            "{\"examples\": [...]} and no markdown commentary."
        )
        user_msg = (
            f"Theme: {theme}.\n{instruction}\n"
            "Rules: Natural, grammatically accurate Turkish. Keep each answer concise (1-2 short sentences). "
            "Do not mention external APIs or claim human emotions."
        )
        target_path = args.eval_output if category == "heldout_style_qa_eval" else args.output
        for model_name in models_to_try:
            if provider.quota.remaining() == 0:
                break
            try:
                resp = provider.chat(
                    [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
                    model=model_name,
                    temperature=0.35,
                    max_tokens=args.max_tokens,
                )
                rows = _parse_batch(resp.content, category, resp.model)
                fresh = []
                for row in rows:
                    key = (row.get("context", "").casefold(), row["prompt"].casefold())
                    if key not in seen_keys:
                        seen_keys.add(key)
                        fresh.append(row)
                if fresh:
                    with target_path.open("a", encoding="utf-8") as handle:
                        for row in fresh:
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if target_path == args.eval_output:
                        added_eval += len(fresh)
                    else:
                        added_train += len(fresh)
                print(
                    json.dumps({
                        "category": category,
                        "model": resp.model,
                        "parsed": len(rows),
                        "added": len(fresh),
                        "tokens": resp.total_tokens,
                        "latency_ms": round(resp.latency_ms, 1),
                    }, ensure_ascii=False),
                    flush=True,
                )
                if fresh:
                    break
            except Exception as exc:
                print(json.dumps({"category": category, "model": model_name, "error": str(exc)}), flush=True)
                time.sleep(1.5)
        time.sleep(0.3)

    print(json.dumps({
        "train_output": str(args.output),
        "eval_output": str(args.eval_output),
        "previously_saved": existing_count,
        "added_train": added_train,
        "added_eval": added_eval,
        "quota": provider.quota.state(),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
