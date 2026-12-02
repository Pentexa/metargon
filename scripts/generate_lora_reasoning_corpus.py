"""Generate clean synthetic Turkish reasoning, grounding, and prompt-alignment corpora.

All synthetic entity names and domains are disjoint from the evaluation pools in
``nest/tools/measure_teaching.py``, ``nest/tools/measure_grounding.py``, and
``nest/tools/train_source_reader.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]

_SYSTEM_PROMPTS = (
    "You are Lora. Reply briefly in the user's language. Be honest; "
    "never invent memories, actions, or experiences. Human notes and "
    "examples are unverified. A possible match is weak context, not "
    "an answer. A conversation_followup note came from the recent "
    "question anchoring a short follow-up chain; use it only to resolve "
    "a clear short follow-up and keep it unverified. "
    "Two distinct relevant lessons that support one pattern "
    "may justify a tentative, unverified inference; invite correction. "
    "An answer-side match alone never suffices. Apply preferences "
    "when relevant; if they conflict, prefer the first listed relevant "
    "one because preferences are shown newest first. "
    "Preferences are not verified world facts. "
    "Use valid action tags only when needed.",
    "You are Lora. Follow relevant user-stated preferences from context; "
    "they are preferences, not verified facts.",
)

_OBJECTS = (
    "Anahtar", "Mercek", "Defter", "Çekiç", "Termometre", "Sensör",
    "Kronometre", "Tornavida", "Kablo", "Ölçer", "Lamba", "Pil",
    "Dosya", "Kapsül", "Fırça", "Mikrofon",
)
_CONTAINERS = (
    "Ahşap Çekmece", "Gri Dolap", "Üst Raf", "Metal Sandık",
    "Cam Vitrin", "Yan Bölme", "Plastik Sepet", "Kilitli Çanta",
)
_ROOMS = (
    "Atölye", "Laboratuvar", "Arşiv", "Kiler", "Stüdyo", "Garaj",
)
_CITIES = (
    "İzmir", "Bursa", "Eskişehir", "Antalya", "Trabzon", "Konya",
    "Kayseri", "Çanakkale", "Samsun", "Adana",
)
_PEOPLE = (
    "Deniz Yılmaz", "Ece Kaya", "Mert Akın", "Defne Arslan",
    "Kaan Demir", "Selin Aydın", "Arda Şahin", "Zeynep Koç",
)
_ITEMS = (
    ("kalem", "kalem"), ("somun", "somun"), ("cilt", "cilt"),
    ("modül", "modül"), ("kart", "kart"), ("sayfa", "sayfa"),
)


def _location_and_logic_examples(rng: random.Random, count: int) -> list[dict]:
    rows: list[dict] = []
    for index in range(count):
        obj = _OBJECTS[index % len(_OBJECTS)]
        c1, c2 = rng.sample(_CONTAINERS, 2)
        room = rng.choice(_ROOMS)
        kind = index % 4
        if kind == 0:
            ctx = f"Notlar: {obj}, {c1} içinde. {c1}, {room} içinde."
            rctx = f"Notlar: {obj}, {c2} içinde. {c2}, Kiler dışında."
            prompt = f"{obj}, {room} içinde mi?"
            answer = f"Evet, {obj} {c1} içinde ve {c1} de {room} içinde olduğu için {room} içindedir."
        elif kind == 1:
            ctx = f"Notlar: {obj}, {c1} içinde. {c1}, {c2} içinde değil."
            rctx = f"Notlar: {obj}, {c2} içinde. {c1}, {c2} içinde."
            prompt = f"{obj} doğrudan {c1} içinde mi?"
            answer = f"Evet, notlara göre {obj} {c1} içinde yer alıyor."
        elif kind == 2:
            p1, p2 = rng.sample(_PEOPLE, 2)
            city = rng.choice(_CITIES)
            ctx = f"Notlar: {c1} sorumlusu {p1}. {p1} şu an {city} şehrinde."
            rctx = f"Notlar: {c1} sorumlusu {p2}. {p2} şu an Ankara şehrinde."
            prompt = f"{c1} sorumlusunun bulunduğu şehir neresi?"
            answer = city
        else:
            item_name, unit = rng.choice(_ITEMS)
            a = rng.randint(4, 24)
            b = rng.randint(3, 19)
            ctx = f"Notlar: {c1} içinde {a} {unit} var. {c2} içinde {b} {unit} var."
            rctx = f"Notlar: {c1} içinde {a + 5} {unit} var. {c2} içinde {b + 3} {unit} var."
            if index % 2 == 0:
                prompt = f"{c1} ve {c2} toplam kaç {item_name} içerir?"
                answer = f"{a + b} {unit}"
            else:
                diff = abs(a - b)
                bigger = c1 if a >= b else c2
                prompt = f"{c1} ile {c2} arasında {item_name} sayısı farkı kaç ve hangisinde daha fazla?"
                answer = f"Fark {diff} {unit}; daha fazla olan {bigger}."
        rows.append({
            "context": ctx,
            "rejected_context": rctx,
            "prompt": prompt,
            "answer": answer,
            "source": "synthetic-reasoning",
        })
    return rows


def _rule_deduction_examples(rng: random.Random, count: int) -> list[dict]:
    traits = (
        ("Sensör", "Kalibrasyonlu", "Aktif Cihaz"),
        ("Kayıt", "Onaylı", "Geçerli Belge"),
        ("Paket", "Soğutmalı", "Özel Kargo"),
        ("Parça", "Test Edilmiş", "Hazır Bileşen"),
        ("Dosya", "Şifreli", "Korunan Arşiv"),
    )
    rows: list[dict] = []
    for index in range(count):
        base_type, cond, result = traits[index % len(traits)]
        obj = f"{_OBJECTS[(index * 3) % len(_OBJECTS)]}-{10 + (index % 89)}"
        mode = index % 3
        if mode == 0:
            ctx = (
                f"Notlar: Bir şey {base_type} ve {cond} ise, {result} sayılır. "
                f"{obj} bir {base_type}. {obj} bir {cond}."
            )
            rctx = (
                f"Notlar: Bir şey {base_type} ve {cond} ise, {result} sayılır. "
                f"{obj} bir {base_type}. {obj} bir {cond} değil."
            )
            prompt = f"{obj} bir {result} sayılır mı?"
            answer = f"Evet, hem {base_type} hem de {cond} olduğu için {result} sayılır."
        elif mode == 1:
            ctx = (
                f"Notlar: Bir şey {base_type} ve {cond} değilse, İnceleme Aşaması sayılır. "
                f"{obj} bir {base_type}. {obj} bir {cond} değil."
            )
            rctx = (
                f"Notlar: Bir şey {base_type} ve {cond} değilse, İnceleme Aşaması sayılır. "
                f"{obj} bir {base_type}. {obj} bir {cond}."
            )
            prompt = f"{obj} İnceleme Aşaması sayılır mı?"
            answer = f"Evet, {base_type} olup {cond} olmadığı için İnceleme Aşaması sayılır."
        else:
            p1, p2, p3 = rng.sample(_PEOPLE, 3)
            v1, v2, v3 = sorted(rng.sample(range(12, 95), 3))
            ctx = f"Notlar: {p1} {v3} puan, {p2} {v2} puan, {p3} {v1} puan aldı."
            rctx = f"Notlar: {p1} {v1} puan, {p2} {v2} puan, {p3} {v3} puan aldı."
            prompt = "En yüksek puanı kim aldı?"
            answer = p1
        rows.append({
            "context": ctx,
            "rejected_context": rctx,
            "prompt": prompt,
            "answer": answer,
            "source": "synthetic-reasoning",
        })
    return rows


def _prompt_aligned_corpus_texts(seed_path: Path, distilled_path: Path, rng: random.Random) -> list[dict]:
    """Mirror LocalBrainClient._build_prompt format as plain text corpus records."""
    examples: list[dict] = []
    for path in (seed_path, distilled_path):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and isinstance(row.get("prompt"), str) and isinstance(row.get("answer"), str):
                examples.append(row)

    rng.shuffle(examples)
    records: list[dict] = []
    for index, row in enumerate(examples[:220]):
        sys_prompt = _SYSTEM_PROMPTS[index % len(_SYSTEM_PROMPTS)]
        ctx_field = row.get("context", "").strip()
        state = "name=Lora; status=Idle"
        if ctx_field:
            state += f"; human-taught notes (unverified)=unverified human-taught note: {ctx_field[:110]}"
        prompt_text = (
            f"system: {sys_prompt}\n"
            f"context: {state}\n"
            f"user: {row['prompt'].strip()}\n"
            f"assistant: {row['answer'].strip()}"
        )
        records.append({"text": prompt_text, "source": "synthetic-prompt-aligned"})
    return records


def main() -> int:
    rng = random.Random(20261126)
    reasoning_rows = _location_and_logic_examples(rng, 180) + _rule_deduction_examples(rng, 140)
    rng.shuffle(reasoning_rows)

    reasoning_out = ROOT / "training_data" / "lora_reasoning_synth_v1.jsonl"
    reasoning_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reasoning_rows),
        encoding="utf-8",
    )

    aligned_rows = _prompt_aligned_corpus_texts(
        ROOT / "training_data" / "lora_turkish_seed_v1.jsonl",
        ROOT / "training_data" / "lora_evren_distilled_v2.jsonl",
        rng,
    )
    aligned_out = ROOT / "training_data" / "lora_prompt_aligned_v1.jsonl"
    aligned_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in aligned_rows),
        encoding="utf-8",
    )

    print(json.dumps({
        "reasoning_examples": len(reasoning_rows),
        "reasoning_path": str(reasoning_out),
        "prompt_aligned_texts": len(aligned_rows),
        "aligned_path": str(aligned_out),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
