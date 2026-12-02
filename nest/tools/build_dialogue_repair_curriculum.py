"""Practice missing inputs, literal replies, and short plans alongside dialogue replay."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random

from nest.dialogue_instructions import plan_prompt, two_step_task
from nest.tools.build_color_curriculum import _normalize, _user_turns
from nest.tools.build_dialogue_curriculum import _rows


_REPLAY_LIMITS = {
    "answerable": 250, "summary_supplied": 42, "followup": 95, "color": 85,
    "correction": 100, "summary": 55, "translation": 62, "comparison": 55,
    "planning": 58, "debug": 55,
}


_PLAN_TASKS = (
    ("Bardağa su doldurmak", "Bardağı al. Su doldur."),
    ("İçmek için bir bardak su koymak", "Bardağı al. Su doldur."),
    ("Su dolu bir bardak hazırlamak", "Bardağı al. Su doldur."),
    ("Bir bardak içme suyu hazırlamak", "Bardağı al. Su doldur."),
    ("Bir bardak su doldurmak", "Bardağı al. Su doldur."),
    ("Bir bardak su koymak", "Bardağı al. Su doldur."),
    ("Bir fincan su koymak", "Fincanı al. Su doldur."),
    ("Bir fincan içme suyu hazırlamak", "Fincanı al. Su doldur."),
    ("Bir fincanı suyla doldurmak", "Fincanı al. Su doldur."),
    ("Bir şişe içme suyu hazırlamak", "Şişeyi al. Su doldur."),
    ("Bir şişeye su koymak", "Şişeyi al. Su doldur."),
    ("Su dolu bir kupa hazırlamak", "Kupayı al. Su doldur."),
    ("Bir kupaya su koymak", "Kupayı al. Su doldur."),
    ("Bir kupa içme suyu hazırlamak", "Kupayı al. Su doldur."),
    ("Bir kap su doldurmak", "Kabı al. Su doldur."),
    ("Bir sürahi içme suyu hazırlamak", "Sürahiyi al. Su doldur."),
    ("Kahve hazırlamak", "Suyu ısıt. Kahveyi demle."),
    ("Çay demlemek", "Suyu kaynat. Çayı demle."),
    ("Portakal suyu hazırlamak", "Portakalı kes. Suyunu sık."),
    ("Bir defteri etiketlemek", "Etiketi yaz. Kapağa yapıştır."),
    ("Bir meyve tabağı hazırlamak", "Meyveleri yıka. Tabağa diz."),
    ("Odayı havalandırmak", "Pencereyi aç. Birkaç dakika bekle."),
    ("Çalışma masasını toplamak", "Eşyaları kaldır. Masayı sil."),
    ("Bir saksıya tohum ekmek", "Toprağa tohumu koy. Hafifçe sula."),
    ("Bir mektubu zarfa koymak", "Mektubu katla. Zarfa yerleştir."),
    ("Boş bir sayfadan ayraç yapmak", "Kağıdı şerit halinde kes. Üzerini süsle."),
    ("Kahvaltı sofrasını kurmak", "Tabakları yerleştir. Yiyecekleri masaya koy."),
    ("Bir bisikletin selesini ayarlamak", "Sele mandalını gevşet. Seleyi ayarlayıp sık."),
)


def build_plans() -> list[dict]:
    evaluation = (_rows("lora_dialogue_pilot_v1_eval.jsonl")
                  + _rows("lora_dialogue_followup_v2_eval.jsonl")
                  + _rows("lora_summary_pairs_v1_eval.jsonl"))
    reserved = {_normalize(plan_prompt(task)) for row in evaluation
                if (task := two_step_task(row["prompt"])) is not None}
    rows = []
    for task, answer in _PLAN_TASKS:
        for wording in (task, task[0].lower() + task[1:]):
            prompt = plan_prompt(wording)
            if _normalize(prompt) not in reserved:
                rows.append({"prompt": prompt, "answer": answer, "category": "short_plan",
                             "source": "project-curated"})
    return rows


def build(replay: Path) -> list[dict]:
    evaluation = (_rows("lora_dialogue_pilot_v1_eval.jsonl")
                  + _rows("lora_dialogue_followup_v2_eval.jsonl")
                  + _rows("lora_summary_pairs_v1_eval.jsonl"))
    reserved = {_user_turns(row) for row in evaluation}
    rows = {}

    def keep(row: dict) -> None:
        if _user_turns(row) in reserved:
            return
        row = dict(row)
        if "alternatives" in row:
            row["alternatives"] = [text for text in row["alternatives"]
                                   if _user_turns(dict(row, prompt=text)) not in reserved]
        key = (tuple(map(tuple, row.get("history", ()))), _normalize(row["prompt"]))
        rows.setdefault(key, row)

    def add(prompt: str, answer: str, category: str) -> None:
        keep({"prompt": prompt, "answer": answer, "category": category, "source": "project-curated"})

    pilot = _rows("lora_dialogue_pilot_v1_train.jsonl")
    for row in pilot:
        keep(row)
    for filename in ("lora_clarification_router_v1_negatives.jsonl", "lora_turkish_seed_v1.jsonl"):
        for row in _rows(filename):
            keep(row)

    questions = {row["category"]: row["answer"] for row in pilot
                 if row["category"] in {"translation", "comparison"}}

    for material, template in product(("metni", "cümleyi", "yazıyı", "ifadeyi", "sözü", "bunu"), (
        "Şimdi {} başka bir lisanla anlat.", "Lütfen {} farklı bir dile aktar.",
        "{} başka bir dilde yazabilir misin?", "{} yabancı dilde yeniden söyle.",
        "{} hedef dilde yeniden ifade eder misin?", "{} bir başka dilde ifade etmek istiyorum.",
        "{} aslından farklı bir dilde nasıl söyleriz?", "{} başka bir dil kullanarak yeniden yaz.",
    )):
        text = template.format(material)
        add(text[0].upper() + text[1:], questions["translation"], "translation")

    for subject, template in product(("önerilerin", "yaklaşımların", "seçeneklerin", "yöntemlerin",
                                      "tercihlerin", "alternatiflerin"), (
        "{} birbirinden hangi yönlerden ayrıldığını anlat.", "{} farklarını ortaya koy.",
        "{} ne açıdan birbirinden farklı olduğunu açıkla.", "{} hangi noktalarda ayrıştığını göster.",
        "{} benzer ve farklı taraflarını yaz.", "{} arasındaki farkları tek tek belirt.",
        "{} hangi konularda birbirinden ayrıldığını söyler misin?", "{} farklarını yan yana göster.",
    )):
        text = template.format(subject)
        add(text[0].upper() + text[1:], questions["comparison"], "comparison")

    for literal, template in product(("Hoşça kal", "Buyurun", "Günaydın", "Olur", "Peki", "Lale",
                                      "Geldim", "Deniz", "Çınar", "Gri", "mor", "alaca", "İnci",
                                      "bitti", "Pazar", "Arda", "27", "58", "Deneme 4", "B7"), (
        "Sadece şu yanıtı ver: {}", "Yalnızca şunu yaz: {}", "Cevap olarak sadece şunu kullan: {}",
        "Şu ifadeyi aynen gönder: {}", "Yanıtın tam olarak şu olsun: {}",
        "Yalnız şu sözü tekrar et: {}", "Açıklama eklemeden bunu yaz: {}",
    )):
        add(template.format(literal), literal, "answerable")

    plans = (
        ("Bir bardak içme suyu koymak", "Bardağı al. Su doldur."),
        ("Bir bardak su doldurmak", "Bardağı al. Su doldur."),
        ("Bir fincan su koymak", "Fincanı al. Su doldur."),
        ("Bir şişe içme suyu hazırlamak", "Şişeyi al. Su doldur."),
        ("Su dolu bir kupa hazırlamak", "Kupayı al. Su doldur."),
        ("Kahve hazırlamak", "Suyu ısıt. Kahveyi demle."),
        ("Portakal suyu hazırlamak", "Portakalı kes. Suyunu sık."),
        ("Bir defteri etiketlemek", "Etiketi yaz. Kapağa yapıştır."),
        ("Bir meyve tabağı hazırlamak", "Meyveleri yıka. Tabağa diz."),
        ("Odayı havalandırmak", "Pencereyi aç. Birkaç dakika bekle."),
        ("Çalışma masasını toplamak", "Eşyaları kaldır. Masayı sil."),
        ("Bir saksıya tohum ekmek", "Toprağa tohumu koy. Hafifçe sula."),
    )
    for (task, answer), template in product(plans, (
        "{} için iki adım ver.", "{} için iki kısa adım yaz.", "{} için yalnız iki işlem söyle.",
        "{} için iki basit aşama öner.", "{} için iki adımlık bir tarif ver.",
        "{} için yapacağım iki şeyi sırala.",
    )):
        add(template.format(task), answer, "answerable")

    by_category = defaultdict(list)
    with replay.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                by_category[row["category"]].append(row)
    random = Random(171)
    for category, limit in _REPLAY_LIMITS.items():
        candidates = by_category[category]
        for row in random.sample(candidates, min(limit, len(candidates))):
            keep(row)
    return list(rows.values())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    curriculum = parser.add_mutually_exclusive_group(required=True)
    curriculum.add_argument("--replay", type=Path)
    curriculum.add_argument("--plans-only", action="store_true")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    rows = build_plans() if args.plans_only else build(args.replay)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} dialogue practice examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
