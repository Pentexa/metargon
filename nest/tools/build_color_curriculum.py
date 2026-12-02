"""Rehearse Turkish dialogue and add color recall and correction practice."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

from nest.tools.build_dialogue_curriculum import COLORS, _rows


_NOUNS = (
    ("Kilim", "Kilimin"), ("Çerçeve", "Çerçevenin"), ("Bileklik", "Bilekliğin"),
    ("Çarşaf", "Çarşafın"), ("Kavanoz", "Kavanozun"), ("Kalemlik", "Kalemliğin"),
    ("Yastık", "Yastığın"), ("Klasör", "Klasörün"), ("Bavul", "Bavulun"),
    ("Koltuk", "Koltuğun"), ("Duvar", "Duvarın"), ("Saksı", "Saksının"),
    ("Mont", "Montun"), ("Balon", "Balonun"), ("Çatı", "Çatının"), ("Kupa", "Kupanın"),
)
_ACK = ("Anladım.", "Peki.", "Tamam.", "Not ettim.")
_FOLLOW = ("Peki rengi ne?", "Hangi renkti?", "Az önce hangi rengi söyledim?",
           "Rengi nedir?", "Hangi renk olduğunu tekrar söyler misin?")
_AFTER_CORRECTION = ("Şimdi hangi renk?", "Peki son rengi ne?", "Güncel rengi nedir?")


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace("i\u0307", "i").split()).strip(" .!?\"'“”")


def _user_turns(row: dict) -> tuple[str, ...]:
    return (*(_normalize(text) for role, text in row.get("history", ()) if role == "user"),
            _normalize(row["prompt"]))


def build(replay: Path) -> list[dict]:
    evaluation = _rows("lora_dialogue_pilot_v1_eval.jsonl") + _rows("lora_dialogue_followup_v2_eval.jsonl")
    reserved = {_user_turns(row) for row in evaluation}
    rows = []
    seen = set()
    styles = Random(607)

    def keep(row):
        if _user_turns(row) in reserved:
            return
        key = (tuple(map(tuple, row.get("history", ()))), _normalize(row["prompt"]))
        if key not in seen:
            seen.add(key)
            rows.append(row)

    def add(prompt, answer, category, *, history=(), rejected=()):
        row = {"prompt": prompt, "answer": answer, "category": category, "source": "project-curated"}
        if history:
            row["history"] = history
        if rejected:
            row["rejected_answers"] = rejected
        keep(row)

    for line in replay.read_text(encoding="utf-8").splitlines():
        if line.strip():
            keep(json.loads(line))

    for (noun, possessive), color in product(_NOUNS, COLORS):
        answer = color.capitalize() + "."
        notes = (f"{noun} rengi: {color}.", f"{possessive} rengi {color}.",
                 f"{noun} için {color} rengini seçtim.")
        for note, question in product(notes, _FOLLOW):
            ack = styles.choice(_ACK)
            add(question, answer, "color", history=(("user", note), ("assistant", ack)))
        for note in notes:
            add(note, "Anladım.", "answerable")

    for (noun, possessive), old, new in product(_NOUNS, COLORS, COLORS):
        if old == new:
            continue
        first = f"{possessive} rengi {old}." if styles.randrange(2) else f"{noun} rengi: {old}."
        second = (f"Düzeltme: {possessive} rengi {new}." if styles.randrange(3) else
                  f"Aslında {possessive.lower()} rengi {new}.")
        questions = (_AFTER_CORRECTION[0], styles.choice(_AFTER_CORRECTION[1:]))
        acknowledgements = styles.sample(("Not ettim.", "Düzelttim."), 2)
        for question, ack in zip(questions, acknowledgements):
            history = (("user", first), ("assistant", styles.choice(_ACK)),
                       ("user", second), ("assistant", ack))
            add(question, new.capitalize() + ".", "correction", history=history,
                rejected=[old.capitalize() + "."] if styles.randrange(4) == 0 else ())

    clarifications = {row["category"]: row["answer"] for row in rows
                      if row["category"] in {"translation", "summary", "comparison", "planning"}}
    for language, material in product(("Lehçeye", "Dancaya", "Rumenceye", "İsveççeye", "Finceye",
                                       "Urducaya", "Katalancaya", "İngilizceye"),
                                      ("yazıyı", "ifadeyi", "alıntıyı", "cümleyi", "metni")):
        for template in ("Şu {} {} aktarmam gerekiyor.", "Bu {} {} çevirebilir misin?",
                         "Bana bu {} {} aktarır mısın?", "Önce {} {} çevir, sonra bakacağım."):
            add(template.format(material, language), clarifications["translation"], "translation")
    for material, request in product(("bilgi notunu", "duyuruyu", "yazıyı", "raporu", "tutanağı", "belgeyi"),
                                     ("okuyup özünü anlat", "birkaç satırda özetle", "kısaltıp ana fikrini yaz",
                                      "okuyup önemli noktalarını söyle", "okuyup kısa bir özet hazırla")):
        add(f"Şu {material} {request}.", clarifications["summary"], "summary")
    for item, request in product(("yöntem", "seçenek", "yaklaşım", "alternatif", "öneri", "fikir"),
                                 ("arasındaki farkları göster", "arasında karar vermeme yardım et",
                                  "için karşılaştırma yap", "yan yana nasıl ayrışıyor, söyle",
                                  "arasında artıları ve eksileri ayır")):
        add(f"Bu iki {item} {request}.", clarifications["comparison"], "comparison")
    for plan, verb in product(("proje akışı", "proje çizelgesi", "çalışma takvimi", "haftalık düzen",
                               "hazırlık listesi", "eylem planı", "çalışma programı"),
                              ("oluşturmak istiyorum", "çıkarmam lazım", "hazırlamama yardım eder misin",
                               "planlayabilir misin")):
        add(f"Bir {plan} {verb}.", clarifications["planning"], "planning")

    for word in (*COLORS, "selam", "merhaba", "tamam", "hazır", "evet", "hayır", "Ada", "Emir", "Elif",
                 *(str(i) for i in range(16))):
        for template in ("Cevap olarak şu ifadeyi ver: {}", "Yanıt olarak yalnız şunu söyle: {}",
                         "Sadece şu yanıtı ver: {}", "Sadece tek sözcük olacak: {}"):
            add(template.format(word), word, "answerable")

    for event, end in product(("Gösteri", "Ders", "Maç", "Gezi", "Kurs", "Yarış", "Seminer", "Sergi"),
                              ("yeni tarih netleşmedi", "yeni tarih henüz açıklanmadı", "yeni bir tarih verilmedi")):
        for template in ("Şunu özetle: {} iptal edildi, {}.", "{} iptal edildi, {}. Kısa bir özet yaz."):
            add(template.format(event, end), f"{event} iptal edildi; yeni tarih yok.", "answerable")
    for task, answer in (
        ("Bir fincan su hazırlamak", "Fincanı al. Su doldur."),
        ("Bir bardak su doldurmak", "Bardağı al. Su doldur."),
        ("Bir kupa su hazırlamak", "Kupayı al. Su doldur."),
        ("Bir şişe su doldurmak", "Şişeyi al. Su doldur."),
        ("Kahve hazırlamak", "Suyu ısıt. Kahveyi demle."),
        ("Masa hazırlamak", "Masayı temizle. Tabakları yerleştir."),
    ):
        for template in ("{} için iki adım ver.", "{} için iki kısa adım söyle.",
                         "{} için basit bir iki aşamalı plan yaz."):
            add(template.format(task), answer, "answerable")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    rows = build(args.replay)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} practice examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
