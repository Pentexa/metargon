"""Teach short summaries and distinguish a missing source from supplied text."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random

from nest.tools.build_color_curriculum import _normalize, _user_turns
from nest.tools.build_dialogue_curriculum import _rows


_ASK_FOR_SOURCE = "Özetlemem için metni paylaşır mısın?"
_ASK_FOR_TRANSLATION = "Çevirmem için metni paylaşır mısın?"
_EVENTS = ("Piknik", "Gezi", "Turnuva", "Toplantı", "Seminer", "Konser", "Yarış", "Gösteri",
           "Eğitim", "Sergi", "Ders", "Randevu", "Konferans", "Atölye", "Fuar", "Maç",
           "Kamp", "Prova", "Kutlama", "Söyleşi", "Deneme", "Buluşma", "Kurs", "Sunum")


def _read_replay(replay: Path, variety: Random, source_variety: bool) -> list[dict]:
    rows = [json.loads(line) for line in replay.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not source_variety:
        return rows
    limits = {"answerable": 3600, "followup": 1550, "color": 1350, "correction": 1150}
    by_category = defaultdict(list)
    for index, row in enumerate(rows):
        by_category[row["category"]].append(index)
    selected = set()
    for category, indices in by_category.items():
        limit = limits.get(category, len(indices))
        selected.update(variety.sample(indices, limit) if len(indices) > limit else indices)
    return [row for index, row in enumerate(rows) if index in selected]


def _add_source_variety(add, variety: Random) -> None:
    topics = ("Okul", "Mahalle", "Bahar", "Bölge", "Gençlik", "Kültür", "Bilim", "Yaz", "Spor", "Kent",
              "Çocuk", "Dernek", "Hafta sonu", "Kış dönemi", "Okul sonrası", "Yaz sonu")
    activities = ("şenliği", "tanışma buluşması", "kermesi", "belgesel gösterimi", "proje oturumu",
                  "kulüp toplantısı", "müzik dinletisi", "gezi bilgilendirmesi", "teknik çalıştayı",
                  "turnuva hazırlığı", "atölye çalışması", "sinema gecesi", "imza etkinliği",
                  "gönüllü buluşması", "sanat sergisi", "eğitim sunumu")
    requests = ("Bu notun ana mesajını kısaca yaz.", "Yazının özünü bir cümlede söyler misin?",
                "Yönetici özeti çıkarabilir misin?", "Kısa bir karar özeti hazırla.",
                "Bu duyuruyu okuyup önemli bilgiyi söyle.", "Metni okuyup tek cümlede toparla.")
    for topic, activity in product(topics, activities):
        title = f"{topic} {activity}"
        day = variety.choice(("pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar"))
        announcements = (
            (f"{title} iptal edildi. Yeni tarih henüz açıklanmadı.",
             f"{title} iptal edildi; yeni tarih yok."),
            (f"{title} yapılmayacak. Yeniden ne zaman düzenleneceği belli değil.",
             f"{title} iptal edildi; yeni tarih yok."),
            (f"{title} {day} gününe ertelendi. Saat ve yer aynı kaldı.",
             f"{title} {day} günü yapılacak."),
            (f"{title} {day} günü gerçekleşecek. Programda başka değişiklik yok.",
             f"{title} {day} günü yapılacak."),
        )
        for source, expected in announcements:
            request = variety.choice(requests)
            intro = variety.choice((request + "\nMetin: ", request + " İçerik: ",
                                    "Şu duyuruyu özetle: ", "Metni kısalt: "))
            rejected = (_ASK_FOR_SOURCE if variety.randrange(6) == 0 else None)
            add(intro + source, expected, "summary_supplied", rejected)

    for language, document in product(("Felemenkçeye", "İsveççeye", "İngilizceye", "Arapçaya",
                                        "Macarcaya", "Koreceye", "Türkçeye", "Almancaya"),
                                       ("cümleyi", "parçayı", "yazıyı", "metni", "pasajı")):
        for template in ("Şu {} {} çevirmeni rica ediyorum.", "Bu {} {} aktarır mısın?",
                         "Bunun yerine {} {} çevir lütfen."):
            add(template.format(document, language), _ASK_FOR_TRANSLATION, "translation", _ASK_FOR_SOURCE)


def build(replay: Path, *, source_variety=False) -> list[dict]:
    evaluation = []
    for name in ("lora_dialogue_pilot_v1_eval.jsonl", "lora_dialogue_followup_v2_eval.jsonl",
                 "lora_summary_pairs_v1_eval.jsonl"):
        evaluation.extend(_rows(name))
    reserved = {_user_turns(row) for row in evaluation}
    rows = []
    seen = set()
    variety = Random(782)

    def keep(row):
        if _user_turns(row) in reserved:
            return
        key = (tuple(map(tuple, row.get("history", ()))), _normalize(row["prompt"]))
        if key not in seen:
            seen.add(key)
            rows.append(row)

    def add(prompt, answer, category, rejected=None):
        row = {"prompt": prompt, "answer": answer, "category": category, "source": "project-curated"}
        if rejected is not None:
            row["rejected_answers"] = [rejected]
        keep(row)

    for row in _read_replay(replay, Random(911), source_variety):
        keep(row)

    request_forms = [
        "Bunu okuduktan sonra ana mesajını söyler misin?",
        "Özü ne bu yazının, bir iki cümleyle anlatır mısın?",
        "Kısa bir yönetici özeti hazırlar mısın?",
        "Yazıyı oku, bana temel düşüncesini aktar.",
        "Bunu birkaç satıra indir, ana noktaları kalsın.",
        "Şunu oku ve ne anlatmak istediğini kısaca ifade et.",
        "Bir okuyup özünü çıkarabilir misin?",
        "Raporun karar vericilere yönelik özetini istiyorum.",
    ]
    for document, template in product(("raporun", "bültenin", "duyurunun", "incelemenin", "inceleme notunun",
                                       "belgenin", "sunumun", "yazının", "makalenin", "tutanağın",
                                       "dosyanın", "notun"), (
            "Bu {} kısa bir yönetici özetini yaz.", "Şu {} özünü öğrenmek istiyorum.",
            "{} ana mesajını birkaç satırda aktarır mısın?", "{} en önemli noktalarını çıkar.",
            "Bu {} yönetici özetini paylaşabilir misin?", "Bana {} kısa özetini verir misin?")):
        request_forms.append(template.format(document[0].upper() + document[1:]
                                             if template.startswith("{}") else document))

    for request in request_forms:
        add(request, _ASK_FOR_SOURCE, "summary", _ASK_FOR_TRANSLATION)
        for prefix in ("Selam. ", "Bir ricam var. ", "Yardımına ihtiyacım var. "):
            add(prefix + request, _ASK_FOR_SOURCE, "summary")
        for event in variety.sample(_EVENTS, 6):
            text = variety.choice((f"{event} iptal edildi. Yeni gün henüz duyurulmadı.",
                                   f"{event} yapılmayacak ve yeni tarih açıklanmadı.",
                                   f"{event} iptal oldu. Yeniden ne zaman yapılacağı belli değil."))
            separator = variety.choice(("\nMetin: ", " Metin: ", "\n", " İçerik: "))
            add(request + separator + text, f"{event} iptal edildi; yeni tarih yok.",
                "summary_supplied", _ASK_FOR_SOURCE if variety.randrange(4) == 0 else None)

    notices = ("{} iptal edildi, yeni tarih henüz duyurulmadı.",
               "{} iptal edildi, yeni bir tarih belli değil.",
               "{} iptal oldu, yeni gün şu anda açıklanmadı.",
               "{} yapılmayacak. Yeni tarih hakkında bilgi verilmedi.",
               "{} iptal edildi. Etkinlik için yeni bir tarih ilan edilmedi.",
               "{} iptal edildi. Tarih daha sonra açıklanacak.")
    for event, notice, intro in product(_EVENTS, notices,
                                        ("Şunu özetle: ", "Kısaca özetle: ", "Bu duyuruyu özetle: ",
                                         "Bu bilgi notunu tek cümleyle özetle: ")):
        different = variety.choice([name for name in _EVENTS if name != event])
        wrong = f"{different} iptal edildi; yeni tarih yok." if variety.randrange(5) == 0 else None
        add(intro + notice.format(event), f"{event} iptal edildi; yeni tarih yok.", "summary_supplied", wrong)

    for event, day in product(_EVENTS, ("salı", "çarşamba", "perşembe", "cuma", "pazar")):
        note = f"{event} bugünkü programdan çıkarıldı ve {day} gününe ertelendi. Başka değişiklik yok."
        for intro in ("Metnin ana fikrini yaz: ", "Kısaca özetle: ", "Duyuruyu tek cümleye indir: "):
            add(intro + note, f"{event} {day} günü yapılacak.", "summary_supplied")

    examples = (
        ("Koridor cuma günü kapalı olacak. Cumartesi yeniden açılacak.",
         "Koridor cuma kapalı, cumartesi açık."),
        ("İlk sefer sabah sekizde kalkacak. Güzergâhta başka değişiklik yok.",
         "İlk sefer sabah sekizde kalkacak."),
        ("Fiyat arttı. Teslimat süresi aynı kaldı.", "Fiyat arttı, teslimat süresi değişmedi."),
        ("Başvuru çarşamba sona eriyor. Form yalnızca çevrim içi kabul ediliyor.",
         "Çevrim içi başvuru çarşamba sona eriyor."),
    )
    for (text, expected), template in product(examples, (
            "Kısa bir özet ver: {}", "Şu içerikten önemli bilgiyi çıkar: {}", "Şu notu kısalt: {}")):
        add(template.format(text), expected, "summary_supplied", _ASK_FOR_SOURCE)
    if source_variety:
        _add_source_variety(add, variety)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-variety", action="store_true",
                        help="add longer titles and distinct announcement outcomes")
    args = parser.parse_args(argv)
    rows = build(args.replay, source_variety=args.source_variety)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} practice examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
