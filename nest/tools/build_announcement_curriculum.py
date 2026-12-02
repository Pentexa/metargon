"""Train the summary model on title-masked notices with a known source outcome."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from nest.announcement_summary import (
    ASK_FOR_SOURCE, TITLE_SLOT, _DAYS, asks_for_summary_guidance, parse_announcement, parse_summary_request,
    possible_missing_source, source_check_prompt,
)
from nest.tools.build_color_curriculum import _normalize
from nest.tools.build_dialogue_curriculum import _rows


_DO_NOT_ASK = "Metin isteme."


def build(*, with_source_requests: bool = False) -> list[dict]:
    evaluation = (_rows("lora_dialogue_pilot_v1_eval.jsonl")
                  + _rows("lora_dialogue_followup_v2_eval.jsonl")
                  + _rows("lora_summary_pairs_v1_eval.jsonl"))
    reserved = set()
    for row in evaluation:
        announcement = parse_summary_request(row["prompt"])
        if announcement is not None:
            reserved.add(_normalize(announcement.prompt))
    rows = {}

    def add(source: str) -> None:
        announcement = parse_announcement(source)
        if announcement is None:
            raise ValueError(f"invalid synthetic notice: {source}")
        key = _normalize(announcement.prompt)
        if key not in reserved and key not in rows:
            rows[key] = {
                "prompt": announcement.prompt, "answer": TITLE_SLOT + announcement.supported_suffix,
                "source": "project-curated", "category": "announcement_summary",
            }

    cancellations = ("iptal edildi", "iptal oldu", "yapılmayacak")
    unknown_dates = (
        "Yeni tarih henüz açıklanmadı.", "Yeni tarih şu anda belli değil.",
        "Yeni gün duyurulmadı.", "Yeni bir tarih belirlenmedi.",
        "Yeni bir tarih netleşmedi.", "Etkinlik için yeni bir tarih verilmedi.",
        "Daha ileri bir tarih ilan edilmedi.", "Yeni tarih hakkında bilgi verilmedi.",
        "Yeniden ne zaman düzenleneceği belli değil.", "Tarih daha sonra açıklanacak.",
        "Yeni tarih verilmedi.", "Yeni tarih henüz belli değil.",
    )
    for outcome, separator, details in product(cancellations, (". ", ", ", "; "), unknown_dates):
        add(f"Kış dönemi semineri {outcome}{separator}{details}")

    for day, inflected in _DAYS.items():
        for day_phrase, verb in ((inflected, "ertelendi"), (f"{day} gününe", "ertelendi"),
                                 (f"{day} günü", "gerçekleşecek"), (f"{day} günü", "yapılacak")):
            for details in ("", " Salon değişmedi.", " Mekân ve saat aynı kaldı.",
                            " Yer değişmedi.", " Programda başka değişiklik yok.", " Saat aynı."):
                add(f"Mahalle bilim buluşması {day_phrase} {verb}.{details}")
    if with_source_requests:
        _add_source_requests(rows, {_normalize(row["prompt"]) for row in evaluation})
    return list(rows.values())


def _add_source_requests(rows: dict, reserved: set[str]) -> None:
    def add(request: str, answer: str) -> None:
        eligible = possible_missing_source(request) or (answer == _DO_NOT_ASK and asks_for_summary_guidance(request))
        if _normalize(request) in reserved or not eligible:
            return
        prompt = source_check_prompt(request)
        rows[_normalize(prompt)] = {
            "prompt": prompt, "answer": answer, "source": "project-curated",
            "category": "summary_source_check",
        }

    for row in _rows("lora_dialogue_pilot_v1_train.jsonl"):
        if row["category"] == "summary":
            add(row["prompt"], ASK_FOR_SOURCE)

    for subject, request in product(("raporun", "yazının", "tutanağın", "bu konuşmanın",
                                     "belgenin", "duyurunun", "bültenin", "taslağın",
                                     "notların", "bu incelemenin", "mektubun", "bu dosyanın"), (
            "Bana {} özünü kısaca anlat.", "Lütfen {} ana mesajını aktar.",
            "Bir okuyup {} önemli yerlerini çıkar.", "{} ana hatlarını iki cümleyle anlat.",
            "{} özünü tek paragrafta söyler misin?", "{} özetini birkaç maddeye sığdır.",
            "{} en önemli noktalarını bir paragrafta toparlar mısın?",
        )):
        text = request.format(subject)
        add(text[0].upper() + text[1:], ASK_FOR_SOURCE)

    for description, request in product(("karar", "proje", "toplantı", "yönetim", "görüşme",
                                          "çalışma", "araştırma", "ilerleme"), (
            "Bir {} özeti oluşturabilir misin?", "Kısaca {} özetini hazırla.",
            "{} hakkında daha önce yazılanları özetler misin?",
        )):
        text = request.format(description)
        add(text[0].upper() + text[1:], ASK_FOR_SOURCE)

    for subject in ("fotosentezin", "sanayi devriminin", "su döngüsünün", "arıların yaşamının",
                    "futbolun kurallarının", "hücre bölünmesinin", "yer çekiminin", "internetin tarihinin"):
        for template in ("Bana {} kısa bir özetini verir misin?", "{} ana hatlarını anlat.",
                         "{} önemli noktalarını tek paragrafta toparla."):
            text = template.format(subject)
            add(text[0].upper() + text[1:], _DO_NOT_ASK)

    for question, template in product((
        "Uçaklar gökyüzünde nasıl kalır", "Bitkiler nasıl çoğalır", "Mevsimler nasıl oluşur",
        "Piller enerjiyi nasıl depolar", "Kurabiye hamuru nasıl hazırlanır", "Köprüler nasıl dayanır",
        "Hafıza nasıl çalışır", "Deniz suyu neden tuzludur", "İpek yolu nasıl gelişti",
    ), ("{} kısaca özetle.", "{} ana hatlarıyla söyle.", "{} bir paragrafta toparlar mısın?")):
        add(template.format(question), _DO_NOT_ASK)

    for source, template in product((
        "Kar yağışı yüzünden dersler bugün durdu", "Yeni sergi perşembe başlayacak",
        "Akşam otobüsünün güzergâhı değişti", "Köprü bu gece trafiğe kapanacak",
        "İlk toplantı sabah sekizde başlayacak", "Başvurular yalnızca internetten alınıyor",
        "Fırtına çıktığı için vapurlar kalkmadı", "Gönüllüler hafta boyunca kayıt yapacak",
        "Konserin yeri değişti ve bütün biletler geçerli", "Son başvuru tarihi yarın doluyor",
    ), ("{} bunu kısaca özetler misin?", "{} bu yazının ana fikrini aktar.",
        "{} bu duyuruyu bir cümlede özetle.", "{} bu notu birkaç satırda toparla.")):
        add(template.format(source), _DO_NOT_ASK)

    for request in (
        "Yönetici özeti nedir?", "Özet ile giriş bölümü arasındaki fark nedir?",
        "Bir özette nelere dikkat edilir?", "Rapor özetini nasıl yazabilirim?",
        "Bir özeti kısaltırken nelere dikkat etmeliyim?", "Bir karar özeti örneği yaz.",
        "Salonu toparlar mısın?", "Çalışma masasını toparla.", "Filmin özeti nasıl yazılır?",
        "Çantayı nasıl toparlayabilirim?", "Gereksiz bekleme süresini kısaltmak için ne yapmalıyım?",
        "İki cümlede bir yönetici özeti örneği oluştur.", "Özet sözcüğünün anlamı nedir?",
        "Toplantı salı gününe ertelendi bu bilgiyi kısaca özetle.",
        "Servis artık sadece sabah çalışacak bu duyuruyu kısalt.",
        "Atölye iptal oldu ve tarih henüz belirsiz bu duyuruyu özetle.",
        "Fiyat arttı ama kargo ücretsiz kaldı bu haberi kısaltır mısın?",
    ):
        add(request, _DO_NOT_ASK)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--with-source-requests", action="store_true")
    args = parser.parse_args(argv)
    rows = build(with_source_requests=args.with_source_requests)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} summary training examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
