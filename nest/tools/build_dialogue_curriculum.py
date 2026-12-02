"""Build deterministic Turkish dialogue practice from curated patterns."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path


DATA = Path(__file__).resolve().parents[2] / "training_data"
COLORS = ("mavi", "mor", "beyaz", "yeşil", "sarı", "siyah", "kırmızı", "turuncu")
DAYS = ("pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar")
OBJECTS = ("Dosya", "Kutu", "Çanta", "Bardak", "Kalem", "Çiçek", "Kapak", "Pano")


def _rows(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _key(row):
    def normalized(text):
        return " ".join(text.casefold().replace("i\u0307", "i").split()).strip(" .!?")

    return (tuple((role, normalized(text)) for role, text in row.get("history", ())),
            normalized(row["prompt"]))


def build(*, expanded=False):
    rows = []
    reserved = {_key(row) for row in (
        _rows("lora_dialogue_pilot_v1_eval.jsonl") + _rows("lora_dialogue_followup_v2_eval.jsonl"))}

    def add(prompt, answer, *, history=(), category="answerable"):
        row = {"prompt": prompt, "answer": answer, "source": "project-curated", "category": category}
        if history:
            row["history"] = history
        key = _key(row)
        if key not in reserved:
            reserved.add(key)
            rows.append(row)

    for filename in ("lora_dialogue_pilot_v1_train.jsonl", "lora_turkish_seed_v1.jsonl",
                     "lora_clarification_router_v1_negatives.jsonl"):
        for row in _rows(filename):
            add(row["prompt"], row["answer"], category=row.get("category", "answerable"))
            for alternative in row.get("alternatives", ()):
                add(alternative, row["answer"])

    extra_requests = (
        ("Şu cümleyi hedef dile çevirir misin?", "Önce bir çeviri yapmamız lazım.",
         "Bunun yabancı dildeki karşılığına ihtiyacım var.", "Bu pasajı başka dilde yaz.",
         "Sonra okurum, şimdi yazının İngilizce çevirisini ver.", "Bir ifadeyi çevirmemde yardımcı ol.",
         "Bu metni çevirmek için yardımın gerekiyor.", "Şu ifadeyi Türkçeye aktar."),
        ("Uzun bir yazının ana noktalarını çıkar.", "Şu içeriği birkaç satırda toparla.",
         "Raporun kısa bir özetini çıkarabilir misin?", "Bu yazının özünü yaz.",
         "Metnin ana mesajı ne, kısaca açıklar mısın?", "Kısa bir yönetici özeti çıkar.",
         "Bu metni oku ve önemli noktaları özetle.", "Şu içeriği kısaca toparlar mısın?"),
        ("Programım kapanıyor, hatayı birlikte bulalım.", "Derleme sırasında bir sorun çıktı.",
         "Betiğim hata verip durdu.", "Testler geçmiyor, kodu inceleyelim.",
         "Bir fonksiyon hata verince neyin yanlış gittiğine bak.", "Yazdığım kodu onarmama yardım et.",
         "Bir yazılım hatasıyla karşılaştım.", "Derleme hatasını çözebilir misin?"),
        ("İki seçeneğin birbirinden farkını göster.", "İki yolu yan yana değerlendir.",
         "Bu yöntemler arasında karar vermem gerekiyor.", "Hangisi daha mantıklı, kıyaslayalım.",
         "Karşılaştırıp uygun olanı seçmeme yardım et.", "Şu alternatiflerin avantajlarını yaz.",
         "Aralarındaki benzerlikleri ve farkları karşılaştır.", "İkisini karşılıklı değerlendirir misin?"),
        ("Bir çalışma takvimi oluşturmama yardım et.", "Bana adım adım bir hazırlık listesi çıkar.",
         "Bu hedefe varmak için yol haritası hazırla.", "Yapılacak işleri sıraya koymak istiyorum.",
         "Bana uygulanabilir bir program çıkar.", "Bunun için adım adım ilerleyelim.",
         "Önümüzdeki günler için bir proje planı yap.", "Başlangıç için bir eylem planı hazırla."),
    )
    for category, requests in zip(("translation", "summary", "debug", "comparison", "planning"),
                                  extra_requests):
        answer = next(row["answer"] for row in rows if row["category"] == category)
        for prompt in requests:
            add(prompt, answer, category=category)

    words = (*COLORS, *DAYS, "merhaba", "selam", "tamam", "hazır", "evet", "hayır",
             "Deniz", "Ada", "Emir", "Elif", "kalem", "defter", "çay", "su", "güneş", "bulut",
             *(str(n) for n in range(16)))
    for word, pattern in product(words, (
            "Cevap olarak sadece {} yaz.", "Yalnızca {} kelimesini kullan.",
            "Söylediğim tek sözcüğü tekrar et: {}", "{} dışında hiçbir şey yazma.",
            "Sadece şu ifadeyi gönder: {}", "Tek kelimelik cevap istiyorum: {}")):
        add(pattern.format(word), word)

    for a, b in product(range(9), repeat=2):
        add(f"{a} ile {b} toplamı kaç? Yalnız sonucu yaz.", str(a + b))
        add(f"Sayıları karşılaştır: {a}, {b}. Yalnızca büyük olanı yaz.", str(max(a, b)))
        add(f"Python kodu print({a} + {b}) ekrana ne yazar?", str(a + b))
        if a != b:
            add(f"{a} ile {b} arasındaki küçük sayıyı yaz.", str(min(a, b)))

    translations = (("Merhaba", "Hello"), ("Günaydın", "Good morning"),
                    ("İyi akşamlar", "Good evening"), ("İyi geceler", "Good night"),
                    ("Teşekkür ederim", "Thank you"), ("Evet", "Yes"), ("Hayır", "No"),
                    ("Su", "Water"), ("Elma", "Apple"), ("Kitap", "Book"),
                    ("Görüşürüz", "See you"), ("Nasılsın?", "How are you?"),
                    ("Rica ederim", "You're welcome"), ("İyi günler", "Have a nice day"))
    for tr, en in translations:
        for text, target, language in ((tr, en, "İngilizce"), (en, tr, "Türkçe")):
            for template in ("{} karşılığı nedir: {}", "{} çevirisini yaz: {}",
                             "{} olarak şunu yaz: {}", "{} diline aktar: {}"):
                add(template.format(language, text), target.rstrip(".") + ".")

    def follow(note, prompt, answer):
        acknowledgements = ("Not ettim.", "Anladım.", "Tamam.", "Peki.")
        acknowledgement = acknowledgements[len(rows) % len(acknowledgements)]
        add(prompt, answer, history=(("user", note), ("assistant", acknowledgement)),
            category="followup")

    for obj, color in product(OBJECTS, COLORS):
        note = f"{obj} rengi: {color}."
        add(f"Not: {note} Hangi renk?", color.capitalize() + ".")
        for question in ("Peki rengi ne?", "Hangi renkti?", "Az önce hangi rengi söyledim?"):
            follow(note, question, color.capitalize() + ".")

    for event, day in product(("Toplantı", "Ders", "Konser", "Piknik", "Randevu", "Gezi"), DAYS):
        note = f"{event} günü: {day}."
        add(f"{day.capitalize()} günü {event.lower()} var. Hangi gün olduğunu yaz.", day.capitalize() + ".")
        for question in ("Peki hangi gün?", "Gününü tekrar söyler misin?", "Az önce hangi günü söyledim?"):
            follow(note, question, day.capitalize() + ".")
        add(f"Özetle: {event} iptal edildi. Yeni tarih henüz açıklanmadı.",
            f"{event} iptal edildi. Yeni tarih belirsiz.")

    for obj, count in product(("kitap", "bardak", "kapı", "kutu", "dosya"), range(1, 10)):
        follow(f"Rafta {count} {obj} var.", "Kaç tane vardı?", str(count))
        follow(f"Sayıyı hatırla: {count} {obj}.", "Yalnız sayıyı tekrar yaz.", str(count))

    for previous, current in product(COLORS, repeat=2):
        if previous != current:
            add("Şimdi hangi renk?", current.capitalize() + ".", history=(
                ("user", f"Kutunun rengi {previous}."), ("assistant", "Not ettim."),
                ("user", f"Düzeltme: Kutunun rengi {current}."), ("assistant", "Düzelttim."),
            ), category="followup")
    if expanded:
        missing_categories = {"translation", "summary", "debug", "comparison", "planning"}
        for row in list(rows):
            if row["category"] not in missing_categories:
                continue
            for prefix in ("Bir ricam var. ", "Kısaca yardım eder misin? ", "Merhaba. "):
                add(prefix + row["prompt"], row["answer"], category=row["category"])

        for word, template in product(words, (
                "Yalnız bir sözcük yazmanı istiyorum: {}", "Yanıt sadece {} olsun.",
                "Başka bir şey ekleme, cevabın {} olsun.", "Tek sözcükle cevap ver: {}",
                "Yalnızca şu yanıtı ver: {}", "Tek bir kelime yaz lütfen: {}",
                "Metin olarak sadece {} yazabilir misin?", "Lütfen yalnız şu değeri yaz: {}",
                "Yanıtının tamamı {} olsun.", "Yalnız {} yaz, açıklama ekleme.",
                "Yazacağın tek sözcük şu: {}", "Tek cevap olarak {} de.",
                "Yalnızca şu sözcüğü yaz: {}", "{} kelimesini tek başına yaz.")):
            add(template.format(word), word)

        for a, b in product(range(9), repeat=2):
            for template in ("Yalnız sonucu söyle: {} + {}.", "Sadece sayıyla yaz: {} + {} kaç eder?",
                             "{} + {} işleminin sonucunu yaz.", "Sadece cevabı ver. {} ile {} toplamı kaç?"):
                add(template.format(a, b), str(a + b))
            for template in ("Sadece rakamı yaz. {} ile {} arasından hangisi daha büyük?",
                             "{} ve {} arasından büyüğünü seç. Yalnızca sayıyı yaz.",
                             "Sayıyla yanıtla. {} mü {} mü daha büyük?",
                             "{} ve {} arasından büyük olan hangisi?"):
                add(template.format(a, b), str(max(a, b)))

        for tr, en in translations:
            for text, target, language in ((tr, en, "İngilizceye"), (en, tr, "Türkçeye")):
                for template in ("‘{}’ ifadesini {} çevir.", "\"{}\" sözünü {} çevirir misin?",
                                 "'{}' ifadesini {} aktar.", "{} kelimesini {} çevir lütfen.",
                                 "'{}' sözcüğünü {} çevir.", "'{}' sözünü {} aktar.",
                                 "{} ifadesinin {} çevirisi nasıl olur?", "'{}' kelimesini {} çevir."):
                    add(template.format(text, language), target.rstrip(".") + ".")

        for obj, color in product((*OBJECTS, "Levha", "Balon", "Afiş", "Dolap", "Tablo"), COLORS):
            notes = (f"{obj} rengi: {color}.", f"{obj} {color} renkte.",
                     f"{obj} {color} bir nesne.", f"{obj} için renk olarak {color} seçtim.")
            for note in notes:
                if note.startswith(("Afiş rengi:", "Levha rengi:", "Dolap rengi:")):
                    continue  # Keep different objects available for dialogue evaluation.
                add(note, "Anladım.")
                follow(note, "Peki rengi ne?", color.capitalize() + ".")
                follow(note, "Hangi renkti?", color.capitalize() + ".")
                follow(note, "Az önce hangi rengi söyledim?", color.capitalize() + ".")
                add(f"Notta şöyle yazıyor: {note} Nesne ne renk?", color.capitalize() + ".")
                add(f"{note} Rengin adını yaz.", color.capitalize() + ".")

        for event, day in product(("Toplantı", "Ders", "Konser", "Piknik", "Randevu", "Gezi",
                                   "Sunum", "Atölye", "Yarış", "Seminer", "Etkinlik"), DAYS):
            for note in (f"{event} günü: {day}.", f"{event} {day} günü.",
                         f"{event} {day} günü yapılacak.", f"Gün olarak {day} seçildi."):
                add(note, "Anladım.")
                follow(note, "Peki hangi gün?", day.capitalize() + ".")
                follow(note, "Gününü tekrar söyler misin?", day.capitalize() + ".")
                follow(note, "Az önce hangi günü söyledim?", day.capitalize() + ".")
                add(f"Not: {note} Günün adını yaz.", day.capitalize() + ".")

        for obj, count in product(("kitap", "bardak", "kutu", "dosya", "tabak", "kalem", "çatal"), range(1, 10)):
            for note in (f"Kutuda {count} {obj} var.", f"Masada {count} {obj} var.",
                         f"Sepette {count} {obj} gördüm."):
                add(note, "Anladım.")
                follow(note, "Kaç tane vardı?", str(count))
                follow(note, "Yalnız sayıyı tekrar yaz.", str(count))

        for obj, previous, current in product(("Çantanın", "Çekmecenin", "Kapının"), COLORS, COLORS):
            if previous != current:
                add("Şimdi hangi renk?", current.capitalize() + ".", history=(
                    ("user", f"{obj} rengi {previous}."), ("assistant", "Not ettim."),
                    ("user", f"Düzeltme: {obj} rengi {current}."), ("assistant", "Düzelttim."),
                ), category="followup")

        plans = ("Çay hazırlamak|Suyu kaynat. Çayı demle.",
                 "Bir bardak içme suyu hazırlamak|Bardağı al. Su doldur.",
                 "Kahvaltı hazırlamak|Malzemeleri çıkar. Sofrayı kur.",
                 "Masa toplamak|Eşyaları kaldır. Masayı sil.",
                 "Basit bir sunum hazırlamak|Başlıkları yaz. Konuşmayı prova et.",
                 "Bir metni gözden geçirmek|Metni oku. Hataları düzelt.",
                 "Kısa bir gezi planlamak|Gideceğin yeri seç. Ulaşımı ayarla.")
        for item in plans:
            task, answer = item.split("|", 1)
            add(f"{task} için iki basit adım öner.", answer)
            add(f"{task} için iki aşamalı kısa bir plan yaz.", answer)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expanded", action="store_true", help="include a wider range of dialogue forms")
    args = parser.parse_args(argv)
    rows = build(expanded=args.expanded)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} practice examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
