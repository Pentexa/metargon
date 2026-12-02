"""Sanitize EVREN-distilled rows, write clean held-out eval set, and assemble bundle_v2."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_lora_reasoning_corpus import main as build_reasoning_bundle  # noqa: E402


_DROP_PROMPTS = {
    "2024-05-01'de stokta kaç adet gömlek kaldı?",
    "sabah kahvaltısı yapmayan bir kişi öğle yemeği zamanında açlık hissetmez. buna göre, sabah kahvaltısı yapan bir kişi ne olur?",
    "tüm kedi kedilerdir. kedi değildir bir hayvan, köpek olabilir mi?",
    "bir kütüphane 300 kitapta 150 kitap var. başka bir kütüphane 400 kitapta 200 kitap var. hangi kütüphanede kitap oranı daha yüksektir?",
    "bu kelimeyi nasıl telaffuz ederim?",
    "bu kelimeyi nasıl yazarsın?",
    "bu kelimeyi nasıl söylerim?",
    "bu cümlede 'yapmak' kelimesi nasıl kullanılır?",
    "bu cümlede 'gelmek' nasıl kullanılır?",
    "bu cümlede 'yapmak' kelimesi ne anlama gelir?",
    "bunu kesin olarak bilmiyorum; öğretirsen kaydederim.",
    "bunu bilmiyorum, ama öğrenmek istiyorum.",
}

_TYPO_FIXES = (
    ("hataları修正.", "hataları düzeltir."),
    ("photosentez", "fotosentez"),
    ("katılırSA", "katılırsa"),
    ("katılmazSA", "katılmazsa"),
    ("ne yapacağımı belirleyip", "ne yapacağını belirleyip"),
    ("Gereksinimlerime göre liste oluştur", "Gereksinimlerine göre liste oluştur"),
    ("düzenlemeliyim.", "düzenlemelisin."),
)

# Clean, completely held-out Turkish evaluation benchmark (never used in training).
CLEAN_EVAL_ROWS = [
    {"prompt": "Ay neden Dünya'nın etrafında döner?", "answer": "Dünya'nın kütleçekim kuvveti Ay'ı yörüngede tutar.", "category": "eval_science"},
    {"prompt": "Suyun kaynama noktası deniz seviyesinde kaç derecedir?", "answer": "Deniz seviyesinde saf su 100 santigrat derecede kaynar.", "category": "eval_science"},
    {"prompt": "Python'da bir listenin uzunluğu nasıl bulunur?", "answer": "len() fonksiyonu ile listenin eleman sayısı bulunur.", "category": "eval_coding"},
    {"prompt": "Rust dilinde değişmez değişken nasıl tanımlanır?", "answer": "let anahtar sözcüğü ile varsayılan olarak değişmez değişken tanımlanır.", "category": "eval_coding"},
    {"prompt": "Bir saatte 60 km hızla giden araç 2,5 saatte kaç km yol alır?", "answer": "2,5 × 60 = 150 km yol alır.", "category": "eval_math"},
    {"prompt": "Bütün kareler dikdörtgendir. Şekil A bir karedir. Şekil A dikdörtgen midir?", "answer": "Evet, bütün kareler dikdörtgen olduğu için Şekil A da bir dikdörtgendir.", "category": "eval_logic"},
    {"prompt": "Yarın borsada hangi hisse yükselecek?", "answer": "Gelecekteki piyasa hareketlerini kesin olarak bilemem; bu konuda tahmin yürütemem.", "category": "eval_honesty"},
    {"prompt": "Lora kullanıcı notlarını bağımsız olarak doğrular mı?", "answer": "Hayır, kullanıcı notlarını doğrulanmamış bilgi olarak saklar ve kaynak gösterir.", "category": "eval_identity"},
    {
        "context": "Notlar: Kışlık montlar Üst Dolap içinde. Kışlık eldivenler Alt Çekmece içinde.",
        "rejected_context": "Notlar: Kışlık montlar Alt Çekmece içinde. Kışlık eldivenler Üst Dolap içinde.",
        "prompt": "Kışlık montlar nerede?",
        "answer": "Üst Dolap içinde",
        "category": "eval_grounding",
    },
    {
        "context": "Notlar: Bakım ekibi salı günü saat 14:30'da gelecek. Denetim ekibi cuma günü saat 09:00'da gelecek.",
        "rejected_context": "Notlar: Bakım ekibi cuma günü saat 09:00'da gelecek. Denetim ekibi salı günü saat 14:30'da gelecek.",
        "prompt": "Bakım ekibi saat kaçta gelecek?",
        "answer": "14:30'da",
        "category": "eval_grounding",
    },
    {
        "context": "Notlar: Zeynep Demir muhasebe biriminde çalışıyor. Kemal Arı lojistik biriminde çalışıyor.",
        "rejected_context": "Notlar: Zeynep Demir lojistik biriminde çalışıyor. Kemal Arı muhasebe biriminde çalışıyor.",
        "prompt": "Zeynep Demir hangi birimde çalışıyor?",
        "answer": "muhasebe biriminde",
        "category": "eval_grounding",
    },
    {
        "context": "Notlar: Bir paket Kırılgan ve Ağır ise, Çift Kutu ile taşınır. Paket-42 bir Kırılgan. Paket-42 bir Ağır.",
        "rejected_context": "Notlar: Bir paket Kırılgan ve Ağır ise, Çift Kutu ile taşınır. Paket-42 bir Kırılgan. Paket-42 bir Ağır değil.",
        "prompt": "Paket-42 hangi yöntemle taşınır?",
        "answer": "Çift Kutu",
        "category": "eval_grounding",
    },
]


def _clean_text(text: str) -> str:
    for old, new in _TYPO_FIXES:
        text = text.replace(old, new)
    return " ".join(text.split())


def main() -> int:
    distilled_path = ROOT / "training_data" / "lora_evren_distilled_v2.jsonl"
    raw_rows = [json.loads(line) for line in distilled_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    cleaned: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for row in raw_rows:
        prompt = _clean_text(row["prompt"])
        answer = _clean_text(row["answer"])
        if prompt.casefold() in _DROP_PROMPTS:
            continue
        # Remove malformed alternatives that are answers or copies of the answer instead of question forms.
        row["prompt"] = prompt
        row["answer"] = answer
        if "context" in row:
            row["context"] = _clean_text(row["context"])
        if "rejected_context" in row:
            row["rejected_context"] = _clean_text(row["rejected_context"])
        alts = row.get("alternatives")
        if isinstance(alts, list) and prompt.endswith("?"):
            valid_alts = [
                _clean_text(alt) for alt in alts
                if isinstance(alt, str) and alt.strip().endswith("?")
                and _clean_text(alt).casefold() != prompt.casefold()
                and _clean_text(alt).casefold() != answer.casefold()
            ]
            if valid_alts:
                row["alternatives"] = valid_alts[:3]
            else:
                row.pop("alternatives", None)
        else:
            row.pop("alternatives", None)
        key = (row.get("context", "").casefold(), prompt.casefold())
        if key not in seen:
            seen.add(key)
            cleaned.append(row)

    distilled_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cleaned),
        encoding="utf-8",
    )
    eval_path = ROOT / "training_data" / "lora_eval_turkish_v1.jsonl"
    eval_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in CLEAN_EVAL_ROWS),
        encoding="utf-8",
    )
    build_reasoning_bundle()

    bundle = ROOT / "training_data" / "bundle_v2"
    bundle.mkdir(parents=True, exist_ok=True)
    for name, src in [
        ("01_boun_train.jsonl", ROOT / ".nest" / "studies" / "boun-r2.19" / "train.jsonl"),
        ("02_turkish_seed.jsonl", ROOT / "training_data" / "lora_turkish_seed_v1.jsonl"),
        ("03_evren_distilled.jsonl", distilled_path),
        ("04_reasoning_synth.jsonl", ROOT / "training_data" / "lora_reasoning_synth_v1.jsonl"),
        ("05_prompt_aligned.jsonl", ROOT / "training_data" / "lora_prompt_aligned_v1.jsonl"),
    ]:
        (bundle / name).write_bytes(src.read_bytes())

    print(json.dumps({
        "cleaned_evren_rows": len(cleaned),
        "dropped_evren_rows": len(raw_rows) - len(cleaned),
        "clean_eval_rows": len(CLEAN_EVAL_ROWS),
        "bundle_bytes": sum(p.stat().st_size for p in bundle.iterdir()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
