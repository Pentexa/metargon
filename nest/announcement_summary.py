"""Prepare a bounded announcement for learned summarization with title copying."""

from __future__ import annotations

import re
from dataclasses import dataclass


SUMMARY_CHECKPOINT_NAME = "lora-summary.pt"
TITLE_SLOT = "Etkinlik"
PROMPT_PREFIX = "Duyuruyu özetle.\nMetin: "
ASK_FOR_SOURCE = "Özetlemem için metni paylaşır mısın?"
_CANCELLED = " iptal edildi; yeni tarih yok."
_SUMMARY = re.compile(r"özet|\böz[üu]|ana (?:mesaj|fikr|hat)|önemli (?:yer|nokta)|toparla|kısalt", re.I)
_SUMMARY_GUIDANCE = re.compile(
    r"\b(?:hangi (?:adımları|aşamaları) (?:izle|takip et)|nelere dikkat et"
    r"|nasıl (?:yaz[ıi]l|yazarım|yazabilirim|yazmalıyım|hazırlan|hazırlayabilirim|hazırlamalıyım)"
    r"|özet(?:i|leme)? (?:nedir|örneği)\b)", re.I)
_OTHER_REQUEST = re.compile(r"çevir|ingilizce|almanca|fransızca|arapça|\blütfen\s+ayrıca\b", re.I)
_POSSIBLE_SOURCE = re.compile(r"[:;\r\n`\"“”«»]|(?<=\s)'(?=\S)")
_SOURCE_LABEL = re.compile(r"(?im)^\s*(?:metin|içerik|kaynak|duyuru|not)\s*:\s*")
_INLINE = re.compile(r"^([^:\r\n]{2,160}):\s*(.+)$", re.S)
_DAYS = {
    "pazartesi": "pazartesiye", "salı": "salıya", "çarşamba": "çarşambaya",
    "perşembe": "perşembeye", "cuma": "cumaya", "cumartesi": "cumartesiye", "pazar": "pazara",
}
_DAY_FOR_FORM = {form: day for day, inflected in _DAYS.items() for form in (day, inflected)}
_DAY_PATTERN = "|".join(sorted(_DAY_FOR_FORM, key=len, reverse=True))
_EARLIER_OUTCOME = re.compile(
    r"\b(?:iptal edildi|iptal oldu|yapılmayacak|ertelendi|yapılacak|gerçekleşecek)\b", re.I)
_EARLIER_DAY = re.compile(rf"\b(?:{'|'.join(_DAYS)})(?:dan|den)\s*$", re.I)
_OPENING = re.compile(
    rf"^(?P<title>[^\r\n.!?;:,…]{{2,100}}?)\s+(?:(?P<cancel>iptal edildi|iptal oldu|yapılmayacak)"
    rf"|(?P<day>{_DAY_PATTERN})(?:\s+gün(?:ü|üne))?\s+(?:ertelendi|yapılacak|gerçekleşecek))"
    r"(?=\s*(?:[.,;]|$))", re.I)
_UNKNOWN_DATE = re.compile(
    r"(?:(?:yeni(?: bir)?|daha ileri bir) (?:tarih|gün) (?:henüz |şu anda )?"
    r"(?:açıklanmadı|duyurulmadı|ilan edilmedi|verilmedi|belli değil|netleşmedi|belirlenmedi)"
    r"|(?:etkinlik için )?(?:daha ileri|yeni) bir tarih (?:verilmedi|ilan edilmedi|açıklanmadı)"
    r"|yeniden ne zaman (?:yapılacağı|düzenleneceği) belli değil"
    r"|yeni tarih hakkında bilgi verilmedi|tarih daha sonra açıklanacak)", re.I)
_UNCHANGED_DETAILS = re.compile(
    r"(?:(?:salon|yer|saat|mekân|mekan)(?: ve (?:salon|yer|saat|mekân|mekan))? "
    r"(?:değişmedi|aynı|aynı kaldı)|(?:programda )?başka değişiklik yok)", re.I)


@dataclass(frozen=True)
class Announcement:
    title: str
    prompt: str
    supported_suffix: str

    def restore_title(self, answer: str) -> str | None:
        # The prediction must agree with the source on both outcome and date.
        answer = answer.strip()
        if answer.casefold() != (TITLE_SLOT + self.supported_suffix).casefold():
            return None
        return self.title + answer[len(TITLE_SLOT):]


def source_check_prompt(text: str) -> str:
    return f"Özet için metin istenmeli mi?\nİstek: {text.strip()}"


def asks_for_summary_guidance(text: str) -> bool:
    return _SUMMARY.search(text) is not None and _SUMMARY_GUIDANCE.search(text) is not None


def possible_missing_source(text: str, history=()) -> bool:
    if (len(text) > 180 or not _SUMMARY.search(text) or _OTHER_REQUEST.search(text)
            or _POSSIBLE_SOURCE.search(text) or _SUMMARY_GUIDANCE.search(text)):
        return False
    # The request can refer to earlier material, including a short reply.
    return not any(turn.get("role") in ("user", "assistant") and turn.get("content")
                   for turn in history)


def parse_summary_request(text: str) -> Announcement | None:
    text = text.strip()
    if not text or len(text) > 520:
        return None
    label = _SOURCE_LABEL.search(text)
    if label:
        request, source = text[:label.start()].strip(), text[label.end():].strip()
    else:
        inline = _INLINE.fullmatch(text)
        if inline is None:
            return None
        request, source = inline.group(1), inline.group(2).strip()
    if not _SUMMARY.search(request) or _OTHER_REQUEST.search(request):
        return None
    return parse_announcement(source)


def parse_announcement(source: str) -> Announcement | None:
    source = source.strip()
    opening = _OPENING.match(source)
    if opening is None:
        return None
    title = opening.group("title")
    if (len(title.split()) > 10 or not title[0].isalnum()
            or _EARLIER_OUTCOME.search(title) or _EARLIER_DAY.search(title)
            or not all(c.isalnum() or c in " -'’" for c in title)):
        return None
    details = source[opening.end():].strip(" .;,\r\n\t")
    if opening.group("cancel"):
        if _UNKNOWN_DATE.fullmatch(details) is None:
            return None
        suffix = _CANCELLED
    else:
        if details and _UNCHANGED_DETAILS.fullmatch(details) is None:
            return None
        day_form = opening.group("day").replace("İ", "i").replace("I", "ı").lower()
        day = _DAY_FOR_FORM.get(day_form)
        if day is None:
            return None
        suffix = f" {day} günü yapılacak."
    mask = TITLE_SLOT + source[opening.end("title"):]
    return Announcement(title, PROMPT_PREFIX + mask, suffix)
