"""Recognize bounded instructions with an explicit literal or two-step task."""

from __future__ import annotations

import re


INSTRUCTION_CHECKPOINT_NAME = "lora-instructions.pt"
_LITERAL = re.compile(
    r"(?:sadece|yalnız|yalnızca) (?:şu (?:yanıtı|cevabı|ifadeyi|sözü|kelimeyi|sözcüğü)"
    r"|şunu|(?:tek|bir|tek bir) (?:kelime|sözcük)) (?:ver|yaz|söyle|tekrar et)"
    r"|tek (?:sözcükle|kelimeyle) (?:yaz|yanıtla|cevap ver)"
    r"|(?:şu ifadeyi|şu sözü) aynen (?:yaz|gönder|tekrar et)"
    r"|yanıtın tam olarak şu olsun", re.I)
_SINGLE_WORD = re.compile(r"kelime|sözcük", re.I)
_PLAN = re.compile(
    r"(?P<task>[^\r\n:?!]{3,120}?) için (?:bana )?(?:iki|2) "
    r"(?:(?:kısa |basit )?(?:adım|aşama) (?:ver|yaz|söyle|öner|sırala)"
    r"|adımlık (?:kısa |basit )?bir (?:tarif|plan) (?:ver|yaz|öner))[.!?]?", re.I)
_TWO_SENTENCES = re.compile(r"[^.!?\r\n]+\.\s+[^.!?\r\n]+\.")
_WORD = re.compile(r"[^\W\d_]+")
_PLAN_MODIFIERS = {"için", "içme", "dolu", "küçük", "büyük", "temiz", "boş"}


def literal_reply(text: str) -> str | None:
    request, colon, value = text.strip().partition(":")
    value = value.strip()
    if (not colon or not 0 < len(value) <= 160 or any(char in value for char in "\r\n<>")
            or _LITERAL.fullmatch(request.strip()) is None):
        return None
    if _SINGLE_WORD.search(request) and len(value.split()) != 1:
        return None
    return value


def plan_prompt(task: str) -> str:
    return f"İki adımda anlat.\nGörev: {task}"


def two_step_task(text: str) -> str | None:
    match = _PLAN.fullmatch(text.strip())
    return match.group("task") if match is not None else None


def valid_two_step_plan(task: str, answer: str) -> bool:
    if len(answer) > 180 or _TWO_SENTENCES.fullmatch(answer) is None:
        return False
    # Keep the plan tied to the subject named in the task.
    words = _WORD.findall(task.casefold())
    subject = next((word for word in words if len(word) >= 4 and word not in _PLAN_MODIFIERS
                    and not word.endswith(("mak", "mek"))), "")
    return bool(subject) and any(word.startswith(subject[:4]) for word in _WORD.findall(answer.casefold()))
