"""Source-span and short answer outputs of the local Transformer."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


GENERATE, COPY, SUMMARY, NUMBER = range(4)
SUMMARY_ENDINGS = (
    " iptal edildi; yeni tarih yok.",
    " pazartesi günü yapılacak.",
    " salı günü yapılacak.",
    " çarşamba günü yapılacak.",
    " perşembe günü yapılacak.",
    " cuma günü yapılacak.",
    " cumartesi günü yapılacak.",
    " pazar günü yapılacak.",
)
NUMBER_COUNT = 31
_PREFIX = "user: "
_SUFFIX = "\nassistant:"


class GroundedOutput(nn.Module):
    """Select a response format and its values from shared contextual states."""

    def __init__(self, width: int, *, announcement=False):
        super().__init__()
        self.nearby = nn.Conv1d(width, width, kernel_size=5, padding=2)
        self.pool_score = nn.Linear(width, 1)
        self.query = nn.Sequential(nn.Linear(width * 3, width), nn.GELU())
        self.format = nn.Linear(width, 4)
        self.span_query = nn.Linear(width, width * 2)
        self.span_keys = nn.Linear(width, width * 2)
        self.outcome = nn.Linear(width, len(SUMMARY_ENDINGS))
        self.number = nn.Linear(width, NUMBER_COUNT)
        self.announcement = None
        if announcement:
            from .announcement_output import AnnouncementOutput

            self.announcement = AnnouncementOutput(len(SUMMARY_ENDINGS))

    def forward(self, states, source_mask, lengths):
        features = F.gelu(self.nearby(states.transpose(1, 2)).transpose(1, 2))
        weights = self.pool_score(features).squeeze(-1).masked_fill(~source_mask, -torch.inf)
        pooled = (features * weights.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        peaks = features.masked_fill(~source_mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        last = states[torch.arange(states.size(0), device=states.device), lengths - 1]
        query = self.query(torch.cat((last, pooled, peaks), dim=-1))
        span_keys = self.span_keys(features).unflatten(-1, (2, -1))
        span_query = self.span_query(query).unflatten(-1, (2, -1)).unsqueeze(1)
        span = (span_keys * span_query).sum(dim=-1) / features.size(-1) ** 0.5
        span = span.masked_fill(~source_mask.unsqueeze(-1), -torch.inf)
        return self.format(query), span, self.outcome(query), self.number(query)


def source_bounds(prompt: str) -> tuple[int, int] | None:
    """Byte range of a standalone user message in the dialogue format."""
    if not prompt.startswith(_PREFIX) or not prompt.endswith(_SUFFIX):
        return None
    content = prompt[len(_PREFIX):-len(_SUFFIX)]
    if not content.strip() or "\nassistant:" in content or "\nuser:" in content:
        return None
    return len(_PREFIX), len(_PREFIX) + len(content.encode("utf-8"))


def token_bounds(tokenizer, ids: list[int]) -> list[tuple[int, int]]:
    table = getattr(tokenizer, "token_bytes", None)
    spans = []
    position = 0
    for token in ids:
        length = len(table[token]) if table is not None else int(token < 256)
        spans.append((position, position + length))
        position += length
    return spans


def overlapping_tokens(spans: list[tuple[int, int]], source: tuple[int, int]) -> list[bool]:
    start, end = source
    return [left < end and right > start and left < right for left, right in spans]


def grounded_reply(head, states, tokenizer, ids, prompt, source, confidence, *,
                   direct_head=None, direct_confidence=0.9, copy_confidence=0.85,
                   reference_confidence=0.55, pair_confidence=0.75, pair_priority=False,
                   announcement_confidence=0.75, announcement_source_boundary=False) -> str | None:
    spans = token_bounds(tokenizer, ids)
    mask = torch.tensor([overlapping_tokens(spans, source)], device=states.device)
    if not mask.any():
        return None
    length = torch.tensor([states.size(1)], device=states.device)
    if head.announcement is not None:
        from .announcement_output import announcement_reply

        result = announcement_reply(head.announcement, prompt, source, spans, SUMMARY_ENDINGS,
                                    announcement_confidence, states.device,
                                    require_source_boundary=announcement_source_boundary)
        if result is not None:
            return result
    if pair_priority:
        from .paired_spans import paired_span_reply

        paired = paired_span_reply(direct_head.joint_copy.paired_rank, prompt, source, spans,
                                   states.device, pair_confidence)
        if paired is not None:
            return paired
    formats, span, outcomes, numbers = head(states, mask, length)
    probability, kind = formats[0].softmax(dim=0).max(dim=0)
    kind = int(kind)
    if direct_head is not None and (kind != SUMMARY or probability < confidence):
        from .direct_output import direct_reply

        direct = direct_reply(direct_head, states, mask, length, prompt, source, spans, direct_confidence,
                              copy_confidence=copy_confidence, reference_confidence=reference_confidence,
                              pair_confidence=pair_confidence, pair_prechecked=pair_priority)
        if direct is not None:
            return direct
    if kind == GENERATE or probability < confidence:
        return None
    if kind == NUMBER:
        probability, number = numbers[0].softmax(dim=0).max(dim=0)
        return str(int(number)) if probability >= 0.65 else None

    starts, ends = span[0].log_softmax(dim=0).unbind(dim=-1)
    positions = torch.arange(len(ids), device=states.device)
    distance = positions[None, :] - positions[:, None]
    joint = (starts[:, None] + ends[None, :]).masked_fill(
        (distance < 0) | (distance >= 24), -torch.inf)
    best = int(joint.argmax())
    first, last = divmod(best, len(ids))
    if starts[first].exp() < 0.25 or ends[last].exp() < 0.25:
        return None
    left = max(source[0], spans[first][0])
    right = min(source[1], spans[last][1])
    try:
        answer = prompt.encode("utf-8")[left:right].decode("utf-8")
    except UnicodeDecodeError:
        return None
    answer = answer.strip(" \r\n\t\"“”«»'‘’`.,:;!?")
    if not answer or "\n" in answer:
        return None
    if kind == SUMMARY:
        probability, outcome = outcomes[0].softmax(dim=0).max(dim=0)
        if probability < 0.55:
            return None
        answer += SUMMARY_ENDINGS[int(outcome)]
    return answer
