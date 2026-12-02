"""A learned readout for an outcome and a verbatim title in an announcement."""
from bisect import bisect_right
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .direct_output import (FEATURE_COUNT, REQUEST_FEATURE_COUNT, SPAN_FEATURE_COUNT, candidates,
                            candidate_tensors, copy_request_tokens, copy_span_tokens)


_BREAKS = re.compile(r"[\n:;?.!]+")
EXTRA_TITLE_FEATURES = 5


def title_features(text, options, device):
    """Describe positions relative to ordinary punctuation, without identifying a title."""
    edges = [0, *(match.end() for match in _BREAKS.finditer(text))]
    relative = []
    for option in options:
        segment = bisect_right(edges, option.begin) - 1
        start = text[edges[segment]:option.begin].strip()
        end = text[option.end:].lstrip()[:1]
        relative.append((
            float(not start), min(len(start.split()), 8) / 8, min(len(start), 75) / 75,
            segment / max(1, len(edges) - 1), float(bool(end) and end in ".,?;!"),
        ))
    _, shape, _ = candidate_tensors(options, device)
    return torch.cat((shape, torch.tensor(relative, dtype=shape.dtype, device=device)), dim=-1)


class AnnouncementOutput(nn.Module):
    """Predict an announcement outcome and its complete title from the raw request."""

    def __init__(self, outcomes):
        super().__init__()
        self.outcome = nn.EmbeddingBag(REQUEST_FEATURE_COUNT + 1, outcomes + 1, mode="sum", padding_idx=0)
        self.boundaries = nn.EmbeddingBag(SPAN_FEATURE_COUNT + 1, 1, mode="sum", padding_idx=0)
        self.title = nn.Sequential(nn.Linear(FEATURE_COUNT + EXTRA_TITLE_FEATURES, 48),
                                   nn.GELU(), nn.Linear(48, 1))
        nn.init.zeros_(self.outcome.weight)
        nn.init.zeros_(self.boundaries.weight)

    def title_logits(self, boundaries, features):
        boundary = self.boundaries(boundaries).reshape(features.shape[:-1])
        return boundary + self.title(features).squeeze(-1)


def announcement_reply(head, prompt, source, token_spans, endings, threshold, device, *, require_source_boundary=False):
    text = prompt.encode("utf-8")[slice(*source)].decode("utf-8")
    source_start = 0
    if require_source_boundary:
        boundary = next((match.end() for match in _BREAKS.finditer(text)
                         if text[:match.start()].strip() and text[match.end():].strip()), None)
        if boundary is None:
            return None
        source_start = boundary
    words = copy_request_tokens(text)
    if not words:
        return None
    tokens = torch.tensor([words], dtype=torch.long, device=device)
    confidence, outcome = head.outcome(tokens)[0].softmax(0).max(0)
    outcome = int(outcome)
    if outcome == 0 or confidence < threshold:
        return None
    options = [option for option in candidates(prompt, source, token_spans, max_words=10)
               if option.begin >= source_start]
    if not options:
        return None
    tokens = pad_sequence([torch.tensor(row, dtype=torch.long) for row in copy_span_tokens(text, options)],
                          batch_first=True).to(device)
    scores = head.title_logits(tokens, title_features(text, options, device))
    probability, choice = scores.softmax(0).max(0)
    if probability < threshold:
        return None
    return options[int(choice)].text + endings[outcome - 1]
