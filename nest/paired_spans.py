"""Learn which source clause or list item a copy request refers to."""
from bisect import bisect_right

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .direct_output import (FEATURE_COUNT, REQUEST_FEATURE_COUNT, SPAN_FEATURE_COUNT, candidates, candidate_tensors,
                            copy_request_tokens, copy_span_tokens)
from .reference_spans import _CLAUSE_BREAKS, REFERENCE_FEATURE_COUNT, STRUCTURE_FEATURE_COUNT, reference_span_features


NONE, OLD, CURRENT, FIRST, SECOND, THIRD, FOURTH, LAST = range(8)
ROLE_COUNT = 8
STATE_COUNT = 3


def clauses(text):
    ranges = []
    start = 0
    for separator in _CLAUSE_BREAKS.finditer(text):
        if text[start:separator.start()].strip():
            ranges.append((start, separator.start()))
        start = separator.end()
    if text[start:].strip():
        ranges.append((start, len(text)))
    return ranges


def _bags(groups, device):
    return pad_sequence([torch.tensor(group, dtype=torch.long) for group in groups], batch_first=True).to(device)


def ordered_candidates(references, target):
    shape = references[..., REFERENCE_FEATURE_COUNT:]
    position = 8 if target == LAST else 3 + (target - FIRST)
    return shape[..., 0].bool() & ~shape[..., 2].bool() & shape[..., position].bool()


class PairedSpanRanker(nn.Module):
    """Score clauses by learned roles and rank the complete eligible spans."""

    def __init__(self):
        super().__init__()
        self.roles = nn.EmbeddingBag(REQUEST_FEATURE_COUNT + 1, ROLE_COUNT + STATE_COUNT, mode="sum", padding_idx=0)
        self.boundaries = nn.EmbeddingBag(SPAN_FEATURE_COUNT + 1, 1, mode="sum", padding_idx=0)
        width = FEATURE_COUNT + REFERENCE_FEATURE_COUNT + STRUCTURE_FEATURE_COUNT
        self.geometry = nn.Sequential(nn.Linear(width, 48), nn.GELU(), nn.Linear(48, 1))
        nn.init.zeros_(self.roles.weight)
        nn.init.zeros_(self.boundaries.weight)

    def clause_logits(self, tokens):
        return self.roles(tokens).split((ROLE_COUNT, STATE_COUNT), dim=-1)

    def span_logits(self, boundaries, geometry):
        nearby = self.boundaries(boundaries).reshape(geometry.shape[:-1])
        return nearby + self.geometry(geometry).squeeze(-1)


def paired_span_choice(head, text, candidates, features, threshold):
    """Return the highest-confidence full span supported by the learned clause roles."""
    device = features.device
    regions = clauses(text)
    if len(regions) < 2:
        return None
    tokens = _bags([copy_request_tokens(text[start:end]) for start, end in regions], device)
    requests, evidence = head.clause_logits(tokens)
    requests = requests.softmax(dim=-1)
    confidence, role = requests.max(dim=-1)
    confidence = confidence.masked_fill(role == NONE, 0)
    request_clause = int(confidence.argmax())
    if confidence[request_clause] < threshold:
        return None
    target = int(role[request_clause])
    starts = [start for start, _ in regions]
    source = torch.tensor([bisect_right(starts, candidate.begin) - 1 for candidate in candidates], device=device)
    references = torch.tensor(reference_span_features(text, candidates, structured=True), device=device)
    eligible = source != request_clause
    if target in (OLD, CURRENT):
        values, roles = evidence.softmax(dim=-1).max(dim=-1)
        reliable = (values >= threshold) & (torch.arange(len(regions), device=device) != request_clause)
        if not ((roles == OLD) & reliable).any() or not ((roles == CURRENT) & reliable).any():
            return None
        eligible &= (roles[source] == target) & reliable[source]
    else:
        eligible &= ordered_candidates(references, target)
    if not eligible.any():
        return None
    boundary = _bags(copy_span_tokens(text, candidates), device)
    joined = torch.cat((features, references), dim=-1)
    scores = head.span_logits(boundary, joined).masked_fill(~eligible, -torch.inf)
    probability, choice = scores.softmax(dim=0).max(dim=0)
    return int(choice) if probability >= threshold else None


def paired_span_reply(head, prompt, source, token_spans, device, threshold):
    options = candidates(prompt, source, token_spans)
    if not options:
        return None
    text = prompt.encode("utf-8")[slice(*source)].decode("utf-8")
    _, features, _ = candidate_tensors(options, device)
    choice = paired_span_choice(head, text, options, features, threshold)
    return options[choice].text if choice is not None else None
