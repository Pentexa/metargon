"""Features and scoring for linking an answer span to references elsewhere in a turn."""
from bisect import bisect_left, bisect_right
import re

import torch
from torch import nn


_WORDS = re.compile(r"\d+|[^\W\d]+(?:[-'’][^\W\d]+)*")
_CLAUSE_BREAKS = re.compile(r"[.;!?\n]+")
_LIST_BREAKS = re.compile(r"[,/|]+|\b(?:ve|ile|veya|yahut)\b", re.IGNORECASE)
REFERENCE_FEATURE_COUNT = 23
STRUCTURE_FEATURE_COUNT = 23


def _shared_prefix(left, right):
    shortest = min(len(left), len(right))
    if shortest < 2:
        return 0.0
    length = 0
    for a, b in zip(left, right):
        if a != b:
            break
        length += 1
    if length >= 3 or length == shortest:
        return length / max(len(left), len(right))
    return 0.0


def _structure_features(text, words, clauses, normalized, candidates):
    starts = [word.start() for word in words]
    ends = [word.end() for word in words]
    first_clause, last_clause = clauses[0], clauses[-1]
    edge_words = {clause: [word for word, group in zip(normalized, clauses) if group == clause]
                  for clause in {first_clause, last_clause}}
    separators = [(match.start(), match.end()) for match in _LIST_BREAKS.finditer(text)]
    groups = {}
    for clause in set(clauses):
        indices = [index for index, group in enumerate(clauses) if group == clause]
        first, last = indices[0], indices[-1]
        splits = [(bisect_left(starts, left), bisect_left(starts, right))
                  for left, right in separators if starts[first] < left < ends[last]]
        groups[clause] = (first, last, splits)

    result = []
    for candidate in candidates:
        first = bisect_left(starts, candidate.begin)
        last = bisect_left(ends, candidate.end)
        clause = clauses[first]
        left, right, splits = groups[clause]
        preceding = [(start, end) for start, end in splits if end <= first]
        following = [(start, end) for start, end in splits if start > last]
        item_start = preceding[-1][1] if preceding else left
        item_end = following[0][0] - 1 if following else right
        item = len(preceding)
        starts_item, ends_item = first == item_start, last == item_end
        crosses = len(preceding) + len(following) < len(splits)
        lead = normalized[max(left, first - 5):first]

        def edge_matches(edge):
            if edge == clause:
                return (0.0, 0.0, 0.0)
            other = edge_words[edge]
            near = tuple(max((_shared_prefix(word, remote) for remote in other), default=0.0) for word in lead)
            return (max(near, default=0.0), max(near[:-1], default=0.0), sum(near) / 5)

        result.append((
            float(bool(splits)), min(len(splits), 4) / 4, float(crosses),
            *(float(bool(splits) and item == index) for index in range(4)),
            item / max(1, len(splits)), float(bool(splits) and item == len(splits)),
            float(starts_item), float(ends_item), float(starts_item and ends_item and not crosses),
            min(max(0, first - item_start), 6) / 6, min(max(0, item_end - last), 6) / 6,
            min(max(0, item_end - item_start + 1), 10) / 10,
            (last - first + 1) / max(1, item_end - item_start + 1),
            *edge_matches(first_clause), *edge_matches(last_clause),
            float(len(lead) > 2),
        ))
    return result


def reference_span_features(text, candidates, *, structured=False):
    words = list(_WORDS.finditer(text))
    starts = [word.start() for word in words]
    ends = [word.end() for word in words]
    boundaries = [match.end() for match in _CLAUSE_BREAKS.finditer(text)]
    clauses = [bisect_right(boundaries, start) for start in starts]
    normalized = [word.group().casefold().replace("i\u0307", "i") for word in words]
    metadata = []
    for index, (word, clause) in enumerate(zip(normalized, clauses)):
        outside = [other for other, group in zip(normalized, clauses) if group != clause]
        similarity = max((_shared_prefix(word, other) for other in outside), default=0.0)
        metadata.append((similarity, float(word in outside), float(index == 0 or clauses[index - 1] != clause)))

    numbers = [item.number for item in candidates if item.number >= 0]
    high, low = (max(numbers), min(numbers)) if numbers else (-1.0, -1.0)
    count_clauses = max(clauses, default=0) + 1
    features = []
    for candidate in candidates:
        first = bisect_left(starts, candidate.begin)
        last = bisect_left(ends, candidate.end)
        clause = clauses[first]
        prev = first - 1
        next_word = last + 1
        prior = metadata[prev] if prev >= 0 and clauses[prev] == clause else (0.0, 0.0, 0.0)
        prior2 = metadata[prev - 1] if prev > 0 and clauses[prev - 1] == clause else (0.0, 0.0, 0.0)
        following = metadata[next_word] if next_word < len(words) and clauses[next_word] == clause else (0.0, 0.0, 0.0)
        inside_first, inside_last = metadata[first], metadata[last]
        before = text[:candidate.begin].rstrip()[-1:]
        after = text[candidate.end:].lstrip()[:1]
        at_start = inside_first[2]
        at_end = next_word == len(words) or clauses[next_word] != clause
        numeric = candidate.number >= 0
        features.append((
            prior[0], prior[1], prior2[0], following[0], following[1],
            inside_first[0], inside_first[1], inside_last[0], inside_last[1],
            at_start, float(at_end), float(bool(prior[0]) and bool(inside_first[0])),
            float(candidate.text[0].isupper() and not at_start),
            float(sum(char.isupper() for char in candidate.text) > 1),
            clause / max(1, count_clauses - 1), min(count_clauses, 5) / 5,
            float(before in {":", "=", "-", "–", "—"}), float(after in {".", ";", "!", "?"}),
            float(after == ","), float(numeric and candidate.number == low),
            float(numeric and candidate.number == high), min(len(numbers), 5) / 5,
            min(last - first + 1, 5) / 5,
        ))
    if structured and candidates:
        structure = _structure_features(text, words, clauses, normalized, candidates)
        return [basic + extra for basic, extra in zip(features, structure)]
    return features


class ReferenceSpanRanker(nn.Module):
    """Score a candidate using the request, its local context and cross-clause references."""

    def __init__(self, shape_width, request_vocab, boundary_vocab, *, structured=False):
        super().__init__()
        self.request = nn.EmbeddingBag(request_vocab, 16, mode="mean", padding_idx=0)
        self.boundary = nn.EmbeddingBag(boundary_vocab, 12, mode="mean", padding_idx=0)
        self.score = nn.Sequential(nn.Linear(shape_width + REFERENCE_FEATURE_COUNT + 28, 64),
                                   nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.structure = None
        if structured:
            self.structure = nn.Sequential(nn.Linear(shape_width + STRUCTURE_FEATURE_COUNT + 28, 64),
                                           nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.structure[-1].weight)
            nn.init.zeros_(self.structure[-1].bias)

    def forward(self, request, boundaries, features, references):
        query = self.request(request).unsqueeze(1).expand(-1, features.size(1), -1)
        nearby = self.boundary(boundaries).reshape(*features.shape[:2], -1)
        basic = references[..., :REFERENCE_FEATURE_COUNT]
        scores = self.score(torch.cat((features, basic, query, nearby), dim=-1))
        if self.structure is not None:
            structure = references[..., REFERENCE_FEATURE_COUNT:]
            scores = scores + self.structure(torch.cat((features, structure, query, nearby), dim=-1))
        return scores.squeeze(-1)
