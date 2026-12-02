"""Learn to rank complete source spans and select operands in a user turn."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from hashlib import blake2s
import re

import torch
from torch import nn
from torch.nn import functional as F

DEFER, SPAN, ADD = range(3)
NUMBER_SCALE = 30
_WORD = re.compile(r"\d+|[^\W\d]+(?:[-'’][^\W\d]+)*")
_QUOTES = "\"'‘’“”«»`"
FEATURE_COUNT = 10
REQUEST_FEATURE_COUNT = 16384
SPAN_FEATURE_COUNT = 16384


@dataclass(frozen=True)
class Candidate:
    text: str
    begin: int
    end: int
    first_token: int
    last_token: int
    number: float
    features: tuple[float, ...]


def candidates(prompt, source, token_spans, *, max_words=5):
    """Enumerate complete nearby words within the user's text."""
    text = prompt.encode("utf-8")[slice(*source)].decode("utf-8")
    words = list(_WORD.finditer(text))
    starts, ends = zip(*token_spans)
    offsets = [source[0]]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode("utf-8")))
    result = []
    for first, word in enumerate(words):
        begin = word.start()
        for last, tail in enumerate(words[first:first + max_words], first):
            if last > first and text[words[last - 1].end():tail.start()].strip(" \t"):
                break
            end = tail.end()
            piece = text[begin:end]
            before = text[:begin].rstrip()[-1:]
            after = text[end:].lstrip()[:1]
            number = int(piece) if re.fullmatch(r"[0-9]{1,2}", piece) else -1
            scaled = number / NUMBER_SCALE if 0 <= number <= NUMBER_SCALE else -1.0
            features = (
                begin / len(text), end / len(text), (last - first + 1) / 5,
                min(len(piece), 40) / 40, float(piece[0].isupper()),
                float(bool(before) and before in _QUOTES),
                float(bool(after) and after in _QUOTES), float(before == ":"),
                float(scaled >= 0), max(0.0, scaled),
            )
            result.append(Candidate(
                piece, begin, end, bisect_right(ends, offsets[begin]),
                bisect_left(starts, offsets[end]) - 1, scaled, features,
            ))
    return result


def candidate_tensors(rows, device):
    positions = torch.tensor([(c.first_token, c.last_token) for c in rows], device=device)
    features = torch.tensor([c.features for c in rows], device=device)
    values = torch.tensor([c.number for c in rows], device=device)
    return positions, features, values


def copy_request_tokens(text):
    """Encode a request with stable word and character features for learned intent scoring."""
    words = _WORD.findall(text.casefold().replace("i\u0307", "i"))
    units = {f"word:{word}" for word in words}
    for word in words:
        bounded = f"^{word}$"
        for size in (3, 4):
            units.update(bounded[i:i + size] for i in range(len(bounded) - size + 1))
    return sorted({1 + int.from_bytes(blake2s(unit.encode("utf-8"), digest_size=4).digest(), "little")
                   % REQUEST_FEATURE_COUNT for unit in units})


def copy_span_tokens(text, rows):
    """Describe each candidate's boundaries with features shared across payloads."""
    dictionaries = {"left": {}, "right": {}}

    def boundary(side, index):
        cache = dictionaries[side]
        if index not in cache:
            left = side == "left"
            piece = text[max(0, index - 18):index] if left else text[index:index + 18]
            piece = " ".join(piece.casefold().split())
            piece = piece[::-1] if left else piece
            units = {f"{side}:{piece[:size]}" for size in (1, 2, 3, 4, 5, 7, 10, 14) if len(piece) >= size}
            units.update(f"{side}/gram:{piece[i:i + 4]}" for i in range(max(0, min(9, len(piece) - 3))))
            if not piece:
                units.add(f"{side}:empty")
            cache[index] = [1 + int.from_bytes(blake2s(unit.encode("utf-8"), digest_size=4).digest(), "little")
                            % SPAN_FEATURE_COUNT for unit in sorted(units)]
        return cache[index]

    return [boundary("left", row.begin) + boundary("right", row.end) for row in rows]


class JointCopyOutput(nn.Module):
    """Score each exact answer against the option to leave the turn to another output."""

    def __init__(self, width, *, lexical=False, local_rank=False, reference_rank=False, reference_conditional=False,
                 reference_structure=False, paired_rank=False):
        super().__init__()
        self.lexical = lexical
        if lexical:
            self.abstain = nn.EmbeddingBag(REQUEST_FEATURE_COUNT + 1, 1, mode="sum", padding_idx=0)
            nn.init.zeros_(self.abstain.weight)
        else:
            self.span = nn.Sequential(nn.Linear(width, 48), nn.GELU(), nn.Linear(48, 1))
            self.abstain = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU(), nn.Linear(48, 1))
        self.span_context = None
        if local_rank:
            self.span_context = nn.EmbeddingBag(SPAN_FEATURE_COUNT + 1, 1, mode="sum", padding_idx=0)
            self.span_shape = nn.Linear(FEATURE_COUNT, 1, bias=False)
            nn.init.zeros_(self.span_context.weight)
            nn.init.zeros_(self.span_shape.weight)
        self.reference_rank = None
        self.reference_conditional = reference_conditional
        if reference_rank:
            from .reference_spans import ReferenceSpanRanker

            self.reference_rank = ReferenceSpanRanker(FEATURE_COUNT, REQUEST_FEATURE_COUNT + 1,
                                                      SPAN_FEATURE_COUNT + 1, structured=reference_structure)
        self.paired_rank = None
        if paired_rank:
            from .paired_spans import PairedSpanRanker

            self.paired_rank = PairedSpanRanker()

    def local_scores(self, span_tokens, features):
        return self.span_context(span_tokens).reshape(features.shape[:-1]) + self.span_shape(features).squeeze(-1)

    def forward(self, ranked, query, span_prior, valid, request_tokens=None, span_tokens=None, features=None,
                references=None, reference_confidence=0.55, copy_confidence=0.85):
        scores = span_prior.masked_fill(~valid, -1e4).log_softmax(dim=1)
        if self.lexical:
            abstain = self.abstain(request_tokens)
            if self.reference_rank is not None:
                residual = self.reference_rank(request_tokens, span_tokens, features, references)
                new_scores = (0.65 * scores + residual).masked_fill(~valid, -1e4).log_softmax(dim=1)
                proposed = torch.cat((new_scores, abstain), dim=1)
                probability, best = proposed.softmax(dim=1).max(dim=1, keepdim=True)
                if self.reference_conditional:
                    span_confidence = new_scores.amax(dim=1, keepdim=True).exp()
                    confident = (span_confidence >= reference_confidence) & (probability >= copy_confidence)
                else:
                    confident = probability >= reference_confidence
                use_new = (best < scores.size(1)) & confident
                scores = torch.where(use_new, new_scores, scores)
            if self.span_context is not None:
                scores = (0.40 * scores + self.local_scores(span_tokens, features)).masked_fill(~valid, -1e4)
                scores = scores.log_softmax(dim=1)
            return torch.cat((scores, abstain), dim=1)
        scores = (scores + self.span(ranked).squeeze(-1)).masked_fill(~valid, -1e4)
        return torch.cat((scores, self.abstain(query)), dim=1)


class DirectOutput(nn.Module):
    """Read whole source spans and numeric operands from shared Transformer states."""

    def __init__(self, width, *, contextual=False, joint_copy=False, copy_lexical=False, local_rank=False,
                 reference_rank=False, reference_conditional=False, reference_structure=False, paired_rank=False):
        super().__init__()
        self.context = nn.Conv1d(width, width, kernel_size=5, padding=2)
        if contextual:
            self.context_input = nn.Linear(width, 32)
            self.turn_attention = nn.TransformerEncoderLayer(
                d_model=32, nhead=4, dim_feedforward=64, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.context_output = nn.Linear(32, width)
        else:
            self.turn_attention = None
        self.query = nn.Sequential(nn.Linear(width * 3, width), nn.GELU())
        self.mode = nn.Linear(width, 3)
        self.candidate = nn.Linear(width * 3 + FEATURE_COUNT, width)
        self.span_score = nn.Linear(width, 1)
        self.operand_scores = nn.Linear(width, 2)
        self.addition = nn.Linear(2, 1)
        self.joint_copy = (JointCopyOutput(width, lexical=copy_lexical, local_rank=local_rank,
                                          reference_rank=reference_rank, reference_conditional=reference_conditional,
                                          reference_structure=reference_structure, paired_rank=paired_rank)
                           if joint_copy else None)

    def _features(self, states, source_mask, lengths, positions, features):
        states = F.gelu(self.context(states.transpose(1, 2)).transpose(1, 2))
        if self.turn_attention is not None:
            padding = torch.arange(states.size(1), device=states.device)[None, :] >= lengths[:, None]
            turn = self.turn_attention(self.context_input(states), src_key_padding_mask=padding)
            states = states + self.context_output(turn)
        batch = torch.arange(states.size(0), device=states.device)
        masked = states.masked_fill(~source_mask.unsqueeze(-1), 0)
        mean = masked.sum(dim=1) / source_mask.sum(dim=1, keepdim=True).clamp_min(1)
        peak = states.masked_fill(~source_mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        query = self.query(torch.cat((states[batch, lengths - 1], mean, peak), dim=-1))
        first, last = positions.unbind(-1)
        start = states[batch[:, None], first]
        end = states[batch[:, None], last]
        prefix = F.pad(states.cumsum(dim=1), (0, 0, 1, 0))
        middle = (prefix[batch[:, None], last + 1] - prefix[batch[:, None], first])
        middle = middle / (last - first + 1).unsqueeze(-1)
        ranked = torch.tanh(self.candidate(torch.cat((start, end, middle, features), dim=-1))
                            + query.unsqueeze(1))
        return ranked, query

    def forward(self, states, source_mask, lengths, positions, features, values, valid, *,
                with_joint_copy=False, request_tokens=None, span_tokens=None, references=None,
                reference_confidence=0.55, copy_confidence=0.85):
        ranked, query = self._features(states, source_mask, lengths, positions, features)
        spans = self.span_score(ranked).squeeze(-1).masked_fill(~valid, -1e4)
        operands = self.operand_scores(ranked).masked_fill(~(valid & (values >= 0)).unsqueeze(-1), -1e4)
        scores = self.mode(query), spans, operands
        if with_joint_copy:
            return (*scores, self.joint_copy(ranked, query, spans, valid, request_tokens, span_tokens,
                                            features, references, reference_confidence, copy_confidence))
        return scores


def direct_reply(head, states, source_mask, length, prompt, source, token_spans, confidence, *,
                 copy_confidence=0.85, reference_confidence=0.55, pair_confidence=0.75, pair_prechecked=False):
    rows = candidates(prompt, source, token_spans)
    if not rows:
        return None
    positions, features, values = candidate_tensors(rows, states.device)
    valid = torch.ones_like(values, dtype=torch.bool)
    arguments = (states, source_mask, length, positions[None], features[None], values[None], valid[None])
    if head.joint_copy is None:
        mode, spans, operands = head(*arguments)
        copy = None
    elif head.joint_copy.lexical:
        text = prompt.encode("utf-8")[slice(*source)].decode("utf-8")
        request = torch.tensor([copy_request_tokens(text)], device=states.device, dtype=torch.long)
        span_tokens = None
        references = None
        if head.joint_copy.span_context is not None or head.joint_copy.reference_rank is not None:
            context = [torch.tensor(tokens, dtype=torch.long) for tokens in copy_span_tokens(text, rows)]
            span_tokens = nn.utils.rnn.pad_sequence(context, batch_first=True).to(states.device)
        if head.joint_copy.reference_rank is not None:
            from .reference_spans import reference_span_features

            structured = head.joint_copy.reference_rank.structure is not None
            references = torch.tensor([reference_span_features(text, rows, structured=structured)], device=states.device)
        mode, spans, operands, copy = head(*arguments, with_joint_copy=True, request_tokens=request,
                                           span_tokens=span_tokens, references=references,
                                           reference_confidence=reference_confidence, copy_confidence=copy_confidence)
    else:
        mode, spans, operands, copy = head(*arguments, with_joint_copy=True)
    certainty, kind = mode[0].softmax(0).max(0)
    kind = int(kind)
    if certainty >= confidence and kind == ADD:
        if int((values >= 0).sum()) < 2:
            return None
        probabilities, selections = operands[0].softmax(0).max(0)
        if probabilities.min() < 0.60 or selections[0] == selections[1]:
            return None
        answer = round(float(head.addition(values[selections])[0]) * NUMBER_SCALE)
        return str(answer) if 0 <= answer <= 2 * NUMBER_SCALE else None
    if copy is not None:
        distribution = copy[0].softmax(0)
        if (not pair_prechecked and head.joint_copy.paired_rank is not None
                and 1 - distribution[-1] >= max(0.5, copy_confidence)):
            from .paired_spans import paired_span_choice

            paired = paired_span_choice(head.joint_copy.paired_rank, text, rows, features, pair_confidence)
            if paired is not None:
                return rows[paired].text
        probability, best = distribution.max(0)
        if int(best) < len(rows) and probability >= copy_confidence:
            return rows[int(best)].text
    if certainty < confidence or kind != SPAN:
        return None
    probability, best = spans[0].softmax(0).max(0)
    return rows[int(best)].text if probability >= 0.30 else None
