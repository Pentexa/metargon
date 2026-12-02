"""A small, trainable language model that runs entirely on the local machine.

This is an intentionally small GPT-style byte-backed model, not a pretrained
model.
It starts with random weights and only learns language from a corpus supplied
to the local training command. There are no API calls or downloaded weights.
"""
from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Sequence
from functools import lru_cache
import heapq
import math
import uuid
from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
from typing import Any

from .brain_learning import BrainLessons
from .learning_cache import register_learning_cache_clearer
from .persistence import durable_replace

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - depends on optional install
    raise RuntimeError(
        "Local brain needs PyTorch. Install it with: "
        "python -m pip install -r nest/requirements-local-brain.txt"
    ) from exc


BYTE_COUNT = 256
BOS_ID = BYTE_COUNT
EOS_ID = BYTE_COUNT + 1
BASE_VOCAB_SIZE = BYTE_COUNT + 2
VOCAB_SIZE = BASE_VOCAB_SIZE
CHECKPOINT_VERSION = 3
MAX_BPE_TOKEN_BYTES = 64
SOURCE_ALIGNMENT_FEATURES = 4
PREFERENCE_MARGIN = 0.2
PREFERENCE_LOSS_WEIGHT = 0.25
CORPUS_REPLAY_MAX_WINDOWS = 192
CORPUS_REPLAY_MAX_TOKENS = 65
CORPUS_REPLAY_ROWS_PER_STEP = 2
CORPUS_REPLAY_LOSS_WEIGHT = 0.5
CORPUS_REPLAY_LEARNING_RATE = 0.0005


def format_answer_prompt(question: str, grounding: str = "", *, history=()) -> str:
    if not grounding:
        scoped = BrainLessons.split_contextual_prompt(question)
        if scoped is not None:
            grounding, question = scoped
    prefix = f"context: {grounding}\n" if grounding else ""
    turns = "".join(f"{role}: {content}\n" for role, content in history)
    return f"{prefix}{turns}user: {question}\nassistant:"


def read_example_history(example: dict) -> tuple[tuple[str, str], ...] | None:
    turns = example.get("history", ())
    if not isinstance(turns, (list, tuple)) or len(turns) % 2:
        return None
    result = []
    for index, turn in enumerate(turns[-4:]):
        if not isinstance(turn, (tuple, list)) or len(turn) != 2:
            return None
        role, content = turn
        if role != ("assistant" if index % 2 else "user") or not isinstance(content, str):
            return None
        content = content.strip()
        if not content or len(content) > 600:
            return None
        result.append((role, content))
    return tuple(result)


def read_example_context(example: dict, field: str = "context") -> str | None:
    """Read optional source text, returning None for an invalid context field."""
    value = example.get(field, "")
    if isinstance(value, str):
        value = value.strip()
        if len(value) <= BrainLessons.MAX_FIELD_CHARS:
            return value
    return None


def read_rejected_context(example: dict, grounding: str) -> str:
    """A contrastive passage must be paired with a distinct supporting passage."""
    rejected = read_example_context(example, "rejected_context")
    return rejected if grounding and rejected and rejected != grounding else ""


def _clip_prompt_tokens(prompt: Sequence[int], limit: int) -> list[int]:
    if len(prompt) <= limit:
        return list(prompt)
    return [BOS_ID, *prompt[len(prompt) - limit + 1:]]


def _answer_window_prompt(prompt: Sequence[int], context: int, target_length: int,
                          continuation: bool) -> tuple[list[int], int]:
    room = context + 1 - target_length
    prompt_limit = min(room, max(2, context // 4)) if continuation else room
    clipped = _clip_prompt_tokens(prompt, prompt_limit)
    return clipped, room - len(clipped)


def configure_cpu_threads(value: str | None = None) -> int | None:
    """Apply the optional local-brain CPU thread limit before tensor work."""
    configured = (os.environ.get("METARGON_LOCAL_BRAIN_THREADS")
                  if value is None else value)
    if configured is None:
        return None
    try:
        thread_count = int(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "METARGON_LOCAL_BRAIN_THREADS must be a positive integer") from exc
    if thread_count <= 0:
        raise ValueError(
            "METARGON_LOCAL_BRAIN_THREADS must be a positive integer")
    torch.set_num_threads(thread_count)
    return thread_count


@dataclass(frozen=True)
class BrainConfig:
    """Shape and recurrent depth of the local decoder-only Transformer."""

    width: int = 128
    layers: int = 4
    heads: int = 4
    context: int = 256
    dropout: float = 0.0
    vocab_size: int = BASE_VOCAB_SIZE
    span_width: int = 0
    recurrent_steps: int = 1
    task_action_count: int = 0
    grounded_output: bool = False
    grounded_confidence: float = 0.9
    announcement_output: bool = False
    announcement_confidence: float = 0.75
    announcement_source_boundary: bool = False
    direct_output: bool = False
    direct_confidence: float = 0.9
    direct_contextual: bool = False
    direct_joint_copy: bool = False
    direct_copy_lexical: bool = False
    direct_copy_local_rank: bool = False
    direct_reference_rank: bool = False
    direct_reference_conditional: bool = False
    direct_reference_structure: bool = False
    direct_paired_rank: bool = False
    direct_pair_priority: bool = False
    direct_pair_confidence: float = 0.75
    direct_reference_confidence: float = 0.55
    direct_copy_confidence: float = 0.85
    dialogue_layers: int = 0

    def __post_init__(self):
        if self.width <= 0 or self.layers <= 0 or self.heads <= 0:
            raise ValueError("width, layers, and heads must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.context < 8:
            raise ValueError("context must be at least 8 tokens")
        if self.vocab_size < BASE_VOCAB_SIZE:
            raise ValueError("vocab_size must include bytes and special tokens")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 <= self.span_width <= self.width:
            raise ValueError("span_width must be between zero and the model width")
        if self.recurrent_steps <= 0:
            raise ValueError("recurrent_steps must be positive")
        if self.dialogue_layers < 0:
            raise ValueError("dialogue_layers must be nonnegative")
        if self.task_action_count < 0:
            raise ValueError("task_action_count must be nonnegative")
        if not 0 < self.grounded_confidence <= 1:
            raise ValueError("grounded_confidence must be in (0, 1]")
        if self.announcement_output and not self.grounded_output:
            raise ValueError("announcement_output requires grounded_output")
        if self.announcement_source_boundary and not self.announcement_output:
            raise ValueError("announcement_source_boundary requires announcement_output")
        if not 0 < self.announcement_confidence <= 1:
            raise ValueError("announcement_confidence must be in (0, 1]")
        if self.direct_output and not self.grounded_output:
            raise ValueError("direct_output requires grounded_output")
        if self.direct_contextual and not self.direct_output:
            raise ValueError("direct_contextual requires direct_output")
        if self.direct_joint_copy and not self.direct_output:
            raise ValueError("direct_joint_copy requires direct_output")
        if self.direct_copy_lexical and not self.direct_joint_copy:
            raise ValueError("direct_copy_lexical requires direct_joint_copy")
        if self.direct_copy_local_rank and not self.direct_copy_lexical:
            raise ValueError("direct_copy_local_rank requires direct_copy_lexical")
        if self.direct_reference_rank and (not self.direct_copy_lexical or self.direct_copy_local_rank):
            raise ValueError("direct_reference_rank requires lexical copy without direct_copy_local_rank")
        if self.direct_reference_conditional and not self.direct_reference_rank:
            raise ValueError("direct_reference_conditional requires direct_reference_rank")
        if self.direct_reference_structure and not self.direct_reference_rank:
            raise ValueError("direct_reference_structure requires direct_reference_rank")
        if self.direct_paired_rank and not self.direct_copy_lexical:
            raise ValueError("direct_paired_rank requires direct_copy_lexical")
        if self.direct_pair_priority and not self.direct_paired_rank:
            raise ValueError("direct_pair_priority requires direct_paired_rank")
        if not 0 < self.direct_pair_confidence <= 1:
            raise ValueError("direct_pair_confidence must be in (0, 1]")
        if not 0 < self.direct_reference_confidence <= 1:
            raise ValueError("direct_reference_confidence must be in (0, 1]")
        if not 0 < self.direct_confidence <= 1:
            raise ValueError("direct_confidence must be in (0, 1]")
        if not 0 < self.direct_copy_confidence <= 1:
            raise ValueError("direct_copy_confidence must be in (0, 1]")


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer; Turkish and code need no fixed vocabulary."""

    vocab_size = BASE_VOCAB_SIZE

    @staticmethod
    def encode(text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    @staticmethod
    def decode(ids: list[int]) -> str:
        raw = bytes(token for token in ids if 0 <= token < BYTE_COUNT)
        return raw.decode("utf-8", errors="replace")

    @staticmethod
    def to_state_dict() -> dict:
        return {"kind": "byte", "merges": []}


class BPEByteTokenizer:
    """Small learned byte-pair vocabulary with lossless byte fallback."""

    def __init__(self, merges=()):
        self.merges = []
        self.token_bytes = [bytes((i,)) for i in range(BYTE_COUNT)] + [b"", b""]
        seen_pairs = set()
        for pair in merges:
            left, right = int(pair[0]), int(pair[1])
            if (left < 0 or right < 0 or left >= len(self.token_bytes)
                    or right >= len(self.token_bytes)):
                raise ValueError("BPE merge references a token that does not exist yet")
            if (not self.token_bytes[left] or not self.token_bytes[right]
                    or len(self.token_bytes[left]) + len(self.token_bytes[right])
                    > MAX_BPE_TOKEN_BYTES):
                raise ValueError("BPE merge is empty or exceeds the token byte limit")
            if (left, right) in seen_pairs:
                raise ValueError("BPE tokenizer contains a duplicate merge")
            seen_pairs.add((left, right))
            self.merges.append((left, right))
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])
        self.vocab_size = len(self.token_bytes)
        self._merge_ranks = {
            pair: rank for rank, pair in enumerate(self.merges)}

    @classmethod
    def train(cls, texts, vocab_size: int = 512,
              max_training_bytes: int = 100_000):
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}")
        remaining = max(0, int(max_training_bytes))
        tokens: list[int] = []
        prev_idx: list[int] = []
        next_idx: list[int] = []
        token_lengths = [1] * BYTE_COUNT + [0, 0]
        for text in texts:
            if remaining <= 0:
                break
            encoded = text.encode("utf-8")[:remaining]
            if not encoded:
                continue
            start = len(tokens)
            count = len(encoded)
            tokens.extend(encoded)
            prev_idx.extend(i - 1 if i > 0 else -1 for i in range(count))
            next_idx.extend(start + i + 1 if i + 1 < count else -1
                            for i in range(count))
            for i in range(1, count):
                prev_idx[start + i] = start + i - 1
            remaining -= count

        alive = bytearray(b"\x01") * len(tokens)
        pair_positions: dict[tuple[int, int], set[int]] = {}
        hot_pairs: dict[tuple[int, int], None] = {}

        def add_pair(left: int) -> None:
            if left < 0 or not alive[left]:
                return
            right = next_idx[left]
            if right < 0 or not alive[right]:
                return
            pair = (tokens[left], tokens[right])
            positions = pair_positions.get(pair)
            if positions is None:
                pair_positions[pair] = {left}
            else:
                positions.add(left)
                if len(positions) >= 2:
                    hot_pairs[pair] = None

        def remove_pair(left: int) -> None:
            if left < 0 or not alive[left]:
                return
            right = next_idx[left]
            if right < 0 or not alive[right]:
                return
            pair = (tokens[left], tokens[right])
            positions = pair_positions.get(pair)
            if positions is None:
                return
            positions.discard(left)
            if len(positions) < 2:
                hot_pairs.pop(pair, None)
                if not positions:
                    del pair_positions[pair]

        for index in range(len(tokens)):
            if next_idx[index] >= 0:
                add_pair(index)

        merges = []
        for _ in range(vocab_size - BASE_VOCAB_SIZE):
            best_pair = None
            best_count = 1
            for candidate in hot_pairs:
                if token_lengths[candidate[0]] + token_lengths[candidate[1]] <= MAX_BPE_TOKEN_BYTES:
                    count = len(pair_positions[candidate])
                    if count > best_count:
                        best_count = count
                        best_pair = candidate
            if best_pair is None:
                break
            new_id = BASE_VOCAB_SIZE + len(merges)
            positions = sorted(pair_positions.get(best_pair, ()))
            for left in positions:
                if not alive[left]:
                    continue
                right = next_idx[left]
                if (right < 0 or not alive[right]
                        or (tokens[left], tokens[right]) != best_pair):
                    continue
                before = prev_idx[left]
                after = next_idx[right]
                remove_pair(before)
                remove_pair(left)
                remove_pair(right)
                tokens[left] = new_id
                alive[right] = 0
                next_idx[left] = after
                if after >= 0:
                    prev_idx[after] = left
                add_pair(before)
                add_pair(left)
            merges.append(best_pair)
            token_lengths.append(token_lengths[best_pair[0]] + token_lengths[best_pair[1]])
        return cls(merges)

    def encode(self, text: str, add_bos: bool = True,
               add_eos: bool = True) -> list[int]:
        data = text.encode("utf-8")
        count = len(data)
        merge_ranks = self._merge_ranks
        tokens = array("q", (byte for byte in data))
        previous = array("q", (index - 1 for index in range(count)))
        following = array(
            "q", (index + 1 if index + 1 < count else -1
                  for index in range(count)))
        alive = bytearray(b"\x01") * count
        candidates = []

        def queue_pair(left: int) -> None:
            if left < 0 or not alive[left]:
                return
            right = following[left]
            if right < 0:
                return
            rank = merge_ranks.get((tokens[left], tokens[right]))
            if rank is not None:
                heapq.heappush(candidates, (rank, left, right))

        for index in range(count - 1):
            queue_pair(index)

        while candidates:
            rank, left, right = heapq.heappop(candidates)
            if (not alive[left] or not alive[right]
                    or following[left] != right
                    or merge_ranks.get((tokens[left], tokens[right])) != rank):
                continue
            before = previous[left]
            after = following[right]
            tokens[left] = BASE_VOCAB_SIZE + rank
            following[left] = after
            alive[right] = 0
            if after >= 0:
                previous[after] = left
            # Only the two pairs adjacent to a merge can become new candidates.
            queue_pair(before)
            queue_pair(left)

        encoded = [token for token, is_alive in zip(tokens, alive) if is_alive]
        if add_bos:
            encoded.insert(0, BOS_ID)
        if add_eos:
            encoded.append(EOS_ID)
        return encoded

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.token_bytes[token]
                       for token in ids
                       if 0 <= token < self.vocab_size
                       and token not in (BOS_ID, EOS_ID))
        return raw.decode("utf-8", errors="replace")

    def to_state_dict(self) -> dict:
        return {"kind": "byte-bpe", "merges": [list(pair) for pair in self.merges]}


def tokenizer_from_state(state: dict | None):
    if not state or state.get("kind") == "byte":
        return ByteTokenizer()
    if state.get("kind") == "byte-bpe":
        return BPEByteTokenizer(state.get("merges", []))
    raise ValueError("unsupported local brain tokenizer")


class CausalBlock(nn.Module):
    def __init__(self, config: BrainConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width)
        self.attention = nn.MultiheadAttention(
            config.width, config.heads, dropout=config.dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(config.width)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.width, config.width * 4),
            nn.GELU(),
            nn.Linear(config.width * 4, config.width),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        attended, _ = self.attention(
            normalized, normalized, normalized,
            attn_mask=causal_mask, need_weights=False,
        )
        x = x + attended
        return x + self.feed_forward(self.norm2(x))

    def forward_with_cache(self, x: torch.Tensor, causal_mask: torch.Tensor):
        """Process a whole prompt once and return its reusable key/value cache."""
        batch_size, length, width = x.shape
        heads = self.attention.num_heads
        head_width = width // heads
        normalized = self.norm1(x)
        qkv = nn.functional.linear(
            normalized, self.attention.in_proj_weight,
            self.attention.in_proj_bias,
        )
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.view(batch_size, length, heads, head_width).transpose(1, 2)
        key = key.view(batch_size, length, heads, head_width).transpose(1, 2)
        value = value.view(batch_size, length, heads, head_width).transpose(1, 2)
        allowed = (~causal_mask)[None, None, :, :]
        attended = nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=allowed, dropout_p=0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, length, width)
        attended = self.attention.out_proj(attended)
        x = x + attended
        x = x + self.feed_forward(self.norm2(x))
        return x, (key, value)

    def forward_step(self, x: torch.Tensor, cache=None, position: int = 0):
        """Process one token and append its key/value tensors to the cache."""
        batch_size, length, width = x.shape
        heads = self.attention.num_heads
        head_width = width // heads
        normalized = self.norm1(x)
        qkv = nn.functional.linear(
            normalized, self.attention.in_proj_weight,
            self.attention.in_proj_bias,
        )
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.view(batch_size, length, heads, head_width).transpose(1, 2)
        key = key.view(batch_size, length, heads, head_width).transpose(1, 2)
        value = value.view(batch_size, length, heads, head_width).transpose(1, 2)
        next_cache = cache
        if cache is not None:
            if position < 0 or position >= cache[0].shape[-2]:
                raise ValueError("cache position is outside its allocated context")
            cache[0][:, :, position:position + 1, :].copy_(key)
            cache[1][:, :, position:position + 1, :].copy_(value)
            attention_key = cache[0][:, :, :position + 1, :]
            attention_value = cache[1][:, :, :position + 1, :]
        else:
            attention_key, attention_value = key, value
            next_cache = (key, value)

        attended = nn.functional.scaled_dot_product_attention(
            query, attention_key, attention_value, dropout_p=0.0,
        ).transpose(1, 2).contiguous()
        attended = attended.view(batch_size, length, width)
        attended = self.attention.out_proj(attended)
        x = x + attended
        x = x + self.feed_forward(self.norm2(x))
        return x, next_cache


class LocalBrain(nn.Module):
    """Decoder-only Transformer trained from local text data."""

    def __init__(self, config: BrainConfig | None = None):
        super().__init__()
        self.config = config or BrainConfig()
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.width)
        self.position_embedding = nn.Embedding(self.config.context, self.config.width)
        # The token table also projects normalized activations into logits.
        # Unit-variance entries would make the fresh model strongly favor copying.
        embedding_scale = self.config.width ** -0.5
        with torch.no_grad():
            self.token_embedding.weight.mul_(embedding_scale)
            self.position_embedding.weight.mul_(embedding_scale)
        self.blocks = nn.ModuleList(
            CausalBlock(self.config) for _ in range(self.config.layers)
        )
        self.dialogue_blocks = nn.ModuleList(
            CausalBlock(self.config) for _ in range(self.config.dialogue_layers)
        )
        self.final_norm = nn.LayerNorm(self.config.width)
        self.output = nn.Linear(self.config.width, self.config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight
        if self.config.task_action_count:
            self.task_output = nn.Linear(self.config.width, self.config.task_action_count)
        if self.config.grounded_output:
            from .grounded_output import GroundedOutput

            self.grounded_output = GroundedOutput(self.config.width, announcement=self.config.announcement_output)
        if self.config.direct_output:
            from .direct_output import DirectOutput

            self.direct_output = DirectOutput(self.config.width, contextual=self.config.direct_contextual,
                                              joint_copy=self.config.direct_joint_copy,
                                              copy_lexical=self.config.direct_copy_lexical,
                                              local_rank=self.config.direct_copy_local_rank,
                                              reference_rank=self.config.direct_reference_rank,
                                              reference_conditional=self.config.direct_reference_conditional,
                                              reference_structure=self.config.direct_reference_structure,
                                              paired_rank=self.config.direct_paired_rank)
        if self.config.span_width:
            self.span_scan = nn.GRU(self.config.width + SOURCE_ALIGNMENT_FEATURES,
                                    self.config.span_width, batch_first=True, bidirectional=True)
            self.span_output = nn.Linear(2 * self.config.span_width, 2)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _execution_blocks(self, dialogue: bool = False):
        """Reuse the same learned blocks for extra depth without new weights."""
        for _ in range(self.config.recurrent_steps):
            yield from self.blocks
        if dialogue:
            yield from self.dialogue_blocks

    def hidden_states(self, token_ids: torch.Tensor, *, dialogue: bool = False) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        _, length = token_ids.shape
        if length > self.config.context:
            raise ValueError("sequence exceeds the model context length")
        positions = torch.arange(length, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=token_ids.device),
            diagonal=1,
        )
        for block in self._execution_blocks(dialogue):
            x = block(x, causal_mask)
        return self.final_norm(x)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.output(self.hidden_states(token_ids, dialogue=True))

    def source_logits(self, token_ids: torch.Tensor, source_ends: torch.Tensor,
                      question_ends: torch.Tensor, alignment: torch.Tensor) -> torch.Tensor:
        """Score the start and end of a source span or position zero for abstention."""
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        question = (positions[None, :] > source_ends[:, None]) & (positions[None, :] < question_ends[:, None])
        embeddings = self.token_embedding(token_ids)
        query = (embeddings * question[:, :, None]).sum(1) / question.sum(1, keepdim=True).clamp_min(1)
        source_length = alignment.shape[1]
        source = embeddings[:, :source_length] + query[:, None]
        scan_input = torch.cat((source, alignment), dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(scan_input, source_ends.cpu(), batch_first=True,
                                                  enforce_sorted=False)
        hidden, _ = self.span_scan(packed)
        states, _ = nn.utils.rnn.pad_packed_sequence(hidden, batch_first=True)
        scores = self.span_output(states)
        padding = positions[None, :source_length] >= source_ends[:, None]
        return scores.masked_fill(padding[:, :, None], -torch.inf)

    def _cached_step(self, token_ids: torch.Tensor, caches, position: int, *, dialogue: bool = True):
        positions = torch.tensor([position], dtype=torch.long, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]
        blocks = tuple(self._execution_blocks(dialogue))
        if len(caches) != len(blocks):
            raise ValueError("cache depth does not match recurrent model depth")
        next_caches = []
        for block, cache in zip(blocks, caches):
            x, cache = block.forward_step(x, cache, position)
            next_caches.append(cache)
        return self.output(self.final_norm(x))[:, -1, :], next_caches

    def _prefill_cache(self, token_ids: torch.Tensor, *, dialogue: bool = True):
        length = token_ids.shape[1]
        capacity = self.config.context
        positions = torch.arange(length, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=token_ids.device),
            diagonal=1,
        )
        caches = []
        for block in self._execution_blocks(dialogue):
            x, cache = block.forward_with_cache(x, causal_mask)
            key, value = cache
            key_storage = key.new_empty(
                (*key.shape[:-2], capacity, key.shape[-1]))
            value_storage = value.new_empty(
                (*value.shape[:-2], capacity, value.shape[-1]))
            key_storage[:, :, :length, :].copy_(key)
            value_storage[:, :, :length, :].copy_(value)
            caches.append((key_storage, value_storage))
        return self.output(self.final_norm(x))[:, -1, :], caches

    @torch.inference_mode()
    def read_grounded_reply(self, prompt: str, *, tokenizer, device,
                            max_new_tokens: int) -> str | None:
        """Try the learned readouts on a complete, standalone user turn."""
        if not self.config.grounded_output or max_new_tokens <= 0:
            return None
        from .grounded_output import grounded_reply, source_bounds

        source = source_bounds(prompt)
        if source is None:
            return None
        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(prompt_ids) > self.config.context:
            return None

        inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        self.eval()
        answer = grounded_reply(
            self.grounded_output, self.hidden_states(inputs), tokenizer,
            prompt_ids, prompt, source, self.config.grounded_confidence,
            direct_head=getattr(self, "direct_output", None),
            direct_confidence=self.config.direct_confidence,
            copy_confidence=self.config.direct_copy_confidence,
            reference_confidence=self.config.direct_reference_confidence,
            pair_confidence=self.config.direct_pair_confidence,
            pair_priority=self.config.direct_pair_priority,
            announcement_confidence=self.config.announcement_confidence,
            announcement_source_boundary=self.config.announcement_source_boundary,
        )
        if answer is not None and len(tokenizer.encode(
                " " + answer, add_bos=False, add_eos=False)) <= max_new_tokens:
            return answer
        return None

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 256,
                 temperature: float = 0.8, top_k: int = 40,
                 device: str | torch.device | None = None,
                 tokenizer=None, *, continuation_prompt: str | None = None,
                 use_grounded_output: bool = True, dialogue: bool = True) -> str:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        target = torch.device(device or next(self.parameters()).device)
        tokenizer = tokenizer or ByteTokenizer()
        if use_grounded_output:
            answer = self.read_grounded_reply(
                prompt, tokenizer=tokenizer, device=target, max_new_tokens=max_new_tokens)
            if answer is not None:
                return prompt + " " + answer
        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        prompt_length = len(prompt_ids)
        self.eval()
        ids = torch.empty(
            (1, prompt_length + max_new_tokens), dtype=torch.long, device=target)
        ids[0, :prompt_length] = torch.tensor(
            prompt_ids, dtype=torch.long, device=target)
        length = prompt_length
        caches = None
        cache_length = 0
        retained_prompt = None
        history_room = 0
        context = self.config.context
        for _ in range(max_new_tokens):
            if caches is None or cache_length >= context:
                if caches is not None and continuation_prompt is not None:
                    if retained_prompt is None:
                        # Match the question and recent-answer layout used by training.
                        prefix, history_room = _answer_window_prompt(
                            tokenizer.encode(continuation_prompt, add_eos=False),
                            context, context // 2, continuation=True)
                        retained_prompt = torch.tensor([prefix], dtype=torch.long, device=target)
                    recent = ids[:, max(prompt_length, length - history_room):length]
                    context_ids = torch.cat((retained_prompt, recent), dim=1)
                else:
                    context_ids = ids[:, max(0, length - context):length]
                logits, caches = self._prefill_cache(context_ids, dialogue=dialogue)
                cache_length = context_ids.shape[1]
            else:
                logits, caches = self._cached_step(
                    ids[:, length - 1:length], caches, cache_length, dialogue=dialogue)
                cache_length += 1
            logits = logits / temperature
            logits[:, BOS_ID] = float("-inf")
            if top_k > 0:
                count = min(top_k, logits.shape[-1] - 1)
                threshold = torch.topk(logits, count).values[:, -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            token = int(next_id.item())
            if token == EOS_ID:
                break
            ids[:, length:length + 1].copy_(next_id)
            length += 1
        return tokenizer.decode(ids[0, :length].tolist())

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | None = None):
        target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        payload = torch.load(Path(path), map_location=target, weights_only=True)
        if payload.get("format_version") not in (1, 2, CHECKPOINT_VERSION):
            raise ValueError("unsupported local brain checkpoint version")
        config = BrainConfig(**payload["config"])
        tokenizer = tokenizer_from_state(payload.get("tokenizer"))
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError(
                "checkpoint tokenizer size does not match the model vocabulary"
            )
        try:
            with torch.device("meta"):
                brain = cls(config)
            brain.load_state_dict(payload["model"], assign=True)
        except TypeError:
            # Keep compatibility with older supported PyTorch builds.
            brain = cls(config).to(target)
            brain.load_state_dict(payload["model"])
        # The input and output projection share one trainable weight matrix.
        brain.output.weight = brain.token_embedding.weight
        brain.eval()
        return brain, target, payload


def expand_token_vocabulary(brain: LocalBrain, tokenizer) -> LocalBrain:
    """Add BPE rows to a byte-only model while preserving its learned weights."""
    old_vocab_size = brain.config.vocab_size
    if old_vocab_size != BASE_VOCAB_SIZE:
        raise ValueError("vocabulary expansion currently requires a byte-only checkpoint")
    if tokenizer.vocab_size < old_vocab_size:
        raise ValueError("the new tokenizer cannot be smaller than the current vocabulary")
    if tokenizer.vocab_size == old_vocab_size:
        return brain

    config = replace(brain.config, vocab_size=tokenizer.vocab_size)
    expanded = LocalBrain(config).to(next(brain.parameters()).device)
    previous_state = brain.state_dict()
    expanded_state = expanded.state_dict()
    with torch.no_grad():
        for name, target in expanded_state.items():
            if name in {"token_embedding.weight", "output.weight"}:
                continue
            source = previous_state.get(name)
            if source is not None and source.shape == target.shape:
                target.copy_(source)

        target_embedding = expanded.token_embedding.weight
        source_embedding = brain.token_embedding.weight
        target_embedding[:old_vocab_size].copy_(source_embedding)
        for rank, (left_id, right_id) in enumerate(tokenizer.merges):
            new_id = BASE_VOCAB_SIZE + rank
            left_size = len(tokenizer.token_bytes[left_id])
            right_size = len(tokenizer.token_bytes[right_id])
            total_size = left_size + right_size
            target_embedding[new_id].copy_(
                (target_embedding[left_id] * left_size
                 + target_embedding[right_id] * right_size) / total_size)
    expanded.eval()
    return expanded


def _optimizer_sidecar_path(path: str | Path) -> Path:
    target = Path(path)
    return target.with_name(target.name + ".optimizer.pt")


def load_optimizer_state(path: str | Path, checkpoint: dict,
                         map_location=None) -> dict | None:
    """Load optimizer state lazily, keeping it out of inference memory."""
    legacy_state = checkpoint.get("optimizer")
    if isinstance(legacy_state, dict):
        return legacy_state

    generation = checkpoint.get("optimizer_generation")
    if not isinstance(generation, str):
        if checkpoint.get("format_version") in (1, 2):
            # Older checkpoints embedded optimizer tensors in the model file.
            legacy = torch.load(Path(path), map_location=map_location,
                                weights_only=True)
            state = legacy.get("optimizer") if isinstance(legacy, dict) else None
            return state if isinstance(state, dict) else None
        return None

    try:
        sidecar = torch.load(_optimizer_sidecar_path(path),
                             map_location=map_location, weights_only=True)
    except FileNotFoundError:
        return None
    if (not isinstance(sidecar, dict)
            or sidecar.get("generation") != generation):
        return None
    state = sidecar.get("optimizer")
    return state if isinstance(state, dict) else None


def save_checkpoint(path: str | Path, brain: LocalBrain,
                    optimizer: torch.optim.Optimizer | None = None,
                    training: dict[str, Any] | None = None,
                    tokenizer=None) -> str | None:
    """Atomically save model weights and a separate optimizer sidecar."""
    tokenizer = tokenizer or ByteTokenizer()
    if tokenizer.vocab_size != brain.config.vocab_size:
        raise ValueError("tokenizer size must match the model vocabulary")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    optimizer_target = _optimizer_sidecar_path(target)
    optimizer_temporary = optimizer_target.with_name(
        f".{optimizer_target.name}.{uuid.uuid4().hex}.tmp")
    optimizer_generation = uuid.uuid4().hex if optimizer is not None else None
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_VERSION,
        "config": asdict(brain.config),
        "model": brain.state_dict(),
        "parameter_count": brain.parameter_count,
        "training": training or {},
        "tokenizer": tokenizer.to_state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_generation"] = optimizer_generation
    try:
        if optimizer is not None:
            torch.save({"generation": optimizer_generation,
                        "optimizer": optimizer.state_dict()},
                       optimizer_temporary)
            durable_replace(optimizer_temporary, optimizer_target)
        torch.save(payload, temporary)
        durable_replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        optimizer_temporary.unlink(missing_ok=True)
        raise
    return optimizer_generation


def _build_adamw(brain: LocalBrain, learning_rate: float,
                 weight_decay: float = 0.01,
                 betas: tuple[float, float] = (0.9, 0.999)) -> torch.optim.AdamW:
    """Apply weight decay only to 2D+ non-embedding weights."""
    decay_params = []
    no_decay_params = []
    seen = set()
    for name, param in brain.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if (param.ndim >= 2 and "token_embedding" not in name
                and "position_embedding" not in name and "output" not in name):
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)


def _learning_rate_for_step(base_lr: float, step: int, total_steps: int, *,
                           lr_schedule: str = "constant",
                           warmup_steps: int = 0,
                           min_lr_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    if lr_schedule == "cosine":
        span = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / span))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
    return base_lr


def train_on_tokens(brain: LocalBrain, tokens: torch.Tensor, steps: int,
                    batch_size: int, sequence_length: int, learning_rate: float,
                    device: torch.device, optimizer=None, log_every: int = 100,
                    step_callback=None, *,
                    lr_schedule: str = "constant", warmup_steps: int = 0,
                    min_lr_ratio: float = 0.1, grad_accum_steps: int = 1,
                    weight_decay: float = 0.01):
    """Train next-token prediction; optionally report each completed step."""
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    if sequence_length < 2 or sequence_length > brain.config.context:
        raise ValueError("sequence_length must be in [2, model context]")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if grad_accum_steps <= 0:
        raise ValueError("grad_accum_steps must be positive")

    stream = tokens.to(dtype=torch.long, device="cpu")
    if stream.numel() < sequence_length + 1:
        raise ValueError("corpus is too short for the requested sequence length")
    if optimizer is None:
        betas = (0.9, 0.95) if lr_schedule == "cosine" else (0.9, 0.999)
        optimizer = _build_adamw(
            brain, learning_rate, weight_decay=weight_decay, betas=betas)
    brain.to(device)
    brain.train()
    max_start = stream.numel() - sequence_length - 1
    last_loss = 0.0
    for step in range(1, steps + 1):
        step_lr = _learning_rate_for_step(
            learning_rate, step, steps,
            lr_schedule=lr_schedule, warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            starts = torch.randint(max_start + 1, (batch_size,))
            batch = torch.stack([stream[start:start + sequence_length + 1]
                                 for start in starts.tolist()]).to(device)
            inputs, targets = batch[:, :-1], batch[:, 1:]
            logits = brain(inputs)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, brain.config.vocab_size), targets.reshape(-1)
            )
            accum_loss += float(loss.detach().cpu()) / grad_accum_steps
            (loss / grad_accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        optimizer.step()
        last_loss = accum_loss
        if step_callback is not None:
            step_callback(step, last_loss)
        if log_every and step % log_every == 0:
            print(f"step {step}/{steps} · loss {last_loss:.4f}", flush=True)
    brain.eval()
    return optimizer, last_loss


def _pack_token_ids(tokens: list[int]) -> memoryview:
    return memoryview(array("I", tokens)).toreadonly()


@dataclass(frozen=True)
class _AnswerWindow:
    stream: list[int]
    first_target: int  # Index in stream of the first supervised token.


def read_corpus_replay(training: dict, config: BrainConfig) -> torch.Tensor | None:
    tokens = training.get("corpus_replay")
    if tokens is None:
        return None
    if (not isinstance(tokens, torch.Tensor) or tokens.dtype != torch.int32
            or tokens.ndim != 2 or not 1 <= tokens.shape[0] <= CORPUS_REPLAY_MAX_WINDOWS
            or not 2 <= tokens.shape[1] <= min(config.context + 1, CORPUS_REPLAY_MAX_TOKENS)):
        raise ValueError("invalid corpus replay windows in checkpoint")
    tokens = tokens.cpu()
    if (tokens.min() < -1 or tokens.max() >= config.vocab_size or (tokens[:, :2] < 0).any()
            or ((tokens[:, :-1] < 0) & (tokens[:, 1:] >= 0)).any()):
        raise ValueError("invalid corpus replay token IDs in checkpoint")
    return tokens


def _corpus_replay_batch(tokens: torch.Tensor, start: int, count: int) -> list[_AnswerWindow]:
    windows = []
    for index in range(start, start + count):
        row = [token for token in tokens[index % len(tokens)].tolist() if token >= 0]
        windows.append(_AnswerWindow(row, 1))
    return windows


@dataclass(frozen=True)
class _AnswerEncoding:
    prompt: tuple[int, ...]
    answer: memoryview
    context: int

    @property
    def target_length(self) -> int:
        if len(self.answer) >= self.context:
            return self.context // 2
        return len(self.answer)

    @property
    def window_count(self) -> int:
        length = self.target_length
        return (len(self.answer) + length - 1) // length

    def window(self, index: int) -> _AnswerWindow:
        length = self.target_length
        count = self.window_count
        start = (round(index * (len(self.answer) - length) / (count - 1))
                 if count > 1 else 0)
        return self.span(start, length)

    def span(self, start: int, target_length: int) -> _AnswerWindow:
        # Keep a prompt suffix and, for continuations, some teacher-forced history.
        prompt, history_room = _answer_window_prompt(
            self.prompt, self.context, target_length, continuation=start > 0)
        history_start = max(0, start - history_room)
        prefix = prompt + self.answer[history_start:start].tolist()
        return _AnswerWindow(prefix + self.answer[start:start + target_length].tolist(),
                             len(prefix))


@lru_cache(maxsize=256)
def _cached_example_encoding(tokenizer, prompt: str, answer: str,
                             context: int, grounding: str = "", history: tuple = ()) -> _AnswerEncoding:
    """Encode once, then expand only the selected span into Python integers."""
    prefix = _clip_prompt_tokens(tokenizer.encode(
        format_answer_prompt(prompt, grounding, history=history), add_eos=False),
                                 context)
    answer_tokens = tokenizer.encode(f" {answer}", add_bos=False, add_eos=True)
    return _AnswerEncoding(tuple(prefix), _pack_token_ids(answer_tokens), context)


def _preference_windows(preferred: _AnswerEncoding, rejected: _AnswerEncoding
                        ) -> tuple[_AnswerWindow, _AnswerWindow] | None:
    """Score both versions after the same question and shared answer history."""
    longer = max(len(preferred.answer), len(rejected.answer))
    if longer < preferred.context:
        start, length = 0, longer
    else:
        # Long revisions may agree for many windows before the actual edit.
        start = next((i for i, (a, b) in enumerate(zip(preferred.answer,
                                                       rejected.answer))
                      if a != b), None)
        if start is None:
            return None
        length = preferred.context // 2
    return preferred.span(start, length), rejected.span(start, length)


@dataclass
class _ReplayExample:
    encoding: _AnswerEncoding
    weight: float
    preferences: tuple[tuple[_AnswerWindow, _AnswerWindow], ...]
    forms: tuple[str, ...]
    answer: str
    grounding: str
    history: tuple
    next_window: int = 0
    next_form: int = 0


def _training_examples(examples, tokenizer, context: int) -> list[_ReplayExample]:
    prepared = []
    for example in examples:
        prompt, answer = example.get("prompt"), example.get("answer")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        prompt, answer = prompt.strip(), answer.strip()
        grounding = read_example_context(example)
        history = read_example_history(example)
        if len(prompt) < 2 or not answer or grounding is None or history is None:
            continue
        forms = BrainLessons.question_forms(dict(example, prompt=prompt))
        focus_form = example.get("focus_form")
        if focus_form in forms[1:]:
            forms = (focus_form, *(form for form in forms if form != focus_form))
        prompt = forms[0]
        encoding = _cached_example_encoding(tokenizer, prompt, answer, context, grounding, history)
        preferences = []
        rejections = example.get("rejected_answers")
        if isinstance(rejections, list):
            preferred_key = " ".join(answer.split()).casefold()
            for rejected in rejections[:2]:
                if (isinstance(rejected, str) and 2 <= len(rejected.strip()) <= 4000
                        and " ".join(rejected.split()).casefold() != preferred_key):
                    negative = _cached_example_encoding(
                        tokenizer, prompt, rejected.strip(), context, grounding, history)
                    preference = _preference_windows(encoding, negative)
                    if preference is not None:
                        preferences.append(preference)
                        break
        rejected_context = read_rejected_context(example, grounding)
        if rejected_context:
            negative = _cached_example_encoding(tokenizer, prompt, answer, context, rejected_context, history)
            length = encoding.target_length
            preferred_window = encoding.span(0, length)
            rejected_window = negative.span(0, length)
            if preferred_window != rejected_window:
                preferences.append((preferred_window, rejected_window))
        try:
            confirmations = max(0, int(example.get("confirmation_count", 0)))
        except (TypeError, ValueError):
            confirmations = 0
        if example.get("source") == "human-confirmed":
            confirmations = max(confirmations, 1)
        weight = 1.0 + 0.25 * min(confirmations, 4)
        if example.get("correction") is True:
            weight = max(weight, 1.5)
        count = encoding.window_count
        first = int(torch.randint(count, (1,)).item()) if count > 1 else 0
        first_form = int(torch.randint(len(forms), (1,)).item()) if len(forms) > 1 else 0
        prepared.append(_ReplayExample(encoding, weight, tuple(preferences), forms, answer, grounding, history,
                                       next_window=first, next_form=first_form))
    return prepared


def _answer_losses(brain, windows: list[_AnswerWindow], device):
    """Return the sum and count of supervised next-token losses per row."""
    length = max(len(window.stream) - 1 for window in windows)
    inputs = torch.full((len(windows), length), EOS_ID, dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    counts = []
    for row, window in enumerate(windows):
        tokens = torch.tensor(window.stream, dtype=torch.long)
        size = len(window.stream) - 1
        inputs[row, :size] = tokens[:-1]
        targets[row, window.first_target - 1:size] = tokens[window.first_target:]
        counts.append(len(window.stream) - window.first_target)
    logits = brain(inputs.to(device))
    token_losses = nn.functional.cross_entropy(
        logits.reshape(-1, brain.config.vocab_size), targets.to(device).flatten(),
        reduction="none", ignore_index=-100)
    return (token_losses.reshape(len(windows), length).sum(dim=1),
            torch.tensor(counts, device=device))


@lru_cache(maxsize=64)
def _cached_document_encoding(tokenizer, text: str) -> memoryview:
    """Cache full document tokens compactly for random context-window replay."""
    tokens = tokenizer.encode(text, add_bos=True, add_eos=True)
    return _pack_token_ids(tokens)


def clear_training_encoding_cache() -> None:
    """Erase cached lesson and note encodings after durable memory changes."""
    _cached_example_encoding.cache_clear()
    _cached_document_encoding.cache_clear()


register_learning_cache_clearer(
    "local-brain-tokenization", clear_training_encoding_cache)


def train_on_documents(brain: LocalBrain, documents: list[dict], tokenizer,
                       steps: int, batch_size: int, learning_rate: float,
                       device: torch.device, optimizer=None,
                       focus_last_document: bool = True):
    """Apply bounded updates using random windows from taught documents."""
    if not documents:
        raise ValueError("no active teaching notes to train on")
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    context = brain.config.context
    encoded = []
    for document in documents:
        if not isinstance(document, dict):
            continue
        topic = document.get("topic")
        text = document.get("text")
        if not isinstance(topic, str) or not isinstance(text, str):
            continue
        topic, text = topic.strip(), text.strip()
        if not topic or len(text) < 2:
            continue
        provenance = ("Human-taught and user-confirmed, not independently verified"
                     if document.get("verification") == "human-confirmed"
                     else "Human-taught, unverified")
        tokens = _cached_document_encoding(
            tokenizer, f"{provenance} note about {topic}:\n{text}")
        if len(tokens) > 2:
            try:
                confirmation_count = max(
                    0, int(document.get("confirmation_count", 0)))
            except (TypeError, ValueError):
                confirmation_count = 0
            if (confirmation_count == 0
                    and document.get("verification") == "human-confirmed"):
                confirmation_count = 1
            document_weight = 1.0 + 0.25 * min(confirmation_count, 4)
            if document.get("correction") is True:
                document_weight = max(document_weight, 1.5)
            encoded.append((tokens, document_weight))
    if not encoded:
        raise ValueError("teaching notes do not contain usable text")

    sequence_length = min(context, max(len(tokens) - 1 for tokens, _ in encoded))
    effective_batch = max(1, min(int(batch_size), len(encoded)))
    optimizer = optimizer or torch.optim.AdamW(brain.parameters(), lr=learning_rate)
    brain.to(device)
    brain.train()
    last_loss = 0.0
    for step_index in range(steps):
        if focus_last_document and len(encoded) > 1:
            older_count = len(encoded) - 1
            replay_count = min(effective_batch - 1, older_count)
            selected = [len(encoded) - 1]
            if replay_count:
                selected.extend(torch.randperm(older_count)[:replay_count].tolist())
        else:
            selected = torch.randint(len(encoded), (effective_batch,)).tolist()

        input_batch = torch.full(
            (len(selected), sequence_length), EOS_ID, dtype=torch.long)
        target_batch = torch.full_like(input_batch, EOS_ID)
        loss_mask = torch.zeros_like(input_batch, dtype=torch.bool)
        document_weight_batch = torch.ones(len(selected), dtype=torch.float32)
        for row, document_index in enumerate(selected):
            tokens, document_weight = encoded[document_index]
            max_start = max(0, len(tokens) - sequence_length - 1)
            if (focus_last_document
                    and document_index == len(encoded) - 1):
                # Spread repeated focus on the newest record across its length.
                bucket_count = min(steps, max_start + 1)
                bucket = step_index % bucket_count
                lower = (bucket * (max_start + 1)) // bucket_count
                upper = (((bucket + 1) * (max_start + 1))
                         // bucket_count) - 1
                start = lower + int(torch.randint(
                    upper - lower + 1, (1,)).item())
            else:
                start = (int(torch.randint(max_start + 1, (1,)).item())
                         if max_start else 0)
            valid = min(sequence_length, len(tokens) - start - 1)
            window = torch.tensor(tokens[start:start + valid + 1].tolist(),
                                  dtype=torch.long)
            input_batch[row, :valid] = window[:-1]
            target_batch[row, :valid] = window[1:]
            loss_mask[row, :valid] = True
            document_weight_batch[row] = document_weight

        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device)
        loss_mask = loss_mask.to(device)
        document_weight_batch = document_weight_batch.to(device)
        logits = brain(input_batch)
        token_losses = nn.functional.cross_entropy(
            logits.reshape(-1, brain.config.vocab_size),
            target_batch.reshape(-1), reduction="none",
        ).reshape(len(selected), sequence_length)
        weighted_mask = (loss_mask.to(dtype=token_losses.dtype)
                         * document_weight_batch[:, None])
        loss = (token_losses * weighted_mask).sum() / weighted_mask.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
    brain.eval()
    return optimizer, last_loss


def train_on_examples(brain: LocalBrain, examples: list[dict], tokenizer,
                      steps: int, batch_size: int, learning_rate: float,
                      device: torch.device, optimizer=None, log_every: int = 0,
                      step_callback=None, focus_last_example: bool = False,
                      cover_replay: bool = False, prioritize_replay: bool = False,
                      corpus_replay: torch.Tensor | None = None, replay_offset: int = 0,
                      *, lr_schedule: str = "constant", warmup_steps: int = 0,
                      min_lr_ratio: float = 0.1, weight_decay: float = 0.01):
    """Fine-tune teacher answers and optionally report each completed step."""
    if not examples:
        raise ValueError("no active teaching examples to train on")
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    encoded = _training_examples(examples, tokenizer, brain.config.context)
    if not encoded:
        raise ValueError("teaching examples do not contain usable answers")
    if optimizer is None:
        betas = (0.9, 0.95) if lr_schedule == "cosine" else (0.9, 0.999)
        optimizer = _build_adamw(
            brain, learning_rate, weight_decay=weight_decay, betas=betas)
    brain.to(device)
    brain.train()
    last_loss = 0.0
    older_count = len(encoded) - 1
    replay_slots = batch_size - 1
    corpus_rows = (min(CORPUS_REPLAY_ROWS_PER_STEP, len(corpus_replay))
                   if corpus_replay is not None else 0)
    replay_order = (torch.randperm(older_count).tolist()
                    if cover_replay and focus_last_example and older_count else [])
    replay_queue = deque()
    # Small replay pools already fit in a couple of batches.
    if (prioritize_replay and focus_last_example and not cover_replay
            and replay_slots > 0 and older_count > 2 * replay_slots):
        replay_queue.extend(torch.randperm(older_count).tolist())
    track_replay_loss = bool(replay_queue) and older_count <= (steps - 1) * replay_slots
    replay_losses: dict[int, float] = {}
    for step in range(1, steps + 1):
        step_lr = _learning_rate_for_step(
            learning_rate, step, steps,
            lr_schedule=lr_schedule, warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        row_indices = torch.randint(len(encoded), (batch_size,)).tolist()
        if focus_last_example:
            row_indices[0] = len(encoded) - 1
            if replay_order:
                start = (step - 1) * replay_slots
                row_indices[1:] = [
                    replay_order[(start + row) % len(replay_order)]
                    for row in range(replay_slots)
                ]
            elif replay_queue:
                replay_rows = []
                # Reserve one row for the highest last loss only after every
                # candidate has had a chance to be measured in this update.
                if len(replay_losses) == older_count:
                    replay_rows.append(max(replay_losses, key=replay_losses.__getitem__))
                while len(replay_rows) < replay_slots:
                    candidate = replay_queue[0]
                    replay_queue.rotate(-1)
                    if candidate not in replay_rows:
                        replay_rows.append(candidate)
                row_indices[1:] = replay_rows
            elif replay_slots and older_count:
                replay_count = min(replay_slots, older_count)
                row_indices[1:1 + replay_count] = torch.randperm(
                    older_count)[:replay_count].tolist()
                remaining_count = replay_slots - replay_count
                if remaining_count:
                    row_indices[1 + replay_count:] = torch.randint(
                        older_count, (remaining_count,)).tolist()
        windows = []
        weights = []
        correction_windows = []
        preference_indices = []
        for row, index in enumerate(row_indices):
            example = encoded[index]
            count = example.encoding.window_count
            if row == 0 and focus_last_example:
                form_index = (step - 1) % len(example.forms)
                if steps >= count:
                    window_index = (step - 1) % count
                elif steps > 1:
                    window_index = round((step - 1) * (count - 1) / (steps - 1))
                else:
                    window_index = 0
            else:
                form_index = example.next_form
                example.next_form = (form_index + 1) % len(example.forms)
                window_index = example.next_window
                example.next_window = (window_index + 1) % count
            encoding = (example.encoding if form_index == 0 else
                        _cached_example_encoding(tokenizer, example.forms[form_index],
                                                 example.answer, brain.config.context,
                                                 example.grounding, example.history))
            window = encoding.window(window_index)
            windows.append(window)
            weights.append(example.weight)
            for preferred, rejected in example.preferences:
                preferred_row = row
                if preferred != window:
                    preferred_row = batch_size + len(correction_windows)
                    correction_windows.append(preferred)
                rejected_row = batch_size + len(correction_windows)
                correction_windows.append(rejected)
                preference_indices.append((preferred_row, rejected_row, example.weight))

        replay_windows = (_corpus_replay_batch(
            corpus_replay, replay_offset + (step - 1) * corpus_rows, corpus_rows)
                          if corpus_rows else [])
        sums, counts = _answer_losses(brain, windows + correction_windows + replay_windows, device)
        row_weights = torch.tensor(weights, device=device)
        loss = (sums[:batch_size] * row_weights).sum() / (
            counts[:batch_size] * row_weights).sum()
        if preference_indices:
            preferred_rows, rejected_rows, pair_weights = zip(*preference_indices)
            nll = sums / counts
            # A lower mean loss gives the preferred answer a higher score.
            pair_losses = nn.functional.softplus(
                PREFERENCE_MARGIN + nll[list(preferred_rows)] - nll[list(rejected_rows)])
            pair_weights = torch.tensor(pair_weights, device=device)
            loss = loss + PREFERENCE_LOSS_WEIGHT * (
                pair_losses * pair_weights).sum() / pair_weights.sum()
        if corpus_rows:
            corpus_loss = sums[-corpus_rows:].sum() / counts[-corpus_rows:].sum()
            loss = loss + CORPUS_REPLAY_LOSS_WEIGHT * corpus_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        optimizer.step()
        if track_replay_loss:
            measured = sums[1:batch_size].detach() / counts[1:batch_size]
            last_loss, *older_losses = torch.cat((loss.detach().reshape(1), measured)).tolist()
            replay_losses.update(zip(row_indices[1:], older_losses))
        else:
            last_loss = float(loss.detach().cpu())
        if step_callback is not None:
            step_callback(step, last_loss)
        if log_every and step % log_every == 0:
            print(f"step {step}/{steps} · answer loss {last_loss:.4f}",
                  flush=True)
    brain.eval()
    return optimizer, last_loss
