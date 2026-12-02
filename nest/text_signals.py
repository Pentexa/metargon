"""Small shared text features used by local retrieval."""
from __future__ import annotations

import re
from collections.abc import Iterator
from functools import lru_cache

from .learning_cache import register_learning_cache_clearer


_TURKISH_SUFFIXES = tuple(sorted({
    "larındaki", "lerindeki", "larından", "lerinden", "larımız", "lerimiz",
    "larınız", "leriniz", "larımızda", "lerimizde", "dığınız", "diğiniz",
    "duğunuz", "düğünüz", "tığınız", "tiğiniz", "tuğunuz", "tüğünüz",
    "acağım", "eceğim", "acaksın", "eceksin", "acağız", "eceğiz",
    "acaklar", "ecekler", "mışsınız", "mişsiniz", "muşsunuz", "müşsünüz",
    "mışsın", "mişsin", "muşsun", "müşsün", "mışım", "mişim", "muşum",
    "müşüm", "ların", "lerin",
    "lara", "lere", "ları", "leri", "larda", "lerde", "lardan", "lerden",
    "ımız", "imiz", "umuz", "ümüz", "ınız", "iniz", "unuz", "ünüz",
    "dınız", "diniz", "dunuz", "dünüz", "tınız", "tiniz", "tunuz", "tünüz",
    "ıyorum", "iyorum", "uyorum", "üyorum", "daki", "deki", "taki", "teki",
    "dım", "dim", "dum", "düm", "tım", "tim", "tum", "tüm",
    "dın", "din", "dun", "dün", "tın", "tin", "tun", "tün",
    "acak", "ecek", "ıyor", "iyor", "uyor", "üyor", "mış", "miş", "muş",
    "müş", "mak", "mek", "ma", "me", "yor", "sın", "sin", "sun", "sün",
    "dı", "di", "du", "dü", "tı", "ti", "tu", "tü", "daki", "deki",
    "dan", "den", "tan", "ten", "lar", "ler", "dır", "dir", "dur", "dür",
    "tır", "tir", "tur", "tür", "lık",
    "lik", "luk", "lük", "lıkta", "likte", "lukta", "lükte", "ıyla", "iyle",
    "yla", "yle", "nda", "nde", "nın", "nin", "nun", "nün", "ın", "in",
    "un", "ün", "da", "de", "ta", "te", "ya", "ye", "la", "le", "sı",
    "si", "su", "sü", "nı", "ni", "nu", "nü",
}, key=len, reverse=True))
_TURKISH_SUFFIXES = tuple(suffix.replace("ı", "i")
                          for suffix in _TURKISH_SUFFIXES)


_EXPLICIT_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|without|neither|nor|cannot|can't|can’t|"
    r"don't|don’t|doesn't|doesn’t|didn't|didn’t|isn't|isn’t|"
    r"aren't|aren’t|wasn't|wasn’t|weren't|weren’t|won't|won’t|"
    r"wouldn't|wouldn’t|shouldn't|shouldn’t|couldn't|couldn’t|"
    r"mustn't|mustn’t|değil\w*|degil\w*|yok\w*|hiç\w*|hic\w*|"
    r"asla|olmadan|olmayan)\b",
    re.IGNORECASE,
)


def has_explicit_negation(text: str) -> bool:
    """Return whether text contains a clear English or Turkish negation marker."""
    return bool(_EXPLICIT_NEGATION_RE.search(text))


def unfenced_lines(text: str) -> Iterator[str]:
    fence = None
    for line in text.splitlines():
        marker = line.strip()[:3]
        if marker in {"```", "~~~"} and fence in {None, marker}:
            fence = marker if fence is None else None
        elif fence is None:
            yield line


def stem_turkish_word(word: str, max_suffixes: int = 1) -> str:
    """Strip common Turkish inflections while preserving a useful stem."""
    word = word.casefold().replace("ı", "i").replace("i\u0307", "i")
    for _ in range(max(0, int(max_suffixes))):
        for suffix in _TURKISH_SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[:-len(suffix)]
                break
        else:
            break
    return word


@lru_cache(maxsize=4096)
def character_ngram_similarity(left: str, right: str) -> float:
    """Return a compact Dice score over character trigrams for two tokens."""
    if right < left:
        left, right = right, left
    if left == right:
        return 1.0
    if min(len(left), len(right)) < 3 or max(len(left), len(right)) > 64:
        return 0.0
    if len(left) >= 4 and right.startswith(left):
        return len(left) / len(right)
    left_grams = {left[index:index + 3] for index in range(len(left) - 2)}
    right_grams = {right[index:index + 3] for index in range(len(right) - 2)}
    return 2 * len(left_grams & right_grams) / (len(left_grams) + len(right_grams))


register_learning_cache_clearer(
    "character-ngram-similarity", character_ngram_similarity.cache_clear)
