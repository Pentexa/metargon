"""Cache invalidation hooks for derived user-learning data."""
from __future__ import annotations

import threading
from collections.abc import Callable


_lock = threading.RLock()
_clearers: dict[str, Callable[[], None]] = {}


def register_learning_cache_clearer(name: str,
                                   clear: Callable[[], None]) -> None:
    """Register a lazy component's cache clearer without importing that component."""
    with _lock:
        _clearers[name] = clear


def clear_learning_caches() -> None:
    """Drop derived text caches whenever durable user learning changes."""
    with _lock:
        clearers = tuple(_clearers.values())
    for clear in clearers:
        clear()
