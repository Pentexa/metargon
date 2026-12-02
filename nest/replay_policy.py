"""Shared bounded replay priority for explicitly taught memories."""
from __future__ import annotations


def replay_priority(record: dict) -> int:
    """Prioritize user-confirmed and corrected records without changing loss."""
    if not isinstance(record, dict):
        return 0
    try:
        confirmations = max(0, int(record.get("confirmation_count", 0)))
    except (TypeError, ValueError):
        confirmations = 0
    is_confirmed = (
        record.get("source") == "human-confirmed"
        or record.get("verification") == "human-confirmed"
    )
    if confirmations == 0 and is_confirmed:
        confirmations = 1
    return min(confirmations, 4) + (2 if record.get("correction") is True else 0)


def retrieval_reinforcement(record: dict) -> float:
    """Give confirmed/corrected memories a small, bounded tie-break bonus."""
    return 0.015 * min(replay_priority(record), 4)
