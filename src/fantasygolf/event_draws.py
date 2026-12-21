"""Shared result and coverage schema for full-field simulators."""

from dataclasses import dataclass, field

import pandas as pd

KEY = ["draw_id", "event_id", "player_id"]
MONEY = ["official_usd", "bonus_usd", "eligible_usd", "points"]
RESULT_COLUMNS = [
    *KEY,
    "status",
    "order",
    "position",
    *MONEY,
    "available",
    "reason",
    "rule_version",
    "mechanism_version",
    "ordering_version",
]
COVERAGE_COLUMNS = ["event_id", "format", "disposition", "reason"]
MODES = ("preseason", "actual_field")
SIMULATED, UNSUPPORTED = "simulated", "unsupported_format"


@dataclass(frozen=True, eq=False)
class EventDraws:
    """One result per start and one coverage row per configured event.

    A missing seed is allowed for callers constructing a results-only PL draw directly.
    Both simulators supply the seed and coverage for registration.
    """

    results: pd.DataFrame
    coverage: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=COVERAGE_COLUMNS))
    mode: str = "preseason"
    seed: int | None = None


def format_disposition(format_name: str, supported_formats: tuple[str, ...]) -> tuple[str, str]:
    if format_name in supported_formats:
        return SIMULATED, ""
    return UNSUPPORTED, f"unsupported format {format_name!r}"
