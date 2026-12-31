"""Small parser for the IntervalTier TextGrid files shipped with Easy2Sound."""

from __future__ import annotations

import re
from pathlib import Path


_INTERVAL_BLOCK = re.compile(
    r"intervals \[\d+\]:(.*?)(?=\n\s*intervals \[|\Z)",
    re.DOTALL,
)
_XMIN = re.compile(r"\bxmin = ([0-9.eE+-]+)")
_XMAX = re.compile(r"\bxmax = ([0-9.eE+-]+)")
_TEXT = re.compile(r'^\s*text = "(.*)"\s*$', re.MULTILINE)
_TIER = re.compile(
    r'name = "([^"]+)"(.*?)(?=\n\s*item \[|\Z)',
    re.DOTALL,
)


def read_interval_tier(path: str | Path, tier_name: str = "phones") -> list[tuple[float, float, str]]:
    """Read `(start_seconds, end_seconds, label)` entries from an IntervalTier."""
    content = Path(path).read_text(encoding="utf-8-sig")
    for name, tier_body in _TIER.findall(content):
        if name != tier_name:
            continue
        intervals = []
        for block in _INTERVAL_BLOCK.findall(tier_body):
            start = _XMIN.search(block)
            end = _XMAX.search(block)
            label = _TEXT.search(block)
            if start is None or end is None or label is None:
                continue
            start_value = float(start.group(1))
            end_value = float(end.group(1))
            if end_value > start_value:
                intervals.append((start_value, end_value, label.group(1).strip()))
        return intervals
    raise ValueError(f"Tier {tier_name!r} not found in {path}")
