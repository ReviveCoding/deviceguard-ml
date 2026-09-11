"""Support-aware primitives for V6 post-hoc diagnostics."""

from __future__ import annotations

from typing import Literal

ANALYSIS_CLASSES = {
    "DESCRIPTIVE_POSTHOC",
    "EXPLORATORY_POSTHOC",
    "OPERATIONAL_WHAT_IF",
    "DESCRIPTIVE_CROSS_GENERATION_POSTHOC",
    "V7_HYPOTHESIS",
}

Support = Literal["PRIMARY_REPORTABLE_SLICE", "EXPLORATORY_LOW_SUPPORT", "SUPPRESS"]


def support_classification(n: int, fraud: int, legitimate: int) -> Support:
    """Apply the frozen V5-compatible support thresholds."""
    if n >= 1000 and fraud >= 30 and legitimate >= 100:
        return "PRIMARY_REPORTABLE_SLICE"
    if n >= 500 and fraud >= 15:
        return "EXPLORATORY_LOW_SUPPORT"
    return "SUPPRESS"
