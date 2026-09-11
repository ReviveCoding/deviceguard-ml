"""Post-hoc operational diagnostics for the immutable DeviceGuard-ML V5 result."""

from .core import (
    ANALYSIS_CLASS,
    SupportThresholds,
    apply_support,
    block_bootstrap_interval,
    calibration_summary,
    drift_numeric,
    expected_calibration_error,
    make_policy_edges,
    slice_metrics,
    stable_capacity_decisions,
)

__all__ = [
    "ANALYSIS_CLASS",
    "SupportThresholds",
    "apply_support",
    "block_bootstrap_interval",
    "calibration_summary",
    "drift_numeric",
    "expected_calibration_error",
    "make_policy_edges",
    "slice_metrics",
    "stable_capacity_decisions",
]
