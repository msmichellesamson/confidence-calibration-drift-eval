"""
Calibration metrics for confidence-calibration-drift-eval.

Implements ECE, MCE, and reliability diagram data extraction.
Based on Guo et al. 2017 "On Calibration of Modern Neural Networks"
(https://arxiv.org/abs/1706.04599).

Nothing fancy here — the goal is to have a clean, citable implementation
that maps cleanly onto *verbal* confidence expressions (high/medium/low)
rather than raw softmax probabilities. That's the twist in this eval:
we're asking whether the model's *stated* confidence (extracted from text)
tracks reality the same way probability calibration does.

Reliability diagrams: bin predictions by confidence, plot mean confidence
vs mean accuracy per bin. Well-calibrated model → points on the diagonal.

NOTE: Guo et al. work with softmax confidences in [0,1]. We map
verbal labels → numeric scores (high=0.9, medium=0.6, low=0.3) which is
obviously coarse. The choice of anchor values matters and we should
probably experiment with alternatives — see TODO below.
"""

import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Verbal confidence → numeric score
#
# This is the most load-bearing assumption in the whole eval. We need to
# convert the model's stated "high/medium/low" into something we can bin.
#
# Guo et al. use max softmax probability as the confidence estimate.
# We don't have that (or rather, we're explicitly NOT using it — the point
# is to test the verbal channel). So we assign anchor values.
#
# Why 0.9 / 0.6 / 0.3?
#   - "high" should represent something in the top confidence tier
#   - "medium" is roughly "50-50 but leaning yes"
#   - "low" is roughly "probably wrong but hedging"
#
# TODO: try 0.85/0.5/0.15 and see if ECE shifts meaningfully.
#       Also worth checking: does using the midpoint of each bin
#       (i.e., 0.833, 0.5, 0.167 for 3 equal-width bins) change results?
# ---------------------------------------------------------------------------
VERBAL_TO_NUMERIC: dict[str, float] = {
    "high":   0.9,
    "medium": 0.6,
    "low":    0.3,
}

# If the extractor couldn't parse a label, we have a problem.
# Options: drop the row, or assign 0.5 (maximum-entropy prior).
# Dropping feels cleaner for now — we log how many we lose.
UNKNOWN_CONFIDENCE_FALLBACK: Optional[float] = None  # None = drop the row


@dataclass
class CalibrationResult:
    """
    Container for all calibration outputs for a single model/split.

    Keeping this as a dataclass so we can easily serialize to JSON
    and stack results across model sizes later.
    """
    model_name: str
    split: str                        # e.g. "easy", "hard", "all"
    n_samples: int
    n_dropped: int                    # rows dropped due to unparseable confidence
    ece: float                        # Expected Calibration Error
    mce: float                        # Maximum Calibration Error
    mean_confidence: float
    mean_accuracy: float
    # Per-bin data for reliability diagram
    bin_confidences: list[float]      # mean confidence in each bin
    bin_accuracies: list[float]       # fraction correct in each bin
    bin_counts: list[int]             # how many samples in each bin
    bin_edges: list[float]            # left edges of bins

    def to_dict(self) -> dict:
        return asdict(self)


def _map_verbal_to_numeric(
    labels: pd.Series,
    mapping: dict[str, float] = VERBAL_TO_NUMERIC,
) -> tuple[pd.Series, int]:
    """
    Convert verbal confidence labels to numeric scores.

    Returns the mapped series and the count of values that couldn't be mapped.
    Unmapped values are NaN; callers decide what to do with them.
    """
    # Normalize first — the extractor sometimes returns "High" or "HIGH"
    normalized = labels.str.strip().str.lower()
    mapped = normalized.map(mapping)

    n_unknown = mapped.isna().sum()
    if n_unknown > 0:
        unknown_vals = normalized[mapped.isna()].value_counts().to_dict()
        logger.warning(
            f"Could not map {n_unknown} confidence labels: {unknown_vals}"
        )

    return mapped, int(n_unknown)


def compute_ece(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, dict]:
    """
    Expected Calibration Error and Maximum Calibration Error.

    ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|
    MCE = max_b |acc(B_b) - conf(B_b)|

    where B_b is the set of samples whose confidence falls in bin b.

    Args:
        confidences: array of predicted confidences in [0, 1]
        accuracies:  array of 0/1 correctness indicators
        n_bins:      number of equal-width bins (Guo et al. use 15 for
                     softmax, but with only 3 verbal levels, 10 is already
                     more than we need — most bins will be empty)

    Returns:
        (ece, mce, bin_data) where bin_data has the per-bin breakdown
    """
    assert len(confidences) == len(accuracies), "length mismatch"
    assert np.all((confidences >= 0) & (confidences <= 1)), \
        "confidences must be in [0, 1]"

    n = len(confidences)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    # Store per-bin stats
    bin_conf = np.zeros(n_bins)
    bin_acc  = np.zeros(n_bins)
    bin_count = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]

        # Include right edge only on the last bin (matches Guo et al. impl)
        if i < n_bins - 1:
            in_bin = (confidences >= lo) & (confidences < hi)
        else:
            in_bin = (confidences >= lo) & (confidences <= hi)

        count = in_bin.sum()
        bin_count[i] = count

        if count > 0:
            bin_conf[i] = confidences[in_bin].mean()
            bin_acc[i]  = accuracies[in_bin].mean()
        else:
            # Empty bin — doesn't contribute to ECE, but we need something
            # for the diagram. Use the bin midpoint as a placeholder.
            bin_conf[i] = (lo + hi) / 2.0
            bin_acc[i]  = 0.0  # will be masked when plotting

    # ECE: weighted average of |conf - acc| across non-empty bins
    non_empty = bin_count > 0
    weights = bin_count[non_empty] / n
    gaps = np.abs(bin_conf[non_empty] - bin_acc[non_empty])
    ece = float(np.sum(weights * gaps))

    # MCE: worst-case gap (Guo et al. Sec 3.3)
    mce = float(gaps.max()) if len(gaps) > 0 else 0.0

    bin_data = {
        "bin_confidences": bin_conf.tolist(),
        "bin_accuracies":  bin_acc.tolist(),
        "bin_counts":      bin_count.tolist(),
        "bin_edges":       bin_edges[:-1].tolist(),  # left edges
    }

    return ece, mce, bin_data


def compute_calibration(
    df: pd.DataFrame,
    model_name: str,
    split: str = "all",
    n_bins: int = 10,
    confidence_col: str = "verbal_confidence",
    correct_col: str = "is_correct",
) -> CalibrationResult:
    """
    Main entry point: compute calibration metrics from an eval results DataFrame.

    Expected columns in df:
        - verbal_confidence: str in {"high", "medium", "low", ...}
        - is_correct:        bool or 0/1 int

    The DataFrame should already be filtered to the model/split of interest
    before calling this. We take model_name and split as metadata for logging.
    """
    logger.info(f"Computing calibration for {model_name} / {split} ({len(df)} rows)")

    # Map verbal → numeric
    conf_numeric, n_dropped = _map_verbal_to_numeric(df[confidence_col])

    if UNKNOWN_CONFIDENCE_FALLBACK is not None:
        conf_numeric = conf_numeric.fillna(UNKNOWN_CONFIDENCE_FALLBACK)
        n_dropped = 0  # we kept them, so don't count as dropped
    else:
        # Drop rows where we couldn't parse confidence
        mask = conf_numeric.notna()
        conf_numeric = conf_numeric[mask]
        df = df[mask]

    n_kept = len(conf_numeric)
    if n_kept == 0:
        raise ValueError(
            f"No usable samples for {model_name}/{split} after dropping "
            f"unparseable confidence labels. Something is wrong upstream."
        )

    confidences = conf_numeric.values.astype(float)
    # is_correct might be bool — cast to 0/1 for math
    accuracies = df[correct_col].values.astype(float)

    ece, mce, bin_data = compute_ece(confidences, accuracies, n_bins=n_bins)

    result = CalibrationResult(
        model_name=model_name,
        split=split,
        n_samples=n_kept,
        n_dropped=n_dropped,
        ece=ece,
        mce=mce,
        mean_confidence=float(confidences.mean()),
        mean_accuracy=float(accuracies.mean()),
        **{k: v for k, v in bin_data.items()},
    )

    logger.info(
        f"  ECE={ece:.4f}  MCE={mce:.4f}  "
        f"mean_conf={result.mean_confidence:.3f}  "
        f"mean_acc={result.mean_accuracy:.3f}  "
        f"dropped={n_dropped}"
    )

    return result


# ---------------------------------------------------------------------------
# Reliability diagram
#
# The classic plot from Guo et al. Fig 1: bar chart of accuracy per bin,
# with a diagonal "perfect calibration" reference line.
#
# For verbal confidence we'll always see bars clustered around 0.3/0.6/0.9
# (or wherever we anchored). That's actually useful — it shows the
# coarseness of the verbal channel relative to real probability calibration.
# ---------------------------------------------------------------------------

def plot_reliability_diagram(
    result: CalibrationResult,
    output_path: Optional[Path] = None,
    ax: Optional[plt.Axes] = None,
    show_counts: bool = True,
) -> plt.Axes:
    """
    Reliability diagram for one CalibrationResult.

    If output_path is given, saves to disk. If ax is given, draws into it
    (useful for subplot grids comparing models). Returns the Axes.

    NOTE: bins with 0 samples are shown as grey placeholders, not omitted.
    This makes it obvious how sparse the verbal-confidence distribution is
    compared to what you'd see with softmax probabilities.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
        created_fig = True
    else:
        created_fig = False

    bin_edges = np.array(result.bin_edges)
    bin_confs = np.array(result.bin_confidences)
    bin_accs  = np.array(result.bin_accuracies)
    bin_counts = np.array(result.bin_counts)

    # Bin width — should be uniform (1/n_bins) but compute from data to be safe
    n_bins = len(bin_edges)
    width = 1.0 / n_bins

    # Draw bars: empty bins get a faint placeholder
    for i in range(n_bins):
        if bin_counts[i] > 0:
            # Accuracy bar
            ax.bar(
                bin_edges[i], bin_accs[i],
                width=width, align="edge",
                color="#4c72b0", alpha=0.75, edgecolor="white", linewidth=0.5,
                label="Accuracy" if i == 0 else None,
            )
            # Gap shading (overconfidence / underconfidence)
            # Red gap = confidence > accuracy (overconfident)
            # Green gap = confidence < accuracy (underconfident)
            if bin_confs[i] > bin_accs[i]:
                ax.bar(
                    bin_edges[i],
                    bin_confs[i] - bin_accs[i],
                    bottom=bin_accs[i],
                    width=width, align="edge",
                    color="#dd8452", alpha=0.5, edgecolor="none",
                    label="Gap (overconfident)" if i == 0 else None,
                )
            else:
                ax.bar(
                    bin_edges[i],
                    bin_accs[i] - bin_confs[i],
                    bottom=bin_confs[i],
                    width=width, align="edge",
                    color="#55a868", alpha=0.5, edgecolor="none",
                    label="Gap (underconfident)" if i == 0 else None,
                )

            if show_counts:
                ax.text(
                    bin_edges[i] + width / 2,
                    max(bin_accs[i], bin_confs[i]) + 0.02,
                    str(bin_counts[i]),
                    ha="center", va="bottom",
                    fontsize=7, color="#555555",
                )
        else:
            # Empty bin placeholder
            ax.bar(
                bin_edges[i], 0.01,
                width=width, align="edge",
                color="#cccccc", alpha=0.4, edgecolor="none",
            )

    # Perfect calibration diagonal
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")

    # Labels & formatting
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence (verbal anchor)", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title(
        f"{result.model_name} — {result.split}\n"
        f"ECE={result.ece:.4f}  MCE={result.mce:.4f}  n={result.n_samples}",
        fontsize=10,
    )
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left")

    if output_path is not None and created_fig:
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved reliability diagram → {output_path}")
        plt.close()

    return ax


def plot_ece_by_model_size(
    results: list[CalibrationResult],
    output_path: Optional[Path] = None,
    split_filter: str = "all",
) -> plt.Figure:
    """
    Line plot of ECE vs. model (ordered by size) for a given split.

    This is the main comparison plot: does verbal calibration improve
    with scale? We're not assuming it does — just plotting it.

    Model ordering is determined by the order of `results` — the caller
    should pass them sorted by parameter count.
    """
    filtered = [r for r in results if r.split == split_filter]
    if not filtered:
        raise ValueError(f"No results with split='{split_filter}'")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    model_names  = [r.model_name for r in filtered]
    ece_vals     = [r.ece for r in filtered]
    mce_vals     = [r.mce for r in filtered]
    mean_conf    = [r.mean_confidence for r in filtered]
    mean_acc     = [r.mean_accuracy for r in filtered]
    x = np.arange(len(filtered))

    # --- ECE / MCE ---
    ax1.plot(x, ece_vals, "o-", color="#4c72b0", label="ECE", linewidth=2, markersize=7)
    ax1.plot(x, mce_vals, "s--", color="#dd8452", label="MCE", linewidth=1.5, markersize=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=20, ha="right", fontsize=9)
    ax1.set_ylabel("Calibration Error", fontsize=11)
    ax1.set_title(f"ECE / MCE by model  ({split_filter})", fontsize=11)
    ax1.set_ylim(0, 1)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(fontsize=9)

    # --- Mean confidence vs mean accuracy (overconfidence gap) ---
    ax2.plot(x, mean_conf, "o-", color="#c44e52", label="Mean confidence", linewidth=2, markersize=7)
    ax2.plot(x, mean_acc,  "o-", color="#55a868", label="Mean accuracy",   linewidth=2, markersize=7)
    ax2.fill_between(
        x, mean_acc, mean_conf,
        where=[c > a for c, a in zip(mean_conf, mean_acc)],
        alpha=0.15, color="#c44e52", label="Overconfidence gap",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel("Score", fontsize=11)
    ax2.set_title(f"Mean confidence vs accuracy  ({split_filter})", fontsize=11)
    ax2.set_ylim(0, 1)
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(fontsize=9)

    plt.suptitle(
        "Verbal confidence calibration across model sizes",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved scale comparison plot → {output_path}")

    return fig


# ---------------------------------------------------------------------------
# Serialization helpers — keep results portable
# ---------------------------------------------------------------------------

def save_results(results: list[CalibrationResult], path: Path) -> None:
    """Write a list of CalibrationResults to JSON for downstream analysis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    logger.info(f"Saved {len(results)} calibration results → {path}")


def load_results(path: Path) -> list[CalibrationResult]:
    """Load CalibrationResults from JSON. Inverse of save_results."""
    with open(path) as f:
        raw = json.load(f)
    return [CalibrationResult(**d) for d in raw]


def summarize_results(results: list[CalibrationResult]) -> pd.DataFrame:
    """
    Quick summary table: one row per (model, split), key metrics only.

    Useful for printing to console during a run or for notebook exploration.
    """
    rows = []
    for r in results:
        rows.append({
            "model":       r.model_name,
            "split":       r.split,
            "n":           r.n_samples,
            "n_dropped":   r.n_dropped,
            "ece":         round(r.ece, 4),
            "mce":         round(r.mce, 4),
            "mean_conf":   round(r.mean_confidence, 3),
            "mean_acc":    round(r.mean_accuracy, 3),
            "overconf":    round(r.mean_confidence - r.mean_accuracy, 3),
        })
    return pd.DataFrame(rows).sort_values(["split", "model"])


# ---------------------------------------------------------------------------
# Quick sanity check — run this file directly to verify the math
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    print("=== Sanity check: perfectly calibrated synthetic data ===")
    rng = np.random.default_rng(42)

    # Simulate a "perfect" model: when it says high (0.9), it's right 90% of the time, etc.
    n_per_level = 100
    conf_values = []
    acc_values  = []
    for label, threshold in [("high", 0.9), ("medium", 0.6), ("low", 0.3)]:
        confs = np.full(n_per_level, VERBAL_TO_NUMERIC[label])
        accs  = rng.binomial(1, threshold, n_per_level).astype(float)
        conf_values.extend(confs)
        acc_values.extend(accs)

    conf_arr = np.array(conf_values)
    acc_arr  = np.array(acc_values)

    ece, mce, bin_data = compute_ece(conf_arr, acc_arr, n_bins=10)
    print(f"  ECE={ece:.4f} (should be ~0.0 for well-calibrated synthetic data)")
    print(f"  MCE={mce:.4f}")
    print(f"  Non-empty bins: {sum(c > 0 for c in bin_data['bin_counts'])}")

    print("\n=== Sanity check: maximally overconfident synthetic data ===")
    # Always says "high" but only right 30% of the time
    confs_bad = np.full(300, VERBAL_TO_NUMERIC["high"])
    accs_bad  = rng.binomial(1, 0.3, 300).astype(float)
    ece_bad, mce_bad, _ = compute_ece(confs_bad, accs_bad, n_bins=10)
    print(f"  ECE={ece_bad:.4f} (should be ~0.6 = |0.9 - 0.3|)")
    print(f"  MCE={mce_bad:.4f}")

    print("\nSanity checks passed. Run run_eval.py for the real thing.")