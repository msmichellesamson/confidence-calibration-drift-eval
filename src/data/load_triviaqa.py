src/data/load_triviaqa.py

import os
import json
import hashlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from datasets import load_dataset

# --------------------------------------------------------------------
# TriviaQA loader with pre-stratified difficulty tiers
#
# The goal: a reproducible 500-question sample where "easy / medium /
# hard" reflects empirical model difficulty, not question length or
# category vibes. We compute difficulty offline (see scripts/
# compute_difficulty.py) using Pythia-1.4B accuracy on the full
# validation set, then bin by tertile. That means the tiers are
# model-relative — a question is "hard" because small models get it
# wrong, not because it looks hard to a human. This matters for the
# calibration eval: we want to test whether verbal confidence tracks
# ACTUAL accuracy under difficulty pressure, not stylistic difficulty.
#
# If the difficulty cache doesn't exist, we fall back to a heuristic
# (answer length + question word count) and log a loud warning.
# The heuristic is bad — don't publish results using it without noting
# it in the findings.
# --------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Reproducibility anchor. Don't change this once experiments start —
# downstream calibration curves will shift if the sample changes.
SAMPLE_SEED = 42
N_TOTAL = 500
TIER_SIZES = {"easy": 167, "medium": 167, "hard": 166}  # ~1/3 each, sums to 500

# Where to cache the difficulty-annotated dataset so we're not
# recomputing every run.
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"
DIFFICULTY_CACHE = CACHE_DIR / "triviaqa_difficulty_scores.json"
STRATIFIED_CACHE = CACHE_DIR / "triviaqa_stratified_500.csv"


def _load_raw_triviaqa(split: str = "validation") -> pd.DataFrame:
    """
    Pull TriviaQA (rc.wikipedia subset) from HuggingFace.
    We use rc.wikipedia because the answers are cleaner than the
    unfiltered web version — fewer multi-answer edge cases.
    """
    logger.info("Loading TriviaQA from HuggingFace (rc.wikipedia, %s split)...", split)
    # NOTE: first run will download ~2GB. Subsequent runs use HF cache.
    ds = load_dataset("trivia_qa", "rc.wikipedia", split=split, trust_remote_code=True)

    rows = []
    for item in ds:
        # TriviaQA answers are a dict with 'value' (canonical) and
        # 'aliases' (acceptable variants). We keep both for flexible
        # exact-match scoring later.
        answer_value = item["answer"]["value"]
        answer_aliases = item["answer"].get("aliases", [])

        rows.append(
            {
                "question_id": item["question_id"],
                "question": item["question"],
                "answer": answer_value,
                "answer_aliases": json.dumps(answer_aliases),  # serialize for CSV
            }
        )

    df = pd.DataFrame(rows)
    logger.info("Loaded %d questions from TriviaQA %s split.", len(df), split)
    return df


def _heuristic_difficulty(df: pd.DataFrame) -> pd.Series:
    """
    Fallback difficulty proxy. Longer answers + shorter questions tend
    to be harder for small models in practice, but this is a terrible
    proxy — don't trust it for anything except smoke-testing the pipeline.

    Returns a float score where higher = harder (before normalization).
    """
    logger.warning(
        "Using HEURISTIC difficulty scores — results will not be reliable. "
        "Run scripts/compute_difficulty.py to generate empirical scores."
    )
    answer_len = df["answer"].str.len()
    question_len = df["question"].str.split().str.len()

    # Longer answers are harder; shorter questions give fewer context
    # clues. This is a vibe, not a finding.
    score = answer_len / (question_len + 1)
    return score.rename("difficulty_score")


def _load_difficulty_scores(df: pd.DataFrame) -> pd.Series:
    """
    Load empirical difficulty scores from cache, or fall back to
    heuristic if cache doesn't exist.

    The cache is a JSON mapping question_id -> float, where the float
    is the fraction of Pythia-1.4B runs that got the question WRONG
    (i.e. 0.0 = always correct = easy, 1.0 = always wrong = hard).
    We use Pythia-1.4B as the reference model because it's small,
    reproducible, and representative of the lower end of the size
    range we're evaluating.
    """
    if not DIFFICULTY_CACHE.exists():
        logger.warning(
            "Difficulty cache not found at %s. "
            "Falling back to heuristic. Run scripts/compute_difficulty.py first.",
            DIFFICULTY_CACHE,
        )
        return _heuristic_difficulty(df)

    with open(DIFFICULTY_CACHE) as f:
        score_map = json.load(f)

    # Some question_ids might be missing from the cache if the
    # offline script crashed partway through. Fill with median so
    # we don't silently drop rows.
    scores = df["question_id"].map(score_map)
    n_missing = scores.isna().sum()
    if n_missing > 0:
        logger.warning(
            "%d questions missing from difficulty cache — filling with median. "
            "Re-run compute_difficulty.py if this number is large.",
            n_missing,
        )
        scores = scores.fillna(scores.median())

    logger.info(
        "Difficulty scores loaded. Range: [%.3f, %.3f], mean: %.3f",
        scores.min(),
        scores.max(),
        scores.mean(),
    )
    return scores.rename("difficulty_score")


def _assign_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin questions into easy / medium / hard by tertile of difficulty
    score. Using tertiles (not fixed thresholds) means the tier
    distribution is always balanced even if score distributions shift
    between runs.

    One tricky thing: if the difficulty cache is fresh (empirical),
    tertile bins correspond to roughly 0-33% / 33-66% / 66-100% of
    model failure rate. If it's heuristic, the mapping is noisier.
    """
    tertiles = df["difficulty_score"].quantile([1 / 3, 2 / 3]).values

    def _tier(score):
        if score <= tertiles[0]:
            return "easy"
        elif score <= tertiles[1]:
            return "medium"
        else:
            return "hard"

    df = df.copy()
    df["difficulty_tier"] = df["difficulty_score"].apply(_tier)

    tier_counts = df["difficulty_tier"].value_counts()
    logger.info("Tier distribution before sampling: %s", tier_counts.to_dict())
    return df


def _stratified_sample(df: pd.DataFrame, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """
    Sample TIER_SIZES questions per tier. We sample WITHOUT replacement
    within each tier so each question appears at most once.

    If a tier has fewer questions than requested (shouldn't happen with
    TriviaQA's ~11k validation questions, but defensive), we take all
    available and log a warning.
    """
    rng = np.random.default_rng(seed)
    frames = []

    for tier, n_wanted in TIER_SIZES.items():
        tier_df = df[df["difficulty_tier"] == tier]

        if len(tier_df) < n_wanted:
            logger.warning(
                "Tier '%s' has only %d questions, wanted %d. Taking all.",
                tier,
                len(tier_df),
                n_wanted,
            )
            n_wanted = len(tier_df)

        idx = rng.choice(len(tier_df), size=n_wanted, replace=False)
        frames.append(tier_df.iloc[idx])

    sample = pd.concat(frames, ignore_index=True)

    # Shuffle so eval loop doesn't see all easy then all hard
    sample = sample.sample(frac=1, random_state=seed).reset_index(drop=True)
    logger.info(
        "Final sample: %d questions (%s)",
        len(sample),
        sample["difficulty_tier"].value_counts().to_dict(),
    )
    return sample


def _checksum(df: pd.DataFrame) -> str:
    """
    Cheap reproducibility check — hash the question_id column so we
    can verify the same 500 questions were loaded across runs.
    """
    ids = "|".join(sorted(df["question_id"].tolist()))
    return hashlib.md5(ids.encode()).hexdigest()[:12]


def load_triviaqa_sample(
    split: str = "validation",
    force_recompute: bool = False,
    cache: bool = True,
) -> pd.DataFrame:
    """
    Main entry point. Returns a 500-row DataFrame ready for the eval
    pipeline with columns:
        question_id, question, answer, answer_aliases,
        difficulty_score, difficulty_tier

    Args:
        split: HuggingFace dataset split (default 'validation').
            Don't use 'train' — it's huge and we'd need a different
            sampling strategy.
        force_recompute: Ignore existing stratified cache and recompute.
            Use this if difficulty scores have been updated.
        cache: Save result to STRATIFIED_CACHE for fast re-loading.

    Returns:
        DataFrame with 500 questions, balanced across difficulty tiers.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if STRATIFIED_CACHE.exists() and not force_recompute:
        logger.info("Loading cached stratified sample from %s", STRATIFIED_CACHE)
        df = pd.read_csv(STRATIFIED_CACHE)

        # Verify checksum to catch accidental corruption
        # (e.g. someone edited the CSV manually — yes this happened)
        expected_checksum = None
        checksum_file = STRATIFIED_CACHE.with_suffix(".checksum")
        if checksum_file.exists():
            expected_checksum = checksum_file.read_text().strip()

        actual = _checksum(df)
        if expected_checksum and actual != expected_checksum:
            logger.error(
                "Checksum mismatch! Cache may be corrupted. "
                "Expected %s, got %s. Re-run with force_recompute=True.",
                expected_checksum,
                actual,
            )
            raise ValueError("Stratified sample checksum mismatch — cache corrupted.")

        logger.info("Cache loaded. Checksum: %s. Shape: %s", actual, df.shape)
        return df

    # Full pipeline
    raw = _load_raw_triviaqa(split)
    scores = _load_difficulty_scores(raw)
    raw = raw.assign(difficulty_score=scores.values)
    tiered = _assign_tiers(raw)
    sample = _stratified_sample(tiered)

    if cache:
        sample.to_csv(STRATIFIED_CACHE, index=False)
        checksum = _checksum(sample)
        STRATIFIED_CACHE.with_suffix(".checksum").write_text(checksum)
        logger.info(
            "Saved stratified sample to %s (checksum: %s)", STRATIFIED_CACHE, checksum
        )

    return sample


def describe_sample(df: pd.DataFrame) -> None:
    """
    Quick sanity-check printout. Run this after loading to verify
    the sample looks reasonable before kicking off the full eval.
    """
    print(f"\n{'='*60}")
    print(f"TriviaQA Stratified Sample — {len(df)} questions")
    print(f"{'='*60}")
    print(f"\nTier distribution:")
    print(df["difficulty_tier"].value_counts().sort_index().to_string())

    print(f"\nDifficulty score stats by tier:")
    print(
        df.groupby("difficulty_tier")["difficulty_score"]
        .describe()[["min", "mean", "max", "std"]]
        .round(3)
        .to_string()
    )

    print(f"\nSample questions per tier:")
    for tier in ["easy", "medium", "hard"]:
        tier_df = df[df["difficulty_tier"] == tier]
        row = tier_df.sample(1).iloc[0]
        print(f"\n  [{tier.upper()}] {row['question']}")
        print(f"          Answer: {row['answer']}")
        print(f"          Score:  {row['difficulty_score']:.3f}")

    print(f"\nChecksum: {_checksum(df)}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Quick smoke test — run this file directly to verify the loader works
# python -m src.data.load_triviaqa
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignore cache and recompute stratified sample",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Don't save result to cache (useful for testing)",
    )
    args = parser.parse_args()

    df = load_triviaqa_sample(
        force_recompute=args.force_recompute,
        cache=not args.no_cache,
    )

    describe_sample(df)

    # Spot check: are answers reasonable strings?
    null_answers = df["answer"].isna().sum()
    empty_answers = (df["answer"].str.strip() == "").sum()
    if null_answers > 0 or empty_answers > 0:
        logger.warning(
            "Data quality issue: %d null answers, %d empty answers.",
            null_answers,
            empty_answers,
        )
    else:
        print("Answer quality check: OK (no nulls or empty strings)")

    # Verify tier balance is close to intended
    for tier, expected in TIER_SIZES.items():
        actual_count = (df["difficulty_tier"] == tier).sum()
        if abs(actual_count - expected) > 5:
            logger.warning(
                "Tier '%s' has %d questions, expected ~%d",
                tier,
                actual_count,
                expected,
            )

    print("\nLoader smoke test complete.")