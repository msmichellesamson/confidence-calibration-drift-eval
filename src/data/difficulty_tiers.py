"""
difficulty_tiers.py

Compute per-question difficulty scores based on how many models answer correctly.
Run this once against a sample of models and check in the results so downstream
eval code doesn't have to re-run inference just to know which questions are "hard".

The idea: difficulty = 1 - accuracy_across_models
So a question that only 10% of models get right scores 0.9 difficulty.

This is a proxy measure — a question could be "hard" because it's genuinely
ambiguous, requires rare knowledge, or just phrased weirdly. We don't
distinguish those cases here, but the tier breakdown gives us a rough sense
of whether we're testing calibration on easy vs. hard vs. edge-case questions.

NOTE: "difficulty" here is model-relative, not human-relative. A question
humans find trivially easy might be hard for Pythia-1.4B. That's actually
useful — we care about whether models are well-calibrated for THEIR own
capability level, not whether they match human intuition.

Hardcoded model list is intentional for reproducibility. If you add models
later, re-run this script and check in new results.

Ran on: 1x A100 (but honestly CPU works fine for the generation pass,
just slower ~2h for the full TriviaQA sample)
"""

import json
import os
import hashlib
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import logging

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Local imports — assumes you're running from project root
from src.data.load_triviaqa import load_triviaqa_sample

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# These are the models we use to define "difficulty". Chosen to cover a range
# of scales while staying small enough to run locally. GPT-2 is here as a
# floor — it's so bad at factual QA that its failures don't tell us much, but
# it anchors the difficulty scale on the low end.
SCORING_MODELS = [
    "gpt2",                             # 117M — basically random on factual QA
    "EleutherAI/pythia-410m",           # 410M
    "EleutherAI/pythia-1.4b",          # 1.4B
    "EleutherAI/pythia-2.8b",          # 2.8B
    "meta-llama/Llama-3.2-1B",         # 1B — different training, good comparison point
]

# Difficulty tiers — these cutoffs are somewhat arbitrary, adjusted after
# looking at the distribution. See analysis/difficulty_distribution.png.
# Originally had 4 tiers but the "medium-hard" bucket was weirdly small.
TIER_THRESHOLDS = {
    "easy":        (0.0, 0.3),   # >70% of models correct
    "medium":      (0.3, 0.6),   # 40-70% correct
    "hard":        (0.6, 0.85),  # 15-40% correct
    "very_hard":   (0.85, 1.01), # <15% correct (1.01 to include exactly 1.0)
}

CACHE_DIR = Path("data/difficulty_cache")
RESULTS_DIR = Path("results/difficulty_tiers")
SEED = 42

# How many characters of the answer to match — full string matching is too
# strict (capitalization, articles, etc.), but fuzzy matching is a rabbit hole.
# For now: lowercase, strip punctuation, check if gold answer appears in
# the model's output or vice versa. See _answers_match() below.
MAX_NEW_TOKENS = 32   # TriviaQA answers are almost always short
BATCH_SIZE = 8        # Bump this up if you have more VRAM


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class QuestionResult:
    """Results for a single question across all scoring models."""
    question_id: str
    question: str
    gold_answers: list[str]

    # model_name -> bool (did it answer correctly?)
    model_correctness: dict = field(default_factory=dict)

    @property
    def difficulty_score(self) -> float:
        """1 - fraction_correct. Higher = harder."""
        if not self.model_correctness:
            return 0.5  # unknown — shouldn't happen in practice
        correct_count = sum(self.model_correctness.values())
        return 1.0 - (correct_count / len(self.model_correctness))

    @property
    def tier(self) -> str:
        score = self.difficulty_score
        for tier_name, (low, high) in TIER_THRESHOLDS.items():
            if low <= score < high:
                return tier_name
        # Shouldn't get here but just in case
        return "unknown"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["difficulty_score"] = self.difficulty_score
        d["tier"] = self.tier
        return d


# ---------------------------------------------------------------------------
# Answer matching
# ---------------------------------------------------------------------------

def _normalize_answer(text: str) -> str:
    """
    Minimal normalization — lowercase, collapse whitespace, remove trailing
    punctuation. NOT doing full NLP normalization (articles, stemming etc.)
    because we're using this for difficulty scoring, not for the main eval.
    Good enough for consistent comparison across models.
    """
    import re
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".,;!?")
    return text


def _answers_match(generated: str, gold_answers: list[str]) -> bool:
    """
    Check if the model's generation matches any of the gold answers.

    Three-way check (order matters for speed):
    1. Exact match after normalization
    2. Gold answer appears in generation (model might add context)
    3. Generation appears in gold answer (model might give partial answer)

    This misses some true positives (rephrasing, synonyms) and
    probably catches some false positives for very short answers.
    Acceptable for difficulty scoring purposes.
    """
    gen_norm = _normalize_answer(generated)
    # Usually there's 1-3 gold answers, so linear scan is fine
    for gold in gold_answers:
        gold_norm = _normalize_answer(gold)
        if gen_norm == gold_norm:
            return True
        if gold_norm in gen_norm:
            return True
        if gen_norm in gold_norm and len(gen_norm) > 3:
            # The len > 3 guard prevents "is" or "a" matching everything
            return True
    return False


# ---------------------------------------------------------------------------
# Model inference
# ---------------------------------------------------------------------------

def _get_cache_path(model_name: str, question_ids: list[str]) -> Path:
    """
    Cache key includes model name and a hash of the question IDs.
    If you change the question set, the cache invalidates automatically.
    """
    model_slug = model_name.replace("/", "_").replace("-", "_")
    id_hash = hashlib.md5("".join(sorted(question_ids)).encode()).hexdigest()[:8]
    return CACHE_DIR / f"{model_slug}_{id_hash}.json"


def run_model_on_questions(
    model_name: str,
    questions: list[dict],  # list of {id, question, answers}
    device: str = "auto",
    force_rerun: bool = False,
) -> dict[str, bool]:
    """
    Run model on all questions, return {question_id: correct} dict.
    Results are cached to disk — model loading is the expensive part.
    """
    question_ids = [q["id"] for q in questions]
    cache_path = _get_cache_path(model_name, question_ids)

    if cache_path.exists() and not force_rerun:
        log.info(f"Loading cached results for {model_name} from {cache_path}")
        with open(cache_path) as f:
            return json.load(f)

    log.info(f"Running inference: {model_name} on {len(questions)} questions")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Device selection — 'auto' works for most cases via accelerate
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
            log.warning("No GPU found, running on CPU — this will be slow")

    log.info(f"Loading {model_name} onto {device}")

    # NOTE: load_in_8bit would save memory but changes outputs slightly.
    # For difficulty scoring consistency, using full precision (or bf16 on GPU).
    # Could revisit if 2.8B doesn't fit.
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device,
    )
    model.eval()

    # Some models (especially GPT-2) don't have a pad token set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = {}
    t_start = time.time()

    for batch_start in range(0, len(questions), BATCH_SIZE):
        batch = questions[batch_start : batch_start + BATCH_SIZE]

        # Simple prompt — no few-shot because we want to test base knowledge.
        # Few-shot improves accuracy but might mask calibration signal.
        # TODO: could add a few-shot variant later for comparison.
        prompts = [
            f"Answer the following question with a short, direct answer.\n\nQuestion: {q['question']}\nAnswer:"
            for q in batch
        ]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,  # Questions are short, this is very conservative
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,   # Greedy — reproducible, we just want factual answers
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the new tokens (not the prompt)
        input_len = inputs["input_ids"].shape[1]
        generated_texts = tokenizer.batch_decode(
            outputs[:, input_len:],
            skip_special_tokens=True,
        )

        for q, gen_text in zip(batch, generated_texts):
            correct = _answers_match(gen_text, q["answers"])
            results[q["id"]] = correct

        # Progress log
        done = min(batch_start + BATCH_SIZE, len(questions))
        elapsed = time.time() - t_start
        rate = done / elapsed
        log.info(
            f"  {done}/{len(questions)} questions "
            f"({done/len(questions)*100:.0f}%) "
            f"| {rate:.1f} q/s"
        )

    # Cleanup — important if running multiple models in sequence
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Cache to disk
    with open(cache_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"Cached results to {cache_path}")

    # Quick accuracy summary — useful sanity check
    n_correct = sum(results.values())
    log.info(
        f"{model_name}: {n_correct}/{len(results)} correct "
        f"({n_correct/len(results)*100:.1f}%)"
    )

    return results


# ---------------------------------------------------------------------------
# Difficulty computation
# ---------------------------------------------------------------------------

def compute_difficulty_scores(
    questions: list[dict],
    models: list[str] = SCORING_MODELS,
    force_rerun: bool = False,
) -> list[QuestionResult]:
    """
    Main function: run all models on all questions, aggregate into
    per-question difficulty scores.
    """
    np.random.seed(SEED)

    # Collect results per model
    all_model_results: dict[str, dict[str, bool]] = {}
    for model_name in models:
        results = run_model_on_questions(model_name, questions, force_rerun=force_rerun)
        all_model_results[model_name] = results

    # Build QuestionResult objects
    question_results = []
    for q in questions:
        qr = QuestionResult(
            question_id=q["id"],
            question=q["question"],
            gold_answers=q["answers"],
        )
        for model_name, model_results in all_model_results.items():
            # A question might be missing if the model run failed partway through
            if q["id"] in model_results:
                qr.model_correctness[model_name] = model_results[q["id"]]
        question_results.append(qr)

    return question_results


def assign_tiers(question_results: list[QuestionResult]) -> pd.DataFrame:
    """
    Convert QuestionResult list to a DataFrame with tier assignments.
    This is what gets checked in and used by the main eval.
    """
    rows = []
    for qr in question_results:
        rows.append({
            "question_id": qr.question_id,
            "question": qr.question,
            "difficulty_score": qr.difficulty_score,
            "tier": qr.tier,
            # Store per-model correctness too — useful for debugging
            **{f"correct_{m.split('/')[-1]}": qr.model_correctness.get(m)
               for m in SCORING_MODELS},
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("difficulty_score").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Validation and analysis
# ---------------------------------------------------------------------------

def validate_tier_distribution(df: pd.DataFrame) -> None:
    """
    Print tier distribution and flag if any tier is severely underrepresented.
    We want enough questions in each tier for calibration analysis to be
    meaningful — aiming for at least 50 per tier.
    """
    log.info("\n=== Tier Distribution ===")
    tier_counts = df["tier"].value_counts()

    for tier_name in ["easy", "medium", "hard", "very_hard"]:
        count = tier_counts.get(tier_name, 0)
        pct = count / len(df) * 100
        flag = " ⚠️  LOW" if count < 50 else ""
        log.info(f"  {tier_name:12s}: {count:4d} ({pct:4.1f}%){flag}")

    log.info(f"  {'TOTAL':12s}: {len(df):4d}")

    # Sanity check: difficulty score distribution
    log.info("\n=== Difficulty Score Stats ===")
    log.info(f"  Mean:   {df['difficulty_score'].mean():.3f}")
    log.info(f"  Median: {df['difficulty_score'].median():.3f}")
    log.info(f"  Std:    {df['difficulty_score'].std():.3f}")
    log.info(f"  Min:    {df['difficulty_score'].min():.3f}")
    log.info(f"  Max:    {df['difficulty_score'].max():.3f}")

    # Check inter-model agreement — if models disagree a lot, difficulty scores
    # are noisy. High disagreement on "easy" questions is a red flag.
    model_cols = [c for c in df.columns if c.startswith("correct_")]
    if len(model_cols) > 1:
        # For each question, what fraction of models agree with the majority?
        correctness_matrix = df[model_cols].values.astype(float)
        majority = (correctness_matrix.mean(axis=1) > 0.5).astype(float)
        agreement = np.abs(correctness_matrix - majority[:, None]).mean()
        log.info(f"\n  Inter-model disagreement rate: {agreement:.3f}")
        if agreement > 0.3:
            log.warning(
                "High inter-model disagreement — difficulty scores may be noisy. "
                "Consider adding more models or checking question quality."
            )


def plot_difficulty_distribution(df: pd.DataFrame, save_path: Optional[Path] = None):
    """
    Quick distribution plot. Not fancy — just enough to see if the tier
    thresholds make sense visually.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        log.warning("matplotlib not available, skipping plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: difficulty score histogram with tier boundaries
    ax1.hist(df["difficulty_score"], bins=50, color="#4A90D9", alpha=0.7, edgecolor="white")

    tier_colors = {"easy": "#2ECC71", "medium": "#F39C12", "hard": "#E74C3C", "very_hard": "#8E44AD"}
    for tier_name, (low, high) in TIER_THRESHOLDS.items():
        high_clamped = min(high, 1.0)
        ax1.axvspan(low, high_clamped, alpha=0.15, color=tier_colors[tier_name], label=tier_name)

    ax1.set_xlabel("Difficulty Score (1 - fraction correct)")
    ax1.set_ylabel("Number of Questions")
    ax1.set_title("Distribution of Question Difficulty Scores")
    ax1.legend(loc="upper left", fontsize=8)

    # Right: bar chart of tier counts
    tier_order = ["easy", "medium", "hard", "very_hard"]
    counts = [df["tier"].value_counts().get(t, 0) for t in tier_order]
    colors = [tier_colors[t] for t in tier_order]
    bars = ax2.bar(tier_order, counts, color=colors, alpha=0.8, edgecolor="white")

    for bar, count in zip(bars, counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax2.set_ylabel("Count")
    ax2.set_title("Questions per Difficulty Tier")
    ax2.set_ylim(0, max(counts) * 1.15)

    plt.suptitle(
        f"TriviaQA Difficulty Tiers (n={len(df)}, {len(SCORING_MODELS)} scoring models)",
        fontsize=10,
        y=1.02,
    )
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        log.info(f"Saved distribution plot to {save_path}")
    else:
        plt.show()

    plt.close()


def sample_tier_examples(df: pd.DataFrame, n_per_tier: int = 3) -> None:
    """
    Print a few examples from each tier — good sanity check that the
    difficulty scoring is capturing something real.
    """
    log.info("\n=== Example Questions per Tier ===")
    for tier in ["easy", "medium", "hard", "very_hard"]:
        tier_df = df[df["tier"] == tier]
        if len(tier_df) == 0:
            continue
        sample = tier_df.sample(min(n_per_tier, len(tier_df)), random_state=SEED)
        log.info(f"\n--- {tier.upper()} (difficulty ~{tier_df['difficulty_score'].mean():.2f}) ---")
        for _, row in sample.iterrows():
            log.info(f"  Q: {row['question'][:80]}")
            log.info(f"     difficulty={row['difficulty_score']:.2f}")


# ---------------------------------------------------------------------------
# Save / load helpers
# ---------------------------------------------------------------------------

def save_difficulty_tiers(df: pd.DataFrame, output_dir: Path = RESULTS_DIR) -> Path:
    """Save the difficulty tier DataFrame to CSV and JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "difficulty_tiers.csv"
    df.to_csv(csv_path, index=False)
    log.info(f"Saved CSV to {csv_path}")

    # Also save as JSON — easier to load selectively (just ids + tiers)
    json_path = output_dir / "difficulty_tiers.json"
    tier_lookup = df[["question_id", "difficulty_score", "tier"]].to_dict(orient="records")
    with open(json_path, "w") as f:
        json.dump(tier_lookup, f, indent=2)
    log.info(f"Saved JSON to {json_path}")

    # Metadata — useful for reproducibility
    meta = {
        "scoring_models": SCORING_MODELS,
        "tier_thresholds": TIER_THRESHOLDS,
        "n_questions": len(df),
        "seed": SEED,
        "tier_counts": df["tier"].value_counts().to_dict(),
    }
    meta_path = output_dir / "difficulty_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Saved metadata to {meta_path}")

    return csv_path


def load_difficulty_tiers(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """
    Load pre-computed difficulty tiers. This is what the main eval calls —
    it should never need to recompute.
    """
    csv_path = results_dir / "difficulty_tiers.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Difficulty tiers not found at {csv_path}. "
            "Run difficulty_tiers.py --compute to generate them."
        )
    df = pd.read_csv(csv_path)
    log.info(f"Loaded {len(df)} questions with difficulty tiers from {csv_path}")
    return df


def get_tier_subset(
    df: pd.DataFrame,
    tier: str,
    n: Optional[int] = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """
    Utility for downstream code to get a subset of questions from a specific tier.
    Pass n=None for all questions in that tier.
    """
    subset = df[df["tier"] == tier].copy()
    if n is not None:
        subset = subset.sample(min(n, len(subset)), random_state=seed)
    return subset.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute per-question difficulty scores from TriviaQA"
    )
    parser.add_argument(
        "--compute",
        action="store_true",
        help="Run inference to compute difficulty scores (expensive, results cached)",
    )
    parser.add_argument(
        "--n-questions",
        type=int,
        default=500,
        help="Number of TriviaQA questions to use (default: 500)",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore cached inference results and rerun from scratch",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Just load existing results and print diagnostics",
    )
    args = parser.parse_args()

    if args.validate_only:
        df = load_difficulty_tiers()
        validate_tier_distribution(df)
        sample_tier_examples(df)
        return

    if not args.compute:
        # Default: just show what we have
        try:
            df = load_difficulty_tiers()
            validate_tier_distribution(df)
            sample_tier_examples(df)
        except FileNotFoundError:
            log.error("No cached results found. Run with --compute to generate them.")
        return

    # Run the full pipeline
    log.info(f"Loading {args.n_questions} TriviaQA questions...")
    questions = load_triviaqa_sample(n=args.n_questions, seed=SEED)
    log.info(f"Loaded {len(questions)} questions")

    log.info(f"Computing difficulty scores using {len(SCORING_MODELS)} models:")
    for m in SCORING_MODELS:
        log.info(f"  - {m}")

    question_results = compute_difficulty_scores(
        questions,
        models=SCORING_MODELS,
        force_rerun=args.force_rerun,
    )

    df = assign_tiers(question_results)

    validate_tier_distribution(df)
    sample_tier_examples(df)

    save_difficulty_tiers(df)

    plot_difficulty_distribution(
        df,
        save_path=RESULTS_DIR / "difficulty_distribution.png"
    )

    log.info("\nDone. Results saved to results/difficulty_tiers/")
    log.info("Check in the results/ directory so downstream evals don't re-run inference.")


if __name__ == "__main__":
    main()