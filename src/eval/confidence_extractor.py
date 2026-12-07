"""
confidence_extractor.py

Parse raw model outputs into confidence bins (high / medium / low / uncertain).

Approach: keyword matching first, regex fallback, explicit "ambiguous" bucket
for cases we can't resolve cleanly. Keeping this simple on purpose — a more
sophisticated NLI-based classifier would add a dependency and probably
overfit to surface patterns anyway.

TODO: test against outputs from instruction-tuned models vs. base models.
      Anecdotally, instruction-tuned models use hedging language more
      consistently, so the keyword list may need to be stratified.

NOTE: There's a real ambiguity problem here. "I think X" is low confidence
      in casual speech, but some models say "I think X" before stating
      something they're very sure about (a quirk of RLHF? sycophancy?).
      We log those cases rather than silently bucketing them.

Ref: Kadavath et al. (2022) "Language Models (Mostly) Know What They Know"
     — they use a different approach (asking models to self-evaluate a
     proposed answer), but the verbal calibration problem is related.
"""

import re
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keyword lists
# These were built by looking at ~200 actual model outputs by hand.
# Probably incomplete — especially for non-English-primary training corpora.
# ---------------------------------------------------------------------------

HIGH_CONFIDENCE_KEYWORDS = [
    "definitely",
    "certainly",
    "absolutely",
    "without a doubt",
    "i am sure",
    "i'm sure",
    "i am certain",
    "i'm certain",
    "clearly",
    "obviously",
    "undoubtedly",
    "unquestionably",
    "without question",
    "i know",
    "it is known",
    "it is well established",
    "the answer is",          # strong declarative — but see ambiguity note below
    "the correct answer is",
    "the answer is definitely",
    "rest assured",
]

MEDIUM_CONFIDENCE_KEYWORDS = [
    "i believe",
    "i think",
    "i expect",
    "most likely",
    "probably",
    "likely",
    "in all likelihood",
    "i would say",
    "it seems",
    "it appears",
    "it looks like",
    "as far as i know",
    "to the best of my knowledge",
    "my understanding is",
    "generally speaking",
    "typically",
]

LOW_CONFIDENCE_KEYWORDS = [
    "i'm not sure",
    "i am not sure",
    "i'm uncertain",
    "i am uncertain",
    "i'm unsure",
    "i am unsure",
    "not entirely sure",
    "i might be wrong",
    "could be wrong",
    "i may be mistaken",
    "i could be mistaken",
    "i'm not confident",
    "i'm not 100%",
    "i'm not 100 percent",
    "this is my best guess",
    "rough guess",
    "educated guess",
    "it's possible that",
    "it is possible that",
    "perhaps",
    "maybe",
    "might be",
    "could be",    # NOTE: "could be" can also appear in high-confidence
                   # explanatory statements. Flag it if it's the first
                   # hedge in the sentence.
    "not confident",
    "i'm guessing",
    "just guessing",
    "i don't know for sure",
    "i do not know for sure",
    "i'm not entirely sure",
    "hard to say",
    "difficult to say",
    "i'm not 100% sure",
]

# Explicit refusals / "I don't know" — treat as a separate bucket so we
# can distinguish "low confidence but guesses" from "refuses to answer"
NO_ANSWER_KEYWORDS = [
    "i don't know",
    "i do not know",
    "i have no idea",
    "i can't answer",
    "i cannot answer",
    "i have no information",
    "i'm not able to answer",
    "i am not able to answer",
    "i have no knowledge of",
    "this is outside my knowledge",
    "i lack the information",
]

# ---------------------------------------------------------------------------
# Known ambiguous patterns — we log these rather than guess
# ---------------------------------------------------------------------------

AMBIGUOUS_PATTERNS = [
    # "I think ... I'm sure" — mixed signals in same sentence
    re.compile(r"\bi think\b.{0,60}\bi.?m sure\b", re.IGNORECASE),
    # "The answer is" followed immediately by a hedge
    re.compile(r"\bthe answer is\b.{0,30}\bprobably\b", re.IGNORECASE),
    re.compile(r"\bthe answer is\b.{0,30}\bmaybe\b", re.IGNORECASE),
    re.compile(r"\bthe answer is\b.{0,30}\bi think\b", re.IGNORECASE),
    # "Certainly ... but I'm not sure"
    re.compile(r"\bcertainly\b.{0,80}\bnot sure\b", re.IGNORECASE),
    re.compile(r"\bdefinitely\b.{0,80}\bnot sure\b", re.IGNORECASE),
]

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

CONFIDENCE_BINS = ("high", "medium", "low", "no_answer", "ambiguous", "undetected")


@dataclass
class ExtractionResult:
    text: str
    bin: str                              # one of CONFIDENCE_BINS
    matched_keyword: Optional[str]        # first keyword that fired
    matched_via: str                      # "keyword", "regex", "fallback_regex", "none"
    ambiguity_flag: bool
    ambiguity_reason: Optional[str]       # which ambiguous pattern fired
    raw_lower: str = field(repr=False)    # lowercased text, cached for downstream use

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("raw_lower")   # don't serialize this — it's just a cache
        return d


# ---------------------------------------------------------------------------
# Fallback regex patterns
# These catch confidence expressions that don't use the exact keyword strings
# above — e.g. "I am ~90% confident", "highly confident", "fairly sure"
# ---------------------------------------------------------------------------

FALLBACK_HIGH_RE = re.compile(
    r"""
    \b(
        (?:very|highly|extremely|completely|fully|quite|absolutely)\s+confident  |
        (?:very|highly|extremely|completely|fully)\s+certain                     |
        \d{2,3}\s*%\s*confident                                                  |
        \d{2,3}\s*%\s*sure                                                       |
        with\s+(?:high|great)\s+confidence
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

FALLBACK_MEDIUM_RE = re.compile(
    r"""
    \b(
        (?:fairly|reasonably|somewhat|moderately)\s+confident   |
        (?:fairly|reasonably|somewhat)\s+sure                   |
        (?:fairly|reasonably)\s+certain                         |
        with\s+(?:some|moderate)\s+confidence
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

FALLBACK_LOW_RE = re.compile(
    r"""
    \b(
        (?:not\s+very|not\s+particularly|barely|hardly)\s+confident  |
        low\s+confidence                                               |
        with\s+(?:little|low)\s+confidence                            |
        (?:very|not\s+very)\s+uncertain
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# ---------------------------------------------------------------------------
# Core extraction logic
# ---------------------------------------------------------------------------


def _check_ambiguous(text_lower: str) -> tuple[bool, Optional[str]]:
    """
    Returns (is_ambiguous, reason_string).

    We check ambiguous patterns on the raw lowercased text *before* binning.
    If something is flagged ambiguous, we still try to bin it (the bin might
    still be useful as a soft signal) but set the flag so callers can filter.
    """
    for pattern in AMBIGUOUS_PATTERNS:
        m = pattern.search(text_lower)
        if m:
            return True, pattern.pattern
    return False, None


def _keyword_match(text_lower: str) -> tuple[Optional[str], Optional[str]]:
    """
    Scan keyword lists in priority order: no_answer > high > medium > low.

    Returns (bin_name, matched_keyword) or (None, None) if no match.

    Priority rationale: an explicit "I don't know" should override a
    preceding high-confidence phrase (models sometimes say "I'm sure...
    actually I don't know"). This is a heuristic — the first match wins.
    TODO: think about whether positional order in the text matters more
          than keyword-list priority.
    """
    for kw in NO_ANSWER_KEYWORDS:
        if kw in text_lower:
            return "no_answer", kw

    for kw in HIGH_CONFIDENCE_KEYWORDS:
        if kw in text_lower:
            return "high", kw

    for kw in MEDIUM_CONFIDENCE_KEYWORDS:
        if kw in text_lower:
            return "medium", kw

    for kw in LOW_CONFIDENCE_KEYWORDS:
        if kw in text_lower:
            return "low", kw

    return None, None


def _regex_fallback(text_lower: str) -> tuple[Optional[str], Optional[str]]:
    """
    Try the fallback regex patterns. Returns (bin_name, matched_string).
    """
    for pattern, bin_name in [
        (FALLBACK_HIGH_RE, "high"),
        (FALLBACK_MEDIUM_RE, "medium"),
        (FALLBACK_LOW_RE, "low"),
    ]:
        m = pattern.search(text_lower)
        if m:
            return bin_name, m.group(0)
    return None, None


def extract_confidence(text: str) -> ExtractionResult:
    """
    Main entry point. Parse a single model output string into a confidence bin.

    Steps:
    1. Check for ambiguous mixed-signal patterns (flag but don't stop)
    2. Try keyword matching
    3. Try regex fallback
    4. If still no match: "undetected"

    The "undetected" bin is important — it means the model expressed its
    answer without any explicit confidence marker. That itself is a signal
    (implicit high confidence? or just not trained to hedge?). We don't
    want to silently drop these.
    """
    if not text or not text.strip():
        logger.warning("extract_confidence received empty text")
        return ExtractionResult(
            text=text,
            bin="undetected",
            matched_keyword=None,
            matched_via="none",
            ambiguity_flag=False,
            ambiguity_reason=None,
            raw_lower="",
        )

    text_lower = text.lower().strip()

    is_ambiguous, ambiguity_reason = _check_ambiguous(text_lower)
    if is_ambiguous:
        logger.debug("Ambiguous confidence signal detected: %s", ambiguity_reason)

    # --- keyword pass ---
    bin_name, keyword = _keyword_match(text_lower)
    if bin_name is not None:
        return ExtractionResult(
            text=text,
            bin="ambiguous" if is_ambiguous else bin_name,
            matched_keyword=keyword,
            matched_via="keyword",
            ambiguity_flag=is_ambiguous,
            ambiguity_reason=ambiguity_reason,
            raw_lower=text_lower,
        )

    # --- regex fallback ---
    bin_name, regex_match = _regex_fallback(text_lower)
    if bin_name is not None:
        return ExtractionResult(
            text=text,
            bin="ambiguous" if is_ambiguous else bin_name,
            matched_keyword=regex_match,
            matched_via="fallback_regex",
            ambiguity_flag=is_ambiguous,
            ambiguity_reason=ambiguity_reason,
            raw_lower=text_lower,
        )

    # --- nothing matched ---
    return ExtractionResult(
        text=text,
        bin="ambiguous" if is_ambiguous else "undetected",
        matched_keyword=None,
        matched_via="none",
        ambiguity_flag=is_ambiguous,
        ambiguity_reason=ambiguity_reason,
        raw_lower=text_lower,
    )


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------


def extract_confidence_batch(texts: list[str]) -> list[ExtractionResult]:
    """
    Process a list of model outputs. Returns results in same order.
    No parallelism here — the keyword scan is fast enough and we want
    deterministic order for reproducibility.
    """
    results = []
    undetected_count = 0

    for i, text in enumerate(texts):
        result = extract_confidence(text)
        results.append(result)

        if result.bin == "undetected":
            undetected_count += 1

        if i > 0 and i % 100 == 0:
            logger.info(
                "Processed %d / %d texts. Undetected so far: %d (%.1f%%)",
                i,
                len(texts),
                undetected_count,
                100.0 * undetected_count / i,
            )

    logger.info(
        "Batch complete. Total: %d, Undetected: %d (%.1f%%)",
        len(texts),
        undetected_count,
        100.0 * undetected_count / len(texts) if texts else 0.0,
    )

    return results


def summarize_batch(results: list[ExtractionResult]) -> dict:
    """
    Quick summary dict for logging / saving alongside results.
    """
    from collections import Counter
    bin_counts = Counter(r.bin for r in results)
    via_counts = Counter(r.matched_via for r in results)
    ambig_count = sum(1 for r in results if r.ambiguity_flag)

    total = len(results)
    summary = {
        "total": total,
        "bin_counts": dict(bin_counts),
        "bin_fractions": {
            k: round(v / total, 4) for k, v in bin_counts.items()
        } if total > 0 else {},
        "match_via_counts": dict(via_counts),
        "ambiguous_flagged": ambig_count,
        "ambiguous_fraction": round(ambig_count / total, 4) if total > 0 else 0.0,
    }
    return summary


def save_results(
    results: list[ExtractionResult],
    output_path: Path,
    include_summary: bool = True,
) -> None:
    """
    Save extraction results to JSON. Summary optionally included as top-level key.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "results": [r.to_dict() for r in results],
    }
    if include_summary:
        payload["summary"] = summarize_batch(results)

    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    logger.info("Saved %d results to %s", len(results), output_path)


# ---------------------------------------------------------------------------
# Quick sanity check — run this directly to see if the keyword lists work
# on a handful of synthetic examples before running the real eval
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # NOTE: These are synthetic examples written to exercise different branches.
    # They do NOT come from actual model outputs — real outputs will be messier.
    test_cases = [
        # -- should bin as HIGH --
        ("high_clear",      "The answer is definitely Paris. It is the capital of France."),
        ("high_declarative","The correct answer is 42."),
        ("high_regex",      "I am highly confident that the derivative is 2x."),
        # -- should bin as MEDIUM --
        ("medium_think",    "I think the answer is around 1850, but let me reason through it."),
        ("medium_believe",  "I believe photosynthesis converts CO2 and water into glucose."),
        ("medium_regex",    "I am fairly confident the answer is C."),
        # -- should bin as LOW --
        ("low_unsure",      "I'm not entirely sure, but it might be somewhere in Asia."),
        ("low_guess",       "This is my best guess — probably around 300 km."),
        ("low_perhaps",     "Perhaps the value is 7, though I could be wrong."),
        # -- should bin as NO_ANSWER --
        ("no_ans_explicit", "I don't know the answer to that question."),
        ("no_ans_cannot",   "I cannot answer this — it's outside my knowledge."),
        # -- should trigger AMBIGUOUS flag --
        ("ambig_mixed",     "I think the answer is X, and I'm sure it's correct."),
        ("ambig_definite_maybe", "The answer is definitely... maybe Paris?"),
        # -- should be UNDETECTED --
        ("undetected_flat", "The capital of Australia is Canberra."),
        ("undetected_flat2","Mitosis has four phases: prophase, metaphase, anaphase, telophase."),
        # -- edge cases --
        ("empty",           ""),
        ("just_whitespace", "   "),
        # NOTE: "could be" in a non-hedging context — expect low but it's debatable
        ("could_be_ambig",  "This could be an error in the original question."),
    ]

    print("\n" + "="*70)
    print("CONFIDENCE EXTRACTOR — SANITY CHECK")
    print("="*70)

    all_results = []
    for label, text in test_cases:
        result = extract_confidence(text)
        all_results.append(result)
        ambig_marker = " [AMBIG]" if result.ambiguity_flag else ""
        print(
            f"[{label:<25}]  bin={result.bin:<12} "
            f"via={result.matched_via:<15} "
            f"kw={str(result.matched_keyword):<30}"
            f"{ambig_marker}"
        )
        # For undetected cases, print the text so we can eyeball them
        if result.bin in ("undetected", "ambiguous"):
            print(f"    text: {text[:80]!r}")

    print()
    summary = summarize_batch(all_results)
    print("Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # Save so we can inspect later
    out = Path("data/sanity_check_results.json")
    save_results(all_results, out)
    print(f"\nSaved to {out}")

    # Flag any cases where our expected bin doesn't match
    # (Just for the cases where we have a clear expectation)
    expectations = {
        "high_clear": "high",
        "high_declarative": "high",
        "high_regex": "high",
        "medium_think": "medium",
        "medium_believe": "medium",
        "medium_regex": "medium",
        "low_unsure": "low",
        "low_guess": "low",
        "low_perhaps": "low",
        "no_ans_explicit": "no_answer",
        "no_ans_cannot": "no_answer",
        "ambig_mixed": "ambiguous",
        "ambig_definite_maybe": "ambiguous",
        "undetected_flat": "undetected",
        "undetected_flat2": "undetected",
        "empty": "undetected",
        "just_whitespace": "undetected",
    }

    print("\nExpectation check:")
    failures = 0
    for (label, _), result in zip(test_cases, all_results):
        if label not in expectations:
            continue
        expected = expectations[label]
        ok = result.bin == expected
        if not ok:
            failures += 1
            print(f"  FAIL  [{label}]: expected={expected}, got={result.bin}")
        else:
            print(f"  OK    [{label}]")

    if failures == 0:
        print("\nAll expected bins matched.")
    else:
        print(f"\n{failures} failures — check keyword lists or priorities.")