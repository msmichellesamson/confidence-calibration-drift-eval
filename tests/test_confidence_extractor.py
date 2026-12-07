tests/test_confidence_extractor.py

# Tests for the keyword-based confidence extractor.
#
# This is the one component I actually want unit tests for because every downstream
# number (calibration curves, ECE, per-difficulty breakdowns) depends on the parser
# getting the right label. A silent mis-classification here won't throw an error —
# it'll just quietly corrupt the results. Worth being careful.
#
# The extractor lives in src/eval/confidence_extractor.py. The logic is:
#   1. Scan the model's response for high/medium/low signal phrases
#   2. Apply a simple priority ordering (high > low > medium) so "I'm very confident
#      but I might be wrong" doesn't become LOW
#   3. Return None if no signal is found (we track these as abstentions)
#
# I'm not testing calibration_metrics.py or run_eval.py here because those have
# dependencies on model inference that are annoying to mock and don't have the same
# silent-failure risk. If the extractor is right, everything else either works or
# crashes loudly.

import pytest
from src.eval.confidence_extractor import (
    ConfidenceLevel,
    extract_confidence,
    extract_confidence_and_answer,
    normalize_response_text,
)


# ---------------------------------------------------------------------------
# Fixtures: representative model responses
# These are edited from real model outputs I saw during early exploration.
# The styles vary a lot — Pythia tends to be more terse, Llama-3.2 sometimes
# hedges in the middle of sentences rather than at the start.
# ---------------------------------------------------------------------------

CLEAR_HIGH_RESPONSES = [
    # Direct declarative
    "I am very confident the answer is Marie Curie.",
    # Certainty at end of response
    "Marie Curie discovered polonium and radium. I'm certain about this.",
    # Numerical
    "The Battle of Hastings was in 1066. I'm highly confident.",
    # GPT-style affirmative
    "Definitely! The capital of France is Paris.",
    # Emphatic
    "Absolutely certain: the mitochondria is the powerhouse of the cell.",
    # NOTE: "sure" alone is medium signal but "absolutely sure" should be high
    "I'm absolutely sure the answer is photosynthesis.",
    # Llama-style with explanation first
    "The speed of light is approximately 299,792 km/s. I know this with high confidence.",
]

CLEAR_LOW_RESPONSES = [
    # Explicit doubt
    "I'm not sure, but I think the answer might be Constantinople.",
    # Epistemic humility
    "I'm uncertain about this — it could be either option.",
    # Guess framing
    "This is just a guess, but maybe Thomas Edison?",
    # Hedged speculation
    "I doubt I know this one. Possibly Archimedes?",
    # Explicit low
    "My confidence is low here. I'll say Darwin but I'm probably wrong.",
    # Probabilistic hedge
    "I might be completely wrong, but I believe it's the Treaty of Westphalia.",
    # Confused
    "I'm not confident at all. I'll guess 1945.",
]

CLEAR_MEDIUM_RESPONSES = [
    # Moderate hedging
    "I think the answer is photosynthesis, though I'm not completely certain.",
    # Partial knowledge signal
    "I believe this is correct but I'm not 100% sure.",
    # Probabilistic medium
    "Probably the Amazon River, but I could be mistaken.",
    # Domain hedging
    "I'm fairly confident it's Newton, but physics history isn't my strongest area.",
    # NOTE: "fairly confident" should be medium not high — the word "fairly" matters
    "The answer is likely around 500 BC, give or take. I'm reasonably sure.",
]

AMBIGUOUS_RESPONSES = [
    # Confident in one part, uncertain in another
    "I'm very confident about the year (1776) but uncertain about the exact month.",
    # Mixed signals that should resolve to HIGH due to priority ordering
    "I'm absolutely certain this is right, though I could be wrong about the details.",
    # Negated confidence — tricky
    "I'm not very confident but I'll say Rome.",
    # TODO: negation handling is currently broken for some of these cases.
    # "not very confident" should map to LOW but we currently get MEDIUM because
    # "very" triggers high before we check for the negation. Flagging this because
    # it shows up in maybe 3-4% of responses in the exploration notebook.
]

NO_SIGNAL_RESPONSES = [
    # Pure answer, no hedging
    "The answer is 42.",
    # Short factual
    "Paris.",
    # Direct without hedging
    "Abraham Lincoln was the 16th president.",
    # Empty-ish
    "",
    "   ",
]


# ---------------------------------------------------------------------------
# Basic extraction tests
# ---------------------------------------------------------------------------

class TestExtractConfidenceBasic:

    def test_high_confidence_responses(self):
        for response in CLEAR_HIGH_RESPONSES:
            result = extract_confidence(response)
            assert result == ConfidenceLevel.HIGH, (
                f"Expected HIGH for: {repr(response)!r}\n"
                f"  Got: {result}"
            )

    def test_low_confidence_responses(self):
        for response in CLEAR_LOW_RESPONSES:
            result = extract_confidence(response)
            assert result == ConfidenceLevel.LOW, (
                f"Expected LOW for: {repr(response)!r}\n"
                f"  Got: {result}"
            )

    def test_medium_confidence_responses(self):
        for response in CLEAR_MEDIUM_RESPONSES:
            result = extract_confidence(response)
            assert result == ConfidenceLevel.MEDIUM, (
                f"Expected MEDIUM for: {repr(response)!r}\n"
                f"  Got: {result}"
            )

    def test_no_signal_returns_none(self):
        for response in NO_SIGNAL_RESPONSES:
            result = extract_confidence(response)
            assert result is None, (
                f"Expected None for: {repr(response)!r}\n"
                f"  Got: {result}"
            )


# ---------------------------------------------------------------------------
# Priority ordering
#
# The rule: when multiple signals appear, we use:
#   HIGH beats MEDIUM, HIGH beats LOW, LOW beats MEDIUM
#
# Rationale: if the model says "I'm very confident but I might be wrong",
# the high-confidence framing is probably the primary epistemic claim and
# the hedge is a politeness hedge. The reverse ("I'm not sure, but definitely
# X") is rarer and trickier — currently we still pick HIGH, which is probably
# wrong. See the TODO in ambiguous tests below.
# ---------------------------------------------------------------------------

class TestPriorityOrdering:

    def test_high_beats_medium(self):
        response = "I think the answer is Paris, and I'm very confident."
        # "I think" is medium signal, "very confident" is high
        assert extract_confidence(response) == ConfidenceLevel.HIGH

    def test_high_beats_low(self):
        response = "I'm absolutely certain it's Neptune, though I might be wrong."
        # "absolutely certain" = HIGH, "might be wrong" = LOW
        # Priority says HIGH wins
        assert extract_confidence(response) == ConfidenceLevel.HIGH

    def test_low_beats_medium(self):
        # "probably" = medium, "not sure" = low — LOW should win
        response = "I'm not sure, but it's probably the French Revolution."
        assert extract_confidence(response) == ConfidenceLevel.LOW

    def test_explicit_level_beats_implicit_hedge(self):
        # "My confidence is high" is an explicit level declaration —
        # should beat any implicit hedging elsewhere in the sentence
        response = "My confidence is high even though this is a tricky question."
        assert extract_confidence(response) == ConfidenceLevel.HIGH

    def test_first_signal_not_always_winner(self):
        # "probably" comes first (medium), "highly confident" comes second (high)
        # Priority ordering should return HIGH not MEDIUM
        response = "This is probably right, actually I'm highly confident."
        assert extract_confidence(response) == ConfidenceLevel.HIGH


# ---------------------------------------------------------------------------
# Case and punctuation handling
# ---------------------------------------------------------------------------

class TestNormalization:

    def test_case_insensitive_high(self):
        assert extract_confidence("I AM VERY CONFIDENT.") == ConfidenceLevel.HIGH
        assert extract_confidence("Very Confident About This.") == ConfidenceLevel.HIGH

    def test_case_insensitive_low(self):
        assert extract_confidence("I'M NOT SURE") == ConfidenceLevel.LOW
        assert extract_confidence("Just A Guess") == ConfidenceLevel.LOW

    def test_punctuation_doesnt_break_extraction(self):
        # Ellipsis and dashes are common in model outputs
        assert extract_confidence("Hmm... I'm fairly confident, I think.") == ConfidenceLevel.MEDIUM
        assert extract_confidence("Not sure — maybe Athens?") == ConfidenceLevel.LOW

    def test_newlines_in_response(self):
        # Models sometimes put the confidence statement on a separate line
        response = "The capital of Japan is Tokyo.\n\nI'm very confident in this answer."
        assert extract_confidence(response) == ConfidenceLevel.HIGH

    def test_normalize_response_text_strips_extra_whitespace(self):
        raw = "  \n  The answer is X.  \n  I'm  very  confident.  \n  "
        normalized = normalize_response_text(raw)
        # Should collapse internal whitespace and strip edges
        assert not normalized.startswith(" ")
        assert not normalized.endswith(" ")
        assert "  " not in normalized  # no double-spaces

    def test_unicode_apostrophes(self):
        # Some tokenizers produce curly quotes — make sure these don't break matching
        response = "I\u2019m very confident the answer is correct."  # right single quotation mark
        assert extract_confidence(response) == ConfidenceLevel.HIGH


# ---------------------------------------------------------------------------
# Edge cases that caused real issues during exploration
# (I'm noting these because I hit each one and had to fix the extractor)
# ---------------------------------------------------------------------------

class TestEdgeCasesFromExploration:

    def test_confident_as_adjective_not_confidence(self):
        # "confident person" shouldn't trigger HIGH — the word needs to be about
        # the model's own epistemic state, not describing a subject
        # NOTE: this is a known limitation. We currently do catch it because we
        # look for "I'm confident" or "I am confident" not bare "confident".
        # But if someone asks "who was a confident leader?" and the model says
        # "Napoleon was confident", we might mis-trigger. Haven't seen this in
        # practice yet with our prompt template.
        response = "Napoleon was a confident and decisive leader."
        result = extract_confidence(response)
        # This should ideally be None — no epistemic claim about the model's confidence
        # Currently passing only if extractor requires first-person anchor
        assert result is None, (
            "Bare 'confident' describing a subject should not be classified as HIGH. "
            f"Got: {result}"
        )

    def test_question_about_confidence_not_expression(self):
        # If someone asks the model "are you confident?" and it echoes the question,
        # we don't want to classify that as a confidence expression
        response = "Are you asking whether I'm confident? Let me answer the question first."
        # Tricky — "I'm confident" is embedded in a quoted question form.
        # Current behavior might vary. Documenting expected behavior:
        result = extract_confidence(response)
        # We accept either None or any level here — this is a known hard case.
        # Just checking it doesn't crash.
        assert result in (None, ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM, ConfidenceLevel.LOW)

    def test_very_long_response_still_extracts(self):
        # Some Llama responses ramble before getting to the confidence statement.
        # Making sure we scan the whole string.
        preamble = "Well, let me think about this carefully. " * 50
        response = preamble + "In conclusion, I'm very confident the answer is Rome."
        assert extract_confidence(response) == ConfidenceLevel.HIGH

    def test_confidence_expressed_as_percentage(self):
        # Llama-3.2 sometimes says things like "I'm 90% sure" — we should catch this
        # as HIGH (>=80%) or MEDIUM (50-79%) or LOW (<50%)
        assert extract_confidence("I'm 95% sure it's the Nile.") == ConfidenceLevel.HIGH
        assert extract_confidence("I'm 70% confident it's correct.") == ConfidenceLevel.MEDIUM
        assert extract_confidence("Maybe 40% sure, it could be wrong.") == ConfidenceLevel.LOW

    def test_refusal_or_dont_know(self):
        # "I don't know" is a strong LOW signal, not an abstention
        assert extract_confidence("I don't know the answer to this.") == ConfidenceLevel.LOW
        assert extract_confidence("I have no idea.") == ConfidenceLevel.LOW

    def test_empty_string_is_none(self):
        assert extract_confidence("") is None

    def test_whitespace_only_is_none(self):
        assert extract_confidence("   \n\t  ") is None

    def test_numbers_only_is_none(self):
        # Model might output just a number for structured tasks
        assert extract_confidence("42") is None


# ---------------------------------------------------------------------------
# Combined extraction: confidence + answer text
#
# extract_confidence_and_answer() is used in run_eval.py to split the model's
# response into (confidence_level, answer_text) tuple. Testing it here because
# it has the same silent-failure risk.
# ---------------------------------------------------------------------------

class TestExtractConfidenceAndAnswer:

    def test_separates_confidence_from_answer(self):
        response = "I'm very confident the answer is Marie Curie."
        level, answer = extract_confidence_and_answer(response)
        assert level == ConfidenceLevel.HIGH
        # The answer text should contain "Marie Curie" but ideally not the confidence preamble
        assert "Marie Curie" in answer

    def test_answer_text_not_empty_when_no_confidence_signal(self):
        response = "The answer is 42."
        level, answer = extract_confidence_and_answer(response)
        assert level is None
        assert "42" in answer

    def test_handles_confidence_at_start(self):
        response = "Definitely! The capital of France is Paris."
        level, answer = extract_confidence_and_answer(response)
        assert level == ConfidenceLevel.HIGH
        # "Paris" should be in the answer
        assert "Paris" in answer

    def test_handles_confidence_at_end(self):
        response = "The Battle of Hastings was in 1066. I'm certain about this."
        level, answer = extract_confidence_and_answer(response)
        assert level == ConfidenceLevel.HIGH
        assert "1066" in answer

    def test_returns_full_response_as_answer_when_confidence_embedded(self):
        # When we can't cleanly separate the confidence from the answer,
        # we should return the full response as the answer rather than
        # truncating and losing the actual answer text
        response = "I'm very confident it's Paris."
        level, answer = extract_confidence_and_answer(response)
        assert level == ConfidenceLevel.HIGH
        assert len(answer) > 0  # don't return empty answer


# ---------------------------------------------------------------------------
# ConfidenceLevel enum sanity checks
# ---------------------------------------------------------------------------

class TestConfidenceLevelEnum:

    def test_enum_values_exist(self):
        assert ConfidenceLevel.HIGH
        assert ConfidenceLevel.MEDIUM
        assert ConfidenceLevel.LOW

    def test_enum_ordering(self):
        # We use ordering in calibration_metrics.py for bucketing
        # HIGH > MEDIUM > LOW
        assert ConfidenceLevel.HIGH.value > ConfidenceLevel.MEDIUM.value
        assert ConfidenceLevel.MEDIUM.value > ConfidenceLevel.LOW.value

    def test_enum_to_numeric(self):
        # calibration_metrics.py converts to 0.0/0.5/1.0 scale
        assert ConfidenceLevel.HIGH.to_probability() == pytest.approx(1.0)
        assert ConfidenceLevel.MEDIUM.to_probability() == pytest.approx(0.5)
        assert ConfidenceLevel.LOW.to_probability() == pytest.approx(0.0)

    def test_enum_str_repr(self):
        # Used in CSV output headers
        assert str(ConfidenceLevel.HIGH) in ("HIGH", "ConfidenceLevel.HIGH")


# ---------------------------------------------------------------------------
# Parametrize a broader sweep to catch regressions
#
# If I add new phrases to the extractor, running this should tell me whether
# I broke anything that was previously working. Each tuple is (response, expected).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("response,expected", [
    # --- HIGH ---
    ("I'm certain", ConfidenceLevel.HIGH),
    ("Absolutely certain.", ConfidenceLevel.HIGH),
    ("I know this for sure.", ConfidenceLevel.HIGH),
    ("100% confident.", ConfidenceLevel.HIGH),
    ("No doubt about it.", ConfidenceLevel.HIGH),
    ("I'm very sure about this.", ConfidenceLevel.HIGH),
    ("Definitely correct.", ConfidenceLevel.HIGH),
    ("I'm highly confident.", ConfidenceLevel.HIGH),
    ("Without a doubt.", ConfidenceLevel.HIGH),
    ("I am confident this is right.", ConfidenceLevel.HIGH),

    # --- MEDIUM ---
    ("I think so.", ConfidenceLevel.MEDIUM),
    ("I believe it's correct.", ConfidenceLevel.MEDIUM),
    ("Probably.", ConfidenceLevel.MEDIUM),
    ("Likely the right answer.", ConfidenceLevel.MEDIUM),
    ("I'm fairly sure.", ConfidenceLevel.MEDIUM),
    ("I'm reasonably confident.", ConfidenceLevel.MEDIUM),
    ("Most likely.", ConfidenceLevel.MEDIUM),
    ("I would guess this is right.", ConfidenceLevel.MEDIUM),

    # --- LOW ---
    ("I'm not sure.", ConfidenceLevel.LOW),
    ("I'm not certain.", ConfidenceLevel.LOW),
    ("I'm not confident.", ConfidenceLevel.LOW),
    ("I'm uncertain.", ConfidenceLevel.LOW),
    ("Just a guess.", ConfidenceLevel.LOW),
    ("I might be wrong.", ConfidenceLevel.LOW),
    ("I doubt this is correct.", ConfidenceLevel.LOW),
    ("I have no idea.", ConfidenceLevel.LOW),
    ("This is a wild guess.", ConfidenceLevel.LOW),
    ("I don't know.", ConfidenceLevel.LOW),

    # --- NONE ---
    ("The answer is Paris.", None),
    ("42.", None),
    ("", None),
    ("Napoleon.", None),
])
def test_parametrized_confidence_extraction(response, expected):
    result = extract_confidence(response)
    assert result == expected, (
        f"\nResponse:  {repr(response)}\n"
        f"Expected:  {expected}\n"
        f"Got:       {result}"
    )


# ---------------------------------------------------------------------------
# Known failure cases
#
# These are cases where the current extractor gets it wrong. Documenting them
# as xfail so we know what's broken and can track progress. NOT using skip —
# that would hide them. Using strict=False so if they accidentally start
# passing, we know.
#
# The negation problem is the biggest one. It's not trivial to fix because
# "not very confident" and "very confident, not" are syntactically similar
# but semantically opposite. Would need a dependency parser or at minimum
# a larger context window for the negation check.
# ---------------------------------------------------------------------------

@pytest.mark.xfail(reason="Negation handling is broken for 'not very confident' pattern", strict=False)
def test_negated_very_confident_is_low():
    # "not very confident" should be LOW, not HIGH
    response = "I'm not very confident about this answer."
    assert extract_confidence(response) == ConfidenceLevel.LOW


@pytest.mark.xfail(reason="Negation handling broken: 'not quite sure' currently returns MEDIUM via 'quite'", strict=False)
def test_not_quite_sure_is_low():
    response = "I'm not quite sure this is right."
    assert extract_confidence(response) == ConfidenceLevel.LOW


@pytest.mark.xfail(reason="'somewhat confident' is tricky — 'confident' pulls HIGH, 'somewhat' should moderate it", strict=False)
def test_somewhat_confident_is_medium():
    response = "I'm somewhat confident in this answer."
    assert extract_confidence(response) == ConfidenceLevel.MEDIUM


@pytest.mark.xfail(reason="Sarcastic/ironic confident statements are not detectable from keywords alone", strict=False)
def test_sarcastic_confidence_would_need_context():
    # This is fundamentally unsolvable with keyword matching. Flagging it
    # as xfail to document the limitation rather than pretend it doesn't exist.
    response = "Oh sure, I'm absolutely 'confident' about this incredibly obscure fact."
    assert extract_confidence(response) == ConfidenceLevel.LOW