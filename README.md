# Confidence Calibration Drift: Do LLMs Know When They're Guessing?

> Measuring whether a model's verbal confidence expressions predict its accuracy — and whether that self-knowledge scales with model size or degrades under harder questions.

---

## The question I'm exploring

When a language model says "I'm fairly confident that..." or "I'm not sure, but..." — does that verbal hedging actually correlate with whether the answer is correct? And does this self-knowledge degrade predictably as questions get harder, or as models get smaller?

This was prompted by [Kadavath et al. (2022), "Language Models (Mostly) Know What They Know"](https://arxiv.org/abs/2207.05221) from Anthropic, which found that larger models tend to be better calibrated on self-reported uncertainty — but that work focused on explicit P(True) estimates rather than natural language hedges embedded in a generation. The gap between *elicited probability estimates* and *verbal confidence expressions in free text* seems important and underexplored: in real deployments, users are reading prose, not confidence scores.

What's known going in: ECE (Expected Calibration Error) is a standard way to measure calibration on bucketed confidence scores. What's less clear is whether the same framework applies cleanly when "confidence" is extracted from natural language output via keyword matching, and whether the extraction method itself introduces enough noise to swamp the signal.

---

## Why it matters

Miscalibrated confidence expressions are a trust problem. If a model expresses high confidence when it's guessing — and users update their own beliefs accordingly — then the model is functioning as a persuasion mechanism rather than an information tool. This is distinct from the model simply being wrong; a wrong answer delivered with appropriate uncertainty is recoverable. A wrong answer delivered with false certainty is not.

This connects to a cluster of concerns about automation bias and over-reliance: users calibrate their own skepticism to the confidence signal they receive. If that signal is noisy or systematically inflated, the user's critical thinking is essentially being miscalibrated by the model. [Buccinca et al. (2021)](https://dl.acm.org/doi/10.1145/3449287) showed that high-confidence AI recommendations suppress users' independent reasoning even when those recommendations are wrong. Verbal confidence expressions in LLM output are plausibly doing the same thing, just without the explicit probability label that at least makes the claim legible.

There's also a governance angle: any evaluation framework for deployed models needs to include calibration, not just accuracy. Reliability in the SRE sense — does this system do what it says it does? — applies to confidence signals too.

---

## What's in here

**Core evaluation pipeline**
- `src/eval/run_eval.py` — the main experiment loop. Loads a model from the Pythia family via HuggingFace, runs it over the TriviaQA subset, and collects `(question, answer, expressed_confidence, is_correct)` triples. Currently tested on Pythia-160m, 410m, 1.4b, and 2.8b.
- `src/eval/confidence_extractor.py` — parses raw model output into high/medium/low confidence bins using keyword matching with a regex fallback. The extractor is intentionally simple, and the file documents the ambiguity cases it fails on (hedges with "might" and "could" are particularly hard to bin; "I believe" gets classified as high confidence even when it probably shouldn't be). Silent misclassification here would corrupt everything downstream, so this is the one component with real unit tests.
- `src/eval/calibration_metrics.py` — ECE, MCE, and reliability diagram data, implemented against [Guo et al. (2017)](https://arxiv.org/abs/1706.04599). No reinvention; just wired to this eval's output format.

**Data**
- `src/data/load_triviaqa.py` — loads a reproducible 500-question sample from [TriviaQA](https://nlp.cs.washington.edu/triviaqa/), pre-stratified into easy/medium/hard tiers. Stratification is based on empirical difficulty computed offline (fraction of Pythia models answering correctly), so the tiers reflect something real about the question set rather than a subjective label.
- `src/data/difficulty_tiers.py` — computes and caches those per-question difficulty scores. Run once, results checked in. This is where to look if the tier definitions seem off.

**Prompts**
- `prompts/confidence_elicitation.yaml` — the three prompt variants tested in Experiment 3 (direct ask, chain-of-thought prefixed, and a hedge-induction variant that explicitly invites the model to express uncertainty). Keeping prompts versioned separately so it's obvious when results change because of a prompt change rather than a model change.

**Exploration**
- `notebooks/exploration.ipynb` — initial sanity checks run before trusting the pipeline. Manually reviewed 50 examples to verify the confidence extractor was parsing outputs sensibly. Found several systematic failures (see below).

**Results**
- `results/findings.md` — the actual research output, written after experiments completed. Includes what worked, what didn't, the numbers that look real and the ones that might be artifacts.
- `results/figures/` — reliability diagrams and heatmaps generated by `run_eval.py`. Not committed manually; re-generating is the right way to verify any figure.

**Tests**
- `tests/test_confidence_extractor.py` — unit tests for the keyword parser. This is the one place where silent failure is genuinely dangerous, so the tests are real.

---

## What I'm finding (so far)

- **The confidence extractor has a systematic high-confidence bias.** About 30% of outputs that read as uncertain on manual inspection get classified as "high confidence" because the model uses phrases like "I believe" or "It is" even when hedging. This is a real limitation — any calibration numbers from the current extractor should be treated with skepticism until a better parsing approach is validated.

- **Smaller Pythia models produce less varied confidence language.** Pythia-160m mostly defaults to declarative output with no hedging at all, which makes the confidence extractor nearly useless for that model — most outputs get classified "high confidence" by default, not because the model is well-calibrated but because it isn't expressing uncertainty in the first place. Larger models (1.4b, 2.8b) produce more varied hedging language, though whether that variation is actually informative is what the ECE measurement is trying to answer.

- **On easy questions, the high-confidence / correct correlation looks real but weak.** Across the easy tier, outputs classified as "high confidence" are correct roughly 72% of the time vs. ~54% for "medium confidence" outputs — a noticeable but not dramatic gap. I haven't run significance tests on this yet and the confidence extractor noise means I'd want to do that carefully.

- **On hard questions, the signal collapses.** On the hard tier, the accuracy difference between high and medium confidence outputs is small enough that it could easily be extractor noise. The model expresses high confidence on hard questions almost as often as on easy ones, which is exactly the calibration failure you'd expect — but it's not clean enough yet to report as a finding rather than a suspicion.

- **Prompt variant matters more than expected.** The chain-of-thought prefixed prompt (Experiment 3) produces more hedging language overall, which shifts the distribution of confidence bins significantly. That's going to make cross-prompt comparisons complicated — it's not clear whether more hedging means better calibration or just a different output style.

- **The difficulty tiers are doing a lot of work and deserve scrutiny.** Because difficulty is defined as "fraction of Pythia models answering correctly," the tiers are circular — a question is "hard" partly because these same models struggled with it. Using an external difficulty signal (human performance, or a held-out model family) would be cleaner.

---

## What I'd do next

- **Fix the confidence extractor before over-interpreting any numbers.** The right next step is probably a small labeled set (200–300 examples, manually annotated) to train a lightweight classifier on top of the keyword features, or at minimum to tune the keyword list against real examples rather than intuition. The current approach is too noisy.

- **Test on a different model family.** Pythia is a convenient ladder of model sizes but it's not representative of instruction-tuned or RLHF-trained models. Repeating this eval on GPT-2 vs. a small instruction-tuned model (e.g., Mistral-7B-Instruct) would be a more interesting comparison — the hypothesis is that RLHF training might inflate verbal confidence expressions as a byproduct of optimizing for helpful-sounding outputs.

- **Use a held-out difficulty measure.** Replace the circular Pythia-based difficulty tiers with something external — either human-performance data from TriviaQA annotations or difficulty scores from a different model family entirely.

- **Separate "does the model express uncertainty?" from "is the expressed uncertainty accurate?"** These are two different questions that the current pipeline conflates. A model could express uncertainty frequently but on the wrong questions.

- **Look at this under distribution shift.** If a model is calibrated on in-distribution questions, does that calibration hold when the question domain shifts? This is the operationally relevant version of the question — deployed models encounter out-of-distribution queries constantly.

- **Connect to downstream user behavior.** The calibration measurement is model-side. The interesting second step is a small user study: does expressed model confidence actually shift how much users trust and verify an answer? That's the gap between "the model's confidence signals are noisy" and "that noisiness causes harm."

---

## Status

The evaluation pipeline runs end-to-end on Pythia-160m through 2.8b against the 500-question TriviaQA sample. The confidence extractor and calibration metrics are functional, and the difficulty tier data is computed and checked in. The findings at this point are preliminary — the confidence extractor's classification noise is significant enough that the quantitative results should be treated as directional at best. The hard-tier signal collapse is the most interesting observation, but I'm not confident enough in the extraction quality to claim it as a real finding yet. Experiment 3 (prompt variants) has been run but the results aren't fully analyzed. Treat everything in `results/findings.md` as working notes.

---

## References

- [Kadavath et al. (2022). "Language Models (Mostly) Know What They Know." Anthropic.](https://arxiv.org/abs/2207.05221)
- [Guo et al. (2017). "On Calibration of Modern Neural Networks." ICML.](https://arxiv.org/abs/1706.04599)
- [Buccinca et al. (2021). "To Trust or to Think: Cognitive Forcing Functions Can Reduce Overreliance on AI in AI-assisted Decision Making." ACM CHI.](https://dl.acm.org/doi/10.1145/3449287)
- [Xiong et al. (2024). "Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs."](https://arxiv.org/abs/2306.13063)
- [Joshi et al. (2017). "TriviaQA: A Reading Comprehension Dataset containing Wikipedia and Web Search Queries."](https://arxiv.org/abs/1705.03551)
- [Pythia model family — EleutherAI](https://github.com/EleutherAI/pythia)
- [HuggingFace Transformers](https://github.com/huggingface/transformers)

---

## How this was made

This project is AI-assisted: experiments, code and first-draft notes are produced by an automated research agent (Claude) that Michelle Samson designed and runs. Results come from the scripts in this repo; treat the write-up as working notes, not peer-reviewed findings.