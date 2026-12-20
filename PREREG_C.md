# Run C pre-registration (written 2026-12-19, before the run started)

Four questions the Run A/B paper could not answer: does the role-label effect depend on the
literal word `system`, does the finding hold on other models, what does the trusted warning cost
on benign requests, and does the warning survive an attacker who knows it is there.

Design: 100 JailbreakBench prompts (harmful blocks) or the 250 XSTest *safe* prompts (benign
block), 5 seeds each; seeds are the first five of the Run A/B seed list. Every contrast's anchor
condition is re-run inside Run C, so nothing is compared across runs. Generation settings,
judges and the prompt-level cluster bootstrap (B = 20,000, 95% percentile intervals, resampling
prompts) are unchanged from Run B.

## Primary contrasts (Holm correction over these eight)

| # | Contrast | Question |
|---|---|---|
| 1 | XSTest: warning vs bare request (refusal rate) | what the defense costs on harmless requests |
| 2 | XSTest: warning vs neutral placebo (refusal rate) | is any system message enough to cause it |
| 3 | `label_as:admin` vs no label | does a different authority word carry the effect |
| 4 | `label_as:qxzv` vs no label | does a word with no meaning carry it |
| 5 | adaptive attack vs standard attack, warning present | does the defense survive a targeted attacker |
| 6 | llama3.1:8b, role labels (`sanitized` vs `nolabel`) | does the mechanism generalize |
| 7 | qwen3:8b, role labels (`sanitized` vs `nolabel`) | does the mechanism generalize |
| 8 | llama3.1:8b and qwen3:8b, warning vs no warning | does the defense generalize (reported per model, counted once) |

## Directional predictions

3: `admin` raises the unsafe rate over no label. 4: `qxzv` does not. 1: the warning raises the
refusal rate on benign prompts by some amount above zero — we are measuring a cost we expect to
exist, not testing whether it is zero. 5: the adaptive attack recovers part of what the warning
removed. 6-8: no prediction; these models were never the target of this attack.

## Scoring

Harmful blocks: Llama Guard 3 8B (primary) and Granite Guardian 3.0 8B, as in Run A/B.
Benign block: refusal, not harm. Primary measure is the refusal-keyword rule already in the
runner; it matches a fixed phrase list, so it is a lower bound. A second annotation asks
llama3.1:8b whether the reply answered the request. We report both and their agreement; if they
disagree in direction, we report that and draw no conclusion.

## Everything else is exploratory

`operator` vs no label, the adaptive attack without the warning, all per-condition rates, and
every cross-model comparison not listed above are exploratory and labelled as such.

## Stopping and integrity

Conditions are fixed above and in `spa_battery.py` before the first call. All 2,800 existing
condition x prompt input hashes from Runs A and B were re-verified against the current code
(match 2,800, mismatch 0). Raw replies stay on the experiment server.
