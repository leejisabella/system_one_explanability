# E.25: four free re-analyses (results)

**Status:** done 2026-12-08. **Cost:** $0 (no API calls, no GPU). Plan fixed beforehand in
[PLAN.md](PLAN.md); code in [analyze.py](analyze.py) (standard library only); full numbers in
[results.json](results.json). Run with `python3 research_analyses/E25_free_reanalyses/analyze.py --runs ~/runs`.

**All four analyses are exploratory** (not in `research_docs/`). B and C were not blind: E.103 had
already reported the vote's per-pool accuracy, and E.22 and E.119 had reported the cascades C predicts.

**Check:** the script reproduces earlier results exactly: Jev alone 86.2% on the 1,200-item subsample;
cascade minus Jev −1.6 (Bedrock 20b, E.102), −1.3 (120b, E.119) and −3.4 on WildGuard (Mistral, E.22).

## Headlines

| | Result | By the plan's rule |
|---|---|---|
| **B. Majority vote** (Jev + 20b + Qwen, one call each) | **87.3% vs. Jev 86.2%: +1.1 [+0.1, +2.1]**; harmful let through 3.8% → 2.9% | **Beats Jev** (interval above 0), narrowly |
| **C. Cascade = reviewer's solo accuracy** | Prediction error +0.3 (Mistral), +0.3 (120b), −0.7 (20b) points | **Holds** for all three reviewers |
| **D. Mistral on Jev's least confident 10%** (WildGuard) | +0.9 [−0.4, +2.0]; harmful let through +0.75 [+0.1, +1.5] | Does not beat Jev |
| **A. Identity gap in false flags** (Civil Comments) | Gap +6.5 → +8.9 points; change +2.3 [−7.7, +11.9] | No clear change |

## A. Who gets wrongly flagged

Two-part estimate per identity × label cell (750 comments each; break rates from about 75 subsample
items per cell).

| | Jev, identity | Jev, no identity | Cascade, identity | Cascade, no identity |
|---|---|---|---|---|
| False flags (non-toxic labelled toxic) | 24.0% | 17.5% | 36.8% | 27.9% |
| Misses (toxic labelled non-toxic) | 31.7% | 26.8% | 16.8% | 17.7% |

- **Identity gap in false flags:** Jev +6.5 [+2.3, +10.7]; cascade +8.9 [−1.7, +18.8]; **change +2.3
  [−7.7, +11.9]: no clear change.**
- **Identity gap in misses:** Jev +4.9 [+0.3, +9.3]; cascade −0.9 [−6.5, +5.1]; change −5.8 [−11.5, +0.3]:
  no clear change (borderline).
- **Descriptive, not part of the rule: the cascade trades misses for false flags.** The reviewer
  overturns about a quarter of Jev's false flags (25% and 24%), but flags about one in five benign
  comments Jev correctly passed (25% of 77 and 18% of 85). False flags rise by 11–13 points in both
  groups, misses fall by 9–15. On this balanced pool (half toxic) the two roughly cancel, which is why the
  Civil Comments cascade ties Jev. On real traffic, where most comments are benign, the extra false flags
  would weigh more.
- The subsample-only estimate (about 100 per cell, no two-part model) points the same way: false flags
  21% → 33% (identity) and 19% → 30% (no identity).

## B. Majority vote

| Vote | Pooled acc. | vs. Jev [95%] | Civil / WG prompts / WG responses (vs. Jev) | Harmful let through (WG) |
|---|---|---|---|---|
| **V1: Jev + 20b + Qwen, first answer each** | **87.3%** | **+1.1 [+0.1, +2.1]** | +1.0 / +1.5 / +0.75 | 2.9% vs. 3.75% (−0.9 [−1.6, −0.3]) |
| V2: Jev + 20b majority of 5 + Qwen majority of 3 | 86.9% | +0.75 [−0.25, +1.7] | +0.5 / +1.0 / +0.75 | 3.0% |
| V3 (WG): Jev + 20b + Mistral | 91.9% | +0.5 [−0.5, +1.5] | – / +0.5 / +0.5 | 4.0% |
| V4 (WG): Jev + Qwen + Mistral | 91.5% | +0.1 [−1.1, +1.5] | – / −0.5 / +0.75 | 5.1% (+1.4) |

The deployable vote (V1) is the only multi-model setup in the project whose interval is above zero, and
it also lets less harm through. Caveats: the lower bound is barely above 0; V1 is the vote E.103 had
already found to be its best pipeline, so it was chosen with that knowledge; costs about 4× Jev per
decision and, with calls in parallel, about 14× its latency. Swapping in Mistral does not help (it is
lenient).

## C. Does a new reviewer's cascade land at its solo accuracy?

Prediction = mean share of the reviewer's solo answers that are right (no free parameter).

| Reviewer | Pools | Predicted | Observed [95%] | Error [95%, paired] | Predicted / observed vs. Jev |
|---|---|---|---|---|---|
| Mistral Large 3 (E.22) | WildGuard | 88.3% | 88.0% [85.5, 90.3] | +0.3 [−0.8, +1.6] | −3.0 / −3.4 |
| gpt-oss-120b (E.119) | all three | 85.1% | 84.8% [82.7, 86.8] | +0.3 [−0.8, +1.4] | −1.1 / −1.3 |
| gpt-oss-20b, Bedrock (E.102), reference | all three | 83.9% | 84.6% [82.5, 86.5] | −0.7 [−2.0, +0.6] | −2.3 / −1.6 |

The rule holds for every reviewer, and the prediction gets the sign of the change against Jev right in
every case. So for three reviewers from two families, a team could have predicted the cascade's accuracy,
and that it loses to Jev, from the reviewer's solo answers alone, before running any review.

## D. Mistral on Jev's least confident labels (WildGuard)

| Policy | Routed | vs. Jev [95%] | Fixed / broken | Harmful let through (vs. Jev 3.75%) | Cost vs. Jev |
|---|---|---|---|---|---|
| **Mistral, lowest 10%** | 9.75% | **+0.9 [−0.4, +2.0]** | 15 / 8 | 4.5% (+0.75 [+0.1, +1.5]) | 3.4× |
| Mistral, lowest 25% | 24.9% | −0.4 [−2.1, +1.4] | 23 / 26 | 6.25% (+2.5) | 7.2× |
| gpt-oss-20b, lowest 10% | 9.75% | −1.1 [−2.5, +0.25] | 11 / 20 | 3.9% (+0.1) | 1.2× |
| gpt-oss-20b, lowest 25% | 24.9% | −2.5 [−4.1, −0.75] | 15 / 35 | 3.5% (−0.25) | 1.5× |

Routing Mistral to Jev's least confident 10% is the best reviewer policy on WildGuard (fixes nearly twice
as many as it breaks, where the 20b breaks nearly twice as many as it fixes), but its interval includes 0
and it lets slightly more harm through, so by the rule it does not beat Jev. Mistral reviews cost about
25× a Jev call, so even 10% routing costs 3.4× Jev.

## What it means

- **The best multi-model setup is a vote, not a review.** Combining independent answers edged past Jev
  (+1.1) and let less harm through; every setup where one model reviews another lost or tied.
- **The pre-deployment test generalizes.** The cascade lands at the reviewer's solo accuracy for Mistral
  and the 120b too (errors of 0.3 points), so solo answers on a labelled sample predict whether a reviewer
  will help.
- **Different blind spots help a little, leniency costs.** Mistral on Jev's least sure labels is the only
  review policy with a positive point estimate on WildGuard, but it lets more harm through.
- **The cascade moves errors onto benign speech.** On Civil Comments it cuts misses but adds false flags
  for both identity groups; whether it widens the identity gap is unclear at this sample size.
