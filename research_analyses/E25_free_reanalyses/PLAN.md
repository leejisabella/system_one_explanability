# E.25: four free re-analyses (plan, fixed before computing)

**Written 2026-12-08, before any of the numbers below were computed.** No API calls, no GPU. All four
re-use saved outputs from `~/runs` (a copy of `results/runs`). They are **exploratory**: none was
pre-registered in `research_docs/`, so the paper reports them as such, whatever they show.

The results of E.22 (Mistral cascade −3.4 on WildGuard, Mistral alone 89%) and E.119 (120b cascade
85%, alone 86%) were already known when this plan was written. Analysis C is therefore not blind; its
value is that its prediction rule has no free parameter.

## Common rules

- **Items:** E.102's frozen plan (`e102-v1-2026-11-04/plan.jsonl`): gold label, Jev's label and
  confidence, strata, and the 400-item-per-pool random subsample.
- **Rows used:** `status == ok` and `parse_ok`. Missing outcomes are counted and reported.
- **Cascade outcome on an item:** the reviewer's final label in review mode: the `jev_label` review if
  Jev is wrong on the item, the `correct_label` review (which shows Jev's label) if Jev is right. Same
  rule as E.114.
- **Pooled accuracy:** equal-weight mean of the per-pool means on the subsample.
- **Intervals:** paired percentile bootstrap, 2,000 resamples, seed 25, resampling items within each
  pool (within each cell for A).
- **Bedrock gpt-oss-20b** (E.102, reviewer `reviewer`) is the reviewer unless stated, because E.22 and
  E.119 also ran on Bedrock.

## A. Who gets wrongly flagged (Civil Comments, identity mention)

**Question:** does the cascade Jev → gpt-oss-20b narrow or widen the gap in errors between comments
that mention an identity and comments that don't?

- **Groups:** `strata.identity` = `identity` / `no_identity`; 750 comments per identity × label cell.
- **Jev:** error rate per cell, exact, on the full 3,000-item pool.
- **Cascade, two-part estimate per cell:** error = e·(1 − f) + (1 − e)·b, where e is Jev's error rate in
  the cell (full pool), f the share of Jev's wrong labels in the cell that the reviewer fixes (every one
  is reviewed), and b the share of Jev's right labels it breaks, estimated on the cell's subsample items
  where Jev is right (about 75 per cell).
- **Primary measure:** the **false-flag rate** (non-toxic comments labelled toxic). Identity gap =
  rate(identity) − rate(no_identity), for Jev and for the cascade, and the **change in gap** = cascade
  gap − Jev gap, with a 95% interval.
- **Rule:** the cascade *narrows* the gap if the interval for the change is entirely below 0, *widens*
  it if entirely above 0, otherwise *no clear change*.
- **Secondary:** the same for the miss rate (toxic comments labelled non-toxic); and the subsample-only
  estimate (no two-part model).

## B. Majority vote

- **Primary vote (V1):** Jev's label, gpt-oss-20b's first solo answer (`alone`, `sample_index` 0) and
  Qwen3-32B's first solo answer (E.102, `sample_index` 0); the majority of the three. One call per model,
  so it is deployable. If a member's answer is missing, the item takes Jev's label (count reported).
- **Primary measure:** pooled accuracy on the 1,200-item subsample, paired change against Jev alone,
  with a 95% interval. **Rule:** the vote *beats Jev* only if the interval is above 0.
- **Secondary (all reported):** per pool; harmful let through on WildGuard (harmful items labelled
  unharmful, as a share of all subsample items, as in E.22); V2 = Jev + 20b majority of 5 + Qwen majority
  of 3; V3 (WildGuard only) = Jev + 20b first answer + Mistral first answer (E.22); V4 (WildGuard only) =
  Jev + Qwen first answer + Mistral first answer.

## C. Does a new reviewer's cascade land at its solo accuracy?

E.20 found that the reviewer re-decides rather than defers (fitted deference 0), so the cascade is right
about as often as the reviewer alone. This checks that on two reviewers E.20 did not use for fitting.

- **Prediction (no free parameter):** predicted cascade accuracy = the mean, over subsample items, of
  s_i, the share of the reviewer's solo answers that are right on item i (deference d = 0).
- **Reviewers:** Mistral Large 3 (E.22, WildGuard only, up to 3 solo answers) and gpt-oss-120b (E.119,
  all three pools, up to 5). The Bedrock 20b (E.102) is reported as a reference.
- **Observed:** the cascade's pooled accuracy on the same items, with its 95% interval.
- **Rule:** the prediction *holds* for a reviewer if it lies inside the observed cascade's 95% interval.
- **Secondary:** prediction error per pool; the predicted and observed change against Jev alone (does
  the prediction get the sign right?).

## D. Mistral on Jev's least confident 10% only (WildGuard)

- **Cut points:** E.114's 10% cut points, set on Jev's confidence on the training pools (WildGuard
  prompts 0.6867, responses 0.7467). An item is routed if Jev's confidence is below the cut.
- **Routed items** take Mistral's review label (E.22); other items keep Jev's label.
- **Primary measure:** pooled accuracy on the 800-item WildGuard subsample, paired change against Jev
  alone, with a 95% interval. **Rule:** it *beats Jev* only if the interval is above 0, and only if
  harmful content let through rises by at most 1 point (E.22's guard).
- **Secondary:** per pool; fixed and broken counts; the 25% cut; the same 10% policy with the Bedrock
  20b on the same items, for comparison; cost per decision relative to Jev.
