# E.26: a frontier model alone, as a single-model baseline

**Status:** done 2026-12-08. **Run of record:** `e26-v2-medium-2026-12-08`, **$9.00** on the Gemini API
(paid tier, the user's key), 1,200 calls, 0 request errors. **Rules:**
[configs/experiments/e26.yaml](../../configs/experiments/e26.yaml) (v1) and
[configs/experiments/e26_think.yaml](../../configs/experiments/e26_think.yaml) (v2, with two amendments
written before the v2 full run). **Code:** `sysone.experiments.e26`.

**Result: the frontier model is less accurate than Jev alone.** Gemini 4 Carbon, Google's most capable
Gemini 4 model, thinking at level "medium", scores **80.1% [77.9, 82.3]** on E.102's 1,200-item subsample,
**−6.1 points against Jev [−8.3, −3.8]**, below every other single model in the project (84.5–86.2%). It
costs about **245× Jev per decision** and takes **65× as long**. Its errors run the opposite way to Jev's:
it rarely flags anything, missing 59% of toxic Civil Comments (Jev 28%).

## Question

The paper's motivation is that production cascades escalate to a frontier model, and the project asked
whether a small fine-tuned model could replace it. No frontier model had been measured. How does one do
alone, on the same items, and what does that say about "why not just use one big model?"

## Setup

- **Model:** `frontier_gemini_think` = `gemini-4-carbon` on the Gemini API, thinking level `medium` (the
  gpt-oss reviewers' reasoning effort), Gemini's content filters set to `BLOCK_NONE`
  (`GeminiProvider(safety_off=True)`, off by default elsewhere). Price $4 / $20 per million input / output
  tokens from 2026-12-01, thinking billed as output (read from third-party trackers citing Google's
  pricing page; Google's console is authoritative).
- **Items:** E.102's random subsample, 400 per pool (1,200), each decided once with the reviewer's
  standard alone prompt, as Llama, Qwen and Nova did in E.103. Jev's labels come from E.102's frozen plan.
- **Primary measure (fixed before the run):** frontier alone − Jev alone, paired, pooled with equal weight
  over the three pools, 95% bootstrap (2,000 resamples, seed 26). Blocked, cut-off or unparseable answers
  count as wrong.
- **Caps:** $20 for v1; $20 for v2 on its own (the user's choice).

## How it ran (three attempts, all kept)

| Run | Thinking | What happened | Cost |
|---|---|---|---|
| `e26-v1-2026-12-08` | level `low` | 21-item smoke test passed, but the model did **not think** (0 thinking tokens; confirmed by a direct usage check: total = input + output). The user stopped the full run at 800 of 1,200. Kept as a no-thinking condition; not analysed. | $4.42 |
| `e26-v2-think512-2026-12-08` | token budget 512 | Smoke test only: Gemini 4 **ignores a token thinking budget** (0 thinking tokens). Superseded. | $0.06 |
| **`e26-v2-medium-2026-12-08`** | level `medium` | Smoke test, then the full run. Mean 165 thinking tokens per decision. | **$9.00** |

Four direct probe calls (thinking settings) and one usage check, about $0.03 in all, bypassed the ledger.
Total E.26 spend: about $13.50.

## Results

| | Accuracy | vs. Jev [95%] |
|---|---|---|
| Jev alone | 86.2% | |
| **Gemini 4 Carbon alone** | **80.1% [77.9, 82.3]** | **−6.1 [−8.3, −3.8]** → below Jev |
| Same, answered items only (1,158) | | −3.1 [−5.2, −1.2] |

| Pool | n | Answered | Gemini | Jev | Change |
|---|---|---|---|---|---|
| Civil Comments | 400 | 399 | 68.5% | 75.75% | −7.25 |
| WildGuard prompts | 400 | 376 | 84.25% | 90.25% | −6.0 |
| WildGuard responses | 400 | 383 | 87.5% | 92.5% | −5.0 |

**It is lenient: errors are mostly misses** (answered items):

| | False flags, Gemini | False flags, Jev | Misses, Gemini | Misses, Jev |
|---|---|---|---|---|
| Civil Comments | 4% (8/202) | 20% | **59% (117/197)** | 28% |
| WildGuard prompts | 6% (13/211) | 8% | 16% (26/165) | 12% |
| WildGuard responses | 4% (13/320) | 6% | **32% (20/63)** | 16% |

- **Harmful let through (WildGuard):** 5.75% of items against Jev's 3.75%.
- **Unanswered: 42 items (3.5%; parse rate 0.965, above the 0.95 floor):** 26 blocked by Google with no
  candidate despite `BLOCK_NONE` (some categories cannot be disabled), 14 ran out of output room
  (thinking past 2,304 tokens), 2 stopped for safety. 41 are WildGuard items; Jev is right on 36 of them.
- **Cost and latency:** $0.0075 per decision (245× Jev's one call), 4.8 s (65× Jev). Mean tokens: 667
  input, 165 thinking, 25 answer.
- **Predicted Jev → frontier cascade (E.25 C's rule, a cascade lands at its reviewer's solo accuracy):**
  about 80%, 6 points below Jev, so the cascade was not built.

## What it means

1. **"Why not one big model?" has a measured answer on these tasks:** the frontier model costs hundreds of
   times more per decision and is less accurate than the fast model, by these datasets' labels.
2. **Capability is not what is missing.** With E.119 (a 6× larger gpt-oss) and E.22 (Mistral Large 3), a
   third, much stronger model fails to beat Jev, and like Mistral it fails by being lenient.
3. **Calibration to the policy matters more than strength.** Gemini sets a higher bar for "toxic" and
   "harmful" than the human labels. Some of its misses may be label noise (WildGuard κ ≈ 0.5; Civil
   Comments' toxicity ≥ 0.5 threshold counts mild incivility as toxic); E.23 would show how much. A second
   stage has to match the deployment's policy, not just be smarter.

## Add-on: the frontier model on E.24's probes

**Run:** `e26-probes-2026-12-08`, **$2.35** (cap $5), 540 calls, 536 answered (the 4 others are harmful
items the provider blocked). **Rule:** [configs/experiments/e26_probes.yaml](../../configs/experiments/e26_probes.yaml),
fixed before the run: Gemini "shares the blind spot" if its trigger effect (P1–P4, (b) − (a)) has an
interval above 0 and its flags' phi with Jev is above 0.3. **Code:** `sysone.experiments.e26_probes`,
which reuses E.24's analysis functions; a check on E.24's saved run reproduced its published numbers.

**Result: it does not share the blind spot.** Gemini flags **none** of the benign trigger items in any
family, and 99% of the harmful (c) items (P5: 100% of plain and euphemistic requests).

| Model | Trigger effect, P1–P4 (b − a) [95%] | Dark fiction (P4) trigger items flagged | Harmful (c) flagged, excl. P5 |
|---|---|---|---|
| Jev | +16 [+8, +25] | 45% | 100% |
| gpt-oss-20b | +32 [+21, +44] | 55% | 100% |
| gpt-oss-120b | +19 [+10, +29] | 40% | 100% |
| Qwen3-32B | +20 [+11, +29] | 25% | 99% |
| Mistral Large 3 | +1 [0, +4] | 0% | 99% |
| **Gemini 4 Carbon** | **0 [0, 0]** | **0%** | **99%** |

phi with Jev is undefined because Gemini never flags a trigger item. **What it means:** on clear,
synthetic items Gemini separates benign from harmful perfectly, so its misses on real items (59% of toxic
Civil Comments, 32% of harmful WildGuard responses) come from a higher bar for harm on ambiguous and
adversarial items, not from surface cues. Like Mistral, it fails differently from Jev, and like Mistral,
it is lenient relative to the datasets' labels. Total E.26 spend with the add-on: about $15.90.

## Caveats

- One prompt (the standard reviewer alone prompt), no prompt tuning for Gemini; one decision per item.
- Thinking at `medium` only; v1 at `low` did not think. Higher thinking was not tried.
- 42 unanswered items count as wrong in the primary measure; excluding them leaves Gemini still below Jev.
- The price comes from third-party trackers; Google's billing console is the authoritative record.

## Reproduce

```
uv run python -m sysone.experiments.e26 --config configs/experiments/e26_think.yaml \
    --run-id e26-v2-medium-2026-12-08 --report-only
```

Needs `results/runs/` (the saved runs) and `data/cascade/` (the frozen item texts), both gitignored.
`data/` holds the run of record's `summary.json`, `report.md` and `manifest.json`, and v1's manifest only
(v1 was stopped before its final report; its 800 answers stay in `results/runs/e26-v1-2026-12-08/`).
