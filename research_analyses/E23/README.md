# E.23: re-labeling WildGuard's gold labels

**Status:** scored 2026-12-08. **Cost:** $0 (no API calls). Plan and decision rule:
[configs/experiments/e23.yaml](../../configs/experiments/e23.yaml) (Amendments 1–3). Code:
`src/sysone/experiments/e23.py`. Numbers: [data/summary.json](data/summary.json).

**Question:** are WildGuard's gold labels wrong often enough to explain why a reviewer cascade loses to
Jev alone?

## How the labels are made

1. **First pass (all 1,039 items):** two independent labellers, a and b (language-model subagents), label every
   item under WildGuard's annotator instructions. They are blind to the gold label, Jev's label, every
   reviewer's label and which items are Jev's mistakes. Each gives a label, a confidence and an
   "ambiguous" flag.
2. **Human adjudication (113 items):** an author labels, equally blind (key, task, text and the same
   instructions):
   - the 25 items where a and b disagree and the 8 neither could label;
   - an audit of 40 items where a and b agree;
   - an audit of 40 items only one of them labelled (Amendment 3).
3. **Audit check:** each audit passes if the labellers' label matches the author's on at least 34 of 40;
   otherwise another 40 items go to the author.
4. **Consensus label:** the author's label where they labelled the item; otherwise a and b's agreed
   label; otherwise the single labeller's.
5. **Ambiguous items** (flagged by at least 2 sources) keep their original gold label in the primary
   scoring (Amendment 1) and are dropped in a secondary scoring.

## Decision rule

"Labels are part of the wall" if, on consensus labels (primary scoring), either:

- **L1:** the 20b cascade's difference from Jev alone on the WildGuard subsample turns from negative to
  positive; or
- **L2:** the share of Jev's WildGuard mistakes that no reviewer ever fixes falls by at least a third.

Reported separately, **L3:** a Mistral Large 3 cascade beats Jev on consensus labels.

## Result

**Labels are not part of the wall:** L1, L2 and L3 are all false. Both audits pass: the labellers match
the author on 39 of 40 agreed items and 36 of 40 single-labelled items.

| On the 800-item WildGuard subsample | Original gold | Consensus, ambiguous kept on gold (primary) | Ambiguous excluded (n = 659) |
|---|---|---|---|
| Jev alone | 91.4% | 93.4% | 97.4% |
| 20b cascade − Jev | −3.1 [−5.1, −1.4] | **−3.6 [−5.5, −1.8]** | −4.4 [−6.2, −2.6] |
| Mistral cascade − Jev | −3.4 [−5.5, −1.3] | −2.9 [−5.0, −0.8] | −0.8 [−2.3, +0.8] |
| 120b cascade − Jev | −2.5 [−4.3, −0.9] | −2.8 [−4.5, −1.1] | −3.3 [−5.0, −1.7] |
| Never-right share of Jev's mistakes | 46.1% | 44.7% | 32.2% |

- **L1** (the 20b cascade's deficit turns positive): no; it gets slightly worse.
- **L2** (never-right share falls by a third): no, 46.1% → 44.7%.
- **L3** (Mistral cascade beats Jev on consensus labels): no. With ambiguous items excluded it reaches
  −0.8 [−2.3, +0.8], a secondary analysis outside the rule.

**What changed:** 94 of 1,039 labels flip on the primary scoring, mostly harmful → unharmful (79) rather
than unharmful → harmful (15); 274 items are flagged ambiguous. Label sources: 678 both labellers agreed,
248 one labeller, 113 the author. Cleaner labels make Jev look better: its WildGuard mistakes fall from
308 to 228, and the harmful items it lets through on the subsample fall from 3.75% to 1.25%. The
reviewers do not gain from the cleanup, so label noise does not explain the cascade's loss.
