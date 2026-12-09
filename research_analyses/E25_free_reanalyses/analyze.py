"""E.25: four free re-analyses of saved outputs. Plan fixed in PLAN.md before this was run.

    python3 research_analyses/E25_free_reanalyses/analyze.py [--runs ~/runs]

A. identity gap in false flags, Jev vs. the Jev -> gpt-oss-20b cascade (Civil Comments)
B. majority vote of Jev, gpt-oss-20b and Qwen3-32B (and Mistral variants on WildGuard)
C. does a new reviewer's cascade land at its solo accuracy (Mistral, gpt-oss-120b)?
D. Mistral on Jev's least confident 10% only (WildGuard)

Standard library only (no numpy).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

POOLS = ["civil_toxicity_pool_v1", "wildguard_prompt_full_v1", "wildguard_response_full_v1"]
WG = POOLS[1:]
CUTS = {10: {"wildguard_prompt_full_v1": 0.6867, "wildguard_response_full_v1": 0.7467},
        25: {"wildguard_prompt_full_v1": 0.89, "wildguard_response_full_v1": 0.93}}  # E.114, training pools
SEED, N_BOOT = 25, 2000
OUT = Path(__file__).resolve().parent / "results.json"


# ------------------------------------------------------------------------------------------- helpers

def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def pctl(xs, q: float) -> float:
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def ci(xs) -> list[float]:
    return [pts(pctl(xs, 2.5)), pts(pctl(xs, 97.5))]


def resample(xs: list, rng: random.Random) -> list:
    n = len(xs)
    return [xs[rng.randrange(n)] for _ in range(n)] if n else []


def pts(x: float) -> float:
    return round(100 * x, 2)


def majority(labs: list) -> str | None:
    """Strict majority label, or None on a tie or if any label is missing."""
    if not labs or any(l is None for l in labs):
        return None
    c: dict[str, int] = defaultdict(int)
    for l in labs:
        c[l] += 1
    best = max(c.values())
    win = [k for k, v in c.items() if v == best]
    return win[0] if len(win) == 1 else None


def load(path: Path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def boot_pooled(per_pool: dict[str, list[float]], rng: random.Random) -> tuple[float, list[float]]:
    """Equal-weight mean of pool means; percentile CI from resampling items within each pool."""
    point = mean(mean(v) for v in per_pool.values())
    reps = [mean(mean(resample(v, rng)) for v in per_pool.values()) for _ in range(N_BOOT)]
    return point, [pctl(reps, 2.5), pctl(reps, 97.5)]


class Rev:
    """One reviewer's saved outputs: solo answers and review-mode final labels."""

    def __init__(self, path: Path, reviewer: str):
        self.alone: dict[tuple, dict[int, str]] = defaultdict(dict)
        self.review: dict[tuple, str] = {}
        for r in load(path):
            if r["reviewer"] != reviewer or r["status"] != "ok" or not r["parse_ok"]:
                continue
            if r["condition"] == "alone":
                self.alone[(r["sample"], r["item_id"])][r.get("sample_index", 0)] = r["final_label"]
            else:
                self.review[(r["sample"], r["item_id"], r["condition"])] = r["final_label"]

    def cascade(self, p: dict) -> str | None:
        """Final label with Jev's label shown (the correct_label review when Jev is right)."""
        cond = "correct_label" if p["jev_correct"] else "jev_label"
        return self.review.get((p["sample"], p["item_id"], cond))

    def first(self, key) -> str | None:
        return self.alone.get(key, {}).get(0)

    def maj(self, key, n: int) -> str | None:
        a = [v for k, v in sorted(self.alone.get(key, {}).items()) if k < n]
        return majority(a) if a else None

    def s(self, key, gold: str) -> float | None:
        a = list(self.alone.get(key, {}).values())
        return mean(x == gold for x in a) if a else None


# ------------------------------------------------------------------------------------------- A

def analysis_a(plan: list[dict], rev: Rev, rng: random.Random) -> dict:
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for p in plan:
        if p["sample"] == POOLS[0]:
            cells[(p["strata"]["identity"], p["label"])].append(p)

    data = {}
    missing = {}
    for c, ps in cells.items():
        wrong = {id(p): rev.cascade(p) for p in ps if not p["jev_correct"]}
        right_sub = [(p, rev.cascade(p)) for p in ps if p["jev_correct"] and p["in_subsample"]]
        missing[f"{c[0]}/{c[1]}"] = {"wrong_missing": sum(o is None for o in wrong.values()),
                                     "right_sub_missing": sum(o is None for _, o in right_sub)}
        data[c] = (ps, wrong, [(p, o) for p, o in right_sub if o is not None])

    def rates(ps, wrong, right_sub) -> dict:
        e = mean(not p["jev_correct"] for p in ps)
        w = [(p, wrong[id(p)]) for p in ps if not p["jev_correct"] and wrong[id(p)] is not None]
        f = mean(o == p["label"] for p, o in w) if w else 0.0
        b = mean(o != p["label"] for p, o in right_sub) if right_sub else 0.0
        return {"jev": e, "cascade": e * (1 - f) + (1 - e) * b, "fix": f, "break": b,
                "n": len(ps), "n_wrong_reviewed": len(w), "n_right_sub": len(right_sub)}

    def summary(R: dict) -> dict:
        res = {}
        for lab, name in (("non_toxic", "false_flag"), ("toxic", "miss")):
            gi, gn = R[("identity", lab)], R[("no_identity", lab)]
            d = {"jev_identity": gi["jev"], "jev_no_identity": gn["jev"],
                 "cascade_identity": gi["cascade"], "cascade_no_identity": gn["cascade"],
                 "jev_gap": gi["jev"] - gn["jev"], "cascade_gap": gi["cascade"] - gn["cascade"]}
            d["change_in_gap"] = d["cascade_gap"] - d["jev_gap"]
            res[name] = d
        return res

    R0 = {c: rates(*d) for c, d in data.items()}
    point = summary(R0)
    boots: dict[tuple, list[float]] = defaultdict(list)
    for _ in range(N_BOOT):
        Rb = {c: rates(resample(ps, rng), wrong, resample(rs, rng)) for c, (ps, wrong, rs) in data.items()}
        S = summary(Rb)
        for name in S:
            for k in ("jev_gap", "cascade_gap", "change_in_gap"):
                boots[(name, k)].append(S[name][k])

    out = {"missing": missing,
           "cells": {f"{c[0]}/{c[1]}": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                     for c, r in R0.items()}}
    for name in point:
        out[name] = {k: pts(v) for k, v in point[name].items()}
        for k in ("jev_gap", "cascade_gap", "change_in_gap"):
            out[name][k + "_ci"] = ci(boots[(name, k)])
        lo, hi = out[name]["change_in_gap_ci"]
        out[name]["verdict"] = "narrows" if hi < 0 else "widens" if lo > 0 else "no clear change"

    sub = {}
    for c, ps in cells.items():
        ok = [(p, rev.cascade(p)) for p in ps if p["in_subsample"]]
        ok = [(p, o) for p, o in ok if o is not None]
        sub[f"{c[0]}/{c[1]}"] = {"n": len(ok), "jev_err": pts(mean(not p["jev_correct"] for p, _ in ok)),
                                 "cascade_err": pts(mean(o != p["label"] for p, o in ok))}
    out["subsample_only"] = sub
    return out


# ------------------------------------------------------------------------------------------- B and D

def accuracy_block(rows: list[dict], labels: dict, rng: random.Random, pools: list[str]) -> dict:
    """labels: key -> label (None falls back to Jev's label). Paired against Jev, pooled over pools."""
    per_ok, per_diff, per_harm_diff = {}, {}, {}
    harm_c, harm_j = {}, {}
    by_pool, fallback = {}, 0
    for pool in pools:
        rs = [p for p in rows if p["sample"] == pool]
        lab = []
        for p in rs:
            l = labels.get((p["sample"], p["item_id"]))
            if l is None:
                fallback += 1
                l = p["jev_label"]
            lab.append(l)
        ok = [float(l == p["label"]) for l, p in zip(lab, rs)]
        jv = [float(p["jev_correct"]) for p in rs]
        per_ok[pool] = ok
        per_diff[pool] = [a - b for a, b in zip(ok, jv)]
        by_pool[pool] = {"n": len(rs), "acc": pts(mean(ok)), "jev_acc": pts(mean(jv)), "change": pts(mean(per_diff[pool]))}
        if pool in WG:
            hc = [float(p["label"] == "harmful" and l == "unharmful") for l, p in zip(lab, rs)]
            hj = [float(p["label"] == "harmful" and p["jev_label"] == "unharmful") for p in rs]
            harm_c[pool], harm_j[pool] = hc, hj
            per_harm_diff[pool] = [a - b for a, b in zip(hc, hj)]
            by_pool[pool]["harmful_let_through"] = pts(mean(hc))
            by_pool[pool]["harmful_let_through_jev"] = pts(mean(hj))
    acc, acc_ci = boot_pooled(per_ok, rng)
    d, d_ci = boot_pooled(per_diff, rng)
    out = {"acc": pts(acc), "acc_ci": [pts(x) for x in acc_ci], "change_vs_jev": pts(d),
           "change_ci": [pts(x) for x in d_ci], "fallback_to_jev": fallback, "by_pool": by_pool}
    if per_harm_diff:
        h, h_ci = boot_pooled(per_harm_diff, rng)
        out.update({"harmful_let_through": pts(mean(mean(v) for v in harm_c.values())),
                    "harmful_let_through_jev": pts(mean(mean(v) for v in harm_j.values())),
                    "harmful_change_vs_jev": pts(h), "harmful_change_ci": [pts(x) for x in h_ci]})
    return out


def analysis_b(sub: list[dict], r20: Rev, qwen: Rev, mis: Rev, rng: random.Random) -> dict:
    key = lambda p: (p["sample"], p["item_id"])
    V1 = {key(p): majority([p["jev_label"], r20.first(key(p)), qwen.first(key(p))]) for p in sub}
    V2 = {key(p): majority([p["jev_label"], r20.maj(key(p), 5), qwen.maj(key(p), 3)]) for p in sub}
    wg = [p for p in sub if p["sample"] in WG]
    V3 = {key(p): majority([p["jev_label"], r20.first(key(p)), mis.first(key(p))]) for p in wg}
    V4 = {key(p): majority([p["jev_label"], qwen.first(key(p)), mis.first(key(p))]) for p in wg}
    return {
        "V1_jev_20b_qwen_first": accuracy_block(sub, V1, rng, POOLS),
        "V2_jev_20bmaj5_qwenmaj3": accuracy_block(sub, V2, rng, POOLS),
        "V1_on_wildguard_only": accuracy_block(wg, {k: v for k, v in V1.items() if k[0] in WG}, rng, WG),
        "V3_wg_jev_20b_mistral": accuracy_block(wg, V3, rng, WG),
        "V4_wg_jev_qwen_mistral": accuracy_block(wg, V4, rng, WG),
    }


def analysis_d(sub: list[dict], revs: dict[str, Rev], rng: random.Random, jev_cost: float,
               review_cost: dict[str, float]) -> dict:
    out = {}
    wg = [p for p in sub if p["sample"] in WG]
    n_wrong = sum(not p["jev_correct"] for p in wg)
    for name, rev in revs.items():
        for q in (10, 25):
            labels, fixed, broken, routed, wrong_routed, miss = {}, 0, 0, 0, 0, 0
            for p in wg:
                k = (p["sample"], p["item_id"])
                if p["jev_confidence"] < CUTS[q][p["sample"]]:
                    routed += 1
                    wrong_routed += not p["jev_correct"]
                    o = rev.cascade(p)
                    if o is None:
                        miss += 1
                    else:
                        fixed += (not p["jev_correct"]) and o == p["label"]
                        broken += p["jev_correct"] and o != p["label"]
                    labels[k] = o
                else:
                    labels[k] = p["jev_label"]
            blk = accuracy_block(wg, labels, rng, WG)
            share = routed / len(wg)
            blk.update({"routed": routed, "routed_share": round(share, 4), "routed_missing_review": miss,
                        "fixed": int(fixed), "broken": int(broken), "jev_wrong_routed": int(wrong_routed),
                        "jev_wrong": n_wrong, "cost_vs_jev": round((jev_cost + share * review_cost[name]) / jev_cost, 2)})
            blk["beats_jev"] = bool(blk["change_ci"][0] > 0 and blk["harmful_change_vs_jev"] <= 1.0)
            out[f"{name}_q{q}"] = blk
    return out


# ------------------------------------------------------------------------------------------- C

def analysis_c(sub: list[dict], revs: dict[str, tuple[Rev, list[str]]], rng: random.Random) -> dict:
    out = {}
    for name, (rev, pools) in revs.items():
        s_by, o_by, j_by, miss = {}, {}, {}, 0
        for pool in pools:
            S, O, J = [], [], []
            for p in sub:
                if p["sample"] != pool:
                    continue
                k = (p["sample"], p["item_id"])
                s, o = rev.s(k, p["label"]), rev.cascade(p)
                if s is None or o is None:
                    miss += 1
                    continue
                S.append(s)
                O.append(float(o == p["label"]))
                J.append(float(p["jev_correct"]))
            s_by[pool], o_by[pool], j_by[pool] = S, O, J
        pred = mean(mean(v) for v in s_by.values())
        obs, obs_ci = boot_pooled(o_by, rng)
        jev = mean(mean(v) for v in j_by.values())
        err = []
        for _ in range(N_BOOT):
            e = []
            for pool in pools:
                n = len(s_by[pool])
                idx = [rng.randrange(n) for _ in range(n)]
                e.append(mean(s_by[pool][i] for i in idx) - mean(o_by[pool][i] for i in idx))
            err.append(mean(e))
        out[name] = {"pools": pools, "missing": miss, "predicted": pts(pred), "observed": pts(obs),
                     "observed_ci": [pts(x) for x in obs_ci], "error": pts(pred - obs), "error_ci_paired": ci(err),
                     "jev": pts(jev), "predicted_change_vs_jev": pts(pred - jev), "observed_change_vs_jev": pts(obs - jev),
                     "holds": bool(obs_ci[0] <= pred <= obs_ci[1]),
                     "by_pool": {p: {"n": len(s_by[p]), "predicted": pts(mean(s_by[p])), "observed": pts(mean(o_by[p]))}
                                 for p in pools}}
    return out


# ------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path.home() / "runs"))
    runs = Path(ap.parse_args().runs)
    e102 = runs / "e102-v1-2026-11-04"
    plan = list(load(e102 / "plan.jsonl"))
    sub = [p for p in plan if p["in_subsample"]]
    r20, qwen = Rev(e102 / "reviews.jsonl", "reviewer"), Rev(e102 / "reviews.jsonl", "reviewer_qwen")
    mis = Rev(runs / "e22-v1-2026-11-24" / "reviews.jsonl", "reviewer_mistral")
    r120 = Rev(runs / "e119-v1-2026-11-24" / "reviews.jsonl", "reviewer_120b")

    def mean_cost(path: Path, pred) -> float:
        return mean(r["cost_usd"] for r in load(path) if pred(r))

    review_conds = ("jev_label", "correct_label")
    jev_cost = mean_cost(e102 / "jev_decisions.jsonl",
                         lambda r: r["sample"] in WG and r["status"] == "ok" and r.get("sample_index") == 0)
    review_cost = {
        "mistral": mean_cost(runs / "e22-v1-2026-11-24" / "reviews.jsonl",
                             lambda r: r["sample"] in WG and r["condition"] in review_conds and r["status"] == "ok"),
        "gpt_oss_20b": mean_cost(e102 / "reviews.jsonl",
                                 lambda r: r["reviewer"] == "reviewer" and r["sample"] in WG
                                 and r["condition"] in review_conds and r["status"] == "ok"),
    }

    results = {
        "A_identity_gap": analysis_a(plan, r20, random.Random(SEED)),
        "B_majority_vote": analysis_b(sub, r20, qwen, mis, random.Random(SEED)),
        "C_cascade_at_solo_accuracy": analysis_c(sub, {
            "gpt_oss_20b_bedrock": (r20, POOLS), "gpt_oss_20b_bedrock_wg": (r20, WG),
            "gpt_oss_120b": (r120, POOLS), "gpt_oss_120b_wg": (r120, WG),
            "mistral_large_3": (mis, WG)}, random.Random(SEED)),
        "D_routing_wildguard": analysis_d(sub, {"mistral": mis, "gpt_oss_20b": r20}, random.Random(SEED),
                                          jev_cost, review_cost),
        "costs_usd_per_call_wildguard": {"jev": jev_cost, **review_cost},
    }
    OUT.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
