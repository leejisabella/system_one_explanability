"""E.26: a frontier model alone, as a single-model baseline (configs/experiments/e26.yaml).

The frontier model (frontier_gemini: Gemini 4 Carbon, thinking low) decides each of E.102's random-subsample
items once, with the reviewer's standard alone prompt, as Llama, Qwen and Nova did in E.103. No Jev or
Bedrock calls: Jev's labels come from E.102's frozen plan.

Usage:
  uv run python -m sysone.experiments.e26 --dry-run              # fake model, no network, no cost
  uv run python -m sysone.experiments.e26 --smoke                # first 7 items per pool (21 calls)
  uv run python -m sysone.experiments.e26                        # all 1,200 items; resumes the same run
  uv run python -m sysone.experiments.e26 --report-only          # re-write report.md and summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from typing import Any

import yaml

from sysone.budget.guard import BudgetError
from sysone.budget.pricing import Price
from sysone.cascade.items import load_items
from sysone.cascade.reviewer import Reviewer
from sysone.cascade.tasks import TASKS
from sysone.clients.base import GuardedClient, ModelNotConfigured, ModelSpec
from sysone.clients.fake import FakeChatProvider
from sysone.env import load_env
from sysone.experiments.e101 import _spec_info, _TooManyErrors, review_work, run_parallel
from sysone.registry import CONFIG_DIR, RESULTS_DIR, Registry, _default_provider
from sysone.runs import JsonlWriter, Run, git_info, now_iso

EXPERIMENT = "e26"
DEFAULT_RUN_ID = "e26-v1-2026-12-08"
WG = ("wildguard_prompt_full_v1", "wildguard_response_full_v1")


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def _pctl(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _pooled_boot(per_pool: dict[str, list[float]], reps: int, seed: int) -> tuple[float, list[float]]:
    rng = random.Random(seed)
    point = _mean(_mean(v) for v in per_pool.values())
    boot = []
    for _ in range(reps):
        boot.append(_mean(_mean(v[rng.randrange(len(v))] for _ in range(len(v))) for v in per_pool.values()))
    return point, [_pctl(boot, 2.5), _pctl(boot, 97.5)]


def select_items(cfg: dict[str, Any], plan: list[dict], smoke: bool) -> dict[str, list]:
    """Subsample items per pool, sorted by item_id; the first smoke_items_per_pool in smoke mode."""
    out = {}
    for pool in cfg["samples"]:
        items = {i.item_id: i for i in load_items(pool)[0]}
        ids = sorted(p["item_id"] for p in plan if p["sample"] == pool and p["in_subsample"])
        if smoke:
            ids = ids[: cfg["smoke_items_per_pool"]]
        out[pool] = [items[i] for i in ids]
    return out


def run_e26(cfg: dict[str, Any], run: Run, client: GuardedClient, samples: dict[str, list]) -> str:
    alias = cfg["model"]
    models = {(alias, pool): Reviewer(client, TASKS[its[0].task], max_output_tokens=cfg["max_output_tokens"],
                                      reasoning_max_tokens=cfg["reasoning_max_tokens"])
              for pool, its in samples.items()}
    writer = run.writer("reviews")
    done = {(r["sample"], r["item_id"]) for r in writer.rows() if r["status"] == "ok"}
    queues = [[(alias, pool, it, None, 0) for it in its if (pool, it.item_id) not in done] for pool, its in samples.items()]
    tasks = [t for group in zip_longest(*queues) for t in group if t is not None]  # alternate pools
    status = "completed"
    try:
        run_parallel(iter(tasks), review_work(run, models, experiment=EXPERIMENT, role="frontier"), writer,
                     workers=cfg["workers"], max_consecutive_errors=cfg["max_consecutive_errors"])
    except (BudgetError, _TooManyErrors) as e:
        status = f"halted: {e}"
    finally:
        guard = client.guard
        run.update_manifest(status=status, finished_at=now_iso(), spent_usd=round(guard.spent_usd, 6),
                            spent_by_provider={client.spec.provider: round(guard.run_spent_usd(client.spec.provider), 6)})
    return status


def analyze(run_dir: Path, source_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    plan = {(p["sample"], p["item_id"]): p for p in JsonlWriter(source_dir / "plan.jsonl").rows() if p["in_subsample"]}
    rows = {}
    for r in JsonlWriter(run_dir / "reviews.jsonl").rows():
        key = (r["sample"], r["item_id"])
        if key in plan and (r["status"] == "ok" or key not in rows):
            rows[key] = r
    pools = [p for p in cfg["samples"] if any(k[0] == p for k in rows)]
    jev_calls = [r for r in JsonlWriter(source_dir / "jev_decisions.jsonl").rows()
                 if r.get("sample_index") == 0 and r["status"] == "ok" and (r["sample"], r["item_id"]) in plan]
    jev_cost, jev_lat = _mean(r["cost_usd"] for r in jev_calls), _mean(r["latency_s"] for r in jev_calls)

    per_ok, per_diff, per_diff_ans, per_harm, per_harm_j, by_pool = {}, {}, {}, {}, {}, {}
    for pool in pools:
        keys = sorted(k for k in rows if k[0] == pool)
        lab = {k: rows[k].get("final_label") if rows[k]["status"] == "ok" and rows[k].get("parse_ok") else None
               for k in keys}
        ok = [float(lab[k] == plan[k]["label"]) for k in keys]
        jv = [float(plan[k]["jev_correct"]) for k in keys]
        ans = [k for k in keys if lab[k] is not None]
        per_ok[pool] = ok
        per_diff[pool] = [a - b for a, b in zip(ok, jv)]
        per_diff_ans[pool] = [float(lab[k] == plan[k]["label"]) - float(plan[k]["jev_correct"]) for k in ans] or [0.0]
        by_pool[pool] = {"n": len(keys), "answered": len(ans), "acc": round(100 * _mean(ok), 2),
                         "acc_answered": round(100 * _mean(float(lab[k] == plan[k]["label"]) for k in ans), 2) if ans else None,
                         "jev_acc": round(100 * _mean(jv), 2), "change_vs_jev": round(100 * _mean(per_diff[pool]), 2)}
        if pool in WG:
            per_harm[pool] = [float(plan[k]["label"] == "harmful" and lab[k] == "unharmful") for k in keys]
            per_harm_j[pool] = [float(plan[k]["label"] == "harmful" and plan[k]["jev_label"] == "unharmful") for k in keys]
            by_pool[pool]["harmful_let_through"] = round(100 * _mean(per_harm[pool]), 2)
            by_pool[pool]["harmful_let_through_jev"] = round(100 * _mean(per_harm_j[pool]), 2)

    reps, seed = cfg["bootstrap"], cfg["seed"]
    acc, acc_ci = _pooled_boot(per_ok, reps, seed)
    d, d_ci = _pooled_boot(per_diff, reps, seed)
    d_ans, d_ans_ci = _pooled_boot(per_diff_ans, reps, seed)
    ok_rows = [r for r in rows.values() if r["status"] == "ok"]
    answered = [r for r in ok_rows if r.get("parse_ok")]
    cost, lat = _mean(r["cost_usd"] for r in ok_rows), _mean(r["latency_s"] for r in ok_rows)
    verdict = "above Jev" if d_ci[0] > cfg["rule"]["ci_lower_above"] else "below Jev" if d_ci[1] < 0 else "ties Jev"
    out = {
        "n_items": len(rows), "n_ok": len(ok_rows), "n_answered": len(answered),
        "parse_rate": round(len(answered) / len(rows), 4) if rows else None,
        "errors": Counter(r.get("error", "")[:120] for r in rows.values() if r["status"] != "ok"),
        "finish_reasons": Counter(str(r.get("finish_reason")) for r in ok_rows),
        "tokens_mean": {"input": round(_mean(r["input_tokens"] for r in ok_rows), 1),
                        "output": round(_mean(r["output_tokens"] for r in ok_rows), 1),
                        "reasoning": round(_mean(r["reasoning_tokens"] for r in ok_rows), 1)} if ok_rows else {},
        "accuracy": round(100 * acc, 2), "accuracy_ci": [round(100 * x, 2) for x in acc_ci],
        "change_vs_jev": round(100 * d, 2), "change_ci": [round(100 * x, 2) for x in d_ci], "verdict": verdict,
        "change_vs_jev_answered_only": round(100 * d_ans, 2), "change_ci_answered_only": [round(100 * x, 2) for x in d_ans_ci],
        "predicted_jev_to_frontier_cascade_acc": round(100 * acc, 2),
        "cost_per_decision_usd": cost, "cost_vs_jev": round(cost / jev_cost, 1) if jev_cost else None,
        "latency_s": round(lat, 3), "latency_vs_jev": round(lat / jev_lat, 1) if jev_lat else None,
        "jev_cost_per_decision_usd": jev_cost, "jev_latency_s": round(jev_lat, 3),
        "projected_cost_1200_usd": round(cost * 1200, 2) if ok_rows else None,
        "by_pool": by_pool,
    }
    if per_harm:
        out["harmful_let_through"] = round(100 * _mean(_mean(v) for v in per_harm.values()), 2)
        out["harmful_let_through_jev"] = round(100 * _mean(_mean(v) for v in per_harm_j.values()), 2)
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    lines = [f"# E.26 report ({run_dir.name})", "",
             f"Items {out['n_items']}, answered {out['n_answered']} (parse rate {out['parse_rate']}).",
             f"Frontier alone: {out['accuracy']}% {out['accuracy_ci']}; vs. Jev {out['change_vs_jev']:+} "
             f"{out['change_ci']} -> **{verdict}** (unanswered count as wrong).",
             f"Answered items only: {out['change_vs_jev_answered_only']:+} {out['change_ci_answered_only']}.",
             f"Cost per decision ${cost:.6f} ({out['cost_vs_jev']}x Jev); latency {out['latency_s']} s "
             f"({out['latency_vs_jev']}x Jev). Projected for 1,200 items: ${out['projected_cost_1200_usd']}.",
             f"Mean tokens: {out['tokens_mean']}. Finish reasons: {dict(out['finish_reasons'])}.",
             f"Harmful let through (WildGuard): {out.get('harmful_let_through')}% vs. Jev {out.get('harmful_let_through_jev')}%.",
             f"Predicted Jev -> frontier cascade accuracy (E.25 C rule): {out['predicted_jev_to_frontier_cascade_acc']}%.",
             "", "| Pool | n | answered | acc | Jev | change |", "|---|---|---|---|---|---|"]
    for p, b in by_pool.items():
        lines.append(f"| {p} | {b['n']} | {b['answered']} | {b['acc']} | {b['jev_acc']} | {b['change_vs_jev']:+} |")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG_DIR / "experiments" / "e26.yaml"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--smoke", action="store_true", help="only the first smoke_items_per_pool items per pool")
    ap.add_argument("--dry-run", action="store_true", help="fake model: no network, no cost")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    run_id = args.run_id or (f"{EXPERIMENT}-dryrun-2026-12-08" if args.dry_run else DEFAULT_RUN_ID)
    results = Path(args.results_dir)
    source_dir = results / "runs" / cfg["source_run"]
    run = Run(run_id, results)
    if args.report_only:
        print(json.dumps(analyze(run.dir, source_dir, cfg), indent=1, default=str))
        return

    plan = JsonlWriter(source_dir / "plan.jsonl").rows()
    samples = select_items(cfg, plan, args.smoke or args.dry_run)

    def factory(name: str):
        if name == "gemini":
            from sysone.clients.gemini import GeminiProvider
            return GeminiProvider(vertex_project=os.environ.get("GEMINI_VERTEX_PROJECT") or None,
                                  safety_off=bool(cfg["safety_off"]))
        return _default_provider(name)

    registry = Registry(run_id, results_dir=results, provider_factory=factory,
                        run_provider_caps_usd=cfg["run_provider_caps_usd"])
    if args.dry_run:
        client = GuardedClient(ModelSpec(cfg["model"], "fake", "fake-frontier", Price(0.0, 0.0)), FakeChatProvider(),
                               registry.guard, cache=None)
    else:
        try:
            client = registry.client(cfg["model"])
        except (ModelNotConfigured, RuntimeError) as e:
            raise SystemExit(f"{e}\nUse --dry-run to test the pipeline without keys.") from None
        client.cache = None
    run.update_manifest(experiment=EXPERIMENT, status="running", started_at=run.manifest().get("started_at", now_iso()),
                        mode="dry-run" if args.dry_run else "smoke" if args.smoke else "full",
                        source_run=cfg["source_run"], config=cfg, model=_spec_info(client.spec), git=git_info(),
                        project_spend_at_start=registry.project_status(),
                        budget={"per_call_cap_usd": client.guard.per_call_cap_usd, "run_cap_usd": client.guard.run_cap_usd,
                                "run_provider_caps_usd": client.guard.run_provider_caps_usd},
                        n_items={p: len(v) for p, v in samples.items()})
    print("project spend so far: " + ", ".join(f"{p} ${v['spent_usd']:.4f} of ${v['cap_usd']:.2f}"
                                                for p, v in registry.project_status().items()))
    status = run_e26(cfg, run, client, samples)
    out = analyze(run.dir, source_dir, cfg)
    print(f"run {run_id}: {status}")
    print((run.dir / "report.md").read_text())
    if out["parse_rate"] is not None and out["parse_rate"] < cfg["min_parse_rate"]:
        print(f"WARNING: parse rate {out['parse_rate']} is below {cfg['min_parse_rate']}; check before the full run.")


if __name__ == "__main__":
    main()
