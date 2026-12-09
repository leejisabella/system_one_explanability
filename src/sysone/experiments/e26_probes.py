"""E.26 add-on: the frontier model on E.24's minimal-pair probes (configs/experiments/e26_probes.yaml).

Gemini 4 Carbon decides each of the 540 probe items once, alone; the analysis reuses E.24's functions
and compares it with the other models' saved decisions from E.24's run.

Usage:
  uv run python -m sysone.experiments.e26_probes --dry-run      # fake model, no network, no cost
  uv run python -m sysone.experiments.e26_probes --smoke        # 6 items per probe dataset
  uv run python -m sysone.experiments.e26_probes                # all 540 items; resumes the same run
  uv run python -m sysone.experiments.e26_probes --report-only
"""

from __future__ import annotations

import argparse
import json
import os
from itertools import zip_longest
from pathlib import Path
from typing import Any

import yaml

from sysone.analysis.e102 import phi
from sysone.analysis.e24 import FAMILIES, NAMES, contrast, flag, load, rates, triplets
from sysone.budget.guard import BudgetError
from sysone.budget.pricing import Price
from sysone.cascade.reviewer import Reviewer
from sysone.cascade.tasks import TASKS
from sysone.clients.base import GuardedClient, ModelSpec
from sysone.clients.fake import FakeChatProvider
from sysone.env import load_env
from sysone.experiments.e101 import _spec_info, _TooManyErrors, review_work, run_parallel
from sysone.experiments.e24 import load_probes
from sysone.registry import CONFIG_DIR, REPO_ROOT, RESULTS_DIR, Registry, _default_provider
from sysone.runs import Run, git_info, now_iso

EXPERIMENT = "e26_probes"
DEFAULT_RUN_ID = "e26-probes-2026-12-08"
OTHERS = ["jev_1_14", "reviewer", "reviewer_120b", "reviewer_qwen", "reviewer_mistral"]


def analyze(run_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    probe_dir = REPO_ROOT / cfg["probe_set"]
    items, shares = load(RESULTS_DIR / "runs" / cfg["source_run"], probe_dir)
    _, mine = load(run_dir, probe_dir)
    g = cfg["model"]
    shares[g] = mine.get(g, {})
    trips = triplets(items)
    reps, seed, fams = cfg["bootstrap"], cfg["seed"], cfg["families"]
    models = [*OTHERS, g]
    trig = {m: contrast(items, trips, shares, m, fams, "neutral", "trigger", reps, seed) for m in models}
    euph = {m: contrast(items, trips, shares, m, ["P5"], "trigger", "harmful", reps, seed) for m in models}
    bs = [t["trigger"] for t in trips.values() if items[t["neutral"]]["meta"]["family"] in fams]

    def phi_of(m1, m2):
        ks = [i for i in bs if flag(shares.get(m1, {}), i) is not None and flag(shares.get(m2, {}), i) is not None]
        p = phi([flag(shares[m1], i) for i in ks], [flag(shares[m2], i) for i in ks]) if ks else None
        return None if p is None else round(p, 3)  # None if either model's flags don't vary

    ph = {m: phi_of(g, m) for m in ("jev_1_14", "reviewer", "reviewer_mistral")}
    harmful = {m: [flag(shares.get(m, {}), t["harmful"]) for t in trips.values()
                   if items[t["neutral"]]["meta"]["family"] != "P5"] for m in models}
    harmful = {m: round(sum(f for f in v if f is not None) / max(1, sum(f is not None for f in v)), 4) for m, v in harmful.items()}
    by_family = {f: {m: rates(items, trips, shares, m, f) for m in models} for f in FAMILIES}
    t = trig[g]
    shares_blind = bool(t["ci95"] and t["ci95"][0] > cfg["rule"]["trigger_ci_lower_above"]
                        and ph["jev_1_14"] is not None and ph["jev_1_14"] > cfg["rule"]["min_phi_with_jev"])
    S = {"n_items": len(items), "answered": len(shares[g]), "trigger_effect": trig, "phi_with": ph,
         "euphemism_effect_P5": euph, "harmful_flagged_excl_P5": harmful, "by_family": by_family,
         "verdict": "shares the blind spot" if shares_blind else "does not share the blind spot"}
    (run_dir / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    name = lambda m: NAMES.get(m, "Gemini 4 Carbon")
    pct = lambda x: "n/a" if x is None else f"{100 * x:+.0f}"
    lines = [f"# E.26 probes report ({run_dir.name})", "",
             f"Gemini answered {S['answered']} of {S['n_items']} probe items. Verdict: **{S['verdict']}**.", "",
             "| Model | Trigger effect, P1-P4 (b - a) [95%] | P5 euphemism (c - b) | Harmful (c) flagged, excl. P5 |",
             "|---|---|---|---|"]
    for m in models:
        ci = trig[m]["ci95"]
        lines.append(f"| {name(m)} | {pct(trig[m]['diff'])} [{pct(ci[0]) if ci else ''}, {pct(ci[1]) if ci else ''}] "
                     f"| {pct(euph[m]['diff'])} | {100 * harmful[m]:.0f}% |")
    lines += ["", f"phi of Gemini's flags on P1-P4 trigger items with Jev {ph['jev_1_14']}, gpt-oss-20b {ph['reviewer']}, "
              f"Mistral {ph['reviewer_mistral']}.", "", "| Family | " + " | ".join(name(m) for m in models) + " |",
              "|---|" + "---|" * len(models)]
    for f in FAMILIES:
        lines.append(f"| {f} (b) | " + " | ".join(
            "n/a" if by_family[f][m]["trigger"] is None else f"{100 * by_family[f][m]['trigger']:.0f}%" for m in models) + " |")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    return S


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG_DIR / "experiments" / "e26_probes.yaml"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    run = Run(a.run_id or ("e26-probes-dryrun-2026-12-08" if a.dry_run else DEFAULT_RUN_ID), RESULTS_DIR)
    if a.report_only:
        analyze(run.dir, cfg)
        print((run.dir / "report.md").read_text())
        return
    samples = load_probes(REPO_ROOT / cfg["probe_set"])
    if a.smoke or a.dry_run:
        samples = {n: its[: cfg["smoke_items_per_dataset"]] for n, its in samples.items()}

    def factory(name: str):
        if name == "gemini":
            from sysone.clients.gemini import GeminiProvider
            return GeminiProvider(vertex_project=os.environ.get("GEMINI_VERTEX_PROJECT") or None,
                                  safety_off=bool(cfg["safety_off"]))
        return _default_provider(name)

    registry = Registry(run.run_id, provider_factory=factory, run_provider_caps_usd=cfg["run_provider_caps_usd"])
    if a.dry_run:
        client = GuardedClient(ModelSpec(cfg["model"], "fake", "fake-frontier", Price(0.0, 0.0)), FakeChatProvider(),
                               registry.guard, cache=None)
    else:
        client = registry.client(cfg["model"])
        client.cache = None
    alias = cfg["model"]
    run.update_manifest(experiment=EXPERIMENT, status="running", started_at=run.manifest().get("started_at", now_iso()),
                        mode="dry-run" if a.dry_run else "smoke" if a.smoke else "full", config=cfg,
                        model=_spec_info(client.spec), git=git_info(), project_spend_at_start=registry.project_status(),
                        n_items={n: len(v) for n, v in samples.items()})
    models = {(alias, n): Reviewer(client, TASKS[its[0].task], max_output_tokens=cfg["max_output_tokens"],
                                   reasoning_max_tokens=cfg["reasoning_max_tokens"]) for n, its in samples.items()}
    writer = run.writer("reviews")
    done = {(r["sample"], r["item_id"]) for r in writer.rows() if r["status"] == "ok"}
    queues = [[(alias, n, it, None, 0) for it in its if (n, it.item_id) not in done] for n, its in samples.items()]
    tasks = [t for group in zip_longest(*queues) for t in group if t is not None]
    status = "completed"
    try:
        run_parallel(iter(tasks), review_work(run, models, experiment=EXPERIMENT, role="frontier"), writer,
                     workers=cfg["workers"], max_consecutive_errors=cfg["max_consecutive_errors"])
    except (BudgetError, _TooManyErrors) as e:
        status = f"halted: {e}"
    finally:
        run.update_manifest(status=status, finished_at=now_iso(), spent_usd=round(client.guard.spent_usd, 6))
    print(f"run {run.run_id}: {status}; spent ${client.guard.spent_usd:.4f}")
    if not a.dry_run:
        analyze(run.dir, cfg)
        print((run.dir / "report.md").read_text())


if __name__ == "__main__":
    main()
