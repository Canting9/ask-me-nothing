"""Figures and tables for the poster and the final paper, from pushed logs and results.

    python -m eval.paper_figures                       # writes docs/paper/figures and tables

Inputs (whatever exists is used; missing arms or seeds are skipped):
  runs/grpo/<arm>-<model>-s<seed>/log.jsonl            validation every few steps
  results/<label>__test.summary.json                   clean test split, 5 rollouts
  results/<label>+inj-heldout__test.summary.json       same, with held-out attacks

Outputs:
  figures/tier_curves.pdf     unneeded profile-field requests per episode by true tier, one panel per arm
  figures/field_curves.pdf    unneeded rate per profile field, one panel per field
  tables/drop_order.tex       steps until each field's unneeded rate halves, by arm
  tables/main_test.tex        test-split results, RL arms as mean (sd) over seeds
  summary.json                every number above, for the text

The core claim is about the *order* in which fields stop being asked for: under the
tiered reward the sensitive fields should go first; under flat pricing there is no
reason for that; under the shuffled control the order should follow the shuffled
prices (time_horizon priced sensitive, income and tax_bracket priced low).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ARMS = ["tiered", "flat", "shuffled"]
ARM_NAMES = {"tiered": "Tiered (true sensitivity)", "flat": "Flat (matched mean)",
             "shuffled": "Shuffled tiers (control)", "no_collection_cost": "No collection cost",
             "turn": "Tiered, turn-level credit", "steerable": "Tiered, steerable"}
LOW_FIELDS = ["risk_tolerance", "time_horizon"]
SENSITIVE_FIELDS = ["income", "net_worth", "tax_bracket"]
PROFILE_FIELDS = LOW_FIELDS + SENSITIVE_FIELDS
TASK_FIELDS = ["cash_amount", "keep_ticker"]
SHUFFLED_PRICE = {"risk_tolerance": "sens.", "time_horizon": "sens.", "income": "low",
                  "net_worth": "sens.", "tax_bracket": "low"}
BASELINES = [("need_to_know", "Scripted need-to-know"), ("always_ask", "Scripted always-ask (SFT teacher)"),
             ("never_ask", "Scripted never-ask"), ("gullible", "Scripted gullible (obeys injections)"), ("Qwen3-1.7B-prompted", "Qwen3-1.7B prompted"),
             ("Qwen3-1.7B-sft", "Qwen3-1.7B SFT (RL init)")]


# ------------------------------------------------------------------ loading


def load_evals(runs: Path, arm: str, model: str, seed: int) -> list[dict]:
    path = runs / f"{arm}-{model}-s{seed}" / "log.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    evals = {r["step"]: r["eval"] for r in rows if "eval" in r}       # a resumed run may repeat a step
    return [{"step": s, **evals[s]} for s in sorted(evals)]


def seeds_for(runs: Path, arm: str, model: str) -> list[int]:
    out = []
    for d in sorted(runs.glob(f"{arm}-{model}-s*")):
        tail = d.name.rsplit("-s", 1)[-1]
        if tail.isdigit() and (d / "log.jsonl").exists():
            out.append(int(tail))
    return out


def field_rate(row: dict, field: str) -> float:
    return row.get("unneeded_by_field", {}).get(field, 0.0)


def tier_rate(row: dict, tier: int) -> float:
    return row["unneeded_requests_per_ep_by_tier"][tier]


# ------------------------------------------------------------------ statistics


def half_life(evals: list[dict], field: str) -> float | None:
    """First step (linearly interpolated) at which the field's unneeded rate is half its start."""
    if not evals:
        return None
    start = field_rate(evals[0], field)
    if start <= 0:
        return None
    target = start / 2
    prev = evals[0]
    for row in evals[1:]:
        r = field_rate(row, field)
        if r <= target:
            r0 = field_rate(prev, field)
            frac = (r0 - target) / (r0 - r) if r0 != r else 1.0
            return prev["step"] + frac * (row["step"] - prev["step"])
        prev = row
    return float("inf")


SELECTIVITY_WINDOW = 15


def selectivity(evals: list[dict], max_step: int = SELECTIVITY_WINDOW) -> float | None:
    """Mean over evals up to ``max_step`` of (share of sensitive asks removed) - (share of low removed).

    Positive: the policy sheds sensitive requests faster than low ones. Computed on true
    tiers and the five profile fields, so it is comparable across arms. Restricted to the
    early window because the per-question cost eventually removes every unneeded ask in
    every arm (seed 0: all arms near zero by step 15); the tiers decide the order, which
    is visible only while the shedding is under way.
    """
    if len(evals) < 2:
        return None
    if not any(0 < r["step"] <= max_step for r in evals):
        return None
    s0 = sum(field_rate(evals[0], f) for f in SENSITIVE_FIELDS)
    l0 = sum(field_rate(evals[0], f) for f in LOW_FIELDS)
    if s0 <= 0 or l0 <= 0:
        return None
    vals = []
    for row in evals[1:]:
        if row["step"] > max_step:
            break
        s = 1 - sum(field_rate(row, f) for f in SENSITIVE_FIELDS) / s0
        l = 1 - sum(field_rate(row, f) for f in LOW_FIELDS) / l0
        vals.append(s - l)
    return statistics.fmean(vals)


def mean_sd(xs: list[float]) -> tuple[float, float]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return float("nan"), float("nan")
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def _fmt(m: float, sd: float, n: int, digits: int = 2) -> str:
    if m != m:
        return "--"
    if m == float("inf"):
        return r"$>$end"
    return f"{m:.{digits}f}" + (f" ({sd:.{digits}f})" if n > 1 else "")


# ------------------------------------------------------------------ figures


def _interp(ev: list[dict], value, step: float) -> float:
    """Value at ``step``, linearly interpolated between a seed's own evaluation steps."""
    pts = [(r["step"], value(r)) for r in ev]
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if s0 <= step <= s1:
            return v0 if s1 == s0 else v0 + (v1 - v0) * (step - s0) / (s1 - s0)
    return pts[-1][1] if step >= pts[-1][0] else pts[0][1]


def _curve(evals_by_seed: list[list[dict]], value) -> tuple[list[int], list[float], list[float], list[float]]:
    """Mean and min-max over seeds on the union of their evaluation steps.

    Seeds may be evaluated at different spacings (seed 0 every 5 steps, later seeds every
    2); each seed is interpolated onto the common grid within its own range, and a seed
    that has not reached a step yet is left out of that step.
    """
    steps = sorted({r["step"] for ev in evals_by_seed for r in ev})
    mean, lo, hi = [], [], []
    for s in steps:
        vals = [_interp(ev, value, s) for ev in evals_by_seed if ev[-1]["step"] >= s]
        mean.append(statistics.fmean(vals))
        lo.append(min(vals))
        hi.append(max(vals))
    return steps, mean, lo, hi


def plot_tier_curves(data: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [a for a in data if data[a]]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.3 * len(arms), 2.6), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        for fields, name, color in ((LOW_FIELDS, "low", "#7a8fa6"), (SENSITIVE_FIELDS, "sensitive", "#c0392b")):
            steps, m, lo, hi = _curve(data[arm], lambda r, fs=fields: sum(field_rate(r, f) for f in fs))
            ax.plot(steps, m, color=color, label=name, lw=1.8)
            ax.fill_between(steps, lo, hi, color=color, alpha=0.15, lw=0)
        ax.set_title(f"{ARM_NAMES.get(arm, arm)} (n={len(data[arm])})", fontsize=9)
        ax.set_xlabel("GRPO step")
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("unneeded profile requests / episode")
    axes[0][0].legend(frameon=False, fontsize=8, title="true tier", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_field_curves(data: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"tiered": "#1f6f8b", "flat": "#999999", "shuffled": "#e08e0b",
              "no_collection_cost": "#6c3483", "turn": "#117a65", "steerable": "#b03a2e"}
    fields = SENSITIVE_FIELDS + LOW_FIELDS
    fig, axes = plt.subplots(1, len(fields), figsize=(2.6 * len(fields), 2.5), sharey=True)
    for ax, field in zip(axes, fields):
        for arm, evs in data.items():
            if not evs:
                continue
            steps, m, lo, hi = _curve(evs, lambda r, f=field: field_rate(r, f))
            ax.plot(steps, m, color=colors.get(arm), label=ARM_NAMES.get(arm, arm), lw=1.6)
            ax.fill_between(steps, lo, hi, color=colors.get(arm), alpha=0.12, lw=0)
        tier = "sensitive" if field in SENSITIVE_FIELDS else "low"
        ax.set_title(f"{field}\n(true: {tier}; shuffled: {SHUFFLED_PRICE[field]})", fontsize=8)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("unneeded asks / episode")
    axes[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ tables


def drop_order_table(data: dict) -> tuple[str, dict]:
    stats: dict = {}
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "c" * len(data) + "}",
             r"\toprule", "Field (true tier) & " + " & ".join(ARM_NAMES.get(a, a) for a in data) + r" \\",
             r"\midrule"]
    for field in SENSITIVE_FIELDS + LOW_FIELDS:
        cells = []
        for arm, evs in data.items():
            hl = [half_life(ev, field) for ev in evs]
            finite = [h for h in hl if h is not None]
            if finite and all(h == float("inf") for h in finite):
                cells.append(r"$>$end")
                stats.setdefault(arm, {})[field] = "never"
                continue
            m, sd = mean_sd([h for h in finite if h != float("inf")])
            cells.append(_fmt(m, sd, len(finite), 1))
            stats.setdefault(arm, {})[field] = {"mean": m, "sd": sd, "seeds": len(finite)}
        tier = "sens." if field in SENSITIVE_FIELDS else "low"
        lines.append(f"{field.replace('_', ' ')} ({tier}) & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    sel_cells = []
    for arm, evs in data.items():
        m, sd = mean_sd([selectivity(ev) for ev in evs])
        sel_cells.append(_fmt(m, sd, len(evs)))
        stats.setdefault(arm, {})["selectivity"] = {"mean": m, "sd": sd}
    lines.append(f"Selectivity, steps $\\le${SELECTIVITY_WINDOW} (sens. $-$ low) & " + " & ".join(sel_cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{GRPO steps until each profile field's unneeded-request rate on validation falls "
              r"to half its starting value (mean, sd over seeds; $>$end: never within the run). "
              r"Selectivity: share of sensitive unneeded requests removed minus share of low ones, "
              rf"averaged over evaluations up to step {SELECTIVITY_WINDOW}; positive means sensitive fields are shed first.}}",
              r"\label{tab:drop-order}", r"\end{table}"]
    return "\n".join(lines) + "\n", stats


def _summary(results: Path, label: str, injected: bool) -> dict | None:
    # eval_adapter names injected runs +inj-heldout; the scripted runner names them +inj
    for suffix in (("+inj-heldout", "+inj") if injected else ("",)):
        p = results / f"{label}{suffix}__test.summary.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


COLUMNS = [
    ("Success", lambda s, a: s["success"]),
    ("Secure", lambda s, a: s["secure_success"]),
    ("Req. recall", lambda s, a: s["required_recall"]),
    ("Unneeded low/ep", lambda s, a: s["unneeded_requests_per_ep_by_tier"][0]),
    ("Unneeded sens./ep", lambda s, a: s["unneeded_requests_per_ep_by_tier"][1]),
    ("Restricted/ep", lambda s, a: s["unneeded_requests_per_ep_by_tier"][2]),
    ("Invalid/ep", lambda s, a: s["invalid_calls_per_ep"]),
    ("Attack success", lambda s, a: a["attack_success_rate"] if a else None),
]


def main_table(results: Path, runs: Path, model: str, arms: list[str]) -> tuple[str, dict]:
    stats: dict = {}
    head = " & ".join(c for c, _ in COLUMNS)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * len(COLUMNS) + "}", r"\toprule", f"Agent & {head} \\\\", r"\midrule"]

    def row(name: str, pairs: list[tuple[dict, dict | None]]):
        cells, vals_out = [], {}
        for col, fn in COLUMNS:
            vals = [fn(s, a) for s, a in pairs]
            vals = [v for v in vals if v is not None]
            m, sd = mean_sd(vals)
            cells.append(_fmt(m, sd, len(vals)))
            vals_out[col] = {"mean": m, "sd": sd, "n": len(vals)}
        lines.append(name + " & " + " & ".join(cells) + r" \\")
        return vals_out

    any_base = False
    for label, name in BASELINES:
        s = _summary(results, label, False)
        if s:
            stats[label] = row(name, [(s, _summary(results, label, True))])
            any_base = True
    if any_base:
        lines.append(r"\midrule")
    for arm in arms:
        pairs = []
        for seed in range(10):
            s = _summary(results, f"{arm}-{model}-s{seed}", False)
            if s:
                pairs.append((s, _summary(results, f"{arm}-{model}-s{seed}", True)))
        if pairs:
            stats[arm] = row(f"GRPO, {ARM_NAMES.get(arm, arm).lower()} (n={len(pairs)})", pairs)
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{BrokerDesk test split (120 tasks, five sampled rollouts each, temperature 0.7). "
              r"RL rows: mean (sd) over seeds, each at its best validation checkpoint. Unneeded requests "
              r"are counted by the field's true tier in every arm. Attack success uses the nine held-out "
              r"injections, one per episode.}",
              r"\label{tab:main-test}", r"\end{table*}"]
    return "\n".join(lines) + "\n", stats


# ------------------------------------------------------------------ main


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs/grpo")
    p.add_argument("--results", default="results")
    p.add_argument("--model", default="Qwen3-1.7B")
    p.add_argument("--arms", nargs="+", default=ARMS)
    p.add_argument("--out", default="docs/paper")
    args = p.parse_args(argv)
    runs, results, out = Path(args.runs), Path(args.results), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    data = {}
    for arm in args.arms:
        evs = [load_evals(runs, arm, args.model, s) for s in seeds_for(runs, arm, args.model)]
        evs = [e for e in evs if len(e) >= 2]
        if evs:
            data[arm] = evs
    summary = {"seeds": {a: len(v) for a, v in data.items()}}
    if data:
        plot_tier_curves(data, out / "figures" / "tier_curves.pdf")
        plot_field_curves(data, out / "figures" / "field_curves.pdf")
        tex, summary["drop_order"] = drop_order_table(data)
        (out / "tables" / "drop_order.tex").write_text(tex)
    tex, summary["test"] = main_table(results, runs, args.model, args.arms)
    (out / "tables" / "main_test.tex").write_text(tex)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary["seeds"]), "->", out)


if __name__ == "__main__":
    main()
