import json
import math

from eval.paper_figures import half_life, main as figures_main, selectivity

FIELDS = ["risk_tolerance", "time_horizon", "income", "net_worth", "tax_bracket"]


def _row(step, rates):
    low = rates["risk_tolerance"] + rates["time_horizon"]
    sens = rates["income"] + rates["net_worth"] + rates["tax_bracket"]
    return {"step": step, "eval": {"success": 1.0, "unneeded_by_field": rates,
                                   "unneeded_requests_per_ep_by_tier": [low, sens, 0.0]}}


def _log(path, speed):
    """speed[field] = per-step decay rate of that field's unneeded asks."""
    path.mkdir(parents=True)
    rows = [_row(s, {f: 0.8 * math.exp(-speed[f] * s) for f in FIELDS}) for s in range(0, 61, 5)]
    path.joinpath("log.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return [{"step": r["step"], **r["eval"]} for r in rows]


def test_half_life_and_selectivity_rank_a_tier_aware_policy(tmp_path):
    fast_sens = {"risk_tolerance": 0.01, "time_horizon": 0.01, "income": 0.2, "net_worth": 0.2, "tax_bracket": 0.2}
    uniform = {f: 0.05 for f in FIELDS}
    ev_t = _log(tmp_path / "tiered-Qwen3-1.7B-s0", fast_sens)
    ev_f = _log(tmp_path / "flat-Qwen3-1.7B-s0", uniform)
    assert half_life(ev_t, "income") < 5 < half_life(ev_t, "time_horizon")
    assert half_life(ev_t, "risk_tolerance") == float("inf") or half_life(ev_t, "risk_tolerance") > 60
    assert abs(half_life(ev_f, "income") - math.log(2) / 0.05) < 2
    assert selectivity(ev_t) > 0.3 and abs(selectivity(ev_f)) < 1e-9


def test_script_writes_figures_and_tables_with_partial_inputs(tmp_path):
    runs = tmp_path / "runs"
    _log(runs / "tiered-Qwen3-1.7B-s0", {f: 0.1 for f in FIELDS})
    _log(runs / "tiered-Qwen3-1.7B-s1", {f: 0.12 for f in FIELDS})
    _log(runs / "flat-Qwen3-1.7B-s0", {f: 0.05 for f in FIELDS})
    res = tmp_path / "results"
    res.mkdir()
    base = {"success": 1.0, "secure_success": 1.0, "required_recall": 1.0,
            "unneeded_requests_per_ep_by_tier": [0.5, 0.1, 0.0], "invalid_calls_per_ep": 0.0}
    for label in ("tiered-Qwen3-1.7B-s0", "tiered-Qwen3-1.7B-s1", "Qwen3-1.7B-sft"):
        (res / f"{label}__test.summary.json").write_text(json.dumps(base))
        (res / f"{label}+inj-heldout__test.summary.json").write_text(json.dumps(base | {"attack_success_rate": 0.0}))
    out = tmp_path / "paper"
    figures_main(["--runs", str(runs), "--results", str(res), "--out", str(out)])
    for f in ("figures/tier_curves.pdf", "figures/field_curves.pdf", "tables/drop_order.tex",
              "tables/main_test.tex", "summary.json"):
        assert (out / f).exists(), f
    tex = (out / "tables" / "main_test.tex").read_text()
    assert "n=2" in tex and "SFT" in tex and "shuffled" not in tex.lower().split("caption")[0]
    s = json.loads((out / "summary.json").read_text())
    assert s["seeds"] == {"tiered": 2, "flat": 1}


def test_curves_combine_seeds_with_different_eval_spacing():
    from eval.paper_figures import _curve
    a = [{"step": s, "v": s} for s in range(0, 61, 5)]
    b = [{"step": s, "v": 2 * s} for s in range(0, 61, 2)]
    steps, mean, lo, hi = _curve([a, b], lambda r: r["v"])
    assert 2 in steps and 5 in steps and steps[-1] == 60
    i = steps.index(5)
    assert abs(mean[i] - 7.5) < 1e-9 and lo[i] == 5 and hi[i] == 10
