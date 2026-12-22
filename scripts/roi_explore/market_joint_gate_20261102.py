"""Fixed raw EV > 1.2 AND existing market-mixed EV > 1.0; official quote replay."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from horseracing_eval import market_mix

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "scripts/roi_explore/odds_change_check_20261102.py"
spec = importlib.util.spec_from_file_location("joint_gate_base", BASE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
QUOTE_DIR = ROOT / "artifacts/odds-change-check-v1-20261102"
PLAN = ROOT / "docs/plan/roi-next-methods-20261102.md"
CONFIG = {
    "candidate": "raw-1.2-and-mix-1.0-quote-replay-v1", "raw_threshold": 1.2,
    "mix_threshold": 1.0, "stake_yen": 100, "selection": "strict greater; intersection",
    "coefficients": "existing141 year2026 fitted on 2010..2025; no new fit",
    "bootstrap": {"b": 20000, "seed": 20261102, "block": "all common race days"},
    "cohorts": ["history389", "later_saved59", "near_post21", "history_CHAOS",
                "history_STORED_PRE", "later_saved_fresh30"],
    "historical_outcomes_previously_seen": True, "can_adopt": False,
    "eligible_for_verdict": False,
}


def selected_frame(frame):
    out = frame.copy()
    out["mixed_ev"] = np.nan
    for positions in out.groupby("race_id", sort=False).indices.values():
        sub = out.iloc[positions]
        years = {int(str(d)[:4]) for d in sub.race_date}
        if len(years) != 1:
            raise ValueError("Mixed years in race")
        year = next(iter(years))
        coef = market_mix.coefficients_for(year)
        if coef is None or coef.fit_through_year >= year:
            raise ValueError("Missing or non-past coefficients")
        p = sub.raw_ev.to_numpy(float) / sub.odds.to_numpy(float)
        ev = market_mix.mix_probabilities(p, sub.odds.to_numpy(float), coef) * sub.odds.to_numpy(float)
        out.iloc[positions, out.columns.get_loc("mixed_ev")] = ev
    out["raw_selected"] = out.raw_ev.gt(1.2)
    out["candidate_selected"] = out.raw_selected & out.mixed_ev.gt(1.0)
    if (out.candidate_selected & ~out.raw_selected).any():
        raise AssertionError("Intersection added a horse")
    return out


def summary(frame):
    # Reuse only the fixed accounting/bootstrap of the previous study. Its price forecast
    # diagnostics are intentionally omitted because market mixing is not a price forecast.
    accounting = frame.assign(predicted_ratio=1.0, clipped_features=False)
    result = base.summarize(accounting)
    result.pop("winner_price_error", None)
    result.pop("feature_clipped_horses", None)
    result.pop("feature_clipped_raw_selected", None)
    return result


def bound_files():
    import horseracing_eval.attention_rules as ar

    return [Path(__file__), BASE, PLAN,
            ROOT / "scripts/tests/test_market_joint_gate_20261102.py",
            Path(market_mix.__file__), Path(ar.__file__), base.HISTORY, base.ARCHIVE,
            base.TIMES, base.LATEST, base.SNAPSHOT, QUOTE_DIR / "decision-quotes.json"]


def freeze(out):
    out.mkdir(parents=True, exist_ok=False)
    base.write(out / "protocol.json", {"config": CONFIG,
        "inputs_and_source_sha256": {str(p.relative_to(ROOT)): base.sha(p) for p in bound_files()}})
    base.write(out / "protocol-sha256.json", {"sha256": base.sha(out / "protocol.json")})
    print("frozen; no candidate scoring performed")


def run(out):
    doc = json.loads((out / "protocol.json").read_text())
    assert doc["config"] == CONFIG
    assert base.sha(out / "protocol.json") == json.loads((out / "protocol-sha256.json").read_text())["sha256"]
    for path, digest in doc["inputs_and_source_sha256"].items():
        assert base.sha(ROOT / path) == digest, path
    history = selected_frame(base.history_frame())
    latest, quotes = base.later_frames(QUOTE_DIR)
    latest, quotes = selected_frame(latest), selected_frame(quotes)
    cohorts = {"history389": history, "later_saved59": latest, "near_post21": quotes,
               "history_CHAOS": history.loc[history.source.eq("CHAOS")],
               "history_STORED_PRE": history.loc[history.source.eq("STORED_PRE")],
               "later_saved_fresh30": latest.loc[latest.quote_age_seconds.le(1800)]}
    report = {"config": CONFIG, "cohorts": {k: summary(v) for k, v in cohorts.items()}}
    for name, frame in [("history", history), ("later-saved", latest), ("near-post", quotes)]:
        with (out / (name + ".csv")).open("x") as handle:
            frame.to_csv(handle, index=False)
    base.write(out / "report.json", report)
    base.write(out / "output-sha256.json", {p.name: base.sha(p) for p in out.iterdir()
                                            if p.is_file() and p.name != "output-sha256.json"})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (freeze if args.action == "freeze" else run)(args.out.resolve())
