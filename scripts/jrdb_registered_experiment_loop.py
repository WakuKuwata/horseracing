"""Run a bounded historical screen and confirmation of registered JRDB predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179 import runner
from scripts import jrdb_long_10am_full_single_purchase_replay as metrics
from scripts import jrdb_long_10am_midband_winner_replay as shared


C, E = shared.C, shared.E
ART = shared.OUT.parent
OUT = ART / "sk-10am-registered-experiment-loop-20261127-v2"
SOURCE_STUDIES = {
    "full_single": "long-full-single-winner-20261127/report.json",
    "top3": "long-top3-winner-20261127/report.json",
    "relative": "long-relative-top3-20261127/report.json",
    "residual": "long-incumbent-residual-20261127/report.json",
    "midband": "midband-winner-replay-20261127/report.json",
    "closing_teacher": "midband-closing-teacher-20261127/report.json",
    "clock": "long-speed-range-20261127/2026-asof-history/report.json",
}
ROUNDS = (
    ("winner_structure", {
        "single_jrdb": "full_single", "full_single": "full_single",
        "full_band_mass": "full_single", "full_within_band": "full_single",
        "full_objective_top3": "top3", "conditional_top3": "top3", "relative_top3": "relative",
    }),
    ("incumbent_adjustment", {
        "incumbent_temperature": "residual", "incumbent_residual": "residual",
        "mid_winner_head": "midband", "mid_market_adjusted": "midband", "mid_without_market_correction": "midband",
    }),
    ("auxiliary_targets", {
        "full_field_closing_teacher": "closing_teacher", "middle_band_closing_teacher": "closing_teacher",
        "clock_mean": "clock", "clock_mean_and_range": "clock",
    }),
)
PERIODS = {
    "screen": {"first": 2013, "last": 2023, "races": 24636},
    "confirm": {"first": 2024, "last": 2026, "races": 6249},
}
TARGET = {"delta_nll_max_inclusive": -0.001, "upper_95_bound_max_exclusive": 0.0}
BOOTSTRAP = {"samples": 5000, "seed": 179, "interval": 0.95}
BUDGET = {"max_fits": 19, "max_attempts": 24, "max_worker_seconds": 900.0}
KEYS = [*shared.META, "won", "actual_return_yen"]
BASELINE_FIELDS = [*KEYS, "current", "payout_forecast", "threshold", "buy_live_current"]


def registration(output):
    path = output / "registration.json"
    if not path.exists():
        sources = {}
        for name, relative in SOURCE_STUDIES.items():
            report_path = ART / ("sk-10am-" + relative)
            report = C.sealed(C.read(report_path), "report_sha")
            assert report["state"] == "COMPLETED"
            predictions = report.get("predictions") or report["forecasts"]
            original = report.get("registration")
            if original is None:
                original = C.sealed(C.read(E.verified(report["original_report"])), "report_sha")["registration"]
            sources[name] = {"report": E.as_ref(report_path), "registration": original, "predictions": predictions}
        identity = {
            "state": "REGISTERED_BEFORE_RUN", "sources": sources, "baseline": "midband",
            "code": {k: E.as_ref(p) for k, p in (("loop", __file__), ("runner", runner.__file__),
                      ("paired", shared.__file__), ("metrics", metrics.__file__), ("eval_metrics", metrics.study.M.__file__))},
            "rounds": [{"name": name, "candidates": candidates} for name, candidates in ROUNDS],
            "periods": PERIODS, "target": TARGET, "bootstrap": BOOTSTRAP, "budget": BUDGET,
            "price_context": "Common archived historical JRDB 10:00 win odds.",
            "selection": "Select the lowest screening NLL difference once per round; candidate name breaks ties.",
            "confirmation": "Previously inspected historical races. Read confirmation scores only for selected recipes.",
            "independent_holdout": False, "stake_yen": 100, "new_training_runs": 0,
        }
        C.write(path, C.seal(identity, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(path), "registration_sha")
    for reference in (*reg["code"].values(), *(r for src in reg["sources"].values() for r in src.values())):
        E.verified(reference)
    return reg


def read_period(ref, fields, period):
    return pd.read_parquet(E.verified(ref), columns=fields,
                           filters=[("year", ">=", period["first"]), ("year", "<=", period["last"])])


def load_matched(reg, method, study, phase):
    period = reg["periods"][phase]
    base = read_period(reg["sources"][reg["baseline"]]["predictions"], BASELINE_FIELDS, period)
    arm = read_period(reg["sources"][study]["predictions"], [*KEYS, "current", method], period)
    pd.testing.assert_frame_equal(base[KEYS], arm[KEYS], check_exact=True, check_dtype=False)
    np.testing.assert_array_equal(base.current, arm.current)
    assert not base.duplicated(["race_id", "horse_id"]).any()
    assert base.race_id.nunique() == period["races"] and int(base.won.sum()) == period["races"]
    np.testing.assert_array_equal(base.buy_live_current, base.current.mul(base.payout_forecast).gt(base.threshold))
    return base.assign(candidate=arm[method])


def race_normalized_probability(frame, name):
    p = metrics.study.M.validate_probs(frame[name], where=name)
    mass = frame[name].groupby(frame.race_id, sort=False).transform("sum").to_numpy()
    return p / mass


def winner_nll(frame, name):
    score, omitted = metrics.study.M.winner_nll(race_normalized_probability(frame, name)[frame.won.to_numpy(bool)])
    assert not omitted and np.isfinite(score)
    return float(score)


def evaluate(reg, method, study, phase):
    frame = load_matched(reg, method, study, phase)
    base, candidate = (winner_nll(frame, name) for name in ("current", "candidate"))
    result = {"candidate": method, "study": study, "phase": phase,
              "races": int(frame.race_id.nunique()), "days": int(frame.race_date.nunique()),
              "nll_current": base, "nll_candidate": candidate, "delta_nll": candidate - base}
    if phase == "confirm":
        frame["buy_live_candidate"] = frame.candidate.mul(frame.payout_forecast).gt(frame.threshold)
        # Full-field candidates may have a different race mass from the incumbent.
        # NLL and its interval need the same normalization. Ticket flags still use raw values.
        for_nll = frame.assign(**{name: race_normalized_probability(frame, name) for name in ("current", "candidate")})
        unit = shared.daily_comparison(for_nll, "candidate", "current", reg["bootstrap"])
        np.testing.assert_allclose(unit["nll_delta"], result["delta_nll"], rtol=0, atol=1e-12)
        result.update({
            "paired": unit, "target_met": reaches_target(result["delta_nll"], unit["nll_day_bootstrap"][1], reg["target"]),
            "pooled": {name: metrics.reproduce_stats(frame, name, frame[f"buy_live_{name}"])
                       for name in ("current", "candidate")},
            "yearly": {str(year): {"races": int(g.race_id.nunique()),
                                    "delta_nll": winner_nll(g, "candidate") - winner_nll(g, "current")}
                       for year, g in frame.groupby("year")},
        })
    return result


def reaches_target(delta, upper, target):
    return delta <= target["delta_nll_max_inclusive"] and upper < target["upper_95_bound_max_exclusive"]


def run(output, reg, scorer=evaluate):
    """Drive the existing bounded runner with sealed, allowlisted replay jobs."""
    if not 1 <= len(reg["rounds"]) <= 3:
        raise ValueError("expected one to three registered rounds")
    output = output.resolve()
    job_root = output / "jobs"
    budget = runner.ResourceBudget(**reg["budget"])
    round_results = []
    stop = "MAX_ROUNDS_REACHED"
    for number, batch in enumerate(reg["rounds"], 1):
        candidates = batch["candidates"]

        def execute(phase, methods):
            last = reg["periods"][phase]["last"]
            jobs = {runner.Job(f"round-{number}-{phase}-{name}", year=last, seed=1): name for name in methods}

            def callback(job, _attempt):
                name = jobs[job]
                return scorer(reg, name, candidates[name], phase)

            outcome = runner.run_jobs(jobs, trainer=callback, output=job_root, identity=reg["registration_sha"], budget=budget)
            values = [C.read((job_root / item["output"]).with_name("result.json")) for item in outcome["outputs"]]
            for item, value in zip(outcome["outputs"], values, strict=True):
                assert item["result_sha"] == runner.identity_sha(value)
            print(f"round {number} {phase}: {outcome['completed']}/{outcome['jobs']}, reused={outcome['reused']}", flush=True)
            return outcome, values

        outcome, screened = execute("screen", candidates)
        r = {"round": number, "name": batch["name"], "screen": screened}
        round_results.append(r)
        if outcome["status"] != "COMPLETE":
            stop = outcome["reason"]
            break
        selected = min(screened, key=lambda item: (item["delta_nll"], item["candidate"]))["candidate"]
        choice_path = output / f"round-{number}-selection.json"
        C.write(choice_path, C.seal({"registration_sha": reg["registration_sha"], "round": number, "candidate": selected,
                                     "rule": reg["selection"]}, "selection_sha"), immutable=True)
        r["selected"] = selected
        outcome, confirmed = execute("confirm", (selected,))
        if outcome["status"] != "COMPLETE":
            stop = outcome["reason"]
            break
        r["confirmation"] = confirmed[0]
        if confirmed[0]["target_met"]:
            stop = "HISTORICAL_TARGET_MET"
            break

    completed = [item["confirmation"] for item in round_results if "confirmation" in item]
    best = min(completed, key=lambda item: (item["delta_nll"], item["candidate"]), default=None)
    normal = stop in ("MAX_ROUNDS_REACHED", "HISTORICAL_TARGET_MET", "BUDGET_EXHAUSTED")
    return {
        "state": "COMPLETED" if normal else "FAILED",
        "registration_sha": reg["registration_sha"], "rounds": round_results,
        "stop_reason": stop, "target_met": stop == "HISTORICAL_TARGET_MET", "best_confirmed": best,
        "independent_holdout": reg["independent_holdout"], "new_training_runs": reg["new_training_runs"],
    }


def main(output=OUT):
    output = Path(output).resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with C.lock(output / ".loop.lock"):
        result = C.seal(run(output, registration(output)), "report_sha")
        path = output / ("report.json" if result["state"] == "COMPLETED" else "failed-run.json")
        C.write(path, result, immutable=result["state"] == "COMPLETED")
    print(path, flush=True)
    return 0 if result["state"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
