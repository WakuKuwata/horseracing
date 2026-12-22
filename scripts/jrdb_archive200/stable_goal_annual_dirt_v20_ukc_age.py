"""Test exact submitted birth ages with the frozen dirt v20 foundation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_new_connection_history as history
from . import stable_goal_turf_ukc_birth_age as ukc

c, flat, fitting, parent, peer = history.c, history.flat, history.fitting, history.parent, history.peer
KEYS, HEADS, LABELS = history.KEYS, history.HEADS, history.LABELS
CONTROL, CHALLENGER = history.CHALLENGER, "v20_with_exact_ukc_age"
OUT = history.OUT.with_name("stable-goal-annual-dirt-v20-ukc-age-20261205-v1")
MODERN = history.OUT.with_name("stable-goal-annual-dirt-v20-modern-residuals-20261205-v1")


def _model_files(report, months, pins):
    result = {}
    for period in months:
        stamp = period["anchor"]
        files = report["fits"][stamp]["files"][CONTROL]
        models = {}
        for role in parent.adopted.COMPONENTS:
            checked = {
                Path(name).name: flat._checked_file(history.OUT / name, expected, pins)
                for name, expected in files.items() if Path(name).parent.name == role
            }
            models[role] = (checked["stage-1.txt"], c.read(checked["model-inputs.json"]))
        result[stamp] = models
    return result


def _inputs(store):
    with TemporaryDirectory(prefix="dirt-ukc-v20-source-") as directory:
        _, learned, held, recent, ledger, _, graph, graph_plan, corrected, _, model_spec, config, pins = (
            history._context(ArtifactStore(Path(directory)))
        )
    read, table = flat.production._doc, flat.production._table
    pins.update({
        path: c.file_sha(path) for path in (str(Path(__file__).resolve()), str(Path(ukc.__file__).resolve()))
    })
    baseline = read(history.OUT / "report.json", "report_sha", pins)
    benchmark = read(history.OUT / "registration.json", "registration_sha", pins)
    diagnostic = read(MODERN / "report.json", "report_sha", pins)
    c.require(
        baseline["registration_sha"] == benchmark["registration_sha"]
        and diagnostic["signed_prediction_report"] == baseline["report_sha"]
        and diagnostic["period"] == ["2024-01-01", "2026-01-01"]
        and not baseline["saved_morning_evidence_used"]
        and columns_unique(model_spec),
        "DIRT_UKC_AGE_BENCHMARK",
    )
    learning = flat._order(learned.loc[learned.race_date.lt("2024-01-01")])
    inputs = ("holdout-raw.parquet", "holdout-corrected.parquet")
    raw, after = (table(history.OUT / name, baseline["files"][name], pins) for name in inputs)
    for reference in (raw, after):
        pd.testing.assert_frame_equal(
            reference[[*KEYS, *LABELS]], held[[*KEYS, *LABELS]], check_exact=True, check_dtype=False,
        )
    archive_data, _, archive_stats = ukc._attach_archival(learning, pins)
    diagnostic_data, _, recent_stats = ukc._attach_archival(recent, pins)
    target = flat._join(held, archive_data[[*KEYS, *ukc.AGE]], ukc.AGE)
    years = {
        year: {name: int(rows[name].notna().sum()) for name in ukc.AGE}
        for year, rows in diagnostic_data.groupby(diagnostic_data.race_date.str[:4])
    }
    c.require(
        all(target[name].notna().any() and target[name].nunique() > 1 for name in ukc.AGE),
        "DIRT_UKC_AGE_ARCHIVE_COVERAGE",
    )
    months = [value for value in benchmark["chronological_folds"] if value["anchor"].startswith("2023")]
    models = _model_files(baseline, months, pins)
    plan = c.seal(
        {
            "candidate": CHALLENGER,
            "reference": CONTROL,
            "hypothesis": "January-based registered age hides actual age differences among peers. Age in days can distinguish older runners' remaining competitive form and younger rivals' maturity.",
            "new_predictors": list(ukc.AGE),
            "novelty": "Exact age features were tried with an older turf model. This transfers the known UKC decoder and feature definitions to current v20 dirt marginal predictions.",
            "modern_residual_study_sha": diagnostic["report_sha"],
            "source_eligibility": "Signed matching dated UKC originals. Withhold inconsistent, missing, or internally future birth-date records. Archive cutoff times are reconstructed.",
            "diagnostic_only_2024_25": {"feature_counts": years, "resolution": dict(recent_stats)},
            "confirmation_interval": ["2023-01-01", "2024-01-01"],
            "exact_target_ids": sorted(target.race_id.unique()),
            "exact_target_days": sorted(target.race_date.unique()),
            "past_evaluations": "Prior 2023 results for different candidates are known. This candidate uses only contemporary v20 development diagnostics to choose its feature family.",
            "history_source": dict(archive_stats),
            "control_report_sha": baseline["report_sha"],
            "same_day_odds_in_prediction": False,
            "saved_morning_used": False,
            "windows": months,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, archive_data, target, ledger, graph, graph_plan, corrected, model_spec, config, raw, after, models, pins


def columns_unique(spec):
    return not (set(ukc.AGE) & set(spec["numeric"] + spec["categorical"]))


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, training, target, ledger, graph, graph_plan, weights, spec, config, raw, after, baselines, pins = _inputs(store)
    if register_only:
        return plan["registration_sha"]

    training = history.project(peer._project_verified(training), ledger)
    target = history.project(peer._project_verified(target), ledger)
    contract = {**spec, "numeric": [*spec["numeric"], *ukc.AGE]}
    folds, receipts = [], {}
    comparator = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    for window in plan["windows"]:
        stamp = window["anchor"]
        learn, tune = parent.train._split(training, "flat", window, config, training.race_date.max())
        existing = {
            role: (lgb.Booster(model_file=str(path)), settings)
            for role, (path, settings) in baselines[stamp].items()
        }
        candidate = peer._fit_components(learn, tune, contract, date.fromisoformat(stamp), pins)
        arms = {CONTROL: existing, CHALLENGER: candidate}
        rows = fitting._rows_for_fold(target, window)
        values = peer._predict(rows, arms)
        pd.testing.assert_frame_equal(
            values[comparator], fitting._rows_for_fold(raw, window)[comparator], check_exact=True, check_dtype=False,
        )
        pd.testing.assert_frame_equal(
            values, peer._predict(rows.assign(**parent.ODDS_PROBES), arms), check_exact=True,
        )
        receipts[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "races": rows.race_id.nunique(),
            "files": parent._weights_files(
                store, stamp, CHALLENGER,
                {role: ([model], layout) for role, (model, layout) in candidate.items()},
            ),
        }
        folds.append(values)
        print(stamp, "two dated UKC history fits", flush=True)
    paired = flat._order(pd.concat(folds, ignore_index=True))
    with patch.object(history.signed_v19, "ARMS", (CONTROL, CHALLENGER)):
        corrected, parity = history.signed_v19._correct(paired, graph, graph_plan, weights, pins)
    pd.testing.assert_frame_equal(
        corrected[comparator], after[comparator], check_exact=True, check_dtype=False,
    )
    output_files = {
        name: c.file_sha(store.write_parquet(name, frame))
        for name, frame in (("raw.parquet", paired), ("corrected.parquet", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "actual_new_tree_fits": 4,
                "folds": receipts,
                "raw": fitting.measure(paired, reference=CONTROL, arms=(CONTROL, CHALLENGER)),
                "corrected": fitting.measure(corrected, reference=CONTROL, arms=(CONTROL, CHALLENGER)),
                "exact_stock_correction_parity": parity,
                "files": output_files,
                "same_day_quote_mutation_bitwise": True,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.stage == "register"), flush=True)
