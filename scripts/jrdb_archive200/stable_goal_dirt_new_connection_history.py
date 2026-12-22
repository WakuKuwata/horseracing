"""Test D−7 jockey/trainer residual histories on top of the v19 dirt foundation."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connection_peer_2023 as signed_v19
from . import stable_goal_dirt_new_peer_noids_july as current_july
from . import stable_goal_dirt_new_peer_composition as peer


c, flat, parent, fitting = peer.c, peer.flat, peer.parent, peer.fitting
KEYS, LABELS, HEADS = peer.KEYS, peer.LABELS, peer.HEADS
OUT = peer.OUT.with_name("stable-goal-dirt-new-connection-history-20261205-v1")
CONTROL, CHALLENGER = ARMS = (
    "peer_without_connection_ids",
    "shrunk_connection_history",
)
TEST = 2023
DIAGNOSTIC = (2024, 2025)
FIRST_HISTORY, LAST_HISTORY = 2014, 2025
LAG, WIDTH, SHRINK = 7, 365, 40
ROLES = current_july.EXCLUDED
FEATURES = {
    "jockey_id": "dirt_rider_pre_cutoff_reference_residual_365d",
    "trainer_id": "dirt_trainer_pre_cutoff_reference_residual_365d",
}


def _archive(form, manifest, pins):
    ledger, evidence = [], {}
    for year in range(FIRST_HISTORY, LAST_HISTORY + 1):
        signed = manifest["years"][str(year)]["files"]
        declarations = pd.read_parquet(
            peer._file(peer.LONG, signed, "features", pins),
            columns=[*KEYS, "track_code", "entry_status"],
        )
        labels = pd.read_parquet(
            peer._file(peer.LONG, signed, "labels", pins),
            columns=[*KEYS, "finish_order", "training_eligible"],
        )
        references = pd.read_parquet(
            peer._file(peer.LONG, signed, "comparison", pins),
            columns=[*KEYS, "kijun_odds"],
        )
        started = declarations.loc[
            declarations.track_code.eq(2) & declarations.entry_status.eq("started"),
            KEYS,
        ]
        outcome = flat._join(started, labels, ["finish_order", "training_eligible"])
        rankings = flat._join(outcome, references, ["kijun_odds"])
        formal = form.loc[
            form.race_date.str.startswith(str(year)),
            [*KEYS, *ROLES, "finish_order", "abnormal_code"],
        ]
        all_rows = rankings.merge(
            formal,
            on=KEYS,
            how="left",
            validate="one_to_one",
            suffixes=("_settled", ""),
            indicator=True,
        )
        fields = all_rows.race_id
        sizes = all_rows.horse_id.groupby(fields, observed=True).transform("size")
        prior_odds = all_rows.kijun_odds.to_numpy(float, na_value=np.nan)
        complete = (
            all_rows["_merge"].eq("both")
            & all_rows.training_eligible
            & all_rows.finish_order.eq(all_rows.finish_order_settled)
            & all_rows.finish_order.ge(1)
            & all_rows.finish_order.le(sizes)
            & ~all_rows.abnormal_code.isin((1, 2, 3, 4, 5, 6))
            & sizes.ge(3)
            & np.isfinite(prior_odds)
            & (prior_odds >= 1)
        )
        good = complete.fillna(False).groupby(fields, observed=True).transform("all")
        full = all_rows.loc[good].copy()
        actual_finish = full.groupby("race_id", observed=True).finish_order.rank(
            method="average"
        )
        reference_rank = full.groupby("race_id", observed=True).kijun_odds.rank(
            method="average"
        )
        residual = (reference_rank - actual_finish).div(sizes.loc[good] - 1)
        c.require(
            residual.between(-1, 1).all()
            and np.allclose(
                residual.groupby(full.race_id, observed=True).sum(),
                0,
                atol=1e-12,
                rtol=0,
            ),
            "DIRT_CONN_HIST_RESIDUAL_RACE_MEAN",
        )
        ledger.append(full[[*KEYS, *ROLES]].assign(residual=residual.astype(float)))
        evidence[str(year)] = {
            "official_started_races": int(started.race_id.nunique()),
            "complete_formal_reference_races": int(full.race_id.nunique()),
            "complete_formal_reference_rows": len(full),
            "known_roles": {role: int(full[role].notna().sum()) for role in ROLES},
        }
    data = flat._order(pd.concat(ledger, ignore_index=True))
    c.require(
        not data.duplicated(KEYS).any() and len(data) > 0, "DIRT_CONN_HIST_ARCHIVE_KEYS"
    )
    return data, evidence


def _ordinals(series):
    return series.to_numpy(dtype="datetime64[D]").astype(np.int64)


def _people(past, role):
    result = {}
    for person, rows in past.groupby(role, observed=True, sort=False):
        dates, residual = _ordinals(rows.race_date), rows.residual.to_numpy(float)
        c.require(np.all(dates[1:] >= dates[:-1]), "DIRT_CONN_HIST_LEDGER_UNSORTED")
        result[person] = (dates, np.r_[0.0, np.cumsum(residual)])
    return result


def project(rows, past, *, support=False):
    dirt = rows.loc[rows.track_code.eq(2), [*KEYS, *ROLES]].reset_index(drop=True)
    through = _ordinals(dirt.race_date) - LAG
    results = {}
    for role, feature in FEATURES.items():
        known = _people(past, role)
        data = np.full(len(dirt), np.nan)
        count = np.zeros(len(dirt), dtype=np.int64)
        for role_id, subset in dirt.groupby(
            role, observed=True, sort=False
        ).indices.items():
            if role_id not in known:
                data[subset] = 0
                continue
            dates, total = known[role_id]
            b = np.searchsorted(dates, through[subset], side="right")
            a = np.searchsorted(dates, through[subset] - WIDTH + 1, side="left")
            n = b - a
            count[subset] = n
            data[subset] = (total[b] - total[a]) / (n + SHRINK)
        results[feature] = data
        if support:
            results[f"{feature}_count"] = count
    return flat._order(
        rows.merge(
            dirt[KEYS].assign(**results), on=KEYS, how="left", validate="one_to_one"
        )
    )


def _diagnose(cards, ledger):
    merged = ledger.loc[
        ledger.race_date.str[:4].isin(map(str, DIAGNOSTIC)), [*KEYS, "residual"]
    ]
    sample = project(cards, ledger, support=True).merge(
        merged, on=KEYS, validate="one_to_one"
    )
    report = {}
    for year, rows in sample.groupby(sample.race_date.str[:4]):
        report[year] = {
            "races": int(rows.race_id.nunique()),
            "runners": len(rows),
            "roles": {},
        }
        for role, feature in FEATURES.items():
            eligible = rows.loc[rows[f"{feature}_count"].gt(0)]
            report[year]["roles"][role] = {
                "rows_with_prior_starts": len(eligible),
                "pearson_to_future_relative_finish": float(
                    eligible[feature].corr(eligible.residual)
                ),
                "mean_outcome_by_signed_estimate": {
                    sign: float(frame.residual.mean())
                    for sign, frame in (
                        ("positive", eligible.loc[eligible[feature].gt(0)]),
                        ("negative", eligible.loc[eligible[feature].lt(0)]),
                    )
                },
            }
    return report


def _context(store):
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            signed_v19,
            signed_v19.protocol,
            current_july,
            peer,
            fitting,
            parent.train,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    config = parent.train.policy()
    foundation = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])[
        "flat"
    ]
    base = {
        **foundation,
        "numeric": [*foundation["numeric"], *peer.FEATURES],
        "categorical": [
            name for name in foundation["categorical"] if name not in ROLES
        ],
    }
    new = {**base, "numeric": [*base["numeric"], *FEATURES.values()]}
    july = read(current_july.OUT / "registration.json", "registration_sha", pins)
    july_report = read(current_july.OUT / "report.json", "report_sha", pins)
    c.require(
        july_report["registration_sha"] == july["registration_sha"]
        and july["predictor_order"] == base["numeric"] + base["categorical"]
        and july["dropped_categorical_ids"] == list(ROLES)
        and set([*ROLES, *parent.ODDS_PROBES]).isdisjoint(
            new["numeric"] + new["categorical"]
        ),
        "DIRT_CONN_HIST_V19_BINDING",
    )
    reference_inputs = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    path = fitting.OUT / "training_full.parquet"
    training = table(path, reference_inputs["files"][path.name], pins)
    training = flat._order(training.loc[training.race_date.lt("2026-01-01")])
    path = fitting.OUT / "dirt_archive_full.parquet"
    recent = table(path, reference_inputs["files"][path.name], pins)
    recent = flat._order(
        recent.loc[recent.race_date.str[:4].isin(map(str, DIAGNOSTIC))]
    )
    with patch.object(peer, "HOLDOUT_YEARS", (TEST,)):
        held, census = peer._holdout_rosters(training, pins)
    graph_runs, graph_plan, tape, grade = signed_v19.protocol._graph_sources(pins)
    pd.testing.assert_frame_equal(
        held[[*KEYS, *LABELS]],
        tape[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    known_plan = read(signed_v19.OUT / "registration.json", "registration_sha", pins)
    known = read(signed_v19.OUT / "report.json", "report_sha", pins)
    c.require(
        known_plan["registration_sha"] == known["registration_sha"]
        and known["same_day_jra_odds_mutation_bitwise"]
        and not known["saved_morning_used"]
        and known_plan["holdout_keys"] == sorted(set(held.race_id)),
        "DIRT_CONN_HIST_OLDER_GRAPH_WITNESS",
    )
    formal = flat.refinement.RELEASE / "form.parquet"
    proof = read(formal.with_name("manifest.json"), "release_sha", pins)
    fields = pd.read_parquet(
        flat._checked_file(formal, proof["files"][formal.name], pins),
        columns=[*KEYS, *ROLES, "track_code", "finish_order", "abnormal_code"],
        filters=[
            ("race_date", ">=", f"{FIRST_HISTORY}-01-01"),
            ("race_date", "<", f"{LAST_HISTORY + 1}-01-01"),
            ("track_code", "=", 2),
        ],
    )
    manifest = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    history, coverage = _archive(fields, manifest, pins)
    known_report = {
        name: table(signed_v19.OUT / name, known["files"][name], pins)
        for name in ("raw.parquet", "corrected.parquet")
    }
    doses = [
        parent.train.period(date(year, month, 1), config)
        for year in (TEST, *DIAGNOSTIC)
        for month in (1, 7)
    ]
    registration = c.seal(
        {
            "candidate": CHALLENGER,
            "control": CONTROL,
            "control_release_foundation_sha": july_report["report_sha"],
            "hypothesis": "Use two back-looking estimates of rider and trainer outcome residuals versus historical JRDB reference ranks, preserving peer-composition predictors and keeping the raw IDs out of the trees.",
            "novelty": "Older dirt connection studies used unadjusted merit, local venue records or pair IDs. This combines independent individual role estimates of within-dirt-race reference-rank residual with a fixed 40-start shrinkage on the v19 no-ID peer foundation.",
            "reference_source": "Signed long JRDB KYI comparison `kijun_odds`. No contemporaneous odds by the new projection. Official settled outcomes and actual rider/trainer IDs are verified against formal SED. Require complete ordinary finishes and positive reference values on every participating runner.",
            "recipe": {
                "age_of_label_min_days": LAG,
                "lookback_days": WIDTH,
                "window": "365 days inclusive ending D−7",
                "shrink_by_starts": SHRINK,
                "relative_residual": "(average reference rank−average actual finish rank)/(starters−1)",
                "model_columns": list(FEATURES.values()),
                "ids_are_join_only": list(ROLES),
            },
            "diagnostic_periods": list(DIAGNOSTIC),
            "diagnostics": _diagnose(recent, history),
            "holdout_window": ["2023-01-01", "2024-01-01"],
            "holdout_races": sorted(set(held.race_id)),
            "holdout_census": census,
            "other_use_of_2023": "Used for other independent analyses including v19 reference qualification. No candidate result for the historical rider/trainer signal was read before fixing the recipe or tests. Earlier 2023 results may enter later cohorts as time-valid historical predictors.",
            "certainty_scope": "Calendar holdout is candidate-specific. Signed retrospective original files do not prove historic live morning receipt timestamps. Shared v19 correction mathematics evaluated on the exact matched 2023 graph and archived signed predecessors.",
            "signed_heldout_control_sha": known["report_sha"],
            "signed_correction_graph_sha": graph_runs["report_sha"],
            "chronological_folds": doses,
            "history_source_census": coverage,
            "same_day_jra_odds_used": False,
            "saved_morning_evidence_used": False,
            "source_pins": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    return (
        registration,
        training,
        held,
        recent,
        history,
        known_report,
        tape,
        graph_plan,
        grade,
        base,
        new,
        config,
        pins,
    )


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _prove_chronology(rows, history):
    stamps = sorted(
        set(
            rows.groupby(rows.race_date.str[:4])
            .race_date.agg(["min", "max"])
            .to_numpy()
            .ravel()
        )
    )
    projection = {}
    for stamp in stamps:
        today = rows.loc[rows.race_date.eq(stamp)].reset_index(drop=True)
        cutoff = (date.fromisoformat(stamp) - timedelta(days=LAG)).isoformat()
        later = history.loc[history.race_date.gt(cutoff)].assign(residual=99.0)
        older = history.loc[history.race_date.le(cutoff)]
        features = [*KEYS, *FEATURES.values()]
        a = project(today, older)[features]
        b = project(today, flat._order(pd.concat([older, later], ignore_index=True)))[
            features
        ]
        alteration = today.assign(
            **parent.ODDS_PROBES, kijun_odds=999, finish_order=999
        )
        oracle = project(alteration, history)[features]
        # Prefix sums are unaffected by edits strictly after the upper bound.
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        pd.testing.assert_frame_equal(a, oracle, check_exact=True)
        projection[stamp] = cutoff
    return projection


def _control_parity(rows, original, *, corrected):
    final = [f"{CONTROL}_{name}" for name in HEADS]
    pd.testing.assert_frame_equal(
        rows[[*KEYS, *LABELS]],
        original[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    np.testing.assert_array_equal(
        rows[final].to_numpy(),
        original[final].to_numpy(),
        f"reference physical parity at stage corrected={corrected}",
    )


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    (
        reg,
        train,
        held,
        recent,
        ledger,
        previous,
        tape,
        graph_plan,
        grade,
        base,
        trial,
        config,
        pins,
    ) = _context(store)
    safeguards = _prove_chronology(pd.concat([held, recent], ignore_index=True), ledger)
    learning = project(peer._project_verified(train), ledger)
    targets = {
        "heldout": project(peer._project_verified(held), ledger),
        "development": project(peer._project_verified(recent), ledger),
    }
    parts = {name: [] for name in targets}
    records = {}
    for window in reg["chronological_folds"]:
        stamp = window["anchor"]
        anchor = date.fromisoformat(stamp)
        cohort = "heldout" if anchor.year == TEST else "development"
        learn, calibrate = parent.train._split(
            learning, "flat", window, config, learning.race_date.max()
        )
        models = {
            arm: peer._fit_components(learn, calibrate, spec, anchor, pins)
            for arm, spec in zip(ARMS, (base, trial), strict=True)
        }
        targets_one = fitting._rows_for_fold(targets[cohort], window)
        forecast = peer._predict(targets_one, models)
        # IDs are required only for the archived history projection; they are not tree inputs.
        jitter = targets_one.assign(
            **parent.ODDS_PROBES, **dict.fromkeys(ROLES, "synthetic-unused-ID")
        )
        pd.testing.assert_frame_equal(
            forecast, peer._predict(jitter, models), check_exact=True
        )
        parts[cohort].append(forecast)
        records[stamp] = {
            "training_last": learn.race_date.max(),
            "calibration_last": calibrate.race_date.max(),
            "paired_races": int(forecast.race_id.nunique()),
            "new_tree_fits": 4,
            "files": {
                arm: parent._weights_files(
                    store,
                    stamp,
                    arm,
                    {
                        name: ([model], spec)
                        for name, (model, spec) in models[arm].items()
                    },
                )
                for arm in ARMS
            },
        }
        print(
            stamp,
            cohort,
            records[stamp]["paired_races"],
            "paired trees sealed",
            flush=True,
        )
    historical_raw = flat._order(pd.concat(parts["heldout"], ignore_index=True))
    _control_parity(historical_raw, previous["raw.parquet"], corrected=False)
    with patch.object(signed_v19, "ARMS", ARMS):
        corrected, parity = signed_v19._correct(
            historical_raw, tape, graph_plan, grade, pins
        )
    _control_parity(corrected, previous["corrected.parquet"], corrected=True)
    modern = flat._order(pd.concat(parts["development"], ignore_index=True))

    def measure(rows):
        return fitting.measure(rows, reference=CONTROL, arms=ARMS)

    outputs = {
        "holdout-raw.parquet": historical_raw,
        "holdout-corrected.parquet": corrected,
        "development-raw.parquet": modern,
    }
    files = {
        name: c.file_sha(store.write_parquet(name, data))
        for name, data in outputs.items()
    }
    coverage = {
        name: {f: int(rows[f].notna().sum()) for f in FEATURES.values()}
        for name, rows in targets.items()
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "paired_annual_results": {
                    "raw": measure(historical_raw),
                    "corrected": measure(corrected),
                },
                "development_raw_results": {
                    year: measure(rows)
                    for year, rows in modern.groupby(modern.race_date.str[:4])
                },
                "live_comparator_refit_bitwise": True,
                "v19_corrected_parity_bitwise": True,
                "graph_witness": parity,
                "past_cutoff_mutation_dates": safeguards,
                "quote_and_direct_id_mutation_bitwise": True,
                "coverage": coverage,
                "saved_morning_evidence_used": False,
                "fits": records,
                "files": files,
                "source_pins": pins,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print({"register": register, "fit": fit}[args.action](args.output), flush=True)
