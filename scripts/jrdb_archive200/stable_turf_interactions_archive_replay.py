"""Check fixed turf interaction candidates on 2020 and 2021 archive races."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import stable_turf_feature_interactions as study

w, q, c, common = study.w, study.q, study.c, study.common
ROOT = q.ROOT / "artifacts/jrdb-morning-dataset"
EVIDENCE = ROOT / "stable-turf-feature-interactions-20261201-v1"
ARCHIVE = ROOT / "stable-dirt-archived-adoption-20261201-v1"
PERIODS = (2020, 2021)


def _scores(rows, baseline, alternatives):
    labels = w.refine.prev._fast_layout(rows)
    sizes = labels[0]
    days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    metrics = q._metrics(baseline, labels)
    changes = {}
    for key, values in alternatives.items():
        evidence = q._metrics(values, labels)
        changes[key] = {}
        for band, mask in w.lite._masks(rows, sizes).items():
            if not mask.any():
                continue
            pair, reference = [
                w.lite.s._subset(item, mask) for item in (evidence, metrics)
            ]
            a, b = [w.a._summarize(entry) for entry in (pair, reference)]
            changes[key][band] = {
                "races": int(mask.sum()),
                "delta": {m: a[m] - b[m] for m in study.METRICS},
                "day95": q._day_interval(pair, reference, days[mask]),
            }
    return {"races": len(sizes), "days": len(set(days)), "comparisons": changes}


def run(output):
    store = w.ArtifactStore(output.resolve())
    report = c._sealed(EVIDENCE / "report.json", "report_sha")
    selected = c._sealed(EVIDENCE / "selection.json", "selection_sha")
    archive = c._sealed(ARCHIVE / "report.json", "report_sha")
    c.REQUIRE(
        selected["selection_sha"] == report["selection_sha"],
        "TURF_INTERACTION_ARCHIVE_SELECTION_CHANGED",
    )
    passed = set(report["passes_all"]["delta"])
    trials = [t for t in selected["trials"] if t["id"] in passed]
    c.REQUIRE(
        trials and selected["nominations"]["all_turf"] in passed,
        "TURF_INTERACTION_ARCHIVE_NO_CANDIDATES",
    )
    axes, spec, _, _, refs, _, choices, _ = q._load_history()
    original = next(t for t in choices["candidates"] if t["id"] == w.ANCHOR)
    for p in (
        Path(__file__),
        Path(study.__file__),
        EVIDENCE / "report.json",
        EVIDENCE / "selection.json",
        ARCHIVE / "report.json",
    ):
        refs[str(p)] = common.file_sha(p)
    pin = common.seal(
        {
            "trials": trials,
            "lead": selected["nominations"]["all_turf"],
            "evaluation_years": PERIODS,
            "evidence": "Extra reconstructed periods for these fixed candidates. These years were used by other research. Original morning receipt time is unknown.",
            "method": "Freeze the candidates that passed the same three scores in all existing replay cohorts. Recreate v6 turf, reusing the all-flat chronologically fitted global models from the dirt adoption replay.",
            "source_pins": refs,
        },
        "registration_sha",
    )
    store.write_json("registration.json", pin)
    cohorts, scores = [], {}
    year_of = axes.race_date.str[:4].astype(int)
    for year in PERIODS:
        key = str(year)
        entry = f"{year}/global/predictions.parquet"
        fit = f"{year}/training.json"
        for relative in (entry, fit):
            path = ARCHIVE / relative
            refs[str(path)] = common.file_sha(path)
            c.REQUIRE(
                refs[str(path)] == archive["outputs"][relative],
                "TURF_INTERACTION_ARCHIVE_FILES_CHANGED",
            )
        receipt = common.read(ARCHIVE / fit)["global"]
        raw = pd.read_parquet(ARCHIVE / entry)
        rows = axes.loc[year_of.eq(year)].reset_index(drop=True)
        columns = w.rank.PREDICTIONS
        global_ = raw[columns].to_numpy()
        c.REQUIRE(
            list(rows[c.KEYS].itertuples(index=False, name=None))
            == list(raw[c.KEYS].itertuples(index=False, name=None))
            and c._hash(global_) == receipt["prediction_values_sha256"]
            and receipt["training_last_day"][:4] == str(year - 2)
            and receipt["calibration_year"] == year - 1,
            "TURF_INTERACTION_ARCHIVE_GLOBAL_CHANGED",
        )
        sizes = w.refine.prev._fast_layout(rows)[0]
        snapshot = date.fromisoformat(rows.race_date.min())
        old = axes.loc[year_of.between(2016, year - 2)].reset_index(drop=True)
        w.lite._prepare(old, rows, spec, year)
        try:
            base_raw, _ = w.lite._fit(
                w.lite._key(original), {original["trees"]}, store.root / key / "v6-turf"
            )
        finally:
            w.lite.CACHE.clear()
        specialist = w.lite.s._compose("joint", base_raw[original["trees"]], (), sizes)
        incumbent = w.lite.s._mix(
            global_,
            specialist,
            w.lite._masks(rows, sizes)["all_turf"],
            sizes,
            original["weight"],
        )
        rows, control = w._slice(rows, {"production": global_, w.ANCHOR: incumbent})
        available = axes.loc[year_of.between(2016, year - 1)].reset_index(drop=True)
        fitted, records = study._fit(
            available,
            rows,
            spec,
            snapshot,
            year,
            w._model_rounds(trials),
            store.root / key / "models",
        )
        store.write_json(f"{year}/training.json", records)
        layout = w.refine.prev._fast_layout(rows)
        lengths = layout[0]
        gate = w.lite._masks(rows, lengths)
        baseline = control[w.ANCHOR]
        forecasts = {}
        for trial in trials:
            mask = np.repeat(gate[trial["gate"]], lengths)
            pred = baseline.copy()
            alternative = (
                0.6 * control["production"][mask]
                + 0.4 * fitted[trial["models"][0]][trial["trees"]][mask]
            )
            pred[mask] += trial["replace"] * (alternative - baseline[mask])
            q._probability_contract(pred, lengths)
            forecasts[trial["id"]] = pred
        cols = {
            f"{name}_{m}": p[:, j]
            for name, p in {**forecasts, "v6_turf": baseline}.items()
            for j, m in enumerate(columns)
        }
        store.write_parquet(f"{year}/predictions.parquet", rows[c.KEYS].assign(**cols))
        scores[key] = _scores(rows, baseline, forecasts)
        store.write_json(f"{year}/results.json", scores[key])
        cohorts.append((rows, baseline, forecasts))
        print(
            year,
            scores[key]["races"],
            {
                k[:8]: s["all_turf"]["delta"]
                for k, s in scores[key]["comparisons"].items()
            },
            flush=True,
        )
    scores["pooled"] = _scores(
        pd.concat([r for r, _, _ in cohorts], ignore_index=True),
        np.concatenate([p for _, p, _ in cohorts]),
        {t["id"]: np.concatenate([v[t["id"]] for _, _, v in cohorts]) for t in trials},
    )
    better = [
        t["id"]
        for t in trials
        if all(
            max(s["comparisons"][t["id"]]["all_turf"]["delta"].values()) < 0
            for s in scores.values()
        )
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": pin["registration_sha"],
                "scored": scores,
                "improves_three_in_both_years": better,
                "source_pins": refs,
                "original_morning_receipt_proven": False,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
