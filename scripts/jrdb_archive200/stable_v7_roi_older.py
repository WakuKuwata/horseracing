"""Replay already selected ticket rules against the 2020–2021 JRDB archive."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_roi as roi
from . import stable_v7_roi_forecasts as models
from . import stable_v7_roi_prices as prices

ROOT = prices.ROOT / "artifacts/jrdb-morning-dataset"
SOURCES = {
    "turf": (
        ROOT / "stable-turf-interactions-archive-replay-20261201-v1",
        "ab0197407c81cf02bfb7598cef96b6ce1170b17f3f1f9a66452245ce71fd74f3",
    ),
    "dirt": (ROOT / "stable-dirt-archived-adoption-20261201-v1", "fixed_12_5"),
}
YEARS = ("2020", "2021")


def run(output, previous):
    store = ArtifactStore(output.resolve())
    main = roi._sealed(previous / "report.json", "report_sha")
    selection = roi._sealed(roi._pinned(previous, main, "selection.json"), "selection_sha")
    rules = roi.common.read(roi._pinned(previous, main, "rules.json"))
    roi.common.require(selection["selection_sha"] == main["selection_sha"], "OLDER_RULES_CHANGED")

    features = prices.core.PRIOR / "features.parquet"
    reg = roi._sealed(features.with_name("registration.json"), "registration_sha")
    roi.common.require(
        roi.common.file_sha(features) == reg["sources"][str(features)], "OLDER_LABELS_CHANGED"
    )
    reports = {
        surface: roi._sealed(folder / "report.json", "report_sha")
        for surface, (folder, _) in SOURCES.items()
    }
    labeled = pd.read_parquet(features, columns=[*models.c.KEYS, *models.LABELS, "track_code"])
    labeled = labeled.loc[labeled.race_date.str[:4].isin(YEARS)]
    forecasts = []
    for year, rows in labeled.groupby(labeled.race_date.str[:4], sort=True):
        preds = {}
        for surface, (folder, prefix) in SOURCES.items():
            columns = {f"{prefix}_{name}": name for name in models.NATIVE}
            file = roi._pinned(folder, reports[surface], f"{year}/predictions.parquet")
            preds[surface] = pd.read_parquet(file, columns=[*roi.KEYS, *columns]).rename(columns=columns)
        forecasts.append(models._merge(rows.reset_index(drop=True), preds))
    forecast = pd.concat(forecasts, ignore_index=True)
    rows, proof, inventory = prices._proxy(forecast, date.fromisoformat(YEARS[0] + "-01-01"))
    quote = pd.DataFrame.from_records(rows, columns=prices.COLUMNS)
    price_file = store.write_parquet("prices.parquet", quote)
    proof_file = store.write_json("price-evidence.json", proof)
    frame, missing = roi._join(quote, forecast)
    checks = {market: {} for market in roi.MARKETS}
    for (slot, market), races in frame.groupby(["slot", "market"], sort=False):
        ids = set(selection["per_slot"][market][slot].values()) | set(selection["portable"][market].values())
        book = roi.Book(races, market, slot)
        checks[market][slot] = roi._check(
            book, sorted(ids), {rule["id"]: rule for rule in rules[market]}, official=False, years=YEARS
        )
        print(f"{market} {slot}: {len(book.days)} races", flush=True)
    return store.write_json(
        "report.json",
        roi.common.seal(
            {
                "main_report_sha": main["report_sha"],
                "selection_sha": selection["selection_sha"],
                "model_reports": {surface: report["report_sha"] for surface, report in reports.items()},
                "labels_sha": reg["sources"][str(features)],
                "inventory": inventory,
                "unmatched_price_fields": missing,
                "scope": "No ticket-rule retuning. Historical vintages replayed on earlier years, not a future holdout.",
                "checks": checks,
                "outputs": {p.name: roi.common.file_sha(p) for p in (price_file, proof_file)},
                "code_sha": {
                    Path(path).name: roi.common.file_sha(path)
                    for path in (__file__, roi.__file__, prices.__file__, models.__file__)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output, args.previous), flush=True)
