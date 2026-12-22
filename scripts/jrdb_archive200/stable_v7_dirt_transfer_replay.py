"""Replay the frozen dirt-form recipe on 2022 using coefficients fit in 2021."""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_dirt_transfer_search as search
from . import stable_v7_probability_candidates_older as older

probe, common, keys = search.probe, search.common, search.keys
residual = search.residual
VINTAGE = probe.ROOT / "stable-v7-reliability-2022-20261202-v1"
EXPERIMENT = probe.ROOT / "stable-v7-dirt-transfer-search-20261202-v1"
RULE = "8f7418153f8e2dc93136d23e783b8394c159fb886bd6928155004540349b8da4"


def run(output):
    store = ArtifactStore(output.resolve())

    def from_report(folder, report, file):
        return probe.roi._pinned(folder, report, file)

    study = probe.roi._sealed(EXPERIMENT / "report.json", "report_sha")
    selected = probe.roi._sealed(
        from_report(EXPERIMENT, study, "selection.json"), "selection_sha"
    )
    common.require(
        selected["selection_sha"] == study["selection_sha"]
        and RULE in study["passes_every_holdout_against_both"],
        "DIRT_TRANSFER_2022_RULE_NOT_FROZEN",
    )
    rule = next(t for t in selected["rules"] if t["id"] == RULE)
    draw_study = probe.roi._sealed(search.SOURCE / "report.json", "report_sha")
    draw_rules = json.loads(
        from_report(search.SOURCE, draw_study, "rules.json").read_text()
    )
    draw = next(t for t in draw_rules if t["id"] == search.DRAW)
    vintage = probe.roi._sealed(VINTAGE / "report.json", "report_sha")
    vintage_file = from_report(VINTAGE, vintage, "dirt/forecasts.parquet")
    first_date = pd.to_datetime(
        pd.read_parquet(vintage_file, columns=["race_date"]).race_date.min()
    )
    past, source_reports, _ = older._older_panels()
    year = past["dirt", "2021"]
    last = year.rows.race_date.max()
    common.require(
        pd.Timestamp(last) <= first_date - timedelta(days=8),
        "DIRT_TRANSFER_2022_TRAINING_CUTOFF",
    )
    archive, _, cards, _, pins = search._raw_features()
    prior = {
        side: search._facts(
            side,
            archive.loc[archive.seen_on.le(pd.Timestamp(last))],
            set(year.rows.horse_id),
        )
        for side in (1, 2)
    }
    draw_coef = residual._fit(
        year, residual._design(year, year.rows)[draw["family"]], draw["penalty"]
    )

    def draw_anchor(panel, source):
        design = residual._design(panel, source)[draw["family"]]
        p = panel.p + draw["share"] * (panel._balanced(design @ draw_coef) - panel.p)
        return probe.Panel(
            panel.rows.assign(**dict(zip(probe.HEADS, p.T, strict=True)))
        )

    learned, _, _ = search._design(year, cards, prior)
    coef = residual._fit(
        draw_anchor(year, year.rows), learned[rule["family"]], rule["penalty"]
    )
    training = common.seal(
        {
            "rule": rule,
            "draw_rule": draw,
            "training_first_day": year.rows.race_date.min(),
            "training_last_day": last,
            "evaluation_first_day": first_date.date().isoformat(),
            "races_fitted": len(year.sizes),
            "draw_coefficients": draw_coef.tolist(),
            "form_coefficients": coef.tolist(),
            "study_sha": study["report_sha"],
            "baseline_training_sources": source_reports,
            "vintage_report_sha": vintage["report_sha"],
            "vintage_file_sha": common.file_sha(vintage_file),
            "source_pins": pins,
            "code_sha": {
                Path(p).name: common.file_sha(Path(p))
                for p in (__file__, search.__file__, residual.__file__)
            },
            "method": "Both residual stages were fit on 2021. The specifications were selected in later research and frozen. No target-race market data enters the residual features.",
        },
        "fit_sha",
    )
    store.write_json("fit.json", training)
    test = probe.Panel(pd.read_parquet(vintage_file))
    draw_features = pd.read_parquet(
        residual.forecast.dirt.t.HISTORY, columns=[*keys, *residual.GROUPS["all"]]
    )
    baseline = draw_anchor(test, draw_features)
    facts = {
        side: search._facts(side, archive, set(test.rows.horse_id)) for side in (1, 2)
    }
    designs, gates, coverage = search._design(test, cards, facts)
    fitted = {(rule["anchor"], rule["family"], rule["penalty"]): coef}
    result, values = search._score(
        {"v7": test, "draw": baseline}, designs, gates, fitted, [rule], detailed=True
    )
    columns = {
        f"{name}_{column}": p[:, i]
        for name, p in {"v7": test.p, "draw": baseline.p, **values}.items()
        for i, column in enumerate(probe.HEADS)
    }
    predictions = store.write_parquet(
        "predictions.parquet", test.rows[keys].assign(**columns)
    )
    effects = np.max(np.abs(values[RULE] - baseline.p), axis=1)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "fit_sha": training["fit_sha"],
                "result": result,
                "coverage": coverage,
                "races_changed_vs_draw": int(
                    np.count_nonzero(np.maximum.reduceat(effects, test.starts) > 1e-12)
                ),
                "forecasts_sha": common.file_sha(predictions),
                "historical_original_cutoff_proven": False,
                "fresh_future_holdout": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
