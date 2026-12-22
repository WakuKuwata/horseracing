"""Check the fixed positional recovery recipe on the incident study's seasonal folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_incident_recent_forward as recent
from . import stable_dirt_position_continuation as recovery

p, c, audit = recent.p, recent.c, recent.audit
REFERENCE = p.ROOT / "stable-dirt-position-continuation-20261202-v1"
FAMILY = "recovery"


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(file)): c.file_sha(Path(file))
        for file in (__file__, recent.__file__, recovery.__file__)
    }
    prior = audit._sealed(REFERENCE / "report.json", "report_sha", pins)
    selection = audit._sealed(REFERENCE / "selection.json", "selection_sha", pins)
    registration = audit._sealed(
        REFERENCE / "registration.json", "registration_sha", pins
    )
    c.require(
        prior["selection_sha"] == selection["selection_sha"]
        and prior["registration_sha"]
        == selection["registration_sha"]
        == registration["registration_sha"]
        and prior["same_day_odds_used"] is False
        and registration["same_day_odds_used"] is False,
        "DIRT_RECOVERY_RECENT_SOURCE",
    )
    ((key, rule),) = (
        (key, rule)
        for key, rule in selection["frozen"].items()
        if rule["family"] == FAMILY
    )
    c.require(c.digest(rule) == key, "DIRT_RECOVERY_RECENT_RULE")
    pinned_form = str(recovery.ARCHIVE)
    pins[pinned_form] = registration["source_sha"][pinned_form]
    data, cards = recent._validate_history(pins)
    form = recovery._past_archive(pins)
    compare = {"recovery": rule, "marginal": dict(rule, family="marginal")}
    signed = c.seal(
        {
            "rule": rule,
            "rule_id": key,
            "source_selection_sha": selection["selection_sha"],
            "fit_year_by_test_year": recent.FOLDS,
            "scope": "Fixed recovery compared against the same marginal data at the same penalty, scope and mixture weight. All upper layers and challenger coefficients fit only on the previous year.",
            "original_selection_year": 2024,
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", signed)
    folds, controls = {}, {}
    for year, fit in recent.FOLDS.items():
        train, test = recent.VINTAGE._dirt_anchors(data[fit], data[year], cards, pins)
        c.require(
            str(train.days.max()) < str(test.days.min()), "DIRT_RECOVERY_RECENT_TIME"
        )
        learn_cards = train.rows[p.KEYS].merge(cards, on=p.KEYS, validate="one_to_one")
        test_cards = test.rows[p.KEYS].merge(cards, on=p.KEYS, validate="one_to_one")
        source, _, _ = recovery._design(train, learn_cards, form)
        design, scopes, _ = recovery._design(test, test_cards, form)
        penalty = rule["penalty"]
        fitted = {
            (candidate["family"], penalty): recovery.scoring._fit(
                train, source[candidate["family"]], "runner_calibrated", penalty
            )
            for candidate in compare.values()
        }
        values = dict(recovery._forecast(test, design, scopes, compare, fitted))
        counter = recent.base._panel(test.rows, values["marginal"])
        folds[year] = recent._table(test, values["recovery"], year, "vs_v12_style")
        controls[year] = recent._table(
            counter, values["recovery"], year, "vs_same_marginal"
        )
        print(
            year,
            recent._scored(folds[year])["delta"],
            recent._scored(controls[year])["delta"],
            flush=True,
        )
    expected = {
        "teacher_2022_24": ("2022", "2023", "2024"),
        "teacher_without_2024_2022_23": ("2022", "2023"),
        "teacher_and_calibration_2023_25": ("2023", "2024", "2025"),
        "teacher_without_2024_2023_25": ("2023", "2025"),
    }
    table_path = store.write_parquet(
        "race-losses.parquet",
        pd.concat([*folds.values(), *controls.values()], ignore_index=True),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": signed["registration_sha"],
                "same_day_odds_used": False,
                "yearly": {
                    "vs_v12_style": {
                        y: recent._scored(frame) for y, frame in folds.items()
                    },
                    "vs_same_marginal": {
                        y: recent._scored(frame) for y, frame in controls.items()
                    },
                },
                "aggregate": {
                    "vs_v12_style": {
                        name: recent._scored(pd.concat([folds[y] for y in years]))
                        for name, years in expected.items()
                    },
                    "vs_same_marginal": {
                        name: recent._scored(pd.concat([controls[y] for y in years]))
                        for name, years in expected.items()
                    },
                },
                "race_loss_parquet_sha": c.file_sha(table_path),
                "source_sha": pins,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
