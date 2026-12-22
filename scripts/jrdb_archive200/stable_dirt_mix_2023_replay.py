"""Score the two frozen dirt mixture rules on 2023 without retuning them."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_mix_search as mix
from . import stable_probability_audit as audit

dirt, c, common = mix.dirt, mix.c, mix.common
PRIOR = mix.release.STUDIES / "stable-dirt-mix-20261201-v1"


def run(output):
    store = ArtifactStore(output.resolve())
    frozen_path = PRIOR / "report.json"
    selection_path = PRIOR / "selection.json"
    frozen = c._sealed(frozen_path, "report_sha")
    picks = c._sealed(selection_path, "selection_sha")
    c.REQUIRE(
        common.file_sha(selection_path) == frozen["outputs"]["selection.json"]
        and frozen["picks"] == picks["picks"]
        and frozen["selected"] == picks["selected"],
        "DIRT_MIX_2023_SELECTION_CHANGED",
    )
    families = ("distance", "field_size")
    rules = [
        rule
        for rule in frozen["rules"]
        if rule["id"] in {picks["picks"][f] for f in families}
    ]
    c.REQUIRE(
        {r["family"] for r in rules} == set(families), "DIRT_MIX_2023_RULES_MISSING"
    )
    code = Path(mix.__file__)
    c.REQUIRE(
        common.file_sha(code) == frozen["source_pins"][str(code)],
        "DIRT_MIX_2023_MAIN_SOURCE_CHANGED",
    )
    spec = {
        "purpose": "Extra historical 2023 diagnostic with previously selected 2024 weights. No re-tuning.",
        "fit": "One dirt joint fit, races in years 2016–2021, 50 trees, one thread.",
        "market": frozen["market"],
        "rules": rules,
        "validation_report_sha": frozen["report_sha"],
        "selection_sha": picks["selection_sha"],
    }
    store.write_json("registration.json", common.seal(spec, "registration_sha"))
    cards, form, model_spec, path, release, refs = mix.m._read_inputs()
    cards, groups = mix.m._feature_groups(cards, form)
    experience = mix.s._prior_experience(cards, form)
    numeric = (
        model_spec["numeric"]
        + [
            column
            for group in mix.m.FAMILIES["combined_jrdb"]
            for column in groups[group]
        ]
        + experience.columns.tolist()
    )
    cards = pd.concat([cards, experience], axis=1)
    rows_are_dirt = cards.track_code.eq(2)
    rows_years = cards.race_date.str[:4].astype(int)
    train = cards.loc[rows_are_dirt & rows_years.between(2016, 2021)].reset_index(
        drop=True
    )
    test = cards.loc[rows_are_dirt & rows_years.eq(2023)].reset_index(drop=True)
    c.REQUIRE(
        train.race_date.max().startswith("2021"), "DIRT_MIX_2023_TRAINING_CHANGED"
    )
    refs.update(
        {
            str(p): common.file_sha(p)
            for p in (
                frozen_path,
                selection_path,
                code,
                Path(__file__),
                Path(audit.__file__),
                Path(dirt.__file__),
                Path(mix.s.__file__),
                audit.LONG / "report.json",
            )
        }
    )
    archive = c._sealed(audit.LONG / "report.json", "report_sha")
    base = audit._probabilities(path, release, archive, refs)[2023]
    base = base.loc[base.race_id.isin(test.race_id)].reset_index(drop=True)
    base = mix._aligned(
        test,
        base.rename(
            columns=dict(zip(c.serving.PROBABILITIES, mix.PREDICTIONS, strict=True))
        ),
    )
    dirt._job_state(train, test, {}, numeric, model_spec["categorical"])
    raw, train_races = dirt._fit(
        ("all_dirt", "existing", "joint"), store.root / "2023/model"
    )
    dirt.STATE.clear()
    labels = dirt.refine.prev._fast_layout(test)
    sizes = labels[0]
    v4_candidate = mix.s._compose("joint", raw + dirt.refine._offset(test), (), sizes)
    v4 = 0.75 * base + 0.25 * v4_candidate
    gates = dirt._fields(test, sizes)
    anchors = {
        k: dirt._summaries(mix.m._events(test, p, labels), gates)
        for k, p in (("production", base), ("previous_dirt", v4))
    }
    results = mix._compare(("2023", test, base, v4, anchors), rules, True, store)
    results["training_races"] = train_races
    results["training_last_day"] = train.race_date.max()
    periods = {"2023": results, **frozen["evidence"]}
    comparison = {
        rule["family"]: {
            stamp: {
                "delta_v4": result["delta_v4"],
                "all_three_improved": all(x < 0 for x in result["delta_v4"].values()),
                "subgroup_delta_v4": {
                    band: {
                        metric: score[metric] - period["anchors"]["v4"][band][metric]
                        for metric in mix.METRICS
                    }
                    for band, score in result["by_band"].items()
                    if band != "all_dirt"
                },
            }
            for stamp, period in periods.items()
            for result in period["rules"]
            if result["id"] == rule["id"]
        }
        for rule in rules
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                **spec,
                "results": results,
                "comparison": comparison,
                "source_pins": refs,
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
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
