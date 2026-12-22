"""Test frozen ba2707 after excluding every December date from its residual fit."""

from __future__ import annotations

import argparse
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_frozen_residual as frozen

g, t, c, mix, cal, common = (
    frozen.gates,
    frozen.t,
    frozen.c,
    frozen.mix,
    frozen.cal,
    frozen.common,
)
PRIOR = mix.release.STUDIES / "stable-dirt-frozen-residual-20261201-v1"
RULE = "ba27077749974860399676d5c76070dc951535af563fc1be9a6928facc45f339"


def run(output):
    store = ArtifactStore(output.resolve())
    refs = {}

    def read(path, key):
        refs[str(path)] = common.file_sha(path)
        return c._sealed(path, key)

    old = read(PRIOR / "report.json", "report_sha")
    picks = read(PRIOR / "selection.json", "selection_sha")
    c.REQUIRE(
        refs[str(PRIOR / "selection.json")] == old["outputs"]["selection.json"]
        and old["registration_sha"] == picks["registration_sha"]
        and old["picks"]["overall"] == RULE
        and common.file_sha(Path(frozen.__file__))
        == old["source_pins"][str(Path(frozen.__file__))],
        "DIRT_RESIDUAL_DECEMBER_FROZEN_RULE_CHANGED",
    )
    rules = [r for r in picks["rules"] if r["id"] == RULE]
    c.REQUIRE(
        len(rules) == 1
        and rules[0]["panel"] == "tempo_context"
        and rules[0]["trees"] == 24
        and rules[0]["strength"] == 1,
        "DIRT_RESIDUAL_DECEMBER_CONFIG_CHANGED",
    )
    refs[str(Path(__file__))] = common.file_sha(Path(__file__))
    refs[str(Path(frozen.__file__))] = common.file_sha(Path(frozen.__file__))
    strict = read(g.STRICT / "report.json", "report_sha")
    research = read(g.ORIGINAL / "report.json", "report_sha")
    prior_selection = read(g.ORIGINAL / "selection.json", "selection_sha")
    prior_rule = prior_selection["rules"][0]["id"]
    expected = read(cal.STUDY / "report.json", "report_sha")
    expected_selection = read(cal.STUDY / "selection.json", "selection_sha")
    release = read(c.serving.distance_release_path(mix.release.ROOT), "release_sha")
    detail_root = mix.release.EVIDENCE
    detail = read(detail_root / "report.json", "report_sha")
    manifest = common.seal(
        {
            "original_report_sha": old["report_sha"],
            "original_selection_sha": picks["selection_sha"],
            "rule": rules[0],
            "teacher": "Identical 2026 deployed specialist.",
            "intervention": "Remove every December 2025 date from the 2026 residual training. Evaluate the same frozen race cohorts and selection.",
            "fit_count": 1,
            "fresh_future_holdout": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", manifest)
    design_name = "2026/models/all_dirt/existing/joint/inputs.json"
    design = common.read(
        frozen._model(detail_root, detail["output_pins"], design_name, refs)
    )
    rows, raw, form, episodes = t._data(refs, design, release)
    target = rows.loc[rows.race_date.str.startswith("2026")]
    december = rows.race_date.str.startswith("2025-12")
    prior_training = rows.loc[
        december & rows.race_date.le(old["fits"]["2026"]["fit_cutoff"])
    ]
    teacher, spec, last_day = frozen._teacher(2026, research, None, detail, refs)
    models, fit = frozen._fit(
        rows.loc[~december],
        2026,
        target.race_date.min(),
        rules,
        teacher,
        spec,
        last_day,
        store,
    )
    c.REQUIRE(
        fit["residual_last_day"] <= "2025-11-30"
        and old["fits"]["2026"]["training_races"] - fit["training_races"]
        == int(prior_training.race_id.nunique())
        and old["fits"]["2026"]["training_runners"] - fit["training_runners"]
        == len(prior_training),
        "DIRT_RESIDUAL_DECEMBER_EXCLUSION_CHANGED",
    )
    cohorts = {"2026": target, "morning": t._morning(form, raw, detail, refs)}
    outcomes = {}
    for period, cards in cohorts.items():
        batch = g._cohort(
            period,
            cards,
            expected,
            expected_selection,
            strict,
            g.STRICT,
            prior_rule,
            refs,
        )
        if period == "2026":
            base = mix._aligned(batch[1], episodes[period])
        else:
            name = "morning/predictions.parquet"
            saved = mix._read(detail_root / name, detail["output_pins"][name], refs)
            base = mix._aligned(
                batch[1],
                saved.rename(columns={f"production_{key}": key for key in frozen.PRED}),
            )
        outcomes[period] = frozen._compare(
            batch, base, teacher, spec, models, rules, store, development=False
        )
    delta_original = {
        period: t.ctx._all_deltas(
            values["rules"][0]["metrics"],
            next(r for r in old["evidence"][period]["rules"] if r["id"] == RULE)[
                "metrics"
            ],
        )
        for period, values in outcomes.items()
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": manifest["registration_sha"],
                "fit": fit,
                "removed_training_dates": sorted(set(prior_training.race_date)),
                "removed_training_races": int(prior_training.race_id.nunique()),
                "removed_training_runners": len(prior_training),
                "evidence": outcomes,
                "delta_vs_original_ba2707": delta_original,
                "source_pins": refs,
                "outputs": {
                    str(f.relative_to(store.root)): common.file_sha(f)
                    for f in store.root.rglob("*")
                    if f.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
