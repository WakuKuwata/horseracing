"""Validate the locked dirt chain on an extra year and price-window cohorts."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_campaign as campaign

inputs = campaign.inputs
c, flat, train, adopted, margin = (
    inputs.c,
    inputs.flat,
    inputs.train,
    inputs.adopted,
    inputs.margin,
)
KEYS, HEADS = inputs.KEYS, inputs.HEADS
OUT = campaign.OUT.with_name("stable-dirt-expanded-validation-20261203-v1")
ODDS = campaign.OUT.with_name("stable-slots-roi-archive-2023-2026-v3")
EPISODES = (date(2017, 7, 1), date(2018, 1, 1), date(2018, 7, 1))
WINDOWS = ("ten_am", "t90", "t60", "t30", "t15", "t5")
DATE_STOP = "2019-01-01"


def _fixed_chain(pins):
    read = flat.production._doc
    report = read(campaign.OUT / "report.json", "report_sha", pins)
    sequence = read(campaign.OUT / "locked.json", "lock_sha", pins)
    registration = read(campaign.OUT / "registration.json", "registration_sha", pins)
    c.require(
        report["lock_sha"] == sequence["lock_sha"]
        and report["registration_sha"]
        == sequence["registration_sha"]
        == registration["registration_sha"]
        and report["rounds_complete"] == len(sequence["rounds"]) == 100
        and not registration["market_win_place_at_target"],
        "DIRT_EXPANDED_CHAIN_PROVENANCE",
    )
    chain = []
    parent = registration["registration_sha"]
    for number, digest in enumerate(sequence["rounds"], 1):
        folder = campaign.OUT / f"round-{number:03d}"
        row = read(folder / "report.json", "round_sha", pins)
        c.require(
            row["round_sha"] == digest
            and row["round"] == number
            and row["baseline_sha"] == parent,
            "DIRT_EXPANDED_CHAIN_DRIFT",
        )
        if row["accepted_strength"] is not None:
            chain.append(row)
            parent = digest
    c.require(
        [v["round"] for v in chain] == sequence["working_parents"]
        and parent == sequence["locked_parent_sha"],
        "DIRT_EXPANDED_CHAIN_FINAL",
    )
    return report, sequence, chain


def _earlier_fit(pins, store):
    historical, _, form, _, _, numeric, cats, _ = flat._inputs(pins)
    rows = historical.loc[historical.race_date.lt(DATE_STOP)].reset_index(drop=True)
    rows = rows.assign(
        **dict(
            zip(
                flat.CLOCK,
                flat._clock_history(rows, form.loc[form.race_date.lt(DATE_STOP)]).T,
                strict=True,
            )
        )
    )
    schedule = train.policy()
    contract = {
        "numeric": numeric + flat.CLOCK,
        "categorical": cats,
        "recipe": {
            **flat.refinement.PROFILES["deep"],
            **schedule["flat_recipe"]["tree_overrides"],
        },
    }
    cols = list(dict.fromkeys([*KEYS, *inputs.LABELS]))
    labels = flat._order(
        pd.read_parquet(
            flat.SOURCE / "features.parquet",
            columns=cols,
            filters=[
                ("track_code", "==", 2),
                ("race_date", ">=", "2017-07-01"),
                ("race_date", "<", DATE_STOP),
            ],
        )
    )
    frames, fits = [], {}
    for anchor in EPISODES:
        rules = train.period(anchor, schedule)
        learn, tune = train._split(rows, "flat", rules, schedule, rows.race_date.max())
        teacher = margin._join_teacher(learn, pins)
        test = rows.loc[
            rows.track_code.eq(2)
            & rows.race_date.ge(str(anchor))
            & rows.race_date.lt(rules["next_anchor"])
        ]
        models = {
            adopted.CONTROL: train._fit_flat(learn, tune, contract, anchor),
            adopted.MARGIN: train._fit_flat(
                teacher,
                tune,
                contract,
                anchor,
                objective=margin._objective(teacher, margin.ARMS[adopted.MARGIN]),
            ),
        }
        predicted = adopted._predict_blend(test, models, 2)
        mask = labels.race_date.ge(str(anchor)) & labels.race_date.lt(
            rules["next_anchor"]
        )
        ready = flat._join(labels.loc[mask], predicted, HEADS)
        predictors = [*contract["numeric"], *cats]
        frames.append(flat._join(ready, test, predictors))
        altered = adopted._predict_blend(
            test.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION), models, 2
        )
        pd.testing.assert_frame_equal(predicted, altered, check_exact=True)
        paths = {}
        for arm, (model, spec) in models.items():
            rel = f"fits/{anchor}/{arm}"
            files = (
                store.write_bytes(f"{rel}/model.txt", model.model_to_string().encode()),
                store.write_json(f"{rel}/model-inputs.json", spec),
            )
            paths.update(
                {str(path.relative_to(store.root)): c.file_sha(path) for path in files}
            )
        fits[str(anchor)] = {
            **rules,
            "trained_through": learn.race_date.max(),
            "calibrated_through": tune.race_date.max(),
            "files": paths,
            "races": ready.race_id.nunique(),
        }
        print("dirt archived foundation", anchor, ready.race_id.nunique(), flush=True)
    return flat.p.Panel(pd.concat(frames, ignore_index=True)), fits


def _earlier_candidate(panel, chain):
    base = panel.p.copy()
    features = campaign._ranks(panel)
    folds = campaign._wire(None, panel.rows, ("2018",))
    updates = {}
    for row in chain:
        hypothesis, mode = row["recipe"]
        child, weights = campaign._forecasts(
            panel, base, features, folds, hypothesis, mode
        )
        base += row["accepted_strength"] * (child - base)
        updates[str(row["round"])] = weights
    view = panel.rows.race_date.ge("2018-01-01").to_numpy()
    return panel.rows.loc[view].reset_index(drop=True), base[view], updates


def _probability_book(frame, values):
    return frame[KEYS].assign(**dict(zip(HEADS, np.asarray(values).T, strict=True)))


def _time_windows(tape, pins):
    report = flat.production._doc(ODDS / "report.json", "report_sha", pins)
    quoted = flat._checked_file(
        ODDS / "coverage-evidence.json",
        report["outputs"]["coverage-evidence.json"],
        pins,
    )
    truth = pd.DataFrame(json.loads(quoted.read_bytes()))
    time_groups = {}
    for slot in WINDOWS:
        group = truth.loc[truth.slot.eq(slot)]
        time_groups[slot] = set(zip(group.day, group.race_id, strict=True))
    if tape is None:
        return time_groups, report["report_sha"]
    released = flat.production._doc(
        flat.FOUNDATION / "manifest.json", "release_sha", pins
    )
    history, form_path = flat.production.engine._archive(
        c.ROOT, released["history_release_sha"]
    )
    tape_path = flat._checked_file(
        form_path.with_name("prices.parquet"), history["files"]["prices.parquet"], pins
    )
    prices = pd.read_parquet(
        tape_path,
        columns=[*KEYS, "post_minutes", "abnormal_code", "odds10_win", "odds10_place"],
        filters=[
            ("race_date", ">=", tape.race_date.min()),
            ("race_date", "<=", tape.race_date.max()),
        ],
    )
    roster = tape[KEYS].merge(
        prices, on=KEYS, how="left", indicator=True, validate="one_to_one"
    )
    valid = (
        roster._merge.eq("both")
        & roster.post_minutes.between(690, 1110)
        & ~roster.abnormal_code.isin((1, 2))
        & roster.odds10_win.ge(1)
        & roster.odds10_place.ge(1)
    )
    all_horses = roster.assign(valid=valid).groupby(KEYS[:2], sort=False).valid.all()
    price_size = prices.groupby(KEYS[:2]).size()
    expected_size = tape.groupby(KEYS[:2]).size()
    actual = expected_size.to_frame("expected").join(price_size.rename("actual"))
    matched = set(all_horses[all_horses & actual.expected.eq(actual.actual)].index)
    time_groups["ten_am"] |= {k for k in matched if str(k[0]) < "2023-01-01"}
    return time_groups, report["report_sha"]


def _metrics_by_year(base, candidate, windows):
    combined = base[KEYS[:2]].apply(tuple, axis=1)
    years = base.race_date.str.slice(0, 4)
    forecasts = flat._join(base[KEYS], candidate, HEADS)
    out = {}
    for year in ("all", *sorted(years.unique())):
        segment = years.eq(year) if year != "all" else np.ones(len(base), dtype=bool)
        out[year] = {}
        for role, pool in {"all_archive": None, **windows}.items():
            use = segment if pool is None else segment & combined.isin(pool)
            if not np.any(use):
                continue
            panel = flat.p.Panel(base.loc[use])
            proposed = flat._join(panel.rows[KEYS], forecasts.loc[use], HEADS)[
                HEADS
            ].to_numpy(float)
            panel.check(proposed)
            out[year][role] = campaign._summary(panel, panel.p, proposed)
    return out


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (__file__, campaign.__file__, inputs.__file__, adopted.__file__)
    }
    prior, lock, chain = _fixed_chain(pins)
    c.require(bool(chain), "DIRT_EXPANDED_NO_FINAL_CHAIN")
    data = flat.production._doc(inputs.OUT / "report.json", "report_sha", pins)
    ledger = flat.production._doc(
        inputs.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        data["registration_sha"] == ledger["registration_sha"]
        and data["actual_same_day_odds_in_predictors"] is False,
        "DIRT_EXPANDED_DATA_LINK",
    )
    last = chain[-1]
    final_book = flat.production._table(
        campaign.OUT / f"round-{last['round']:03d}/working-parent.parquet",
        last["working_parent_sha"],
        pins,
    )
    only_dev = flat.production._table(
        inputs.OUT / "development.parquet",
        data["predictions_sha"]["development.parquet"],
        pins,
    )
    reserve = flat.production._table(
        inputs.OUT / "reserve.parquet", data["predictions_sha"]["reserve.parquet"], pins
    )
    old_result = flat.production._table(
        campaign.OUT / "final/reserve_pooled.parquet",
        prior["files"]["final/reserve_pooled.parquet"],
        pins,
    )
    archive_template = pd.concat((reserve, only_dev), ignore_index=True)
    _, odds_report = _time_windows(None, pins)
    registration = c.seal(
        {
            "sources": dict(pins),
            "fixed_candidate": lock["lock_sha"],
            "layers": lock["working_parents"],
            "heldout": "2018; campaign nomination 2024/25, working comparisons 2023/26, former holdout 2020/21",
            "quote_post_filtered": "SED10 and TYB timestamps select archive cohorts only; exact predictor capture not proven",
            "no_target_day_odds_in_probability": True,
            "frozen_odds_report_sha": odds_report,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    earlier, fits = _earlier_fit(pins, store)
    new_base, new_values, fitted = _earlier_candidate(earlier, chain)
    altered = flat.p.Panel(
        earlier.rows.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
    )
    _, changed, _ = _earlier_candidate(altered, chain)
    np.testing.assert_array_equal(new_values, changed)
    added = _probability_book(new_base, new_values)
    groups, _ = _time_windows(
        pd.concat((new_base, archive_template), ignore_index=True), pins
    )
    full = pd.concat((new_base, archive_template), ignore_index=True)
    compared = pd.concat(
        (added, old_result, final_book.loc[final_book.race_date.ge("2022-01-01")]),
        ignore_index=True,
    )
    confirmation = _metrics_by_year(full, compared, groups)
    together = flat._join(
        full[[*KEYS, *HEADS, *inputs.LABELS]],
        compared.rename(columns={h: f"candidate_{h}" for h in HEADS}),
        [f"candidate_{h}" for h in HEADS],
    )
    forecast_path = store.write_parquet("predictions.parquet", together)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fixed_lock_sha": lock["lock_sha"],
                "source_pins": pins,
                "fixed_new_holdout": confirmation["2018"],
                "historical_slices": confirmation,
                "existing_actual_morning": prior["final_confirmation"]["morning"],
                "extra_base_fits": fits,
                "extra_candidate_fits": fitted,
                "same_day_odds_perturbation_invariant": True,
                "prediction_sha": c.file_sha(forecast_path),
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
