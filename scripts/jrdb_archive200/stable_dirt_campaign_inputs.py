"""Build signed forward predictions for a dirt foundation improvement campaign."""

from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_frozen_candidate_recheck as locked

rounds, margin, adopted = locked.rounds, locked.margin, locked.adopted
c, flat, train = locked.c, locked.flat, locked.train
OUT = rounds.OUT.with_name("stable-dirt-campaign-inputs-20261203-v1")
WARMUP = "2019"
RESERVE = ("2020", "2021")
DEVELOPMENT = ("2022", "2023", "2024", "2025", "2026")
KEYS, HEADS, LABELS = flat.KEYS, flat.HEADS, flat.production.LABELS


def _early(store, rows, source, spec, schedule, pins):
    output, fits = [], {}
    for year in (WARMUP, *RESERVE):
        for month in (1, 7):
            anchor = date(int(year), month, 1)
            rule = train.period(anchor, schedule)
            learn, tune = train._split(
                rows, "flat", rule, schedule, rows.race_date.max()
            )
            archive = rows.loc[
                rows.track_code.eq(2)
                & rows.race_date.ge(str(anchor))
                & rows.race_date.lt(rule["next_anchor"])
            ].reset_index(drop=True)
            historical = margin._join_teacher(learn, pins)
            old = train._fit_flat(learn, tune, spec, anchor)
            new = train._fit_flat(
                historical,
                tune,
                spec,
                anchor,
                objective=margin._objective(historical, margin.ARMS[adopted.MARGIN]),
            )
            models = {adopted.CONTROL: old, adopted.MARGIN: new}
            forecast = adopted._predict_blend(archive, models, 2)
            changed = train.hurdle.baseline.deployed.PRICE_MUTATION
            pd.testing.assert_frame_equal(
                forecast,
                adopted._predict_blend(archive.assign(**changed), models, 2),
                check_exact=True,
            )
            names = {}
            for label, (model, inputs) in models.items():
                folder = f"models/{anchor}/{label}"
                for file in (
                    store.write_bytes(
                        f"{folder}/model.txt", model.model_to_string().encode()
                    ),
                    store.write_json(f"{folder}/model-inputs.json", inputs),
                ):
                    names[str(file.relative_to(store.root))] = c.file_sha(file)
            truth = source.loc[
                source.race_date.ge(str(anchor))
                & source.race_date.lt(rule["next_anchor"])
            ]
            output.append(flat._join(truth, forecast, HEADS))
            fits[str(anchor)] = {
                "files": names,
                "trained_through": learn.race_date.max(),
                "calibrated_through": tune.race_date.max(),
                "cutoff": rule["results_through"],
            }
            print("dirt foundation", anchor, truth.race_id.nunique(), flush=True)
    return pd.concat(output, ignore_index=True), fits


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (__file__, rounds.__file__, adopted.__file__, train.__file__)
    }
    rows, saved, numeric, cats, controls, _, receipts, limit = margin.prior._source(
        pins
    )
    schedule = train.policy()
    spec = {
        "numeric": numeric,
        "categorical": cats,
        "recipe": {
            **flat.refinement.PROFILES["deep"],
            **schedule["flat_recipe"]["tree_overrides"],
        },
    }
    windows = {
        year: [train.period(date(int(year), m, 1), schedule) for m in (1, 7)]
        for year in rounds.YEARS
    }
    panels = rounds.scores._panels(controls, (*rounds.YEARS, "morning"))["dirt"]
    old, foundation, main, previous = rounds._baseline(rows, panels, windows, pins)
    cols = list(dict.fromkeys([*KEYS, *LABELS, "field_size"]))
    cards = flat._order(
        pd.read_parquet(
            flat.SOURCE / "features.parquet",
            columns=cols,
            filters=[
                ("track_code", "==", 2),
                ("race_date", ">=", "2019-01-01"),
                ("race_date", "<", "2022-01-01"),
            ],
        )
    )
    locked_report = flat.production._doc(locked.OUT / "report.json", "report_sha", pins)
    earlier_key = "archive/margin_50.parquet"
    earlier = flat.production._table(
        locked.OUT / earlier_key, locked_report["files"][earlier_key], pins
    )
    late = flat._join(
        controls["dirt"][0].drop(columns=HEADS),
        pd.concat((earlier, old[0]), ignore_index=True),
        HEADS,
    )
    actual = flat._join(controls["dirt"][1].drop(columns=HEADS), old[1], HEADS)
    metadata = c.seal(
        {
            "inputs": pins,
            "foundation_report_sha": foundation,
            "basis_report_sha": main,
            "earlier_margin_report_sha": previous,
            "warmup": WARMUP,
            "reserve": RESERVE,
            "development": DEVELOPMENT,
            "morning": receipts,
            "historical_source_limit": limit,
            "actual_same_day_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", metadata)
    early, fits = _early(store, rows, cards, spec, schedule, pins)
    candidates = {
        "warmup": early.loc[early.race_date.str.startswith(WARMUP)],
        "reserve": early.loc[early.race_date.str[:4].isin(RESERVE)],
        "development": late,
        "morning": actual,
    }
    files = {}
    available = [*numeric, *cats]
    for role, tape in candidates.items():
        frame = flat.p.Panel(tape).rows
        frame = frame.drop(columns=[col for col in ("field_size",) if col in frame])
        card = saved if role == "morning" else rows
        verified = flat._join(frame, card, available)
        file = store.write_parquet(f"{role}.parquet", verified)
        files[file.name] = c.file_sha(file)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": metadata["registration_sha"],
                "predictions_sha": files,
                "early_fits": fits,
                "source_pins": pins,
                "actual_same_day_odds_in_predictors": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
