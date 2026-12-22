"""Recheck frozen dirt candidates on pre-selection 2022 and native saved mornings."""

from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_foundation_rounds as rounds
from . import stable_flat_foundation_serving_replay as native

c, flat, train, margin, adopted = (
    rounds.c,
    rounds.flat,
    rounds.train,
    rounds.margin,
    rounds.adopted,
)
OUT = rounds.OUT.with_name("stable-dirt-frozen-candidate-recheck-20261203-v2")
YEAR = "2022"
ARM = 2
SHARE = 0.15
SMALL, CURRENT, CHALLENGER = "small_leaves", "margin_50", "margin_50_plus_pace_15"
STREAMS = (SMALL, CURRENT, CHALLENGER)


def _models(root, files, pins):
    paths = {
        Path(k).name: flat._checked_file(root / k, v, pins) for k, v in files.items()
    }
    return lgb.Booster(model_file=str(paths["model.txt"])), c.read(
        paths["model-inputs.json"]
    )


def _forecast(rows, models):
    control, decisive, pace = (
        flat._predict(model, rows, spec)[flat.HEADS].to_numpy(float)
        for model, spec in models
    )
    current = 0.5 * control + 0.5 * decisive
    return {
        SMALL: control,
        CURRENT: current,
        CHALLENGER: (1 - SHARE) * current + SHARE * pace,
    }


def _score(panel, vectors):
    events = {}
    for key, tape in vectors.items():
        probability = flat._join(panel.rows[flat.KEYS], tape, flat.HEADS)[
            flat.HEADS
        ].to_numpy(float)
        panel.check(probability)
        events[key] = flat.comparison._vector_scores(panel, probability)
    pairs = (
        (CURRENT, SMALL),
        (CHALLENGER, CURRENT),
        (CURRENT, "v16"),
        (CHALLENGER, "v16"),
    )
    return {
        f"{left}_vs_{right}": flat.comparison._summary(
            {"paired": (events[right], events[left], panel.days)}, ["paired"]
        )
        for left, right in pairs
        if right in events
    }


def _append(buckets, keys, values):
    for name, vector in values.items():
        buckets[name].append(
            keys.assign(**dict(zip(flat.HEADS, vector.T, strict=True)))
        )


def _archive(rows, schedule, contract, proposal, pins, store):
    vectors = {name: [] for name in STREAMS}
    timing, files = {}, {}
    for month in (1, 7):
        anchor = date(int(YEAR), month, 1)
        bounds = train.period(anchor, schedule)
        learn, tune = train._split(rows, "flat", bounds, schedule, rows.race_date.max())
        teacher = margin._join_teacher(learn, pins)
        test = rows.loc[
            rows.race_date.ge(bounds["anchor"])
            & rows.race_date.lt(bounds["next_anchor"])
            & rows.track_code.eq(2)
        ]
        pacer = {**contract, "recipe": {**contract["recipe"], "trees": proposal[-1]}}
        models = (
            train._fit_flat(learn, tune, contract, anchor),
            train._fit_flat(
                teacher,
                tune,
                contract,
                anchor,
                objective=margin._objective(teacher, margin.ARMS[adopted.MARGIN]),
            ),
            train._fit_flat(
                learn, tune, pacer, anchor, objective=rounds._objective(learn, proposal)
            ),
        )
        for label, (model, inputs) in zip(
            ("control", "margin", "pace"), models, strict=True
        ):
            relative = f"fits/{anchor}/{label}"
            for file in (
                store.write_bytes(
                    f"{relative}/model.txt", model.model_to_string().encode()
                ),
                store.write_json(f"{relative}/model-inputs.json", inputs),
            ):
                files[str(file.relative_to(store.root))] = c.file_sha(file)
        raw = _forecast(test, models)
        altered = _forecast(
            test.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION), models
        )
        for label in raw:
            np.testing.assert_array_equal(raw[label], altered[label])
        _append(vectors, test[flat.KEYS], raw)
        timing[str(anchor)] = {
            "learn_through": learn.race_date.max(),
            "calibrate_through": tune.race_date.max(),
            "cutoff": bounds["results_through"],
            "races": test.race_id.nunique(),
        }
        print("archive", anchor, test.race_id.nunique(), flush=True)
    return (
        {k: pd.concat(v, ignore_index=True) for k, v in vectors.items()},
        timing,
        files,
    )


def _morning(books, models, frozen, receipts, active, pins):
    publisher, replay, serving = native.publisher, native.replay, native.serving
    original_history, original_predict = (
        publisher._history_with_form,
        publisher._predict,
    )
    manifest = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    now = datetime.now(UTC)
    parent = serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        parent["release_sha"] == active["turf_connection_release_sha"],
        "DIRT_FROZEN_ACTIVE_PARENT",
    )
    cards = pd.concat([morning for _, morning in books.values()])
    dates = sorted(cards.race_date.unique())
    originals = replay._morning_raw(manifest, dates)
    base = {name: [] for name in STREAMS}
    published = {name: [] for name in (*STREAMS, "v16")}
    with TemporaryDirectory(prefix="dirt-frozen-native-") as scratch:
        sandbox = Path(scratch).resolve()
        for stamp in dates:
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
            wanted = flat._order(cards.loc[cards.race_date.eq(stamp), flat.KEYS])
            available_form = None
            raw = None
            names = None

            def history(*args, **kwargs):
                nonlocal available_form
                rows, evidence, previous, available_form = original_history(
                    *args, **kwargs
                )
                c.require(
                    evidence == receipts[stamp]["formal_sed"],
                    "DIRT_FROZEN_HISTORY_RECEIPTS",
                )
                return rows, evidence, previous, available_form

            def predict(rows, spec, model, sizes):
                nonlocal raw, names
                incumbent = original_predict(rows, spec, model, sizes)
                if choice == "v16":
                    return incumbent
                dirt = rows.track_code.eq(2).to_numpy(dtype=bool)
                c.require(
                    available_form is not None and dirt.any(), "DIRT_FROZEN_INPUTS"
                )
                inputs = (
                    native._clock_rows(rows, sizes, available_form, day)
                    .loc[dirt]
                    .reset_index(drop=True)
                )
                found = _forecast(inputs, models)
                for label, results in frozen.items():
                    if label in found:
                        target = flat._join(inputs[flat.KEYS], results, flat.HEADS)[
                            flat.HEADS
                        ].to_numpy(float)
                        np.testing.assert_allclose(
                            found[label], target, atol=2e-12, rtol=0
                        )
                if raw is None:
                    raw, names = found, inputs[flat.KEYS]
                else:
                    pd.testing.assert_frame_equal(names, inputs[flat.KEYS])
                    for label in found:
                        np.testing.assert_array_equal(raw[label], found[label])
                incumbent[dirt] = found[choice]
                return incumbent

            for choice in published:
                arguments = (originals[stamp], day, wanted, cutoff, now, active, parent)
                with (
                    patch.object(publisher, "_history_with_form", side_effect=history),
                    patch.object(publisher, "_predict", side_effect=predict),
                ):
                    tape, _ = replay._replay_day("flat", sandbox / choice, *arguments)
                    if stamp == dates[0]:
                        altered, _ = replay._replay_day(
                            "flat",
                            sandbox / f"{choice}-mutated",
                            *arguments,
                            mutate=True,
                        )
                        pd.testing.assert_frame_equal(altered, tape, check_exact=True)
                for race in wanted.race_id.unique():
                    native.deployed._verify_proof(
                        sandbox / choice, day, race, active, parent, cutoff
                    )
                published[choice].append(tape)
            c.require(
                raw is not None and names is not None, "DIRT_FROZEN_FOUNDATION_MISSING"
            )
            _append(base, names, raw)
            print("native morning", stamp, names.race_id.nunique(), flush=True)
    raw, refined = (
        {k: pd.concat(v, ignore_index=True) for k, v in group.items()}
        for group in (base, published)
    )
    for surface, (_, saved) in books.items():
        signed = flat._join(saved[flat.KEYS], refined["v16"], flat.HEADS)[
            flat.HEADS
        ].to_numpy(float)
        np.testing.assert_allclose(
            signed, saved[flat.HEADS].to_numpy(float), atol=2e-12, rtol=0
        )
        if surface == "turf":
            for label in STREAMS:
                np.testing.assert_array_equal(
                    signed,
                    flat._join(saved[flat.KEYS], refined[label], flat.HEADS)[
                        flat.HEADS
                    ].to_numpy(float),
                )
    return raw, refined, dates


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    modules = (
        __file__,
        rounds.__file__,
        margin.__file__,
        adopted.__file__,
        native.__file__,
        native.publisher.__file__,
    )
    pins = {str(Path(p).resolve()): c.file_sha(p) for p in modules}
    schedule = train.policy()
    early_study, _ = adopted._proof(pins, schedule)
    folder = rounds.OUT / f"round-{ARM:02d}"
    study = flat.production._doc(folder / "report.json", "report_sha", pins)
    design = flat.production._doc(
        folder / "registration.json", "registration_sha", pins
    )
    selection = flat.production._doc(folder / "selection.json", "selection_sha", pins)
    c.require(
        study["registration_sha"] == design["registration_sha"] == selection["parent"]
        and study["selection_sha"] == selection["selection_sha"]
        and SHARE in selection["shortlist"],
        "DIRT_FROZEN_PACE_RECIPE",
    )
    c.require(
        set(early_study["development"]["dirt"][adopted.CASE]["vs_halfyear_foundation"])
        == {"2024", "2025", "pooled"}
        and YEAR not in study["confirmation"][str(SHARE)],
        "DIRT_FROZEN_PRIOR_EVALUATION_OVERLAP",
    )
    proposal = design["recipe"]
    rows, _, numeric, categories, _, active, _, _ = margin.prior._source(pins)
    _, books = flat.production.load(pins)
    contract = {
        "numeric": numeric,
        "categorical": categories,
        "recipe": {
            **flat.refinement.PROFILES["deep"],
            **schedule["flat_recipe"]["tree_overrides"],
        },
    }
    baseline_bundle = train.OUTPUT / adopted.FIRST / adopted.policy()["id"]
    adopted_report = flat.production._doc(
        baseline_bundle / "report.json", "report_sha", pins
    )
    c.require(
        study["base_before"] == design["baseline"] == adopted_report["report_sha"],
        "DIRT_FROZEN_PACE_INCUMBENT",
    )
    model_ready = tuple(
        _models(
            baseline_bundle,
            {
                k: v
                for k, v in adopted_report["files"].items()
                if k.startswith(f"{name}/")
            },
            pins,
        )
        for name in (adopted.CONTROL, adopted.MARGIN)
    ) + (_models(rounds.OUT, study["fits"][adopted.FIRST]["files"], pins),)
    frozen = {}
    for role, label in (("control", SMALL), (adopted.CASE, CURRENT)):
        filename = f"predictions/{role}-morning.parquet"
        frozen[label] = flat.production._table(
            margin.OUT / filename, early_study["prediction_sha"][filename], pins
        )
    registration = c.seal(
        {
            "sources": pins,
            "archive_year": YEAR,
            "legacy_candidate": adopted.CASE,
            "incremental_candidate": proposal,
            "incremental_weight": SHARE,
            "same_day_price_probability_input": False,
            "reused_morning": True,
            "historical_corrected_as_of_available": False,
            "historical_corrected_blocker": "No time-verified pre-09:00 originals and no full v16 correction vintages for 2022; latest correction weights learn later results.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    archive, windows, files = _archive(rows, schedule, contract, proposal, pins, store)
    archive_panel = flat.p.Panel(
        books["dirt"][0].loc[books["dirt"][0].race_date.str.startswith(YEAR)]
    )
    saved_panel = flat.p.Panel(books["dirt"][1])
    historical_scores = _score(archive_panel, archive)
    historical_hashes = {
        f"archive/{name}.parquet": c.file_sha(
            store.write_parquet(f"archive/{name}.parquet", tape)
        )
        for name, tape in archive.items()
    }
    store.write_json(
        "archive-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "scores": historical_scores,
                "windows": windows,
                "files": {**files, **historical_hashes},
            },
            "report_sha",
        ),
    )
    print("archive report verified", flush=True)
    morning, native_forecasts, dates = _morning(
        books,
        model_ready,
        frozen,
        early_study["saved_morning_receipts"]["dirt"],
        active,
        pins,
    )
    for role, tapes in (("morning", morning), ("native-morning", native_forecasts)):
        for label, tape in tapes.items():
            path = f"{role}/{label}.parquet"
            files[path] = c.file_sha(store.write_parquet(path, tape))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "archive_foundation": historical_scores,
                "archive_native": None,
                "morning_foundation": _score(saved_panel, morning),
                "morning_native": _score(saved_panel, native_forecasts),
                "morning_dates": dates,
                "files": {**files, **historical_hashes},
                "windows": windows,
                "same_day_odds_mutation_passed": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
