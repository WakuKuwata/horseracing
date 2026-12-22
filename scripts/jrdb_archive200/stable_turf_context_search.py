"""Replay course-card, field-matchup, readiness, and rider features on JRDB turf races."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_turf_band_search as turf
from . import stable_recency_pedigree as pedigree

s, a, c, d, rank, refine, common = (
    turf.s,
    turf.a,
    turf.core,
    turf.distance,
    turf.rank,
    turf.refine,
    turf.common,
)
SCOPES = ("all_turf", *turf.BANDS)
PANELS = {
    "control": (),
    "course": ("course",),
    "rival_matchup": ("rival_matchup",),
    "weight_and_rest": ("weight_and_rest",),
    "connections": ("connections",),
    "combined": ("course", "rival_matchup", "weight_and_rest", "connections"),
}
LOSSES = ("joint", "winner_pair")
METRICS = ("winner_nll", "top2_brier", "place_brier")
OPTIONS = (30, 50)
WEIGHTS = (0.125, 0.25, 0.50)
YEARS = (2024, 2025, 2026)
PREVIOUS = c.PRIOR.parent / "stable-turf-bands360-20261201-v1"
STATE = {}


def _course_cards():
    ld = c.long_dataset
    record = c._sealed(pedigree.LONG, "manifest_sha")
    start, end = map(date.fromisoformat, record["date_range_requested"])
    saved, source = ld._inventory(a.ROOT, start, end)
    c.REQUIRE(
        source == record["source_inventory"], "TURF_CONTEXT_BAC_INVENTORY_CHANGED"
    )
    rows, counters = [], Counter()
    for day, files in sorted(saved.items()):
        possible = defaultdict(set)
        for receipt in files.get("BAC", ()):
            member = ld._member(a.ROOT, receipt, day)
            counters["files"] += 1
            for row in ld._decode(member):
                if row.track_code != 1:
                    continue
                rid = race_id_from_key(row.key, file_year=day.year)
                if rid is not None:
                    c.REQUIRE(row.race_date == day, "TURF_CONTEXT_BAC_DAY_CHANGED")
                    possible[rid].add(
                        (
                            row.distance,
                            row.turn_code,
                            row.inout_code,
                            row.juryo_code,
                            row.prizes_man[0],
                        )
                    )
        for rid, values in possible.items():
            if len(values) == 1:
                rows.append((rid, *next(iter(values))))
            else:
                counters["ambiguous_races"] += 1
    frame = pd.DataFrame(
        rows,
        columns=(
            "race_id",
            "bac_distance",
            "bac_turn",
            "bac_inout",
            "bac_weight_rule",
            "bac_prize",
        ),
    )
    c.REQUIRE(
        len(frame) > 10000 and not frame.race_id.duplicated().any(),
        "TURF_CONTEXT_BAC_COVERAGE",
    )
    counters["usable_turf_races"] = len(frame)
    return frame, source, dict(counters)


def _layout(frame, cards):
    projected = frame[["race_id", "distance"]].merge(
        cards, how="left", on="race_id", validate="many_to_one"
    )
    projected.index = frame.index
    match = projected.bac_distance.eq(projected.distance).fillna(False)
    layout = (
        frame.race_id.str[4:6].astype("string")
        + "/"
        + projected.distance.astype("string")
        + "/"
        + projected.bac_turn.astype("Int64").astype("string")
        + "/"
        + projected.bac_inout.astype("Int64").astype("string")
    ).where(
        match & projected.bac_turn.isin([1, 2, 3]) & projected.bac_inout.isin([1, 2])
    )
    return projected.where(match, axis=0), layout


def _draw(rows):
    largest = rows.horse_number.groupby(rows.race_id, sort=False).transform("max")
    return (rows.horse_number - 1) / (largest - 1).where(largest.gt(1))


def _course(rows, form, cards):
    history = turf._past_turf(form)
    _, history["course_layout"] = _layout(history, cards)
    history["gate_third"] = pd.cut(
        _draw(history), [-0.01, 1 / 3, 2 / 3, 1], labels=["inner", "middle", "outer"]
    ).astype("string")
    n = history.groupby("race_id", sort=False).horse_id.transform("size").astype(float)
    history["sample"] = 1.0
    history["win_residual"] = history.win.astype(float) - 1 / n
    history["place_residual"] = history.top3.astype(float) - (3 / n).clip(upper=1)
    bac, joint = _layout(rows, cards)
    draw = _draw(rows)
    query = rows.assign(
        course_layout=joint,
        gate_third=pd.cut(
            draw, [-0.01, 1 / 3, 2 / 3, 1], labels=["inner", "middle", "outer"]
        ).astype("string"),
    )
    when = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    course_ability = turf._rolling_asof(
        query,
        history,
        ("horse_id", "course_layout"),
        ("seconds_gap", "late_ability", "position_gain"),
        "layout",
        when,
    )
    gate = pedigree._progeny(
        query, history, "layout_gate", ("course_layout", "gate_third"), 80
    )
    prep = pd.DataFrame(
        {
            "course_left": bac.bac_turn.eq(2)
            .where(bac.bac_turn.isin([1, 2, 3]))
            .astype(float),
            "course_straight": bac.bac_turn.eq(3)
            .where(bac.bac_turn.isin([1, 2, 3]))
            .astype(float),
            "course_outer": bac.bac_inout.eq(2)
            .where(bac.bac_inout.isin([1, 2]))
            .astype(float),
            "course_outer_draw": draw
            * bac.bac_inout.eq(2).where(bac.bac_inout.isin([1, 2])).astype(float),
            "course_weight_rule": bac.bac_weight_rule.where(
                bac.bac_weight_rule.between(1, 7)
            ).astype(float),
            "course_prize": np.log1p(
                bac.bac_prize.where(bac.bac_prize.gt(0)).astype(float)
            ),
        },
        index=rows.index,
    )
    return pd.concat([prep, course_ability, gate], axis=1), history


def _rivals(rows):
    lead = rows.turf_form_lead_3
    group = rows.race_id
    power = rows.idm.astype(float).groupby(group, sort=False).rank(pct=True)
    starter = lead.ge(0.5).where(lead.notna()).astype(float)
    support = lead.notna().astype(int).groupby(group, sort=False).transform(
        "sum"
    ) - lead.notna().astype(int)

    def others(x):
        return (
            x.fillna(0).groupby(group, sort=False).transform("sum") - x.fillna(0)
        ).where(support.ge(3))

    rival_count = others(starter)
    weighted = others(lead * power)
    max_draw = rows.horse_number.groupby(group, sort=False).transform("max")
    adjacent = pd.Series(0.0, index=rows.index)
    nearby_count = pd.Series(0, index=rows.index)
    # Locate adjacent known runners by their original starting number.
    ahead = rows[["race_id", "horse_number"]].assign(values=lead.to_numpy())
    for shift in (-2, -1, 1, 2):
        aligned = rows[["race_id", "horse_number"]].assign(
            horse_number=rows.horse_number + shift
        )
        found = aligned.merge(
            ahead, on=["race_id", "horse_number"], how="left", validate="one_to_one"
        )["values"].set_axis(rows.index)
        nearby_count += found.notna().astype(int)
        adjacent += found.fillna(0)
    measured_adjacent = adjacent.where(
        support.ge(3) & max_draw.gt(3) & nearby_count.gt(0)
    )
    drawn = _draw(rows)
    return pd.DataFrame(
        {
            "rival_front_count": rival_count,
            "rival_front_weighted": weighted,
            "rival_front_variance": others(lead.pow(2)) / support
            - (others(lead) / support) ** 2,
            "rival_adjacent_lead": measured_adjacent,
            "rival_adjacent_vs_own": measured_adjacent * lead,
            "rival_adjacent_observed": nearby_count.astype(float),
            "rival_finish_vs_strength": weighted * rows.turf_form_late_ability_3,
            "rival_speed_on_outside": drawn * weighted,
            "rival_lone_lead": lead * (1 - rival_count.clip(upper=1)),
        },
        index=rows.index,
    )


def _readiness(rows, form):
    prior = (
        form.loc[~form.abnormal_code.isin([1, 2])]
        .sort_values(["horse_id", "race_date"], kind="stable")
        .reset_index(drop=True)
    )
    prior["effective_on"] = (
        pd.to_datetime(prior.race_date) + pd.Timedelta(days=a.LAG)
    ).astype("datetime64[us]")
    prior["rest_gap"] = (
        pd.to_datetime(prior.race_date)
        .groupby(prior.horse_id, sort=False)
        .diff()
        .dt.days
    )
    usual = turf._rolling_asof(
        rows,
        prior,
        ("horse_id",),
        ("rest_gap",),
        "usual_rest",
        pd.to_datetime(rows.race_date).astype("datetime64[us]"),
    )
    actual = rows.previous_days_ago.astype(float)
    wt = rows.carried_weight.astype(float)
    race = rows.race_id
    relative = wt - wt.groupby(race, sort=False).transform("median")
    weight_chg = rows.change_weight_signed.astype(float)
    freshness = np.log1p(actual.where(actual.ge(0))) - np.log1p(
        usual.usual_rest_rest_gap_3
    )
    return pd.DataFrame(
        {
            "load_relative_to_field": relative,
            "load_field_rank": wt.groupby(race, sort=False).rank(pct=True),
            "load_vs_same_band": relative * rows.same_band_seconds_gap_3,
            "load_change_by_rest": weight_chg * freshness,
            "rest_difference_from_own_pattern": freshness,
            "rest_vs_workout_age": freshness
            * np.log1p(
                rows.cha_workout_days_ago.astype(float).where(lambda x: x.ge(0))
            ),
            "rest_vs_workout_index": freshness * rows.cyb_workout_index.astype(float),
        },
        index=rows.index,
    )


def _connections(rows, history):
    q = rows.assign(turf_band=turf._band(rows.distance))
    history = history.assign(turf_band=history.band)
    when = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    same = turf._rolling_asof(
        q,
        history,
        ("horse_id", "jockey_id"),
        ("seconds_gap", "top3_float"),
        "same_jockey_horse",
        when,
    )
    pair = pedigree._progeny(
        q, history, "jockey_trainer_turf", ("jockey_id", "trainer_id"), 45
    )
    distance_pair = pedigree._progeny(
        q, history, "jockey_trainer_band", ("jockey_id", "trainer_id", "turf_band"), 60
    )
    return pd.concat([same, pair, distance_pair], axis=1)


def _inputs():
    rows, numeric, blocks, spec, base, release, refs = turf._input()
    form = refine.rank._read(
        refine.RELEASE / "manifest.json",
        {"path": "form.parquet", "sha256": refs[str(refine.RELEASE / "form.parquet")]},
        None,
    )
    cards, inventory, bac_counts = _course_cards()
    course, history = _course(rows, form, cards)
    panels = {
        "course": course,
        "rival_matchup": _rivals(rows),
        "weight_and_rest": _readiness(rows, form),
        "connections": _connections(rows, history),
    }
    coverage = {
        n: float(v.loc[rows.track_code.eq(1), n].notna().mean())
        for v in panels.values()
        for n in v
    }
    data = pd.concat([rows, *panels.values()], axis=1)
    cols = {
        n: numeric + [col for group in groups for col in panels[group]]
        for n, groups in PANELS.items()
    }
    keep = list(
        dict.fromkeys(
            [
                *c.KEYS,
                *c.LABELS,
                *spec["categorical"],
                *(n for group in cols.values() for n in group),
            ]
        )
    )
    c.REQUIRE(
        all(
            len(v) == len(set(v)) and set(v).isdisjoint(c.LABELS) for v in cols.values()
        ),
        "TURF_CONTEXT_FEATURE_SCHEMA",
    )
    for path in (
        Path(__file__),
        Path(turf.__file__),
        Path(pedigree.__file__),
        pedigree.LONG,
        PREVIOUS / "report.json",
    ):
        refs[str(path)] = common.file_sha(path)
    return (
        data[keep],
        cols,
        spec,
        base,
        release,
        refs,
        {"inventory": inventory, "Bac": bac_counts, "coverage": coverage},
    )


def _gates(rows, sizes):
    masks = d._gates(rows, sizes)
    return {
        "all_turf": masks["turf"],
        **{band: masks[f"turf_{band}"] for band in turf.BANDS},
    }


def proposals():
    return [
        {
            "id": common.digest([scope, panel, loss, trees, weight]),
            "scope": scope,
            "panel": panel,
            "loss": loss,
            "trees": trees,
            "weight": weight,
        }
        for scope, panel, loss, trees, weight in itertools.product(
            SCOPES, PANELS, LOSSES, OPTIONS, WEIGHTS
        )
    ]


def _worker(train, test, cols, spec, year):
    size = rank.race.sizes_from_ids(train.race_id.to_numpy())
    STATE.update(
        train=train,
        test=test,
        cols=cols,
        spec=spec,
        year=year,
        sizes=size,
        masks=_gates(train, size),
        cache={},
    )


def _fit(key, checkpoints, out):
    scope, panel, loss = key
    index = (scope, panel)
    cache = STATE["cache"]
    if index not in cache:
        train = (
            STATE["train"]
            .loc[np.repeat(STATE["masks"][scope], STATE["sizes"])]
            .reset_index(drop=True)
        )
        cats = STATE["spec"]["categorical"]
        num = STATE["cols"][panel]
        vocab, observed = a.category_maps(train, cats)
        spec = {
            "numeric": num,
            "categorical": cats,
            "cat_maps": vocab,
            "observed_categories": observed,
        }
        x, xx = [
            np.asfortranarray(a.design_matrix(frame, spec))
            for frame in (train, STATE["test"])
        ]
        cache[index] = (
            train,
            spec,
            x,
            xx,
            refine._offset(train),
            refine._offset(STATE["test"]),
        )
        if len(cache) > 2:
            del cache[next(iter(cache))]
    train, spec, x, xx, offset, reference = cache[index]
    labels, objective, extra = s._loss(train, loss)
    ds = lgb.Dataset(
        x,
        label=labels,
        init_score=offset,
        feature_name=spec["numeric"] + spec["categorical"],
        categorical_feature=spec["categorical"],
    )
    model = lgb.train(
        {
            **rank.PARAMS,
            "objective": objective,
            "num_leaves": 25,
            "learning_rate": 0.08,
            "min_data_in_leaf": 100,
            "lambda_l2": 10,
            **extra,
        },
        ds,
        num_boost_round=max(checkpoints),
    )
    if out is not None:
        store = ArtifactStore(out / scope / panel / loss)
        store.write_bytes("model.txt", model.model_to_string().encode())
        store.write_json(
            "inputs.json",
            {**spec, "temperatures": s.TEMPERATURES, "reference_offset": 0.65},
        )
    print(STATE["year"], *key, max(checkpoints), flush=True)
    return {
        n: model.predict(xx, num_iteration=n, raw_score=True, num_threads=1) + reference
        for n in checkpoints
    }


def _fit_key(trial):
    return tuple(trial[k] for k in ("scope", "panel", "loss"))


def _year(year, rows, cols, spec, baseline, grid, prior, workers, store, replay):
    y = rows.race_date.str[:4].astype(int)
    train = rows.loc[y.between(2016, year - 2)].reset_index(drop=True)
    test = rows.loc[y.eq(year)].reset_index(drop=True)
    layout = refine.prev._fast_layout(test)
    sizes = layout[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = test.race_date.to_numpy()[starts]
    masks = _gates(test, sizes)
    base, bs = baseline
    jobs = defaultdict(set)
    for t in grid:
        jobs[_fit_key(t)].add(t["trees"])
    for scope in SCOPES:
        jobs[scope, "control", "joint"].add(50)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker,
        initargs=(train, test, cols, spec, year),
    ) as pool:
        fit = {
            key: pool.submit(
                _fit,
                key,
                checkpoints,
                store.root / "2026/models" if year == 2026 else None,
            )
            for key, checkpoints in jobs.items()
        }
        distributions = {
            key: {
                n: s._compose("joint", raw, bs, sizes)
                for n, raw in result.result().items()
            }
            for key, result in fit.items()
        }
    surface = s._mix(
        base,
        distributions["all_turf", "control", "joint"][50],
        masks["all_turf"],
        sizes,
        0.25,
    )
    base_events = a._events(test, base, layout)
    surf_events = a._events(test, surface, layout)
    events = {}
    controls = {}
    board = {scope: [] for scope in SCOPES}
    for scope, mask in masks.items():
        native = distributions[scope, "control", "joint"][50]
        p = s._mix(base, native, mask, sizes, 0.25)
        events[scope] = {
            "production": s._subset(base_events, mask),
            "old_surface": s._subset(surf_events, mask),
            "old_scope": s._subset(a._events(test, p, layout), mask),
        }
        controls[scope] = {n: a._summarize(ev) for n, ev in events[scope].items()}
        if scope != "all_turf":
            expected = prior["bands"][scope]["controls"]
            for lhs, rhs in (
                ("production", "production"),
                ("old_surface", "surface"),
                ("old_scope", "distance"),
            ):
                c.REQUIRE(
                    all(
                        abs(controls[scope][lhs][k] - expected[rhs][k]) < 1e-12
                        for k in a.METRICS
                    ),
                    "TURF_CONTEXT_OLD_SCOPE_CHANGED",
                )
    for trial in grid:
        scope = trial["scope"]
        mask = masks[scope]
        native = distributions[_fit_key(trial)][trial["trees"]]
        predictions = s._mix(base, native, mask, sizes, trial["weight"])
        e = s._subset(a._events(test, predictions, layout), mask)
        row = {
            **trial,
            "metrics": a._summarize(e),
            "prediction_sha256": c._hash(predictions),
        }
        if replay:
            row["paired_day95"] = {
                n: a._day_bounds(e, c_ev, days[mask])
                for n, c_ev in events[scope].items()
            }
            if year == 2026:
                within = np.repeat(mask, sizes)
                store.write_parquet(
                    f"2026/predictions/{trial['id']}.parquet",
                    test.loc[within, c.KEYS]
                    .reset_index(drop=True)
                    .assign(
                        **dict(
                            zip(rank.PREDICTIONS, predictions[within].T, strict=True)
                        )
                    ),
                )
        board[scope].append(row)
    return {
        scope: {
            "races": int(masks[scope].sum()),
            "controls": controls[scope],
            "board": board[scope],
        }
        for scope in SCOPES
    }


def _freeze(dev):
    keys = {}
    unique = {}
    for scope, r in dev.items():
        controls = r["controls"]["old_surface"]
        selections = {
            m: min(r["board"], key=lambda x: (x["metrics"][m], x["id"]))
            for m in METRICS
        }
        selections["balanced"] = min(
            r["board"],
            key=lambda x: (
                max((x["metrics"][m] - controls[m]) / controls[m] for m in METRICS),
                x["id"],
            ),
        )
        keys[scope] = {m: t["id"] for m, t in selections.items()}
        for t in selections.values():
            unique[t["id"]] = {
                k: t[k] for k in ("id", "scope", "panel", "loss", "trees", "weight")
            }
    return keys, list(unique.values())


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, cols, spec, base, release, refs, details = _inputs()
    prev = c._sealed(PREVIOUS / "report.json", "report_sha")
    groups = {}
    for year in YEARS:
        title = f"{year}/results.json"
        path = PREVIOUS / title
        c.REQUIRE(
            common.file_sha(path) == prev["outputs"][title],
            "TURF_CONTEXT_PREVIOUS_FILE_CHANGED",
        )
        groups[year] = common.read(path)
    grid = proposals()
    reg = common.seal(
        {
            "model_release": release["release_sha"],
            "sources": refs,
            "features": cols,
            "source_details": details,
            "race_card": "Only signed BAC race card attributes; historical release timing reconstructed",
            "history": "Formal JRDB SED, D-7 lag. No same-race result, surface condition or market odds.",
            "selection": "2024 only; each turf scope freezes best of three probability losses and a balanced min-worst relative loss.",
            "learn": "Start 2016, thru year minus two, uniform weights. Test 2024, 2025, 2026.",
            "trials": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    development = _year(
        2024, rows, cols, spec, base[2024], grid, groups[2024], workers, store, False
    )
    store.write_json("2024/results.json", development)
    how, choices = _freeze(development)
    freeze = common.seal({"selections": how, "choices": choices}, "selection_sha")
    store.write_json("selection.json", freeze)
    print(len(grid), "proposals; frozen", len(choices), flush=True)
    replays = {}
    for year in (2025, 2026):
        value = _year(
            year,
            rows,
            cols,
            spec,
            base[year],
            choices,
            groups[year],
            workers,
            store,
            True,
        )
        store.write_json(f"{year}/results.json", value)
        replays[str(year)] = value
    result = common.seal(
        {
            "registration_sha": reg["registration_sha"],
            "selection_sha": freeze["selection_sha"],
            "proposal_count": len(grid),
            "distinct_development_forecasts": {
                scope: len({t["prediction_sha256"] for t in b["board"]})
                for scope, b in development.items()
            },
            "replays": replays,
            "future_holdout": False,
            "old_controls_reproduced": True,
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.output, args.workers)
