"""Search strictly lagged turf-form features and turf distance-band training designs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_distance_search as distance

s, a, core, rank, refine, common = (
    distance.specialist,
    distance.accuracy,
    distance.core,
    distance.rank,
    distance.refine,
    distance.common,
)
ROOT = a.ROOT
PRIOR = core.PRIOR.parent / "stable-distance64-20261201-v1"
BANDS = distance.BANDS["3band"]
PANELS = {
    "existing": (),
    "same_band": ("same_band",),
    "pace": ("pace",),
    "transfer": ("transfer",),
    "combined": ("same_band", "pace", "transfer"),
}
PROFILES = {"hard": 0, "neighbor_300m": 300}
LOSSES = {
    "joint": (0.40, 0.30, 0.30),
    "short": (0.65, 0.20, 0.15),
    "mid_2000": (0.52, 0.28, 0.20),
    "long_2000": (0.25, 0.30, 0.45),
}
TREES = (30, 50)
BLEND = (0.125, 0.25, 0.50)
METRICS = ("winner_nll", "win_top1", "top2_brier", "place_brier")
STATE = {}


def _band(values):
    return pd.cut(values.astype(float), [0, 1400, 2000, np.inf], labels=BANDS).astype(
        "string"
    )


def _past_turf(form):
    h = (
        form.loc[form.track_code.eq(1) & form.abnormal_code.eq(0)]
        .sort_values(["horse_id", "race_date"], kind="stable")
        .reset_index(drop=True)
    )
    core.REQUIRE(
        not h.duplicated(["horse_id", "race_date"]).any(), "TURF_DUPLICATE_FORM"
    )
    field = h.race_id

    def speed_rank(col):
        value = h[col].where(h[col].between(20, 65))
        return 1 - value.groupby(field, sort=False).rank(pct=True, method="average")

    n = field.map(form.groupby("race_id", sort=False).horse_id.size())
    finish = h.finish_time.where(h.finish_time.gt(0))
    early_position = (
        h.corner_1.where(h.corner_1.between(1, n))
        .combine_first(h.corner_2.where(h.corner_2.between(1, n)))
        .combine_first(h.corner_3.where(h.corner_3.between(1, n)))
    )
    late_position = h.corner_4.where(h.corner_4.between(1, n))
    early_ability = speed_rank("first_3f")
    late_ability = speed_rank("last_3f")
    return h.assign(
        band=_band(h.distance),
        venue_code=h.race_id.str[4:6].astype("string"),
        effective_on=(pd.to_datetime(h.race_date) + pd.Timedelta(days=a.LAG)).astype(
            "datetime64[us]"
        ),
        source_day=pd.to_datetime(h.race_date).astype("datetime64[us]"),
        seconds_gap=(finish - finish.groupby(field, sort=False).transform("min"))
        / (h.distance / 1000),
        early_ability=early_ability,
        late_ability=late_ability,
        speed_change=late_ability - early_ability,
        lead=early_position.le(3).astype(float).where(early_position.notna()),
        position_gain=(late_position - h.finish_order) / n,
        top3_float=h.top3.astype(float),
    )


def _rolling_asof(query, history, keys, cols, label, date, *, additional=()):
    keys, cols = list(keys), list(cols)
    source = (
        history[[*keys, "effective_on", *cols, *additional]].dropna(subset=keys).copy()
    )
    groups = source.groupby(keys, sort=False, observed=True)
    roll = (
        groups[cols]
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(list(range(len(keys))))
        .reindex(source.index)
    )
    names = [f"{label}_{name}_3" for name in cols]
    source[names] = roll.to_numpy()
    source[f"{label}_count"] = groups.cumcount() + 1
    facts = source[[*keys, "effective_on", *names, f"{label}_count", *additional]]
    return a.context.ability._asof(query, facts, keys, date)


def _turf_features(rows, form):
    history = _past_turf(form)
    q = rows.assign(band=_band(rows.distance))
    date = pd.to_datetime(q.race_date).astype("datetime64[us]")
    prior = _rolling_asof(
        q,
        history,
        ["horse_id"],
        [
            "seconds_gap",
            "early_ability",
            "late_ability",
            "speed_change",
            "lead",
            "position_gain",
        ],
        "turf_form",
        date,
        additional=("distance",),
    )
    band = _rolling_asof(
        q,
        history,
        ["horse_id", "band"],
        [
            "seconds_gap",
            "late_ability",
            "top3_float",
            "position_gain",
        ],
        "same_band",
        date,
        additional=("source_day",),
    )
    venue = _rolling_asof(
        q,
        history,
        ["horse_id", "venue_code", "band"],
        [
            "seconds_gap",
            "top3_float",
        ],
        "same_venue_band",
        date,
    )
    same = pd.concat([band.drop(columns=["source_day"]), venue], axis=1)
    same["same_band_days"] = (date - band.source_day).dt.days
    same["same_band_gap_before_vs_usual"] = (
        band.same_band_seconds_gap_3 - prior.turf_form_seconds_gap_3
    )
    others = prior.turf_form_lead_3
    by_race = others.groupby(q.race_id, sort=False)
    count = by_race.transform("count") - others.notna().astype(int)
    pressure = (by_race.transform("sum") - others.fillna(0)) / count.where(count.ge(3))
    pace = prior.drop(columns=["distance"]).assign(
        turf_rival_early_pressure=pressure,
        turf_late_under_pressure=prior.turf_form_late_ability_3 * pressure,
        turf_speed_change_under_pressure=prior.turf_form_speed_change_3 * pressure,
        turf_early_ability_vs_pressure=prior.turf_form_early_ability_3 - pressure,
    )
    shift = q.distance.astype(float) - prior.distance.astype(float)
    transfer = pd.DataFrame(
        {
            "turf_distance_delta": shift,
            "turf_change_over_200m": shift.abs()
            .gt(200)
            .where(shift.notna())
            .astype(float),
            "turf_distance_extension_late_speed": shift.clip(lower=0)
            * prior.turf_form_late_ability_3,
            "turf_distance_extension_speed_retention": shift.clip(lower=0)
            * prior.turf_form_speed_change_3,
            "turf_distance_cut_early_speed": (-shift).clip(lower=0)
            * prior.turf_form_early_ability_3,
            "turf_same_band_share": band.same_band_count.fillna(0).div(
                prior.turf_form_count
            ),
        },
        index=rows.index,
    )
    blocks = {"same_band": same, "pace": pace, "transfer": transfer}
    return pd.concat([rows, *blocks.values()], axis=1), {
        k: v.columns.tolist() for k, v in blocks.items()
    }


def proposals():
    return [
        {
            "id": common.digest([band, panel, profile, loss, trees, weight]),
            "band": band,
            "panel": panel,
            "profile": profile,
            "loss": loss,
            "trees": trees,
            "weight": weight,
        }
        for band, panel, profile, loss, trees, weight in itertools.product(
            BANDS, PANELS, PROFILES, ("joint", "band_priority"), TREES, BLEND
        )
    ]


def _input():
    rows, numeric, spec, baseline, release, refs = distance._input()
    form = refine.RELEASE / "form.parquet"
    data, blocks = _turf_features(rows, pd.read_parquet(form))
    for p in (
        Path(__file__),
        Path(distance.__file__),
        PRIOR / "report.json",
        PRIOR / "registration.json",
    ):
        refs[str(p)] = common.file_sha(p)
    return data, numeric, blocks, spec, baseline, release, refs


def _worker(train, test, numeric, blocks, spec, year):
    size = rank.race.sizes_from_ids(train.race_id.to_numpy())
    gates = distance._gates(train, size)
    STATE.update(
        train=train,
        test=test,
        numeric=numeric,
        blocks=blocks,
        spec=spec,
        sizes=size,
        gates=gates,
        year=year,
        prepared={},
    )


def _weight(values, band, profile):
    left, right = distance.DISTANCES[band]
    above = (
        np.maximum(values - right, 0) if right is not None else np.zeros(len(values))
    )
    gap = np.maximum(left - values, 0) + above
    half_life = PROFILES[profile]
    weights = (
        np.maximum(0.10, np.exp2(-gap / half_life))
        if half_life
        else np.ones(len(values))
    )
    return weights / weights.mean()


def _objective(frame, weights, importance):
    ranks, counts, starts, stages = rank._stage_layout(frame)

    def objective(scores, _data):
        gradient, hessian = np.zeros(len(scores)), np.zeros(len(scores))
        for (risk, winner), factor, temp in zip(
            stages, importance, s.TEMPERATURES, strict=True
        ):
            p = rank._stage_prob(scores / temp, risk, counts, starts)
            gradient += factor / temp * (p - winner)
            hessian += factor / temp**2 * p * (1 - p)
        return gradient * weights, np.maximum(
            hessian * weights, rank.race.PROFILE["hessian_floor"]
        )

    return ranks, objective


def _fit(key, rounds, output):
    band, panel, profile, loss = key
    prepared = STATE["prepared"]
    cache_key = band, panel, profile
    if cache_key not in prepared:
        same_band = band != "all_turf" and profile == "hard"
        gates = STATE["gates"]
        selection = gates[f"turf_{band}"] if same_band else gates["turf"]
        train = (
            STATE["train"]
            .loc[np.repeat(selection, STATE["sizes"])]
            .reset_index(drop=True)
        )
        numeric = STATE["numeric"] + [
            n for group in PANELS[panel] for n in STATE["blocks"][group]
        ]
        cats = STATE["spec"]["categorical"]
        vocab, observed = a.category_maps(train, cats)
        design = {
            "numeric": numeric,
            "categorical": cats,
            "cat_maps": vocab,
            "observed_categories": observed,
        }
        x, xx = [
            np.asfortranarray(a.design_matrix(f, design))
            for f in (train, STATE["test"])
        ]
        weight = (
            np.ones(len(train))
            if profile == "hard"
            else _weight(train.distance.to_numpy(dtype=float), band, profile)
        )
        prepared[cache_key] = (
            train,
            design,
            x,
            xx,
            weight,
            refine._offset(train),
            refine._offset(STATE["test"]),
        )
        if len(prepared) > 2:
            del prepared[next(iter(prepared))]
    train, design, x, xx, weight, offset, test_offset = prepared[cache_key]
    importance = LOSSES["joint" if loss == "joint" else band]
    labels, objective = _objective(train, weight, importance)
    data = lgb.Dataset(
        x,
        label=labels,
        init_score=offset,
        feature_name=design["numeric"] + design["categorical"],
        categorical_feature=design["categorical"],
    )
    model = lgb.train(
        {
            **rank.PARAMS,
            "objective": objective,
            "num_leaves": 25,
            "learning_rate": 0.08,
            "min_data_in_leaf": 100,
            "lambda_l2": 10,
        },
        data,
        num_boost_round=max(rounds),
    )
    if output is not None:
        store = ArtifactStore(output / band / panel / profile / loss)
        store.write_bytes("model.txt", model.model_to_string().encode())
        store.write_json(
            "inputs.json",
            {
                **design,
                "rounds": sorted(rounds),
                "reference_offset": 0.65,
                "temperatures": s.TEMPERATURES,
            },
        )
    result = {
        r: model.predict(xx, raw_score=True, num_iteration=r, num_threads=1)
        + test_offset
        for r in rounds
    }
    print(STATE["year"], *key, max(rounds), flush=True)
    return result, {
        "races": int(train.race_id.nunique()),
        "last_training_day": str(train.race_date.max()),
        "weight_effective_runners": float(weight.sum() ** 2 / np.square(weight).sum()),
    }


def _key(trial):
    return tuple(trial[n] for n in ("band", "panel", "profile", "loss"))


def _match_control(y, test, sizes, gates, labels, controls, prior, boards):
    for label, policy in (("surface", "surface"), ("distance", "surface_distance3")):
        item = next(
            t
            for t in boards[str(y)]["trials"]
            if (t["policy"], t["trees"], t["weight"]) == (policy, 50, 0.25)
        )
        if y == 2026:
            rel = f"{y}/predictions/{item['id']}.parquet"
            p = PRIOR / rel
            core.REQUIRE(
                common.file_sha(p) == prior["outputs"][rel], "TURF_OLD_FORECAST_CHANGED"
            )
            reference = pd.read_parquet(p)
            checked = reference[rank.PREDICTIONS].to_numpy()
            turf = np.repeat(gates["turf"], sizes)
            core.REQUIRE(
                reference[core.KEYS].equals(test[core.KEYS])
                and np.allclose(
                    checked[turf], controls[label][turf], rtol=0, atol=1e-12
                ),
                "TURF_CONTROL_FORECAST_DIFFERS",
            )
        for band in BANDS:
            mask = gates[f"turf_{band}"]
            metrics = a._summarize(
                s._subset(a._events(test, controls[label], labels), mask)
            )
            expected = boards[str(y)]["comparisons"][item["id"]][f"turf_{band}"][
                "candidate"
            ]
            core.REQUIRE(
                all(abs(metrics[k] - expected[k]) < 1e-12 for k in a.METRICS),
                "TURF_CONTROL_METRIC_DIFFERS",
            )


def _year(
    y,
    rows,
    numeric,
    blocks,
    spec,
    incumbent,
    grid,
    workers,
    store,
    prior,
    boards,
    replay,
):
    ages = rows.race_date.str[:4].astype(int)
    train = rows.loc[ages.between(2016, y - 2)].reset_index(drop=True)
    test = rows.loc[ages.eq(y)].reset_index(drop=True)
    labels = refine.prev._fast_layout(test)
    sizes = labels[0]
    gates = distance._gates(test, sizes)
    days = test.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    base, base_scores = incumbent
    fits = {}
    for t in grid:
        fits.setdefault(_key(t), set()).add(t["trees"])
    surface = ("all_turf", "existing", "hard", "joint")
    for key in [surface, *((band, "existing", "hard", "joint") for band in BANDS)]:
        fits.setdefault(key, set()).add(50)
    native, metadata = {}, {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker,
        initargs=(train, test, numeric, blocks, spec, y),
    ) as pool:
        results = {
            k: pool.submit(
                _fit, k, v, store.root / "2026/models" if y == 2026 else None
            )
            for k, v in fits.items()
        }
        for key, future in results.items():
            scores, info = future.result()
            native[key] = {
                n: s._compose("joint", v, base_scores, sizes) for n, v in scores.items()
            }
            metadata["/".join(key)] = info
    controls = {
        "production": base,
        "surface": s._mix(base, native[surface][50], gates["turf"], sizes, 0.25),
        "distance": base.copy(),
    }
    for band in BANDS:
        gate = gates[f"turf_{band}"]
        child = native[(band, "existing", "hard", "joint")][50]
        mixed = s._mix(base, child, gate, sizes, 0.25)
        distance._replace(controls["distance"], mixed, gate, sizes)
    _match_control(y, test, sizes, gates, labels, controls, prior, boards)
    control_events = {k: a._events(test, p, labels) for k, p in controls.items()}
    by_band = {}
    for band in BANDS:
        mask = gates[f"turf_{band}"]
        by_band[band] = {
            "races": int(mask.sum()),
            "controls": {
                k: a._summarize(s._subset(v, mask)) for k, v in control_events.items()
            },
            "board": [],
        }
    for t in grid:
        band = t["band"]
        gate = gates[f"turf_{band}"]
        out = s._mix(base, native[_key(t)][t["trees"]], gate, sizes, t["weight"])
        portion = s._subset(a._events(test, out, labels), gate)
        item = {
            **t,
            "metrics": a._summarize(portion),
            "prediction_sha256": core._hash(out),
        }
        if replay:
            item["paired_day95"] = {
                k: a._day_bounds(portion, s._subset(v, gate), days[gate])
                for k, v in control_events.items()
            }
            if y == 2026:
                included = np.repeat(gate, sizes)
                store.write_parquet(
                    f"2026/predictions/{t['id']}.parquet",
                    test.loc[included, core.KEYS]
                    .reset_index(drop=True)
                    .assign(
                        **dict(zip(rank.PREDICTIONS, out[included].T, strict=True))
                    ),
                )
        by_band[band]["board"].append(item)
    return {"bands": by_band, "fit_metadata": metadata}


def _freeze(dev):
    choices, shortlist = {}, {}
    for band, b in dev["bands"].items():
        rows = b["board"]
        references = b["controls"]
        choices[band] = {}
        for metric in METRICS:
            pool = rows
            if metric == "win_top1":
                limit = (
                    min(references[k]["winner_nll"] for k in ("surface", "distance"))
                    + 0.004
                )
                pool = [t for t in rows if t["metrics"]["winner_nll"] <= limit]
            if pool:
                target = min(
                    pool,
                    key=lambda t: (
                        (-1 if metric == "win_top1" else 1) * t["metrics"][metric],
                        t["metrics"]["winner_nll"],
                        t["id"],
                    ),
                )
                choices[band][metric] = target["id"]
                shortlist[target["id"]] = {
                    k: target[k]
                    for k in (
                        "id",
                        "band",
                        "panel",
                        "profile",
                        "loss",
                        "trees",
                        "weight",
                    )
                }
    return choices, list(shortlist.values())


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, numeric, blocks, spec, baseline, release, refs = _input()
    previous = core._sealed(PRIOR / "report.json", "report_sha")
    boards = {}
    for y in (2024, 2025, 2026):
        child = f"{y}/results.json"
        core.REQUIRE(
            common.file_sha(PRIOR / child) == previous["outputs"][child],
            "TURF_PRIOR_BOARD_CHANGED",
        )
        boards[str(y)] = common.read(PRIOR / child)
    grid = proposals()
    registration = common.seal(
        {
            "release_sha": release["release_sha"],
            "source_pins": refs,
            "turf_inputs": blocks,
            "source_time": "D-7 historical formal JRDB turf outcomes only; horse history from both surfaces remains in the existing inputs; historical publication time reconstructed",
            "market": "No same-race odds",
            "bands": {k: distance.DISTANCES[k] for k in BANDS},
            "profiles": PROFILES,
            "objectives": LOSSES,
            "training": "2016 through evaluation year minus two. Fixed average-one weights; native decoded probabilities, no fitted postprocessing.",
            "selection": "2024 only; choose winner NLL, NLL-guarded win top1, top2 Brier and place Brier independently for each band.",
            "trials": grid,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    dev = _year(
        2024,
        rows,
        numeric,
        blocks,
        spec,
        baseline[2024],
        grid,
        workers,
        store,
        previous,
        boards,
        False,
    )
    store.write_json("2024/results.json", dev)
    targets, shortlist = _freeze(dev)
    frozen = common.seal(
        {"decisions": targets, "candidates": shortlist}, "selection_sha"
    )
    store.write_json("selection.json", frozen)
    print(len(grid), "proposals;", len(shortlist), "frozen", flush=True)
    years = {}
    for y in (2025, 2026):
        b = _year(
            y,
            rows,
            numeric,
            blocks,
            spec,
            baseline[y],
            shortlist,
            workers,
            store,
            previous,
            boards,
            True,
        )
        years[str(y)] = b
        store.write_json(f"{y}/results.json", b)
    outputs = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selection_sha": frozen["selection_sha"],
            "new_prospective_holdout": False,
            "candidates_evaluated": len(grid),
            "replays": years,
            "decisions": targets,
            "distinct_development_forecasts": {
                k: len({t["prediction_sha256"] for t in v["board"]})
                for k, v in dev["bands"].items()
            },
            "prior_controls_reproduced": True,
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", outputs), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = cli.parse_args()
    run(args.output, args.workers)
