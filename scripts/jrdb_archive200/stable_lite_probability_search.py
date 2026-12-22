"""Screen real-time-ready probability models using only current JRDB serving inputs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_specialist_search as s

a, c, rank, refine, common = s.accuracy, s.core, s.rank, s.refine, s.common
SCOPES = ("all_turf", "turf_short", "turf_middle", "turf_long", "dirt")
LOSSES = ("joint", "winner_pair", "place_priority")
PROFILES = {"standard": (25, 100, 10), "compact": (12, 160, 18)}
TREES = (30, 50)
WEIGHTS = (0.0625, 0.125, 0.25, 0.40)
METRICS = ("winner_nll", "top2_brier", "place_brier")
CACHE = {}


def _masks(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    track = rows.track_code.to_numpy(dtype=int, na_value=0)
    length = rows.distance.to_numpy(dtype=int, na_value=0)
    c.REQUIRE(
        np.array_equal(np.repeat(track[starts], sizes), track)
        and np.array_equal(np.repeat(length[starts], sizes), length)
        and np.isin(track, [1, 2]).all()
        and (length > 0).all(),
        "LITE_CARD_SCOPE_INVALID",
    )
    turf = track[starts] == 1
    d = length[starts]
    return {
        "all_turf": turf,
        "dirt": ~turf,
        "turf_short": turf & (d <= 1400),
        "turf_middle": turf & (d > 1400) & (d <= 2000),
        "turf_long": turf & (d > 2000),
    }


def proposals():
    return [
        {
            "id": common.digest([scope, loss, profile, trees, w]),
            "scope": scope,
            "loss": loss,
            "profile": profile,
            "trees": trees,
            "weight": w,
        }
        for scope in SCOPES
        for loss in LOSSES
        for profile in PROFILES
        for trees in TREES
        for w in WEIGHTS
    ]


def _objective(train, name):
    if name != "place_priority":
        return s._loss(train, name)[:2]
    ranks, counts, starts, stages = rank._stage_layout(train)

    def objective(scores, dataset):
        c.REQUIRE(np.array_equal(dataset.get_label(), ranks), "LITE_PLACE_LABEL_ORDER")
        grad, hess = np.zeros_like(scores), np.zeros_like(scores)
        for (risk, winner), w, temp in zip(
            stages, (0.25, 0.30, 0.45), s.TEMPERATURES, strict=True
        ):
            p = rank._stage_prob(scores / temp, risk, counts, starts)
            grad += w / temp * (p - winner)
            hess += w / temp**2 * p * (1 - p)
        return grad, np.maximum(hess, rank.race.PROFILE["hessian_floor"])

    return ranks, objective


def _prepare(train, test, spec, year):
    sizes = rank.race.sizes_from_ids(train.race_id.to_numpy())
    CACHE.update(
        train=train,
        test=test,
        spec=spec,
        year=year,
        sizes=sizes,
        masks=_masks(train, sizes),
        previous={},
    )


def _fit(key, rounds, out):
    scope, loss, mode = key
    known = CACHE["previous"]
    if scope not in known:
        gate = np.repeat(CACHE["masks"][scope], CACHE["sizes"])
        train = CACHE["train"].loc[gate].reset_index(drop=True)
        cols, cats = (CACHE["spec"][n] for n in ("numeric", "categorical"))
        vocabulary, observed = a.category_maps(train, cats)
        spec = {
            "numeric": cols,
            "categorical": cats,
            "cat_maps": vocabulary,
            "observed_categories": observed,
            "reference_offset": 0.65,
            "temperatures": s.TEMPERATURES,
        }
        x, z = [
            np.asfortranarray(a.design_matrix(rows, spec))
            for rows in (train, CACHE["test"])
        ]
        known[scope] = (
            train,
            spec,
            x,
            z,
            refine._offset(train),
            refine._offset(CACHE["test"]),
        )
        if len(known) > 2:
            del known[next(iter(known))]
    train, spec, x, z, offset, test_offset = known[scope]
    labels, objective = _objective(train, loss)
    ds = lgb.Dataset(
        x,
        label=labels,
        init_score=offset,
        feature_name=spec["numeric"] + spec["categorical"],
        categorical_feature=spec["categorical"],
    )
    leaves, min_data, l2 = PROFILES[mode]
    model = lgb.train(
        {
            **rank.PARAMS,
            "objective": objective,
            "learning_rate": 0.08,
            "num_leaves": leaves,
            "min_data_in_leaf": min_data,
            "lambda_l2": l2,
        },
        ds,
        num_boost_round=max(rounds),
    )
    if out is not None:
        store = ArtifactStore(out / scope / loss / mode)
        store.write_bytes("model.txt", model.model_to_string().encode())
        store.write_json(
            "inputs.json",
            {
                **spec,
                "rounds": sorted(rounds),
                "training_last_day": str(train.race_date.max()),
            },
        )
    print(CACHE["year"], *key, max(rounds), flush=True)
    return {
        n: model.predict(z, num_iteration=n, raw_score=True, num_threads=1)
        + test_offset
        for n in rounds
    }, int(train.race_id.nunique())


def _key(item):
    return tuple(item[k] for k in ("scope", "loss", "profile"))


def _year(year, rows, spec, prior, grid, workers, store, replay):
    years = rows.race_date.str[:4].astype(int)
    train = rows.loc[years.between(2016, year - 2)].reset_index(drop=True)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    labels = refine.prev._fast_layout(test)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = test.race_date.to_numpy()[starts]
    masks = _masks(test, sizes)
    base, stages = prior
    ev = a._events(test, base, labels)
    grouped = defaultdict(list)
    for i in grid:
        grouped[_key(i)].append(i)
    board = defaultdict(list)
    fits = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_prepare, initargs=(train, test, spec, year)
    ) as pool:
        jobs = {
            key: pool.submit(
                _fit,
                key,
                {t["trees"] for t in v},
                store.root / "2026/models" if year == 2026 else None,
            )
            for key, v in grouped.items()
        }
        for key, job in jobs.items():
            fitted, n = job.result()
            fits["/".join(key)] = n
            native = {
                k: s._compose("joint", r, stages, sizes) for k, r in fitted.items()
            }
            gate = masks[key[0]]
            ref = s._subset(ev, gate)
            for t in grouped[key]:
                out = s._mix(base, native[t["trees"]], gate, sizes, t["weight"])
                events = s._subset(a._events(test, out, labels), gate)
                item = {
                    **t,
                    "metrics": a._summarize(events),
                    "probability_sha": c._hash(out),
                }
                if replay:
                    item["delta_day95"] = a._day_bounds(events, ref, days[gate])
                    if year == 2026:
                        runners = np.repeat(gate, sizes)
                        store.write_parquet(
                            f"2026/predictions/{t['id']}.parquet",
                            test.loc[runners, c.KEYS]
                            .reset_index(drop=True)
                            .assign(
                                **dict(
                                    zip(rank.PREDICTIONS, out[runners].T, strict=True)
                                )
                            ),
                        )
                board[key[0]].append(item)
    return {
        "scopes": {
            scope: {
                "races": int(masks[scope].sum()),
                "production": a._summarize(s._subset(ev, masks[scope])),
                "trials": board[scope],
            }
            for scope in SCOPES
        },
        "trained": fits,
    }


def _freeze(dev):
    selected = {}
    unique = {}
    for scope, item in dev["scopes"].items():
        prod = item["production"]
        board = item["trials"]
        selected[scope] = {}
        for k in (*METRICS, "balanced"):
            key = (
                (
                    lambda row: max(
                        (row["metrics"][m] - prod[m]) / prod[m] for m in METRICS
                    )
                )
                if k == "balanced"
                else (lambda row: row["metrics"][k])
            )
            best = min(board, key=lambda t: (key(t), t["id"]))
            selected[scope][k] = best["id"]
            unique[best["id"]] = {
                n: best[n]
                for n in ("id", "scope", "loss", "profile", "trees", "weight")
            }
    return selected, list(unique.values())


def _morning(release_path, frozen, store, refs):
    rows, raw, temps, boundaries, exclusions = c.observed_inputs(release_path, refs)
    doc = rank._manifest(c.MORNING, "jrdb-morning-dataset-v1")
    cutoffs = {
        d: a.dt.datetime.fromisoformat(val["cutoff"]) for d, val in doc["days"].items()
    }
    eligible = {
        key
        for key, (post, ready, *_) in boundaries.items()
        if ready <= cutoffs[key[0]] < post
    }
    yes = np.asarray(
        [
            pair in eligible
            for pair in rows[c.KEYS[:2]].itertuples(index=False, name=None)
        ]
    )
    rows = rows.loc[yes].reset_index(drop=True)
    stages = tuple(raw[yes] / temp for temp in temps)
    labels = refine.prev._fast_layout(rows)
    sizes = labels[0]
    base = c._marginals(stages, sizes, (1, 1, 1))
    masks = _masks(rows, sizes)
    base_e = a._events(rows, base, labels)
    board = {
        scope: {
            "races": int(gate.sum()),
            "production": a._summarize(s._subset(base_e, gate)),
            "trials": [],
        }
        for scope, gate in masks.items()
        if gate.any()
    }
    for t in frozen:
        scope = t["scope"]
        gate = masks[scope]
        if not gate.any():
            continue
        root = store.root / "2026/models" / Path(*_key(t))
        spec = common.read(root / "inputs.json")
        model = lgb.Booster(model_file=str(root / "model.txt"))
        c.REQUIRE(
            model.feature_name() == spec["numeric"] + spec["categorical"],
            "LITE_MORNING_SCHEMA_CHANGED",
        )
        x = a.design_matrix(rows, spec)
        forecast = model.predict(
            x, raw_score=True, num_iteration=t["trees"], num_threads=1
        ) + refine._offset(rows)
        native = s._compose("joint", forecast, stages, sizes)
        p = s._mix(base, native, gate, sizes, t["weight"])
        board[scope]["trials"].append(
            {**t, "metrics": a._summarize(s._subset(a._events(rows, p, labels), gate))}
        )
    return {
        "scopes": board,
        "all_complete_fields": len(sizes),
        "settlement_hashes": {"/".join(key): boundaries[key][3] for key in eligible},
        "input_evidence": refs,
        "excluded": dict(exclusions),
    }


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, _, spec, path, release, refs = a._read_inputs()
    baselines = {}
    for year, b in c.historic_batches(path, release, refs):
        selected = rows.loc[rows.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        c.REQUIRE(
            selected[c.KEYS].equals(b.rows[c.KEYS]), "LITE_HISTORICAL_FIELD_DIFFERS"
        )
        baselines[year] = b.base, tuple(b.scores / t for t in b.temps)
    cols = list(
        dict.fromkeys(c.KEYS + c.LABELS + spec["numeric"] + spec["categorical"])
    )
    rows = rows[cols]
    refs[str(Path(__file__))] = common.file_sha(Path(__file__))
    registration = common.seal(
        {
            "release_model": release["model"],
            "release_sha": release["release_sha"],
            "inputs": refs,
            "features": spec["numeric"] + spec["categorical"],
            "training": "Only rows from 2016 through Y−2. No fitted postprocessing or current odds.",
            "selection": "Choose by 2024 probability metrics and minimum worst relative loss only.",
            "trials": proposals(),
            "new_prospective_holdout": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    b = _year(
        2024, rows, spec, baselines[2024], registration["trials"], workers, store, False
    )
    store.write_json("2024/results.json", b)
    picks, short = _freeze(b)
    frozen = common.seal(
        {"recommendations": picks, "candidates": short}, "selection_sha"
    )
    store.write_json("selection.json", frozen)
    print(len(registration["trials"]), "proposals, frozen", len(short), flush=True)
    replays = {}
    for year in (2025, 2026):
        r = _year(year, rows, spec, baselines[year], short, workers, store, True)
        store.write_json(f"{year}/results.json", r)
        replays[str(year)] = r
    morning = _morning(path, short, store, {})
    store.write_json("morning.json", morning)
    proof = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selection_sha": frozen["selection_sha"],
            "candidates_evaluated": len(registration["trials"]),
            "frozen": picks,
            "replays": replays,
            "saved_morning": morning,
            "distinct_development_outputs": {
                k: len({t["probability_sha"] for t in v["trials"]})
                for k, v in b["scopes"].items()
            },
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", proof), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.output, args.workers)
