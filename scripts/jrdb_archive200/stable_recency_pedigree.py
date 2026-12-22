"""Cross training-year weights with JRDB pedigree features on fixed evaluation races."""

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
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from horseracing_scrape.jrdb.layout.ukc import LAYOUT
from horseracing_scrape.jrdb.normalize import norm_name
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_accuracy_search as accuracy

core, rank, refine = accuracy.core, accuracy.rank, accuracy.refine
common = accuracy.common
ROOT = accuracy.ROOT
LONG = ROOT / "artifacts/jrdb-morning-dataset/long-2007-20261108-v1/manifest.json"
PRIOR = LONG.parent.parent / "stable-accuracy192-20261130-v1"
TEMPERATURES = accuracy.SHARED["recent_form"][1]
STAGE_WEIGHTS = accuracy.SHARED["recent_form"][0]
PROFILES = {
    "uniform": (None, None),
    "half_life_1": (1, None),
    "half_life_2": (2, None),
    "half_life_4": (4, None),
    "half_life_8": (8, None),
    "window_6": (None, 6),
}
ORIGINAL = "half_life_4_original_scale"
PEDIGREE = {
    "parents": (
        ("sire", ("sire_id",), 40),
        ("damsire", ("damsire_id",), 40),
    ),
    "conditions": (
        ("sire_conditions", ("sire_id", "track_code", "distance_band"), 40),
        ("damsire_conditions", ("damsire_id", "track_code", "distance_band"), 40),
        ("sire_age", ("sire_id", "age_band"), 40),
    ),
    "family": (
        ("maternal_siblings", ("dam_id",), 12),
        ("sire_damsire_cross", ("sire_id", "damsire_id"), 35),
    ),
}
FEATURE_SETS = {
    "base": (),
    "parents": ("parents",),
    "parents_and_conditions": ("parents", "conditions"),
    "full_pedigree": ("parents", "conditions", "family"),
}
YEARS = (2024, 2025, 2026)
IDENTITIES = ("sire_id", "dam_id", "damsire_id")
_RAW_FIELDS = {field.name: field for field in LAYOUT.fields}
_STATE = {}


def _pedigree_identity(raw, line, role, birth_year):
    name = norm_name(decode_field(raw, _RAW_FIELDS[f"{role}_name"], line))
    year = decode_field(raw, _RAW_FIELDS[f"{role}_birth_year"], line)
    if name and year and birth_year - 45 <= year < birth_year:
        return f"{year}/{name}"
    return None


def _ukc_events(inventory):
    ld = core.long_dataset
    events, previous, counts = [], {}, Counter()
    for day, refs in sorted(inventory.items()):
        ref = ld._single(refs, "UKC")
        if ref is None:
            continue
        member = ld._member(ROOT, ref, day)
        records, rejected, _ = split_records(member.raw, LAYOUT.record_length - 2)
        core.REQUIRE(not rejected, "PEDIGREE_UKC_FRAMING_CHANGED")
        today = defaultdict(set)
        counts["members"] += 1
        for line, _, raw in records:
            try:
                born = decode_field(raw, _RAW_FIELDS["birth_date"], line)
                record_day = decode_field(raw, _RAW_FIELDS["data_date"], line)
                if (
                    born is None
                    or born >= day
                    or record_day is not None
                    and record_day > day
                ):
                    counts["unavailable_date"] += 1
                    continue
                horse = horse_id_from_blood_no(
                    decode_field(raw, _RAW_FIELDS["blood_reg_no"], line),
                    race_year=day.year,
                    birth_date=born,
                )
                identity = tuple(
                    _pedigree_identity(raw, line, role, born.year)
                    for role in ("sire", "dam", "damsire")
                )
                today[horse].add(identity)
            except (JrdbDecodeError, AttributeError):
                counts["invalid_pedigree_row"] += 1
        for horse, values in today.items():
            identity = next(iter(values)) if len(values) == 1 else (None, None, None)
            counts["ambiguous_same_day_profiles"] += len(values) > 1
            if previous.get(horse) != identity:
                events.append((horse, day, *identity))
                previous[horse] = identity
    facts = pd.DataFrame(events, columns=("horse_id", "effective_on", *IDENTITIES))
    facts["effective_on"] = pd.to_datetime(facts.effective_on).astype("datetime64[us]")
    counts["updates"] = len(facts)
    return facts, counts


def _age_distance(rows):
    return rows.assign(
        distance_band=accuracy.context._band(rows.distance),
        age_band=rows.age.clip(upper=6).astype("string"),
    )


def _long_rows(protocol):
    cols = core.KEYS + ["track_code", "distance", "age", "field_size"]
    observed = []
    for book in protocol["years"].values():
        features = rank._read(LONG, book["files"]["features"], cols)
        labels = rank._read(
            LONG,
            book["files"]["labels"],
            core.KEYS + ["win", "top3", "training_eligible"],
        )
        core.REQUIRE(
            features[core.KEYS].equals(labels[core.KEYS]), "PEDIGREE_LONG_FIELD_CHANGED"
        )
        use = labels.training_eligible.fillna(False).to_numpy()
        field = features.loc[use].copy()
        n = field.field_size.astype(float)
        field["sample"] = 1
        field["win_residual"] = labels.win.loc[use].astype(float) - 1 / n
        field["place_residual"] = labels.top3.loc[use].astype(float) - 3 / n
        observed.append(field)
    return _age_distance(pd.concat(observed, ignore_index=True))


def _asof_groups(query, observations, keys):
    keys = list(keys)
    values = ["sample", "win_residual", "place_residual"]
    obs = observations.dropna(subset=keys)
    facts = (
        obs.groupby([*keys, "race_date"], observed=True, sort=True)[values]
        .sum()
        .reset_index()
        .sort_values("race_date")
    )
    facts[values] = facts.groupby(keys, observed=True, sort=False)[values].cumsum()
    facts["effective_on"] = (
        pd.to_datetime(facts.pop("race_date")) + pd.Timedelta(days=accuracy.LAG)
    ).astype("datetime64[us]")
    return accuracy.context.ability._asof(
        query, facts, keys, pd.to_datetime(query.race_date).astype("datetime64[us]")
    )


def _progeny(query, observations, name, keys, shrink):
    group = _asof_groups(query, observations, keys)
    own = _asof_groups(query, observations, (*keys, "horse_id"))
    outside = group - own.fillna(0)
    support = outside["sample"].where(outside["sample"].gt(0))
    return pd.DataFrame(
        {
            f"ped_{name}_support": support,
            f"ped_{name}_win": (outside.win_residual / (support + shrink)),
            f"ped_{name}_top3": (outside.place_residual / (support + shrink)),
        },
        index=query.index,
    )


def _pedigree_features(rows):
    protocol = core._sealed(LONG, "manifest_sha")
    start, end = map(date.fromisoformat, protocol["date_range_requested"])
    inventory, source = core.long_dataset._inventory(ROOT, start, end)
    core.REQUIRE(
        source == protocol["source_inventory"], "PEDIGREE_LONG_INVENTORY_CHANGED"
    )
    facts, coverage = _ukc_events(inventory)
    observed = _long_rows(protocol)
    obs_pedigree = accuracy.context.ability._asof(
        observed,
        facts,
        ["horse_id"],
        pd.to_datetime(observed.race_date).astype("datetime64[us]"),
    )
    observed = pd.concat([observed, obs_pedigree], axis=1)
    query = _age_distance(rows[core.KEYS + ["track_code", "distance", "age"]])
    current = accuracy.context.ability._asof(
        query,
        facts,
        ["horse_id"],
        pd.to_datetime(query.race_date).astype("datetime64[us]"),
    )
    query = pd.concat([query, current], axis=1)
    blocks, columns = [], {}
    for panel, specs in PEDIGREE.items():
        block = pd.concat([_progeny(query, observed, *spec) for spec in specs], axis=1)
        blocks.append(block)
        columns[panel] = block.columns.tolist()
        print(f"JRDB pedigree {panel}, {len(block.columns)} features", flush=True)
    detail = {
        "ukc_rows": dict(coverage),
        "long_form_runners": len(observed),
        "original_inventory": source,
        "membership_coverage": {
            str(year): {
                n: float(
                    current.loc[rows.race_date.str[:4].eq(str(year)), n].notna().mean()
                )
                for n in IDENTITIES
            }
            for year in YEARS
        },
        "feature_coverage": {
            str(year): {
                n: float(
                    block.loc[rows.race_date.str[:4].eq(str(year)), n].notna().mean()
                )
                for block in blocks
                for n in block
                if n.endswith("_support")
            }
            for year in YEARS
        },
    }
    return pd.concat([rows, *blocks], axis=1), columns, detail


def _objective(train, sample_weights):
    ranks, counts, starts, stages = rank._stage_layout(train)

    def objective(scores, _dataset):
        gradient, hessian = np.zeros_like(scores), np.zeros_like(scores)
        for (risk, winner), weight, temperature in zip(
            stages, STAGE_WEIGHTS, TEMPERATURES, strict=True
        ):
            p = rank._stage_prob(scores / temperature, risk, counts, starts)
            gradient += weight / temperature * (p - winner)
            hessian += weight / temperature**2 * p * (1 - p)
        return gradient * sample_weights, np.maximum(
            hessian * sample_weights, rank.race.PROFILE["hessian_floor"]
        )

    return ranks, objective


def _init(rows, spec, base_numeric, groups, year):
    years = rows.race_date.str[:4].astype(int)
    test = rows.loc[years.eq(year)].reset_index(drop=True)
    _STATE.update(
        rows=rows,
        years=years,
        spec=spec,
        base_numeric=base_numeric,
        groups=groups,
        test=test,
        year=year,
    )


def _fit(panel, profile):
    year, rows, years, test, spec = (
        _STATE[k] for k in ("year", "rows", "years", "test", "spec")
    )
    half_life, window = (4, None) if profile == ORIGINAL else PROFILES[profile]
    end = year - 2
    first = max(2016, end - window + 1) if window else 2016
    training = rows.loc[years.between(first, end)].reset_index(drop=True)
    age = end - training.race_date.str[:4].astype(int).to_numpy()
    weight = np.exp2(-age / half_life) if half_life else np.ones(len(training))
    if profile != ORIGINAL:
        weight /= weight.mean()
    cats = spec["categorical"]
    vocabulary, observed = accuracy.category_maps(training, cats)
    numeric = _STATE["base_numeric"] + [
        n for key in FEATURE_SETS[panel] for n in _STATE["groups"][key]
    ]
    design = {
        **spec,
        "numeric": numeric,
        "cat_maps": vocabulary,
        "observed_categories": observed,
    }
    train_x, test_x = [
        np.asfortranarray(accuracy.design_matrix(frame, design))
        for frame in (training, test)
    ]
    labels, objective = _objective(training, weight)
    data = lgb.Dataset(
        train_x,
        label=labels,
        init_score=refine._offset(training),
        feature_name=numeric + cats,
        categorical_feature=cats,
    )
    booster = lgb.train(
        {
            **rank.PARAMS,
            "objective": objective,
            "num_leaves": 25,
            "learning_rate": 0.08,
            "min_data_in_leaf": 125,
            "lambda_l2": 10,
        },
        data,
        num_boost_round=40,
    )
    score = booster.predict(test_x, raw_score=True, num_threads=1) + refine._offset(
        test
    )
    p = refine._marginals(
        score, rank.race.sizes_from_ids(test.race_id.to_numpy()), TEMPERATURES
    )
    meta = {
        "training_runners": len(training),
        "first_day": training.race_date.min(),
        "last_day": training.race_date.max(),
        "mass_latest_four_years": float(weight[age < 4].sum() / weight.sum()),
        "effective_training_runners": float(
            weight.sum() ** 2 / np.square(weight).sum()
        ),
    }
    print(f"{year} {panel} {profile}", flush=True)
    return p, meta


def _subtract(a, b):
    return {k: a[k] - b[k] for k in accuracy.METRICS}


def _year(year, rows, spec, base_numeric, groups, baseline, workers, store):
    selected = rows.loc[rows.race_date.str[:4].eq(str(year))].reset_index(drop=True)
    labels = refine.prev._fast_layout(selected)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = selected.race_date.to_numpy()[starts]
    base_values = baseline[0]
    base_events = accuracy._events(selected, base_values, labels)
    base_summary = accuracy._summarize(base_events)
    youth = selected.age.eq(2).fillna(False).to_numpy(dtype=bool)
    young = np.add.reduceat(youth, starts) == sizes
    targets = {
        "two_year_old_fields": young,
        "other_fields": ~young,
    }
    cells = list(itertools.product(FEATURE_SETS, PROFILES))
    outcomes, summaries, segments, training, predictions = {}, {}, {}, {}, {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init,
        initargs=(rows, spec, base_numeric, groups, year),
    ) as pool:
        jobs = {pair: pool.submit(_fit, *pair) for pair in [*cells, ("base", ORIGINAL)]}
        for pair, job in jobs.items():
            p, info = job.result()
            ev = accuracy._events(selected, p, labels)
            outcomes[pair] = ev
            summaries[pair] = accuracy._summarize(ev)
            segments[pair] = {
                k: accuracy._summarize(
                    {m: (v[mask], n[mask]) for m, (v, n) in ev.items()}
                )
                for k, mask in targets.items()
            }
            training[pair[1]] = info
            predictions[pair] = p
    board = []
    for panel, profile in cells:
        pair = panel, profile
        ev, metrics = outcomes[pair], summaries[pair]
        ref_weight = panel, "uniform"
        ref_blood = "base", profile
        board.append(
            {
                "panel": panel,
                "profile": profile,
                "metrics": metrics,
                "delta_from_production": _subtract(metrics, base_summary),
                "delta_from_uniform_same_features": _subtract(
                    metrics, summaries[ref_weight]
                ),
                "delta_from_base_same_year_weights": _subtract(
                    metrics, summaries[ref_blood]
                ),
                "year_weight_delta_bootstrap95": accuracy._day_bounds(
                    ev, outcomes[ref_weight], days
                ),
                "pedigree_delta_bootstrap95": accuracy._day_bounds(
                    ev, outcomes[ref_blood], days
                ),
                "segments": segments[pair],
                "forecast_sha256": core._hash(predictions[pair]),
            }
        )
    return (
        {
            "races": len(starts),
            "segments": {k: int(x.sum()) for k, x in targets.items()},
            "baseline_production": base_summary,
            "previous_lead_control": summaries["base", ORIGINAL],
            "weights": training,
            "board": board,
        },
        selected,
        predictions,
    )


def run(output, workers):
    store = ArtifactStore(output.resolve())
    rows, groups, spec, baseline, release, pins = accuracy._baseline()
    old = core._sealed(PRIOR / "report.json", "report_sha")
    old_selection = core._sealed(PRIOR / "selection.json", "selection_sha")
    core.REQUIRE(
        old["release_sha"] == release["release_sha"]
        and old["selection_sha"] == old_selection["selection_sha"],
        "PEDIGREE_PREVIOUS_STUDY_CHANGED",
    )
    previous_id = old_selection["selection"]["best_top2_brier"]
    previous = next(t for t in old_selection["candidates"] if t["id"] == previous_id)
    core.REQUIRE(
        (previous["family"], previous["mode"], previous["trees"])
        == ("combined_jrdb", "recent_form", 40),
        "PEDIGREE_CONTROL_RECIPE_DIFFERS",
    )
    rows, columns, coverage = _pedigree_features(rows)
    base_numeric = spec["numeric"] + [
        n for name in accuracy.FAMILIES["combined_jrdb"] for n in groups[name]
    ]
    keep = list(
        dict.fromkeys(
            [
                *core.KEYS,
                *core.LABELS,
                *base_numeric,
                *spec["categorical"],
                *(n for x in columns.values() for n in x),
            ]
        )
    )
    rows = rows[keep]
    for path in (Path(__file__), LONG, PRIOR / "report.json", PRIOR / "selection.json"):
        pins[str(path)] = common.file_sha(path)
    protocol = common.seal(
        {
            "years": YEARS,
            "model": release["model"],
            "release_sha": release["release_sha"],
            "features": FEATURE_SETS,
            "pedigree_keys": PEDIGREE,
            "year_weights": PROFILES,
            "coverage": coverage,
            "sources": pins,
            "training": "Combined JRDB 40 trees, same fixed stage loss and decode, no post-fit probability adjustment. Earlier years have weight 2^(-age/half-life), rescaled to a mean of one. A separate original-scale arm reproduces the prior finalist.",
            "pedigree": "UKC exact normalized name plus birth year seen by the dated original. Outcomes from full historical long dataset with 7-day lag. Excludes a target horse's own earlier outcomes.",
            "market": "No same-race market odds. Past race odds and JRDB reference retained in every cell.",
            "scope": "Fixed factorial at all historical evaluation years. Publication times of historical sources are reconstructed, and previous studies have used these years.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    results = {}
    for year in YEARS:
        result, selected, forecasts = _year(
            year, rows, spec, base_numeric, columns, baseline[year], workers, store
        )
        if year in (2025, 2026):
            f = f"{year}/predictions/{previous_id}.parquet"
            core.REQUIRE(
                common.file_sha(PRIOR / f) == old["outputs"][f],
                "PEDIGREE_PREVIOUS_FORECAST_CHANGED",
            )
            reference = pd.read_parquet(PRIOR / f)
            core.REQUIRE(
                reference[core.KEYS].equals(selected[core.KEYS])
                and np.allclose(
                    reference[rank.PREDICTIONS].to_numpy(),
                    forecasts["base", ORIGINAL],
                    rtol=0,
                    atol=1e-12,
                ),
                "PEDIGREE_ORIGINAL_WEIGHT_CONTROL_DIFFERS",
            )
        store.write_json(f"{year}.json", result)
        results[str(year)] = result
    print(
        store.write_json(
            "report.json",
            common.seal(
                {
                    "registration_sha": protocol["registration_sha"],
                    "comparisons_per_year": len(FEATURE_SETS) * len(PROFILES),
                    "replays": results,
                    "coverage": coverage,
                    "outputs": {
                        p.name: common.file_sha(p) for p in store.root.glob("*.json")
                    },
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = cli.parse_args()
    run(args.output, args.workers)
