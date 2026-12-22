"""Test point-in-time JRDB obstacle race margins and positional trajectories against v4."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_campaign_confirmation as vintages
from . import stable_obstacle_v4_campaign_timing as evaluation
from . import stable_obstacle_v4_risk_transfer as risk

reference, ref, v1, common, study = (
    evaluation.reference,
    evaluation.ref,
    evaluation.v1,
    evaluation.common,
    evaluation.study,
)
KEYS, HEADS, METRICS, LAG = (
    evaluation.KEYS,
    evaluation.HEADS,
    evaluation.METRICS,
    evaluation.LAG,
)
clock = risk.champion.clock
src = v1.inputs
RAW = ("finish_time", "first_3f", "last_3f", *clock.CORNERS)
FIELDS = {f.name: f for f in src.LAYOUT.fields if f.name in RAW}
FAMILIES = (
    "money_line_margin",
    "near_miss_vs_defeat",
    "within_pack_margin",
    "checkpoint_path",
    "sectional_balance",
    "front_group_retention",
    "projected_field_pressure",
    "route_stability",
    "combined",
)
GATES = ("all", "clock_covered", "checkpoint_covered", "pressured_fields")
PENALTIES = (0.04, 0.16, 0.5)
SHARES = (0.15, 0.35, 0.60)
SUMMARY = (
    "winner_edge",
    "second_edge",
    "third_edge",
    "tight_outside_top3",
    "large_defeat",
    "median_edge",
    "pack_strength",
    "late_position_change",
    "middle_position_change",
    "path_volatility",
    "front_hold",
    "front_difficulty",
    "front_challenge",
    "late_challenge",
    "early_fraction",
    "closing_surplus",
    "acceleration",
    "distance_third_edge",
    "distance_path_change",
    "same_course_third_edge",
    "clock_support",
    "path_support",
    "section_support",
    "second_edge_deviation",
    "front_profile",
    "fresh_third_edge",
)
BASIC = [*KEYS, "rank", "distance", "venue", "before_size"]
TARGET = ("horse_id", "race_date", "distance", "venue")


def _decode(member, accepted):
    records, rejects, _ = src.split_records(member.raw, src.LAYOUT.data_length)
    common.require(not rejects, "OBSTACLE_SECTIONAL_SED_FRAMING")
    stamp = member.day.isoformat()
    matched = {}
    for line, _, raw in records:
        if raw[66:67] != b"3":
            continue
        rid = src.race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        horse = src.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=member.day.year
        )
        key = rid, horse, int(raw[8:10])
        if key not in accepted:
            continue
        common.require(
            key not in matched and raw[18:26] == member.day.strftime("%Y%m%d").encode(),
            "OBSTACLE_SECTIONAL_SED_KEY",
        )
        decoded = [src.decode_field(raw, FIELDS[k], line) for k in RAW]
        rank, distance, size, venue = accepted[key]
        elapsed, *splits = decoded
        matched[key] = (
            stamp,
            *key,
            rank,
            distance,
            venue,
            size,
            elapsed.total_seconds() if elapsed else np.nan,
            *splits,
        )
    common.require(
        matched.keys() == accepted.keys(), "OBSTACLE_SECTIONAL_SED_FINISHERS_CHANGED"
    )
    return list(matched.values())


def _validated_archive(history, dataset, signed, pins):
    path = v1._manifest_file(ref.DATA, dataset, "formal-sed-sources.json")
    pins[str(path)] = common.file_sha(path)
    sources = {item["day"]: item["sha256"] for item in json.loads(path.read_bytes())}
    inventory, proof = src.long_dataset._inventory(
        src.ROOT, src.ARCHIVE_START, src.ARCHIVE_END
    )
    pins[str(src.ROOT / proof["path"])] = proof["sha256"]
    finishers = history.loc[
        history.track_code.eq(3) & history.result_status.eq("finished")
    ]
    records = []
    used = {}
    for stamp, runners in finishers.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        [entry] = [
            item for item in inventory[day]["SED"] if item["sha256"] == sources[stamp]
        ]
        member = src.long_dataset._member(src.ROOT, entry, day)
        records.extend(_decode(member, clock.keys(runners)))
        used[stamp] = entry["sha256"]
    result = pd.DataFrame(records, columns=[*BASIC, *RAW])
    a = result.merge(
        signed[["race_date", "race_id", "horse_id", "seconds"]],
        on=["race_date", "race_id", "horse_id"],
        how="left",
        validate="one_to_one",
    )
    common.require(
        len(a) == len(finishers) == len(signed), "OBSTACLE_SECTIONAL_CLOCK_COHORT"
    )
    np.testing.assert_array_equal(
        a.finish_time.to_numpy(float), a.seconds.to_numpy(float)
    )
    return result, used


def _enrich(source):
    """Derive observations once from each completed historical field."""
    source = source.sort_values(
        ["race_date", "race_id", "horse_number"], kind="stable"
    ).reset_index(drop=True)
    race = source.race_id
    valid_time = source.finish_time.where(source.finish_time.between(140, 430))
    distance_scale = (source.distance / 3000).clip(lower=0.7)

    # Some placed ranks are tied. Use a unique clock anchor or preserve missingness.
    def anchor(place):
        value = valid_time.where(source["rank"].eq(place)).groupby(race, sort=False)
        return value.transform("min").where(value.transform("count").eq(1))

    win, second, third = (anchor(i) for i in (1, 2, 3))
    median = valid_time.groupby(race, sort=False).transform("median")
    winner_edge = np.tanh(((win - valid_time) / distance_scale + 2) / 4)
    second_edge = np.tanh((second - valid_time) / distance_scale / 3)
    third_edge = np.tanh((third - valid_time) / distance_scale / 3)
    median_edge = np.tanh((median - valid_time) / distance_scale / 4)
    small_loss = (
        valid_time.sub(third).div(distance_scale).between(0, 2.0, inclusive="right")
    )
    near = small_loss.astype(float).where(third.notna() & valid_time.notna())
    bad = (
        (valid_time.sub(third).div(distance_scale) > 9)
        .astype(float)
        .where(third.notna() & valid_time.notna())
    )
    pack = np.tanh((median - win) / distance_scale / 6)
    positions = source[list(clock.CORNERS)].to_numpy(float)
    size = source.before_size.to_numpy(float)
    valid = (positions >= 1) & (positions <= size[:, None])
    quality = np.where(
        valid, 1 - (positions - 1) / np.maximum(size[:, None] - 1, 1), np.nan
    )
    available = valid.sum(axis=1)
    row = np.arange(len(source))
    first = np.where(available > 0, quality[row, valid.argmax(axis=1)], np.nan)
    last = np.where(
        available > 0, quality[row, 3 - valid[:, ::-1].argmax(axis=1)], np.nan
    )
    observed_finish = 1 - (source["rank"].to_numpy(float) - 1) / np.maximum(size - 1, 1)
    # The intermediate position changes distinguish horses with the same first/last position.
    path = np.full((len(source), 2), np.nan)
    for i, observed in enumerate(quality):
        route = observed[np.isfinite(observed)]
        if len(route) >= 3:
            path[i] = route[1] - route[0], np.abs(np.diff(route)).mean()
    front = first >= 0.70
    hold = np.where(np.isfinite(first), front * (observed_finish >= 0.70), np.nan)
    retained = pd.Series(hold).groupby(race, sort=False).transform("mean").to_numpy()
    first_split = pd.to_numeric(source.first_3f)
    late_split = pd.to_numeric(source.last_3f)
    first_time = first_split.where(first_split.between(27, 70))
    late_time = late_split.where(late_split.between(27, 95))
    front_speed = np.tanh(
        (first_time.groupby(race).transform("median") - first_time) / 3
    )
    late_speed = np.tanh((late_time.groupby(race).transform("median") - late_time) / 3)
    return source[["race_date", "race_id", "horse_id", "distance", "venue"]].assign(
        win=winner_edge,
        second=second_edge,
        third=third_edge,
        near=near,
        bad=bad,
        median=median_edge,
        pack=pack,
        late=observed_finish - last,
        middle=path[:, 0],
        volatility=path[:, 1],
        retain=hold,
        early=first - 0.5,
        ahead=front_speed,
        close=late_speed,
        accelerate=late_speed - front_speed,
        front_residual=np.where(front, observed_finish - 0.65, np.nan),
        field_retained=retained,
    )


def _profile(history, rows):
    dates = study._stamps(history.race_date)
    tracks = history.distance.to_numpy(float)
    courses = history.venue.astype(int).to_numpy()
    metrics = history[
        [
            "win",
            "second",
            "third",
            "near",
            "bad",
            "median",
            "pack",
            "late",
            "middle",
            "volatility",
            "retain",
            "field_retained",
            "early",
            "front_residual",
            "ahead",
            "close",
            "accelerate",
        ]
    ].to_numpy(float)
    records = history.groupby("horse_id", sort=False).indices
    targets = rows[list(TARGET)]
    out = np.zeros((len(rows), len(SUMMARY)))

    def shrink(values, weights, center=0.0):
        mask = np.isfinite(values)
        return float(
            np.dot(weights[mask], values[mask] - center) / (weights[mask].sum() + 1.5)
        )

    for i, (horse, stamp, distance, venue) in enumerate(
        targets.itertuples(index=False, name=None)
    ):
        positions = records.get(horse)
        if positions is None:
            continue
        day = np.datetime64(stamp, "D").astype(int)
        boundary = np.searchsorted(dates[positions], day - LAG, side="right")
        pick = positions[max(0, boundary - 10) : boundary]
        if not len(pick):
            continue
        recent = np.exp2((dates[pick] - day) / 240)
        similarity = np.exp(-np.abs(tracks[pick] - distance) / 420)
        same_venue = courses[pick] == int(venue)
        matrix = metrics[pick]
        n = matrix.shape[0]
        out[i, :17] = [
            shrink(col, recent, center)
            for col, center in zip(
                matrix.T,
                (
                    0.0,
                    0.0,
                    0.0,
                    0.20,
                    0.15,
                    0.0,
                    0.4,
                    0.0,
                    0.0,
                    0.14,
                    0.20,
                    0.15,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ),
                strict=True,
            )
        ]
        out[i, 17:20] = (
            shrink(matrix[:, 2], recent * similarity),
            shrink(matrix[:, 7], recent * similarity),
            shrink(matrix[:, 2], recent * same_venue),
        )
        out[i, 20:23] = [
            np.log1p(recent[np.isfinite(matrix[:, j])].sum()) for j in (2, 8, 16)
        ]
        second_values = matrix[:, 1][np.isfinite(matrix[:, 1])]
        out[i, 23] = (
            float(second_values.std() * len(second_values) / (len(second_values) + 3))
            if len(second_values)
            else 0.0
        )
        out[i, 24] = shrink(matrix[:, 12], recent)
        out[i, 25] = shrink(matrix[max(0, n - 2) :, 2], recent[max(0, n - 2) :])
    return pd.DataFrame(out, columns=SUMMARY)


def _design(panel, data):
    def col(*names):
        return data[list(names)].to_numpy(float)

    def field_average(values):
        return (np.add.reduceat(values, panel.starts) / panel.sizes)[panel.races]

    p = np.log(np.maximum(panel.sizes[panel.races] * panel.p[:, 0], 1e-10)).clip(
        -2.5, 2.5
    )
    front_pressure = field_average(data.front_profile.to_numpy() > 0.075)
    time_cover = field_average(data.clock_support.to_numpy() > 0.3)
    path_cover = field_average(data.path_support.to_numpy() > 0.25)
    groups = {
        "money_line_margin": np.column_stack(
            (
                col("winner_edge", "second_edge", "third_edge"),
                data.third_edge - data.winner_edge,
                data.second_edge * p,
            )
        ),
        "near_miss_vs_defeat": np.column_stack(
            (
                col(
                    "tight_outside_top3",
                    "large_defeat",
                    "second_edge_deviation",
                    "fresh_third_edge",
                ),
                p * data.large_defeat,
            )
        ),
        "within_pack_margin": np.column_stack(
            (
                col("median_edge", "pack_strength", "third_edge"),
                data.pack_strength * data.median_edge,
                data.median_edge * p,
            )
        ),
        "checkpoint_path": np.column_stack(
            (
                col(
                    "late_position_change",
                    "middle_position_change",
                    "path_volatility",
                    "front_profile",
                ),
                data.path_volatility * p,
            )
        ),
        "sectional_balance": col(
            "early_fraction", "closing_surplus", "acceleration", "section_support"
        ),
        "front_group_retention": np.column_stack(
            (
                col(
                    "front_hold",
                    "front_difficulty",
                    "front_challenge",
                    "late_challenge",
                ),
                data.late_challenge * data.front_difficulty,
            )
        ),
        "projected_field_pressure": np.column_stack(
            (
                data.front_profile * front_pressure,
                data.late_challenge * front_pressure,
                data.late_position_change * front_pressure,
                data.third_edge * front_pressure,
            )
        ),
        "route_stability": np.column_stack(
            (
                col(
                    "distance_third_edge",
                    "same_course_third_edge",
                    "distance_path_change",
                    "second_edge_deviation",
                ),
                data.distance_third_edge - data.third_edge,
            )
        ),
    }
    groups["combined"] = np.column_stack(list(groups.values()))
    gates = {
        "all": np.ones(len(data), bool),
        "clock_covered": time_cover >= 0.5,
        "checkpoint_covered": path_cover >= 0.4,
        "pressured_fields": front_pressure >= 0.25,
    }
    return {
        name: ref.adjustment._scale(matrix, panel) for name, matrix in groups.items()
    }, gates


def _saved_features(panel, archive, dataset, original):
    pieces, sample = [], None
    for stamp, frame in panel.rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(dataset["morning_form"][stamp]["cutoff"])
        sources = src._recent_members(risk.ROOT, day - timedelta(days=LAG), cutoff)
        common.require(
            [src.morning.reference(member) for member in sources] == original[stamp],
            "OBSTACLE_SECTIONAL_SAVED_FORMAL_SOURCES",
        )
        records = []
        for member in sources:
            history = src._history_frame(src.sed_history(member))
            finished = history.loc[
                history.track_code.eq(3) & history.result_status.eq("finished")
            ]
            records.extend(_decode(member, clock.keys(finished)))
        added = pd.DataFrame(records, columns=[*BASIC, *RAW])
        raw = pd.concat([archive, added], ignore_index=True) if len(added) else archive
        common.require(
            not raw[KEYS].duplicated().any()
            and raw.race_date.le((day - timedelta(days=LAG)).isoformat()).all(),
            "OBSTACLE_SECTIONAL_INVALID_SAVED_HISTORY",
        )
        observed = _enrich(raw)
        pieces.append(_profile(observed, frame))
        if sample is None:
            sample = observed, frame
    return pd.concat(pieces, ignore_index=True), sample


def _fit(panels, rules, history):
    panel = ref._panel(
        pd.concat([p.rows for p, *_ in panels], ignore_index=True),
        np.concatenate([p.p for p, *_ in panels]),
    )
    features, _ = _design(panel, _profile(history, panel.rows))
    weights = np.concatenate([g for _, g, *_ in panels]) / panel.sizes[panel.races]
    return {
        (family, penalty): ref.adjustment._fit(
            panel, features[family], weights, penalty
        )
        for family, penalty in sorted({(r["family"], r["penalty"]) for r in rules})
    }


def _guard(sample):
    history, rows = sample
    row = rows.iloc[:1].copy()
    horse = row.horse_id.iloc[0]
    day = date.fromisoformat(row.race_date.iloc[0])
    subset = history.loc[history.horse_id.eq(horse)].copy()
    if subset.empty:
        subset = history.iloc[:1].assign(horse_id=horse)
    base = _profile(subset, row)
    fixture = subset.iloc[:1].assign(third=0.99, race_id="synthetic_checkpoint")
    close = fixture.assign(race_date=(day - timedelta(days=LAG - 1)).isoformat())
    safe = fixture.assign(race_date=(day - timedelta(days=LAG)).isoformat())
    pd.testing.assert_frame_equal(
        base,
        _profile(pd.concat([subset, close], ignore_index=True), row),
        check_exact=True,
    )
    common.require(
        not base.equals(_profile(pd.concat([subset, safe], ignore_index=True), row)),
        "OBSTACLE_SECTIONAL_SYNTHETIC_TIMING",
    )


def _older(result, recipes, history, prior, pins):
    anchor, _, signed, base, _, evidence, coeffs, archived_history, rows = prior
    common.require(
        anchor["release_sha"] == result["v4_release_sha"],
        "OBSTACLE_SECTIONAL_OLDER_RELEASE",
    )
    train = evaluation.rematches.older._older_training(
        rows, archived_history, coeffs[3], base, evidence, pins
    )
    fits = _fit(train, recipes, history)
    earlier, chronology = vintages._base_vintages(
        rows, archived_history, coeffs, base, evidence, signed, pins
    )
    groups = {str(y): panel for y, panel in earlier.items()}
    for tag, years in (
        ("older_pooled", vintages.EARLY),
        ("middle_pooled", vintages.MIDDLE),
    ):
        p = [earlier[year] for year in years]
        groups[tag] = (
            ref._panel(
                pd.concat([x.rows for x, _ in p], ignore_index=True),
                np.concatenate([x.p for x, _ in p]),
            ),
            np.concatenate([g for _, g in p]),
        )
    scores = {}
    for tag, (p, g) in groups.items():
        scores[tag] = {
            k: metric
            for k, _, _, metric in evaluation._evaluate(
                p, g, _design(p, _profile(history, p.rows)), fits, recipes
            )
        }
    return {
        "fit_years": list(vintages.TRAIN),
        "chronology": chronology,
        "results": scores,
        "passes": {
            common.digest(r): [
                tag
                for tag, by_recipe in scores.items()
                if max(by_recipe[common.digest(r)]["delta"].values()) < 0
            ]
            for r in recipes
        },
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    modules = (risk, evaluation, vintages, reference, src, clock)
    pins = {
        str(Path(p)): common.file_sha(Path(p))
        for p in (__file__, *(m.__file__ for m in modules))
    }
    anchor, scores, prepared, original = risk._periods(pins)
    prior = evaluation.rematches._signed_prior(pins)
    assert prior[0] == anchor
    archive, used = _validated_archive(prior[7], prior[4], prior[6][3], pins)
    print(
        "Verified SED hurdle finishers",
        len(archive),
        "race days",
        len(used),
        flush=True,
    )
    history = _enrich(archive)
    observed_histories = {
        name: int(history[name].notna().sum())
        for name in ("third", "early", "middle", "ahead", "close", "accelerate")
    }
    print("Observed historical columns", observed_histories, flush=True)
    rules = [
        dict(family=f, gate=g, penalty=p, share=s)
        for f, g, p, s in product(FAMILIES, GATES, PENALTIES, SHARES)
    ]
    reg = common.seal(
        {
            "active_v4_release_sha": anchor["release_sha"],
            "evaluation_sha": scores["evaluation_sha"],
            "source_sha": pins,
            "used_formal_sed": used,
            "fields": RAW,
            "fit_years": list(risk.FIT),
            "selection_year": 2023,
            "same_day_odds_used": False,
            "formal_sed_cutoff_lag_days": LAG,
            "rules": rules,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    matrices = {}
    for name, (panel, guard, _) in prepared.items():
        if name == "morning":
            features, synthetic = _saved_features(panel, archive, prior[4], original)
            _guard(synthetic)
            x, g = _design(panel, features)
            shock = ref._panel(
                panel.rows.assign(win_odds=1.01, place_low=101.0, place_high=120.0),
                panel.p.copy(),
            )
            other_x, other_g = _design(shock, features)
            for key in x:
                np.testing.assert_array_equal(x[key], other_x[key])
            for key in g:
                np.testing.assert_array_equal(g[key], other_g[key])
        else:
            x, g = _design(panel, _profile(history, panel.rows))
        matrices[name] = x, g
    features = {
        name: {
            "races": len(p.sizes),
            "by_gate": {
                k: int(g[p.starts].sum()) for k, g in matrices[name][1].items()
            },
        }
        for name, (p, _, _) in prepared.items()
    }
    fits = _fit([prepared[str(year)] for year in risk.FIT], rules, history)
    dev, guard, _ = prepared["2023"]
    incumbent = study._outcome(dev.rows, dev.p)
    board = {
        key: study._outcome(dev.rows, pred)
        for key, pred, _ in risk._predictions(dev, guard, matrices["2023"], fits, rules)
    }

    def priority(rule):
        key = common.digest(rule)
        relative = [board[key][m] / incumbent[m] - 1 for m in METRICS]
        return max(relative), sum(relative), key

    fixed = [
        min((r for r in rules if r["family"] == family), key=priority)
        for family in FAMILIES
    ]
    selection = common.seal(
        {
            "registration_sha": reg["registration_sha"],
            "best_2023": common.digest(min(fixed, key=priority)),
            "fixed": fixed,
            "development": board,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    results, predictions = {}, {}
    for name in (*map(str, risk.CHECK), "recent_pooled", "morning"):
        panel, guard, _ = prepared[name]
        scored = evaluation._evaluate(panel, guard, matrices[name], fits, fixed)
        results[name] = {key: score for key, _, _, score in scored}
        if name in ("recent_pooled", "morning"):
            predictions[name] = common.file_sha(
                store.write_parquet(
                    f"{name}-predictions.parquet", evaluation._export(panel, scored)
                )
            )
    approved = [
        key
        for key in results["morning"]
        if all(
            results[k][key]["races_adjusted"] > 0
            and max(results[k][key]["delta"].values()) < 0
            for k in (*map(str, risk.CHECK), "morning")
        )
    ]
    print("Simultaneous current and morning:", approved, flush=True)
    chosen = {common.digest(rule): rule for rule in fixed}
    report = {
        "v4_release_sha": anchor["release_sha"],
        "registration_sha": reg["registration_sha"],
        "selection_sha": selection["selection_sha"],
        "screened": len(rules),
        "fixed": len(fixed),
        "selected": chosen,
        "coverage": features,
        "observed_historical_columns": observed_histories,
        "same_day_odds_used": False,
        "saved_v4_baseline_bit_exact": True,
        "archive_v4_score_parity": True,
        "same_day_odds_mutation_invariant": True,
        "verified_d7_boundary": True,
        "all_three_all_periods": approved,
        "results": results,
        "prediction_files": predictions,
        "limitations": [
            "The morning cohort reuses six previously inspected race fields.",
            "Historical margins only cover valid official clock finishers. Missing checkpoint or section data are neutral.",
            "Archived time-series uses reconstructed vintage v4.",
        ],
        "fitted": {f"{f}/{p}": matrix.tolist() for (f, p), matrix in fits.items()},
    }
    main = common.seal(report, "report_sha")
    print(store.write_json("report.json", main), flush=True)
    if approved:
        check = _older(main, [chosen[k] for k in approved], history, prior, pins)
        check.update(
            {
                "v4_release_sha": anchor["release_sha"],
                "research_report_sha": main["report_sha"],
                "same_day_odds_used": False,
                "source_sha": pins,
            }
        )
        print(
            store.write_json("confirmation.json", common.seal(check, "report_sha")),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
