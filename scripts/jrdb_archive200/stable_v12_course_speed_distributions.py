"""Replay causal course-adjusted speed ranges against the current flat release."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores

p, common, audit = baseline.probe, baseline.common, baseline.audit
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
SURFACES = ("turf", "dirt")
RAW = ("track_code", "distance", "finish_order", "abnormal_code", "finish_time")
CARD = ("track_code", "distance", "venue_code")
LAG = publisher.ability.LAG
EARLIEST = "2014-01-01"
FIT_END = "2024-06-30"
FAMILIES = ("location", "distribution", "route_transfer", "combined")
SCOPES = ("all", "supported")
RULES = tuple(
    dict(family=f, scope=s, share=w)
    for f, s, w in product(FAMILIES, SCOPES, (0.15, 0.35, 0.60))
)


def _day(values):
    return pd.to_datetime(values).to_numpy(dtype="datetime64[D]").astype(int)


def _facts(raw):
    clean = raw.loc[raw.track_code.isin((1, 2))].copy()
    common.require(not clean.duplicated(KEYS).any(), "COURSE_SPEED_KEYS")
    clean["day"] = _day(clean.race_date)
    clean["venue"] = clean.race_id.str[4:6].astype(int)
    clean["band"] = (clean.distance // 300).astype(int)
    speed = 1000 * clean.finish_time / clean.distance
    usable = (
        clean.finish_order.ge(1)
        & ~clean.abnormal_code.isin((3, 4))
        & speed.between(49, 95)
    )
    clean["speed"] = speed.where(usable)
    clean["leader_speed"] = clean.speed.where(clean.finish_order.le(3))
    return clean


def _pars(facts):
    grouping = ["track_code", "venue", "distance", "band", "day"]
    race = facts.groupby([*grouping, "race_id"]).leader_speed.agg(
        ["median", "size", "count"]
    )
    race = (
        race.loc[race["count"] >= 3].reset_index().rename(columns={"median": "value"})
    )
    race["mass"] = np.exp2(race.day / 380)
    race["weighted"] = race.mass * race.value
    layers = {}
    for names in (
        ("track_code", "band"),
        ("track_code", "distance"),
        ("track_code", "venue", "distance"),
    ):
        keys = [*names, "day"]
        daily = race.groupby(keys)[["mass", "weighted"]].sum().reset_index()
        daily[["mass", "weighted"]] = daily.groupby(list(names))[
            ["mass", "weighted"]
        ].cumsum()
        layers[names] = daily.sort_values("day", kind="stable")
    return layers


def _rated(facts, tables):
    race_columns = ["race_id", "track_code", "venue", "distance", "band", "day"]
    races = facts[race_columns].drop_duplicates().copy()
    common.require(not races.race_id.duplicated().any(), "COURSE_SPEED_RACE_KEYS")
    races["cutoff"] = races.day - LAG
    races = races.sort_values("cutoff", kind="stable")
    prior = np.full(len(races), np.nan)
    for idx, (group, source) in enumerate(tables.items()):
        matches = pd.merge_asof(
            races[[*group, "cutoff"]],
            source,
            by=list(group),
            left_on="cutoff",
            right_on="day",
            direction="backward",
        )
        known = matches.mass.notna().to_numpy(bool)
        common.require(
            matches.loc[known, "day"].le(matches.loc[known, "cutoff"]).all(),
            "COURSE_SPEED_PAR_FUTURE",
        )
        weight = matches.mass.fillna(0).to_numpy(float) * np.exp2(
            -races.day.to_numpy(float) / 380
        )
        observed = matches.weighted.to_numpy(float) / matches.mass.to_numpy(float)
        if idx == 0:
            prior = np.where(weight >= 8, observed, np.nan)
        else:
            shrink = weight / (weight + (24 if idx == 1 else 16))
            prior = np.where(
                known,
                np.where(
                    np.isfinite(prior),
                    (1 - shrink) * prior + shrink * observed,
                    np.where(weight >= 8, observed, np.nan),
                ),
                prior,
            )
    raced = facts.merge(
        races[["race_id"]].assign(par=prior), on="race_id", validate="many_to_one"
    )
    raced["rating"] = np.clip((raced.par - raced.speed) / 3, -2.5, 2.5)
    raced["race_strength"] = raced.groupby("race_id").leader_speed.transform("median")
    raced["race_strength"] = np.clip((raced.par - raced.race_strength) / 3, -2.5, 2.5)
    return raced.loc[
        raced.rating.notna(),
        [
            "horse_id",
            "day",
            "track_code",
            "distance",
            "venue",
            "rating",
            "race_strength",
        ],
    ]


def _project(cards, ledger):
    means = np.zeros((len(cards), 10))
    available = ledger.loc[ledger.horse_id.isin(cards.horse_id)].sort_values(
        ["horse_id", "day"], kind="stable"
    )
    by_horse = available.groupby("horse_id", sort=False).indices
    all_days, all_track, all_dist, all_venue, all_ratings, all_quality = (
        available[col].to_numpy()
        for col in ("day", "track_code", "distance", "venue", "rating", "race_strength")
    )
    for i, (horse, day, track, dist, venue) in enumerate(
        zip(
            cards.horse_id,
            _day(cards.race_date),
            cards.track_code,
            cards.distance,
            cards.venue_code,
            strict=True,
        )
    ):
        raw = by_horse.get(horse)
        if raw is None:
            continue
        end = np.searchsorted(all_days[raw], day - LAG, side="right")
        indices = raw[max(0, end - 20) : end]
        indices = indices[
            (all_track[indices] == track) & (all_days[indices] >= day - 730)
        ]
        if not len(indices):
            continue
        age = day - all_days[indices]
        rating = all_ratings[indices]
        weight = np.exp2(-age / 150)
        route = np.exp(-np.abs(all_dist[indices] - dist) / 380)
        venue_match = all_venue[indices] == venue
        avg = np.dot(weight, rating) / (weight.sum() + 2)
        local = weight * route * np.where(venue_match, 1.0, 0.5)
        local_average = (np.dot(local, rating) + 1.5 * avg) / (local.sum() + 1.5)
        var = np.dot(weight, np.square(rating - avg)) / (weight.sum() + 3)
        means[i] = (
            len(indices),
            avg,
            local_average,
            rating[-1] * weight[-1],
            np.dot(weight, np.maximum(rating - avg, 0)) / (weight.sum() + 2),
            np.dot(weight, np.maximum(avg - rating, 0)) / (weight.sum() + 2),
            np.sqrt(var),
            local.sum() / (weight.sum() + 1.0),
            np.dot(weight, np.nan_to_num(all_quality[indices])) / (weight.sum() + 2),
            np.dot(weight, (rating >= 0.20)) / (weight.sum() + 2),
        )
    return means


def _design(panel, raw):
    def center(values):
        return (
            values
            - (np.add.reduceat(values, panel.starts, axis=0) / panel.sizes[:, None])[
                panel.races
            ]
        )

    count, avg, local, last, upper, lower, spread, route, quality, frequent = raw.T
    baseline_win = np.clip(panel.p[:, 0] * panel.sizes[panel.races], 0.0, 5.0)
    formulas = {
        "location": np.column_stack([avg, last, quality]),
        "distribution": np.column_stack(
            [
                avg,
                upper,
                lower,
                spread,
                frequent,
                upper * baseline_win,
                lower * baseline_win,
            ]
        ),
        "route_transfer": np.column_stack(
            [avg, local, local - avg, route * last, (1 - route) * spread]
        ),
        "combined": np.column_stack(
            [
                avg,
                last,
                quality,
                upper,
                lower,
                frequent,
                local,
                route * last,
                upper * baseline_win,
            ]
        ),
    }
    known = np.add.reduceat((count >= 2).astype(float), panel.starts) / panel.sizes
    return {key: center(v) for key, v in formulas.items()}, {
        "all": np.ones(len(panel.sizes), bool),
        "supported": known >= 0.60,
    }


def _inputs(pins):
    active, _, baseline_panels = baseline._baselines(pins)
    source = p.forecast.dirt.t.HISTORY
    archive_form = (
        baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"
    )
    archive = pd.read_parquet(
        archive_form, columns=[*KEYS, *RAW], filters=[("race_date", ">=", EARLIEST)]
    )
    facts = _facts(archive)
    del archive
    tables = _pars(facts)
    history = _rated(facts, tables)
    del facts
    cards = pd.read_parquet(source, columns=[*KEYS, *CARD])
    panels = {}
    for surface in SURFACES:
        bucket = panels.setdefault(surface, {})
        for year in ("2024", "2025", "2026"):
            panel = baseline_panels[surface][year]
            card = panel.rows[KEYS].merge(
                cards, on=KEYS, validate="one_to_one", how="left"
            )
            common.require(
                card.track_code.eq(p.SURFACES[surface]).all()
                and card.distance.notna().all(),
                "COURSE_SPEED_ARCHIVE_CARD",
            )
            pd.testing.assert_frame_equal(
                card[KEYS], panel.rows[KEYS], check_dtype=False
            )
            bucket[year] = (panel, *_design(panel, _project(card, history)), None)
        panel, card, extra, receipts = morning.load(surface, pins)
        items = []
        for stamp, group in card.groupby("race_date", sort=False):
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
            results = publisher._recent(day - timedelta(days=LAG), cutoff)
            common.require(
                [publisher.morning.reference(m) for m in results]
                == receipts[stamp]["formal_sed"],
                "COURSE_SPEED_FORMAL",
            )
            additions = [
                _rated(
                    _facts(publisher._result_fields(member)[0][[*KEYS, *RAW]]), tables
                )
                for member in results
            ]
            current = history.loc[history.horse_id.isin(group.horse_id)]
            items.append(
                _project(group, pd.concat([current, *additions], ignore_index=True))
            )
        raw = np.concatenate(items)
        features, scopes = _design(panel, raw)
        shocked = card.assign(win_odds=5.0, place_odds=77.0)
        copies = []
        for stamp, group in shocked.groupby("race_date", sort=False):
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
            members = publisher._recent(day - timedelta(days=LAG), cutoff)
            additions = [
                _rated(_facts(publisher._result_fields(m)[0][[*KEYS, *RAW]]), tables)
                for m in members
            ]
            copies.append(
                _project(
                    group,
                    pd.concat(
                        [
                            history.loc[history.horse_id.isin(group.horse_id)],
                            *additions,
                        ],
                        ignore_index=True,
                    ),
                )
            )
        np.testing.assert_array_equal(raw, np.concatenate(copies))
        bucket["morning"] = (panel, features, scopes, extra)
    return active, panels


def _project_model(period, coefs, rules):
    panel, x, scopes, _ = period
    alternatives = {
        family: panel._balanced(x[family] @ coef) for family, coef in coefs.items()
    }
    for key, rule in rules.items():
        scope = scopes[rule["scope"]]
        value = np.where(
            scope[panel.races, None],
            panel.p + rule["share"] * (alternatives[rule["family"]] - panel.p),
            panel.p,
        )
        panel.check(value)
        np.testing.assert_array_equal(
            value[~scope[panel.races]], panel.p[~scope[panel.races]]
        )
        yield key, scope, value


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(src)): common.file_sha(Path(src))
        for src in (__file__, baseline.__file__, scores.__file__, publisher.__file__)
    }
    active, all_panels = _inputs(pins)
    prior = p.ROOT / "stable-v12-v4-ordered-hypotheses-20261202-v1/summary.json"
    summary = audit._sealed(prior, "summary_sha", pins)
    common.require(
        summary["flat_release_sha"] == active["release_sha"], "COURSE_SPEED_PRODUCTION"
    )
    book = {common.digest(r): r for r in RULES}
    registration = common.seal(
        {
            "release_sha": active["release_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "fit_end": FIT_END,
            "selection": "2024 second half, best worst-relative-loss per family",
            "historic_min_days": LAG,
            "predicted_periods": ("2025", "2026", "morning"),
            "pars": "EW 380d top-three median seconds/km. Bands of 300m -> surface/distance -> surface/venue/distance. Pars strictly prior by D-7 to each underlying race.",
            "rules": book,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {}
    for surface, year in all_panels.items():
        original, design, scopes, _ = year["2024"]
        fit = original.days <= FIT_END
        cohort = scores._subset(original, fit)
        champion = {
            f: scores._fit(
                cohort, design[f][fit[original.races]], "runner_calibrated", 0.20
            )
            for f in FAMILIES
        }
        dev = ~fit
        selection = {
            key: scores._score(original, val, gate & dev)
            for key, gate, val in _project_model(year["2024"], champion, book)
            if (gate & dev).any()
        }
        locked = {
            min(
                (k for k in selection if book[k]["family"] == f),
                key=lambda k: (selection[k]["worst_relative"], k),
            )
            for f in FAMILIES
        }
        chosen = {k: book[k] for k in sorted(locked)}
        sel = common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection": selection,
                "frozen": chosen,
                "coefficients": {f: x.tolist() for f, x in champion.items()},
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", sel)
        observed, forecasts = {}, []
        for period in ("2025", "2026", "morning"):
            panel, _, _, extension = year[period]
            all_races = np.ones(len(panel.sizes), bool)
            cohorts = (
                {
                    "morning_all": all_races,
                    "morning_original": ~extension,
                    "morning_additional": extension,
                }
                if period == "morning"
                else {period: all_races}
            )
            for key, gate, vals in _project_model(year[period], champion, chosen):
                for stamp, mask in cohorts.items():
                    observed.setdefault(stamp, {})[key] = {
                        "whole": scores._score(panel, vals, mask, detail=True),
                        "scope": scores._score(panel, vals, mask & gate, detail=True),
                    }
                if period == "morning":
                    keep = panel.rows[KEYS].assign(
                        candidate=key, applied=gate[panel.races]
                    )
                    for prefix, matrix in (("v12", panel.p), ("candidate", vals)):
                        for n, col in enumerate(HEADS):
                            keep[f"{prefix}_{col}"] = matrix[:, n]
                    forecasts.append(keep)
        constrained = [
            key
            for key in chosen
            if all(
                entry[key]["scope"]["delta"]
                and max(entry[key]["scope"]["delta"].values()) < 0
                for entry in observed.values()
            )
        ]
        target = store.write_parquet(
            f"{surface}-morning-vectors.parquet",
            pd.concat(forecasts, ignore_index=True),
        )
        results[surface] = {
            "selection_sha": sel["selection_sha"],
            "n_rules": len(selection),
            "frozen": chosen,
            "morning_vectors_sha": common.file_sha(target),
            "all_three": constrained,
            "scores": observed,
        }
        print(
            surface,
            "rules",
            len(selection),
            "frozen",
            len(chosen),
            "passing",
            constrained,
            flush=True,
        )
    report = common.seal(
        {
            "v12_release_sha": active["release_sha"],
            "registration_sha": registration["registration_sha"],
            "results": results,
            "same_day_odds_used": False,
            "source_sha": pins,
            "limits": [
                "Course adjustment has no explicit class covariate and does not remove every field-strength difference.",
                "Historical archives are reconstructions and the saved six days have been used in prior experiments.",
            ],
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
