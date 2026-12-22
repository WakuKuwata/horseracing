"""Test run spacing conditioned on formally observed hurdle-race supply."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v7_obstacle_research_baseline as base
from . import stable_v7_obstacle_weight_partnership as evaluator

c, src, ref, v1 = base.common, base.src, base.ref, base.v1
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
LAG = src.LAG_DAYS
HORIZONS = (100, 240)
WINDOW = 720
CHRON = ("2024", "2025", "2026", "morning")
TEACHER = "teacher_2024_2025"
FAMILIES = (
    "calendar_age",
    "class_distance_supply",
    "familiar_course_supply",
    "calendar_response",
    "recent_campaign_and_supply",
    "destination_scarcity",
    "first_jump_supply",
    "flat_bridge_supply",
    "field_opportunity_contrast",
    "joint_calendar",
)
PENALTIES = (0.025, 0.12)
OBJECTIVES = ("balanced", "runner_calibrated")
SHARES = (0.20, 0.50, 0.80)


def _days(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _read(pins, baseline, proof):
    data = base.risk.reference._read(ref.DATA / "manifest.json", "manifest_sha", pins)
    history_file = v1._manifest_file(ref.DATA, data, "history.parquet")
    pins[str(history_file)] = c.file_sha(history_file)
    raw = pd.read_parquet(
        history_file,
        columns=src.HISTORY,
        filters=[("race_date", ">=", "2019-01-01")],
    )
    long_manifest = src.LONG / "manifest.json"
    long_meta = c.read(long_manifest)
    digest = c.file_sha(long_manifest)
    c.require(
        data["original_long_manifest"]
        == {"path": str(long_manifest), "sha256": digest},
        "V7_CALENDAR_CLASS_ORIGIN",
    )
    pins[str(long_manifest)] = digest
    class_rows = []
    for year in range(2019, 2027):
        item = long_meta["years"][str(year)]["files"]["features"]
        path = src.LONG / item["path"]
        c.require(c.file_sha(path) == item["sha256"], "V7_CALENDAR_CLASS_FILES")
        pins[str(path)] = item["sha256"]
        rows = pd.read_parquet(
            path,
            columns=["race_date", "race_id", "joken_code"],
            filters=[("track_code", "==", 3)],
        ).drop_duplicates()
        class_rows.append(rows)
    classification = pd.concat(class_rows, ignore_index=True).drop_duplicates()
    c.require(not classification.duplicated(KEYS[:2]).any(), "V7_CALENDAR_CLASS_KEYS")
    classification = classification.assign(
        hurdle_class=classification.joken_code.map({"A3": 0, "OP": 1})
    )[[*KEYS[:2], "hurdle_class"]]
    raw = raw.merge(classification, on=KEYS[:2], how="left", validate="many_to_one")
    current = {}
    for stamp in sorted(
        baseline.loc[baseline.cohort.eq("morning"), "race_date"].unique()
    ):
        day = date.fromisoformat(stamp)
        delivered = proof["morning_formal_sed"][stamp]
        cutoff = datetime.fromisoformat(data["morning_form"][stamp]["cutoff"])
        c.require(
            cutoff.utcoffset() is not None
            and datetime.fromisoformat(data["archive_ready_at"]) <= cutoff,
            "V7_CALENDAR_ARCHIVE_AVAILABILITY",
        )
        upper = day - timedelta(days=LAG)
        members = src._recent_members(base.deployed.ROOT, upper, cutoff)
        refs = [src.morning.reference(m) for m in members]
        c.require(
            refs == delivered
            and all(
                m.day <= upper and src.morning.available(m) <= cutoff for m in members
            ),
            "V7_CALENDAR_RECEIPT_AVAILABILITY",
        )
        older = raw.loc[raw.race_date.le(upper.isoformat())]
        additions = [
            src._history_frame(src.sed_history(m)).assign(hurdle_class=np.nan)
            for m in members
        ]
        current[stamp] = (
            pd.concat([older, *additions], ignore_index=True),
            {"input_as_of": cutoff.isoformat(), "formal_sed": refs},
        )
    return raw, current


class CalendarBook:
    """Observe past race supply without assigning hypothetical start eligibility."""

    def __init__(self, frame):
        rows = frame.sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        ).reset_index(drop=True)
        c.require(not rows.duplicated(KEYS).any(), "V7_CALENDAR_HISTORY_KEYS")
        self.date = _days(rows.race_date)
        self.course = rows.venue_code.to_numpy(int)
        self.distance = rows.distance.to_numpy(float)
        self.jump = rows.track_code.eq(3).to_numpy(bool)
        rank = rows.finish_order.to_numpy(float, na_value=np.nan)
        size = rows.field_size.to_numpy(float)
        self.completed = rows.result_status.eq("finished").to_numpy(bool) & np.isfinite(
            rank
        )
        self.quality = np.where(
            self.completed, 1 - (rank - 1) / np.maximum(size - 1, 1) - 0.5, 0.0
        ).clip(-0.5, 0.5)
        self.horses = rows.groupby("horse_id", sort=False).indices
        races = rows.loc[
            self.jump,
            ["race_date", "race_id", "venue_code", "distance", "hurdle_class"],
        ].drop_duplicates()
        c.require(not races.duplicated(KEYS[:2]).any(), "V7_CALENDAR_COMPLETE_RACES")
        self.program = np.column_stack(
            (
                _days(races.race_date),
                races.venue_code.to_numpy(float),
                races.distance.to_numpy(float),
                races.hurdle_class.to_numpy(dtype=float, na_value=np.nan),
            )
        )
        self.program_date = self.program[:, 0]

    def _races(self, begin, end):
        left = self.program_date.searchsorted(begin, side="right")
        right = self.program_date.searchsorted(end, side="right")
        return self.program[left:right]

    def _query(self, horse, day, venue, distance, category, decay):
        cutoff = day - LAG
        starts = self.horses.get(str(horse), np.empty(0, int))
        recent = starts[
            (self.date[starts] >= day - WINDOW) & (self.date[starts] <= cutoff)
        ]
        racing = recent[self.jump[recent]]
        other = recent[~self.jump[recent]]
        first = len(racing) == 0
        origin = (
            self.date[racing[-1]]
            if not first
            else (self.date[other[-1]] if len(other) else day - 90)
        )
        gap = max(day - origin, LAG)
        spans = self._races(origin, cutoff)
        prior = self._races(day - 140, cutoff)
        c.require((spans[:, 0] <= cutoff).all(), "V7_CALENDAR_LAG_HARD_BOUND")
        relevant = np.exp(-abs(spans[:, 2] - distance) / 400)
        matching = (spans[:, 3] == category) & np.isfinite(category)
        at_venue = spans[:, 1] == venue
        matched = relevant * matching
        opportunity = np.log1p(len(spans)) / 4
        own_venues = self.course[racing[-6:]]
        repeated = np.isin(spans[:, 1], own_venues)
        exact_density = np.log1p((matched * at_venue).sum()) / 3
        option = np.log1p((relevant * repeated).sum()) / 4
        general = np.log1p(matched.sum()) / 4
        other_option = np.log1p((relevant * ~at_venue).sum()) / 4
        normalized = np.clip(
            np.log1p(len(spans))
            - np.log1p(len(prior) * max(gap - LAG, 0) / max(140 - LAG, 1)),
            -1.5,
            1.5,
        )
        route_fraction = (matched * at_venue).sum() / (1.5 + matched.sum())
        current_close = (
            np.exp(-abs(prior[:, 2] - distance) / 400)
            * (prior[:, 1] == venue)
            * (prior[:, 3] == category)
        )
        scarcity = 1 / (1 + current_close.sum())
        gaps = []
        if len(racing) > 1:
            prior_starts = racing[-7:]
            for previous, target in zip(
                prior_starts[:-1], prior_starts[1:], strict=True
            ):
                length = len(self._races(self.date[previous], self.date[target] - LAG))
                response = self.quality[target] if self.completed[target] else 0
                weight = np.exp2((self.date[target] - day) / decay)
                gaps.append((length, response, weight))
        recent_quality = np.dot(
            np.exp2((self.date[racing] - day) / decay), self.quality[racing]
        ) / (np.exp2((self.date[racing] - day) / decay).sum() + 2)
        active = len(other[self.date[other] > origin])
        last_activity = (
            0 if not len(recent) else np.exp2((self.date[recent[-1]] - day) / 45)
        )
        none_quality = 0.0
        relative_observation = 0.0
        if gaps:
            length, quality, weights = np.asarray(gaps).T
            contrast = np.clip((np.log1p(len(spans)) - np.log1p(length)), -2.0, 2.0)
            relative_observation = np.dot(weights, contrast) / (weights.sum() + 2.0) / 2
            local = weights * np.exp(-abs(contrast))
            none_quality = np.dot(local, quality) / (local.sum() + 2.0)
        return (
            opportunity,
            normalized,
            np.log1p(gap) / 6,
            general,
            exact_density,
            option,
            other_option,
            relative_observation,
            none_quality,
            recent_quality,
            route_fraction,
            scarcity,
            float(first),
            np.log1p(active) / 2,
            last_activity,
            np.log1p(len(racing)) / 4,
            len(spans),
        )

    def features(self, targets):
        result = np.empty((len(targets), len(HORIZONS), 17))
        for i, (horse, day, venue, distance, category) in enumerate(
            zip(
                targets.horse_id,
                _days(targets.race_date),
                targets.venue,
                targets.distance,
                targets.open_race,
                strict=True,
            )
        ):
            for j, decay in enumerate(HORIZONS):
                result[i, j] = self._query(horse, day, venue, distance, category, decay)
        return result


def _design(panel, inputs):
    def center(matrix):
        return (
            matrix
            - (np.add.reduceat(matrix, panel.starts, axis=0) / panel.sizes[:, None])[
                panel.races
            ]
        )

    output = {}
    for age, x in zip(HORIZONS, inputs.transpose(1, 0, 2), strict=True):
        (
            opp,
            norm,
            gap,
            matching,
            here,
            prior,
            away,
            response,
            quality,
            form,
            route,
            scarce,
            debut,
            flat,
            active,
            experience,
            _,
        ) = x.T
        close = matching * (1 - debut)
        forms = (
            np.column_stack((opp, norm, opp - gap)),
            np.column_stack((close, here, here * form, matching - gap)),
            np.column_stack((prior, away, prior - away, prior * form)),
            np.column_stack((response, quality, response * form)),
            np.column_stack((form * opp, experience * norm, form * norm)),
            np.column_stack((route, scarce * matching, scarce * opp, scarce * form)),
            np.column_stack((debut * opp, debut * matching, debut * active)),
            np.column_stack((flat * opp, flat * norm, active * matching, flat * form)),
            np.column_stack(
                (
                    opp * center(x[:, [15]])[:, 0],
                    matching * center(x[:, [9]])[:, 0],
                    norm * center(x[:, [12]])[:, 0],
                )
            ),
        )
        output[age] = {
            key: center(values)
            for key, values in zip(
                FAMILIES, (*forms, np.column_stack(forms)), strict=True
            )
        }
    return output


def _fit(panel, data):
    return {
        (name, age, objective, penalty): evaluator.scoring._fit(
            panel, values, objective, penalty
        )
        for age, families in data.items()
        for name, values in families.items()
        for objective, penalty in product(OBJECTIVES, PENALTIES)
    }


def _predict(panel, data, parameters, rules):
    cache = {}
    guard = panel.rows.guard.to_numpy(bool)
    for k, rule in rules.items():
        name, age, objective, penalty = (
            rule[n] for n in ("family", "half_life", "objective", "penalty")
        )
        key = name, age, objective, penalty
        if key not in cache:
            cache[key] = panel._balanced(data[age][name] @ parameters[key]) - panel.p
        values = np.where(guard[:, None], panel.p + rule["share"] * cache[key], panel.p)
        panel.check(values)
        yield k, values


def _catalog():
    return {
        c.digest(r)[:16]: r
        for f, h, o, pen, s in product(
            FAMILIES, HORIZONS, OBJECTIVES, PENALTIES, SHARES
        )
        for r in (dict(family=f, half_life=h, objective=o, penalty=pen, share=s),)
    }


def _slice(panel, facts, mask):
    rows = mask[panel.races]
    return evaluator._subset(panel, rows), facts[rows]


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(k)): c.file_sha(Path(k))
        for k in (__file__, base.__file__, evaluator.scoring.__file__)
    }
    proof, rows = base.load(pins)
    path = base.serving.obstacle_collateral_activation_path(base.deployed.ROOT)
    activation = base.risk.reference._read(path, "active_sha", pins)
    c.require(
        activation["release_sha"] == proof["v7_release_sha"]
        and base.serving.obstacle_release_for(
            base.deployed.ROOT,
            date.fromisoformat(activation["effective_date"]),
            now=datetime.now(UTC),
        )
        == activation,
        "V7_CALENDAR_ACTIVE_BASE",
    )
    legacy, asof = _read(pins, rows, proof)
    historical = CalendarBook(legacy)
    grid = _catalog()
    registration = c.seal(
        {
            "release_sha": proof["v7_release_sha"],
            "input_sha": pins,
            "rules": grid,
            "score_policy": "Official win NLL, top-two Brier and actual paid-place Brier; all three must improve on pooled teacher 2024–25 and exact morning.",
            "selection": "Fit on 2023 H1, freeze one setting per family on 2023 H2.",
            "history": "Count actually run hurdle races until apportionment D−7. Counts are descriptive, not eligibility estimates. Same-class route counts use linked archive cards with valid declared condition. Formal extensions before saved cutoff add track/course/distance; their class remains unknown.",
            "morning_proof": {k: v[1] for k, v in asof.items()},
            "same_day_odds_input": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    panels = {n: evaluator._panel(x) for n, x in rows.groupby("cohort", sort=False)}
    feature = {}
    for year, panel in panels.items():
        if year != "morning":
            feature[year] = historical.features(panel.rows)
        else:
            feature[year] = np.concatenate(
                [
                    CalendarBook(asof[d][0]).features(
                        panel.rows.loc[panel.rows.race_date.eq(d)]
                    )
                    for d in sorted(set(panel.days))
                ]
            )
    audit = {}
    for year in ("2024", "2025"):
        panel = panels[year]
        sample = panel.days[len(panel.days) // 2]
        use = panel.days == sample
        cutoff = (date.fromisoformat(sample) - timedelta(days=LAG)).isoformat()
        independently = CalendarBook(legacy.loc[legacy.race_date.le(cutoff)])
        ordinary = feature[year][use[panel.races]]
        np.testing.assert_array_equal(
            ordinary, independently.features(panel.rows.loc[use[panel.races]])
        )
        audit[year] = {"day": sample, "races": int(use.sum()), "runners": len(ordinary)}
    fit, x = _slice(
        panels["2023"], feature["2023"], panels["2023"].days <= base.MORNING_SPLITS
    )
    tune, x2 = _slice(
        panels["2023"], feature["2023"], panels["2023"].days > base.MORNING_SPLITS
    )
    c.require(
        fit.days.max() < tune.days.min() < panels["2024"].days.min(),
        "V7_CALENDAR_CHRONOLOGY",
    )
    models = _fit(fit, _design(fit, x))
    scored = {
        k: evaluator._score(tune, values)
        for k, values in _predict(tune, _design(tune, x2), models, grid)
    }
    frozen = {
        family: min(
            (k for k, r in grid.items() if r["family"] == family),
            key=lambda k: (scored[k]["worst_relative"], k),
        )
        for family in FAMILIES
    }
    locked = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "frozen": frozen,
            "fit_races": len(fit.sizes),
            "tune_races": len(tune.sizes),
            "coefficients": {
                ":".join(map(str, k)): v.tolist() for k, v in models.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", locked)
    test = {y: panels[y] for y in CHRON}
    test[TEACHER] = evaluator._panel(
        pd.concat([test["2024"].rows, test["2025"].rows], ignore_index=True)
    )
    feature[TEACHER] = np.concatenate([feature["2024"], feature["2025"]])
    vectors, metrics = {}, {}
    for year, panel in test.items():
        predictions = dict(_predict(panel, _design(panel, feature[year]), models, grid))
        vectors[year] = predictions
        metrics[year] = {k: evaluator._score(panel, v) for k, v in predictions.items()}
        print(year, len(panel.days), len(panel.rows), flush=True)
    saved = test["morning"]
    shifted = evaluator._panel(
        saved.rows.assign(
            win_odds=900.0,
            place_odds=800.0,
            place_low=111.0,
            place_high=600.0,
            odds10_win=100.0,
            odds10_place=600.0,
            market_rank=1,
        )
    )
    other = np.concatenate(
        [
            CalendarBook(asof[d][0]).features(
                shifted.rows.loc[shifted.rows.race_date.eq(d)]
            )
            for d in sorted(set(shifted.days))
        ]
    )
    np.testing.assert_array_equal(other, feature["morning"])
    for k, v in _predict(shifted, _design(shifted, other), models, grid):
        np.testing.assert_array_equal(v, vectors["morning"][k])
    teacher = {k for k, s in metrics[TEACHER].items() if evaluator._improved(s)}
    am = {k for k, s in metrics["morning"].items() if evaluator._improved(s)}
    both = teacher & am
    fixed = sorted(both & set(frozen.values()))
    retain = sorted(both | set(frozen.values()))
    pieces = []
    for year in CHRON:
        panel = test[year]
        frame = panel.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        for k in retain:
            frame[[f"{k}_{h}" for h in HEADS]] = vectors[year][k]
        pieces.append(frame)
    written = store.write_parquet(
        "predictions.parquet", pd.concat(pieces, ignore_index=True)
    )
    detail = {
        k: {
            year: evaluator._score(panel, vectors[year][k], detailed=True)
            for year, panel in test.items()
        }
        for k in retain
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "v7_release_sha": proof["v7_release_sha"],
                "settings": len(grid),
                "selection_sha": locked["selection_sha"],
                "registration_sha": registration["registration_sha"],
                "predictions_sha": c.file_sha(written),
                "teacher_passes": len(teacher),
                "morning_passes": len(am),
                "frozen_passes": fixed,
                "all_both": sorted(both),
                "details": detail,
                "frozen": frozen,
                "saved_morning_odds_mutation_invariant": True,
                "saved_morning_exact_v7": True,
                "production_changed": False,
                "historical_cutoff_parity": audit,
                "cohorts": {
                    year: {"races": len(panel.days), "runners": len(panel.rows)}
                    for year, panel in test.items()
                },
                "historical_limitation": "Archived outcomes are lagged by date; saved mornings use the signed original acquisition cutoff.",
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
