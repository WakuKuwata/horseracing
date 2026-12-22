"""Test declared hurdle weight and jockey changes above the installed v7 recipe."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v7_obstacle_research_baseline as base
from . import stable_v12_v4_joint_scores as scoring

common, ref, src, v1 = base.common, base.ref, base.src, base.v1
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
MORNING, TEACHER = "morning", "teacher_2024_2025"
DAYS = (150, 365)
PENALTIES = (0.025, 0.12)
OBJECTIVES = ("balanced", "runner_calibrated")
SHARES = (0.2, 0.5, 0.8)
WINDOW = 720
LAG = src.LAG_DAYS
CARD = ("jockey_id", "carried_weight", "age", "sex_code")
FAMILIES = (
    "current_field_burden",
    "personal_jump_burden",
    "flat_to_jump_load",
    "near_load_performance",
    "change_after_success",
    "new_jockey_and_own_route",
    "partnership_near_weight",
    "maturity_and_burden",
    "field_weight_and_experience",
    "joint_weight_partnership",
)


def _days(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _numbers(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(float, na_value=np.nan)


def _card_and_history(pins, baseline):
    dataset = base.risk.reference._read(
        ref.DATA / "manifest.json", "manifest_sha", pins
    )
    rawfile = v1._manifest_file(ref.DATA, dataset, "history.parquet")
    pins[str(rawfile)] = common.file_sha(rawfile)
    facts = pd.read_parquet(
        rawfile,
        columns=[
            *KEYS,
            "jockey_id",
            "distance",
            "track_code",
            "field_size",
            "result_status",
            "finish_order",
        ],
    )
    facts = facts.loc[facts.race_date.ge("2019-01-01")].copy()
    ancient = src.LONG / "manifest.json"
    archive = common.read(ancient)
    pins[str(ancient)] = common.file_sha(ancient)
    # Verify the same immutable long-dataset manifest used by the deployed
    # release's native hurdle training dataset.
    common.require(
        str(ancient) == dataset["original_long_manifest"]["path"]
        and pins[str(ancient)] == dataset["original_long_manifest"]["sha256"],
        "V7_WEIGHT_ARCHIVE_CARD_MANIFEST",
    )
    cards = []
    for year in range(2019, 2027):
        evidence = archive["years"][str(year)]["files"]["features"]
        current = src.LONG / evidence["path"]
        common.require(
            common.file_sha(current) == evidence["sha256"], "V7_WEIGHT_ARCHIVE_CARD"
        )
        pins[str(current)] = evidence["sha256"]
        cards.append(pd.read_parquet(current, columns=[*KEYS, *CARD]))
    cards = pd.concat(cards, ignore_index=True)
    common.require(not cards.duplicated(KEYS).any(), "V7_WEIGHT_ARCHIVE_CARD_KEYS")
    facts = facts.merge(
        cards[[*KEYS, "carried_weight"]], on=KEYS, how="left", validate="one_to_one"
    )

    source = base.deployed.v6.v5.risk.study.adoption
    old_manifest = dataset["original_morning_manifest"]
    path = Path(old_manifest["path"])
    common.require(
        common.file_sha(path) == old_manifest["sha256"], "V7_WEIGHT_MORNING_FILES"
    )
    pins[str(path)] = old_manifest["sha256"]
    manifest = source.publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    dates = sorted(baseline.loc[baseline.cohort.eq("morning"), "race_date"].unique())
    originals = source._morning_raw(manifest, dates)
    saved = []
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        common.require(
            datetime.fromisoformat(dataset["archive_ready_at"]) <= cutoff,
            "V7_WEIGHT_ARCHIVE_NOT_READY",
        )
        actual = source.publisher.morning.build_features(day, originals[stamp], cutoff)
        saved.append(
            actual.loc[
                actual.track_code.eq(3) & actual.entry_status.eq("started"),
                [*KEYS, *CARD],
            ]
        )
    return cards, pd.concat(saved, ignore_index=True), facts


class BurdenHistory:
    """Hold only previously declared weights and formally observed completed runs."""

    def __init__(self, rows):
        rows = rows.sort_values(["race_date", "race_id", "horse_number"], kind="stable")
        common.require(not rows.duplicated(KEYS).any(), "V7_WEIGHT_HISTORICAL_KEYS")
        self.by_horse = rows.groupby("horse_id", sort=False).indices
        self.date = _days(rows.race_date)
        self.jump = rows.track_code.eq(3).to_numpy(bool)
        self.weight = _numbers(rows.carried_weight)
        self.rider = rows.jockey_id.astype("string").fillna("").to_numpy(str)
        self.trip = _numbers(rows.distance)
        self.rank = _numbers(rows.finish_order)
        field = _numbers(rows.field_size)
        self.ok = rows.result_status.eq("finished").to_numpy(bool) & np.isfinite(
            self.rank
        )
        self.quality = np.where(
            self.ok, 1 - (self.rank - 1) / np.maximum(field - 1, 1), 0.0
        )

    def features(self, rows):
        """Return past observations and effective supports through D−7."""
        result = np.zeros((len(rows), len(DAYS), 24))
        weights = _numbers(rows.carried_weight)
        jockeys = rows.jockey_id.astype("string").fillna("").to_numpy(str)
        for i, (horse, day, weight, jockey, trip) in enumerate(
            zip(
                rows.horse_id,
                _days(rows.race_date),
                weights,
                jockeys,
                rows.distance,
                strict=True,
            )
        ):
            available = self.by_horse.get(str(horse))
            if available is None or not np.isfinite(weight):
                continue
            dates = self.date[available]
            lower = np.searchsorted(dates, day - WINDOW, side="left")
            upper = np.searchsorted(dates, day - LAG, side="right")
            active = available[lower:upper]
            if not len(active):
                continue
            common.require(
                np.all(self.date[active] <= day - LAG), "V7_WEIGHT_HISTORY_LOOKAHEAD"
            )
            j = active[self.jump[active]]
            f = active[~self.jump[active]]
            previous_known = j[self.rider[j] != ""]
            declared_change = float(
                bool(jockey)
                and len(previous_known) > 0
                and self.rider[previous_known[-1]] != jockey
            )
            last_two = j[-2:]
            previous_weight = j[np.isfinite(self.weight[j])]
            since_last = (
                float((weight - self.weight[previous_weight[-1]]) / 4)
                if len(previous_weight)
                else 0.0
            )
            since_last_win = since_last * float(
                bool(len(previous_weight)) and self.rank[previous_weight[-1]] <= 2
            )
            since_last_fade = since_last * float(
                bool(len(previous_weight)) and self.quality[previous_weight[-1]] < 0.35
            )
            for k, decay in enumerate(DAYS):

                def stats(idx):
                    recency = np.exp2((self.date[idx] - day) / decay)
                    delta = np.nan_to_num((weight - self.weight[idx]) / 4).clip(-2, 2)
                    verified = np.isfinite(self.weight[idx])
                    q = self.quality[idx] - 0.5
                    w = recency * verified
                    good = w * (self.rank[idx] <= 3)
                    close = np.exp(-2 * abs(delta))
                    unit = w.sum() + 1.75
                    return (
                        np.dot(w, delta) / unit,
                        np.dot(good, delta) / (good.sum() + 1.75),
                        np.dot(w * close, q) / (np.dot(w, close) + 1.75),
                        np.dot(w, q) / unit,
                        np.dot(w, delta * q) / unit,
                        np.dot(w, delta**2) / unit,
                        w.sum(),
                        w,
                        q,
                        close,
                    )

                a, b, c, d, e, g, n, w, q, close = stats(j)
                fa, fb, fc, fd, _, fg, fn, *_ = stats(f)
                same = (self.rider[j] == jockey) & bool(jockey)
                ride = w * same
                local = np.exp(-abs(self.trip[j] - trip) / 350)
                mount = np.dot(ride * close * local, q) / (
                    np.dot(ride, close * local) + 1.75
                )
                other = np.dot(w * ~same * close * local, q) / (
                    np.dot(w * ~same, close * local) + 1.75
                )
                match_rate = ride.sum() / (2.0 + w.sum())
                shape = np.dot(w * local, q) / (np.dot(w, local) + 1.75)
                continuity = float(
                    len(last_two) == 2
                    and bool(jockey)
                    and np.all(self.rider[last_two] == jockey)
                )
                result[i, k] = (
                    a,
                    b,
                    c,
                    d,
                    e,
                    g,
                    np.log1p(n),
                    fa,
                    fb,
                    fc,
                    fd,
                    fg,
                    np.log1p(fn),
                    since_last,
                    since_last_win,
                    since_last_fade,
                    declared_change,
                    declared_change * shape,
                    mount,
                    other,
                    match_rate,
                    continuity,
                    (mount - other) * np.sqrt(match_rate),
                    shape,
                )
        return result


def _center(panel, values):
    return (
        values
        - (np.add.reduceat(values, panel.starts, axis=0) / panel.sizes[:, None])[
            panel.races
        ]
    )


def _design(panel, raw):
    rows = panel.rows
    weight = _numbers(rows.carried_weight)
    age = _numbers(rows.age)
    observed = np.isfinite(weight)
    age_known = np.isfinite(age)
    weight = np.nan_to_num((weight - 60.0) / 3).clip(-3, 3)
    relative = _center(panel, weight[:, None])[:, 0] * observed
    age = np.nan_to_num(age - 6).clip(-4, 6) / 3
    young = ((age < -0.33) & age_known).astype(float)
    starts = np.log1p(_numbers(rows.jump_starts)).clip(0, 3) / 3
    distance = ((_numbers(rows.distance) - 3000) / 650).clip(-1.5, 1.5)
    no = (starts == 0).astype(float)
    sex = (
        rows.sex_code.astype("string")
        .fillna("?")
        .isin(("2", "f", "female", "牝"))
        .to_numpy(float)
    )
    n = panel.sizes[panel.races]
    weight_mean = np.repeat(
        np.add.reduceat(weight, panel.starts) / panel.sizes, panel.sizes
    )
    weight_spread = np.sqrt(np.add.reduceat(relative**2, panel.starts) / panel.sizes)[
        panel.races
    ]
    debut_share = np.repeat(
        np.add.reduceat(no, panel.starts) / panel.sizes, panel.sizes
    )
    open_class = np.nan_to_num(_numbers(rows.open_race))
    strength = np.log(np.maximum(n * panel.p[:, 0], 1e-8)).clip(-3, 3)
    current = np.column_stack(
        [
            relative,
            np.abs(relative),
            relative**2,
            weight * sex,
            relative * open_class,
            relative * distance,
        ]
    )

    def make(x):
        jump = np.column_stack(
            [x[:, 0:2], x[:, 5], x[:, 13], x[:, 0] * relative, x[:, 1] * x[:, 6]]
        )
        flat = np.column_stack(
            [
                x[:, 7:10] * no[:, None],
                (x[:, 7] - x[:, 0]) * starts,
                x[:, 8] * age,
                x[:, 11] * no,
            ]
        )
        near = np.column_stack(
            [
                x[:, 2] - x[:, 3],
                x[:, 4],
                x[:, 2] * strength,
                x[:, 9] - x[:, 10],
                x[:, 2] * x[:, 6],
            ]
        )
        change = np.column_stack(
            [x[:, 14:16], x[:, 16] * x[:, 13], x[:, 13] * distance, x[:, 15] * starts]
        )
        rider = np.column_stack(
            [
                x[:, 16:18],
                x[:, 16] * starts,
                x[:, 16] * open_class,
                x[:, 16] * x[:, 0],
                x[:, 21],
            ]
        )
        pair = np.column_stack(
            [x[:, 18:22], x[:, 22], x[:, 18] * relative, x[:, 20] * x[:, 23]]
        )
        maturity = np.column_stack(
            [
                age,
                young * relative,
                age * starts,
                young * x[:, 7],
                age * x[:, 0],
                age * relative * distance,
                young * x[:, 13],
            ]
        )
        regime = np.column_stack(
            [
                relative * weight_spread,
                relative * debut_share,
                relative * weight_mean,
                x[:, 0] * debut_share,
                x[:, 2] * weight_mean,
            ]
        )
        blocks = (current, jump, flat, near, change, rider, pair, maturity, regime)
        features = (*blocks, np.column_stack(blocks))
        return {
            name: 3 * _center(panel, data)
            for name, data in zip(FAMILIES, features, strict=True)
        }

    return dict(zip(DAYS, (make(raw[:, k]) for k in range(len(DAYS))), strict=True))


def _settings():
    combos = (
        {"family": f, "half_life": d, "objective": o, "penalty": p, "share": s}
        for f, d, o, p, s in product(FAMILIES, DAYS, OBJECTIVES, PENALTIES, SHARES)
    )
    return {common.digest(value)[:16]: value for value in combos}


def _subset(panel, mask):
    return ref._panel(panel.rows.loc[mask].reset_index(drop=True), panel.p[mask])


def _fit(panel, inputs):
    return {
        (f, d, objective, penalty): scoring._fit(panel, x, objective, penalty)
        for d, features in inputs.items()
        for f, x in features.items()
        for objective, penalty in product(OBJECTIVES, PENALTIES)
    }


def _forecasts(panel, design, rules, coefficients):
    cache = {}
    for key, rule in rules.items():
        family, d, objective, penalty = (
            rule[n] for n in ("family", "half_life", "objective", "penalty")
        )
        slot = (family, d, objective, penalty)
        if slot not in cache:
            cache[slot] = (
                panel._balanced(design[d][family] @ coefficients[slot]) - panel.p
            )
        values = np.where(
            panel.rows.guard.to_numpy(bool)[:, None],
            panel.p + rule["share"] * cache[slot],
            panel.p,
        )
        panel.check(values)
        yield key, values


def _score(panel, prediction, detailed=False):
    return scoring._score(
        panel, prediction, np.ones(len(panel.sizes), bool), detail=detailed
    )


def _panel(rows):
    return ref._panel(rows, rows[list(HEADS)].to_numpy(float))


def _improved(result):
    return all(x < 0 for x in result["delta"].values())


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): common.file_sha(Path(path))
        for path in (__file__, base.__file__, scoring.__file__)
    }
    evidence, baseline = base.load(pins)
    archive, saved, facts = _card_and_history(pins, baseline)
    history = BurdenHistory(facts)
    cards = {}
    for year, selected in baseline.groupby("cohort", sort=False):
        actual = selected.merge(
            saved if year == MORNING else archive,
            on=KEYS,
            how="left",
            validate="one_to_one",
        )
        common.require(
            len(actual) == len(selected)
            and actual.carried_weight.notna().all()
            and actual.jockey_id.notna().all()
            and actual.age.notna().all(),
            "V7_WEIGHT_ALIGNED_CARD",
        )
        cards[year] = _panel(actual)
    checks = []
    for y in ("2024", "2025"):
        panel = cards[y]
        stamp = panel.rows.race_date.iloc[len(panel.rows) // 2]
        target = panel.rows.loc[panel.rows.race_date.eq(stamp)].copy()
        cutoff = np.datetime_as_string(np.datetime64(stamp) - np.timedelta64(LAG, "D"))
        short = BurdenHistory(facts.loc[facts.race_date.le(cutoff)])
        np.testing.assert_array_equal(history.features(target), short.features(target))
        checks.append(
            {
                "day": stamp,
                "races": int(target.race_id.nunique()),
                "runners": len(target),
            }
        )
    rules = _settings()
    registration = common.seal(
        {
            "v7_release_sha": evidence["v7_release_sha"],
            "baseline_report_sha": evidence["report_sha"],
            "same_day_win_place_odds_prediction_input": False,
            "input_sha": pins,
            "rules": rules,
            "history": {
                "formal_results_lag_days_inclusive": LAG,
                "maximum_age_days": WINDOW,
                "excluded_late_extensions": "Use historical signed KYI carried weights through 2026-11-08. Approved saved original KYI supplies current declared weights and riders.",
            },
            "chronology": "2023 H1 warmup against v6; settings fixed with 2023 H2 v7 analogue; teacher holdout 2024–25 with signed and replayed v7 analogues; exact installed v7 saved morning.",
            "proposal": "Compare each horse's known carried-weight band and prior familiarity with declared jockey. Separate same horse and different burden, flat-to-jump, age, route, and surrounding field comparisons.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    raw = cards.pop("2023")
    split = raw.rows.race_date.le(base.MORNING_SPLITS).to_numpy()
    learn, select = _subset(raw, split), _subset(raw, ~split)
    common.require(
        learn.days.max() < select.days.min() < cards["2024"].days.min(),
        "V7_WEIGHT_CHRONOLOGY",
    )
    coefficients = _fit(learn, _design(learn, history.features(learn.rows)))
    development = {
        key: _score(select, pred)
        for key, pred in _forecasts(
            select, _design(select, history.features(select.rows)), rules, coefficients
        )
    }
    frozen = {
        family: min(
            (
                key
                for key, definition in rules.items()
                if definition["family"] == family
            ),
            key=lambda key: (development[key]["worst_relative"], key),
        )
        for family in FAMILIES
    }
    selection = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "frozen": frozen,
            "learn_races": len(learn.sizes),
            "selection_races": len(select.sizes),
            "coefficients": {
                ":".join(map(str, key)): value.tolist()
                for key, value in coefficients.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    cards[TEACHER] = _panel(
        pd.concat([cards["2024"].rows, cards["2025"].rows], ignore_index=True)
    )
    scores, predictions = {}, {}
    for year, panel in cards.items():
        design = _design(panel, history.features(panel.rows))
        predictions[year] = dict(_forecasts(panel, design, rules, coefficients))
        scores[year] = {k: _score(panel, pred) for k, pred in predictions[year].items()}
        print(year, len(panel.sizes), len(panel.rows), flush=True)
    am = cards[MORNING]
    altered = _panel(
        am.rows.assign(
            win_odds=1.01,
            place_odds=91.0,
            place_low=2.0,
            place_high=173.0,
            market_rank=1,
            odds10_win=4200.0,
            jra_win_odds=789.0,
        )
    )
    for key, revised in _forecasts(
        altered, _design(altered, history.features(altered.rows)), rules, coefficients
    ):
        np.testing.assert_array_equal(revised, predictions[MORNING][key])
    jointly = {
        k
        for k in rules
        if _improved(scores[TEACHER][k]) and _improved(scores[MORNING][k])
    }
    detailed = jointly | set(frozen.values())
    vectors = []
    for year, panel in cards.items():
        if year == TEACHER:
            continue
        result = panel.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year).copy()
        for key in sorted(detailed):
            result[[f"{key}_{head}" for head in HEADS]] = predictions[year][key]
        vectors.append(result)
    prediction_file = store.write_parquet(
        "predictions.parquet", pd.concat(vectors, ignore_index=True)
    )
    detail = {
        key: {
            year: _score(panel, predictions[year][key], detailed=True)
            for year, panel in cards.items()
        }
        for key in sorted(detailed)
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "v7_release_sha": evidence["v7_release_sha"],
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "evaluated_count": len(rules),
                "families": list(FAMILIES),
                "teacher_all_three": sum(
                    _improved(s) for s in scores[TEACHER].values()
                ),
                "morning_all_three": sum(
                    _improved(s) for s in scores[MORNING].values()
                ),
                "overlap_exploratory_including_frozen": sorted(jointly),
                "frozen_passes": sorted(jointly & set(frozen.values())),
                "frozen_settings": frozen,
                "cohorts": {
                    year: {"races": len(panel.sizes), "runners": len(panel.p)}
                    for year, panel in cards.items()
                },
                "baseline_history_scope": "Archive known at saved cutoff; no later target results or odds.",
                "saved_morning_odds_mutation_invariant": True,
                "physical_truncation_feature_parity": checks,
                "prediction_file_sha": common.file_sha(prediction_file),
                "detail": detail,
                "metrics_by_cohort": scores,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
