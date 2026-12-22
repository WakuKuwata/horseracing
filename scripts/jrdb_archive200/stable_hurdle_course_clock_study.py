"""Refit hurdle rankings with as-of course pars and historical pace conversion."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_base_improvements as base_study

window, base, finalist, training = (
    base_study.previous,
    base_study.base,
    base_study.finalist,
    base_study.training,
)
baseline, common = base_study.baseline, base_study.common
KEYS, LABELS, HEADS, CONTROL = (
    base_study.KEYS,
    base_study.LABELS,
    base_study.HEADS,
    base_study.REFERENCE,
)
clock_module = finalist.clock_release
native = finalist.native
LAG = native.LAG_DAYS
OUT = baseline.ref.ROOT / "stable-hurdle-course-clock-study-20261203-v1"
BLOCKS = {
    "course_par": (
        "clock_par_level",
        "clock_par_local",
        "clock_par_best",
        "clock_par_support",
    ),
    "field_strength": (
        "clock_field_strength",
        "clock_field_quality",
        "clock_field_dispersion",
    ),
    "conversion": (
        "clock_forward_conversion",
        "clock_pace_conversion",
        "clock_early_residual",
        "clock_late_residual",
    ),
    "downside": (
        "clock_downside",
        "clock_floor",
        "clock_variation",
        "clock_latest_change",
    ),
}
ARMS = {
    "par": ("course_par",),
    "field_strength": ("field_strength",),
    "conversion": ("conversion",),
    "downside": ("downside",),
    "par_and_conversion": ("course_par", "conversion"),
    "par_and_downside": ("course_par", "downside"),
    "all_clock": tuple(BLOCKS),
}


def _days(stamps):
    return np.asarray(stamps, dtype="datetime64[D]").astype(np.int64)


def _course_par(races):
    """Estimate winner time/km with only earlier, similarly routed available races."""
    elapsed = _days(races.race_date)
    distance = races.distance.to_numpy(float)
    venue = races.venue.to_numpy(int)
    winner = races.rate.to_numpy(float)
    observed = np.isfinite(winner)
    filled = np.where(observed, winner, 0.0)
    estimated, support = np.full(len(races), np.nan), np.zeros(len(races))
    for start in range(0, len(races), 192):
        take = slice(start, start + 192)
        age = elapsed[take, None] - elapsed[None, :]
        gap = abs(distance[take, None] - distance[None, :])
        use = (age >= LAG) & (age <= 1460) & (gap <= 650) & observed
        global_weight = np.where(
            use, np.exp2(-age.clip(0, 1460) / 650 - gap / 210), 0.0
        )
        global_support = global_weight.sum(axis=1)
        fallback = np.divide(
            global_weight @ filled,
            global_support,
            out=np.full(len(global_support), np.nan),
            where=global_support > 0,
        )
        local = global_weight * (venue[take, None] == venue[None, :])
        local_support = local.sum(axis=1)
        estimated[take] = (local @ filled + 4 * fallback) / (4 + local_support)
        support[take] = np.log1p(local_support)
    return estimated, support


def _race_values(clocks):
    c = clocks.sort_values(["race_date", "race_id", "horse_id"], kind="stable").copy()
    common.require(
        not c.duplicated(["race_date", "race_id", "horse_id"]).any(),
        "HURDLE_COURSE_CLOCK_DUPLICATE",
    )
    seconds = c.seconds.where(c.seconds.between(140, 430))
    rate = seconds * 1000 / c.distance.where(c.distance.between(2400, 5000))
    rate = rate.where(rate.between(35, 120))
    c["rate"] = rate
    races = (
        c.groupby(["race_date", "race_id"], sort=False)
        .agg(
            venue=("venue", "first"),
            distance=("distance", "first"),
            field_median=("rate", "median"),
            field_width=("rate", "std"),
        )
        .reset_index()
    )
    # Dead heats contribute a single official clock to the course par.
    winner = (
        c.loc[c["rank"].eq(1), ["race_date", "race_id", "rate"]]
        .groupby(["race_date", "race_id"], sort=False, as_index=False)
        .rate.min()
    )
    races = races.merge(
        winner, how="left", on=["race_date", "race_id"], validate="one_to_one"
    )
    races["par"], races["par_support"] = _course_par(races)
    races = races.rename(columns={"rate": "winner_rate"})
    c = c.merge(
        races.drop(columns=["venue", "distance"]),
        on=["race_date", "race_id"],
        validate="many_to_one",
    )
    c["horse_par"] = ((c.par - c.rate) / 4).clip(-2, 2)
    c["race_strength"] = ((c.par - c.field_median) / 4).clip(-2, 2)
    c["race_dispersion"] = (c.field_width / 5).clip(0, 2)
    c["pace_conversion"] = (c.passing_gain * (1 + c.race_strength.fillna(0))).clip(
        -2, 2
    )
    c["forward_conversion"] = c.horse_par - (c.early - 0.5)
    return c


def _columns(blocks):
    return [name for block in blocks for name in BLOCKS[block]]


class ClockBook:
    def __init__(self, history):
        c = _race_values(history)
        self.rows = c
        self.groups = c.groupby("horse_id", sort=False).indices
        self.days = _days(c.race_date)
        self.venue = c.venue.to_numpy(int)
        self.distance = c.distance.to_numpy(float)
        self.signals = c[
            [
                "horse_par",
                "race_strength",
                "race_dispersion",
                "forward_conversion",
                "pace_conversion",
                "early",
                "late",
                "par_support",
            ]
        ].to_numpy(float)

    def project(self, rows):
        matrix = np.zeros((len(rows), len(_columns(BLOCKS))))
        for i, (horse, day, venue, distance) in enumerate(
            zip(
                rows.horse_id,
                _days(rows.race_date),
                rows.venue,
                rows.distance,
                strict=True,
            )
        ):
            group = self.groups.get(horse)
            if group is None:
                continue
            limit = np.searchsorted(self.days[group], day - LAG, side="right")
            subset = group[max(0, limit - 8) : limit]
            age = day - self.days[subset]
            subset, age = subset[age <= 890], age[age <= 890]
            if not len(age):
                continue
            par, strength, spread, convert, pace, early, late, support = self.signals[
                subset
            ].T
            short = np.exp2(-age / 260)
            route = short * np.exp2(-abs(self.distance[subset] - distance) / 420)
            route *= np.where(self.venue[subset] == venue, 1, 0.40)

            def estimate(v, weight=short):
                valid = np.isfinite(v)
                w = weight[valid]
                return (w @ v[valid]) / (0.8 + w.sum())

            par_level = estimate(par)
            exposed = np.isfinite(par)
            p = par[exposed]
            best = 0.0 if not len(p) else p.max() * min(1, short[exposed].sum())
            down = np.where(exposed, np.maximum(-par, 0), np.nan)
            last = (p[-1] - par_level) if len(p) else 0.0
            past_median = float(np.quantile(p, 0.2)) if len(p) >= 2 else 0.0
            matrix[i] = (
                par_level,
                estimate(par, route),
                best,
                np.log1p((route * exposed * support).sum()),
                estimate(strength),
                estimate(par * strength),
                estimate(spread),
                estimate(convert, route),
                estimate(pace, route),
                estimate(early - 0.5),
                estimate(late - 0.5),
                estimate(down, route),
                past_median,
                np.sqrt(estimate((par - par_level) ** 2)),
                last,
            )
        common.require(np.isfinite(matrix).all(), "HURDLE_COURSE_CLOCK_OUTPUT")
        return rows.assign(**dict(zip(_columns(BLOCKS), matrix.T, strict=True)))


def _source(pins):
    read = baseline.risk.reference._read
    setup = read(window.OUT / "registration.json", "registration_sha", pins)
    report = read(window.OUT / "report.json", "report_sha", pins)
    control = baseline.risk.reference._parquet(
        window.OUT / "predictions.parquet", report["predictions_sha"], pins
    )
    archive, morning, _, recipe, release, receipts = base._load_data(pins)
    common.require(
        setup["registration_sha"] == report["registration_sha"]
        and setup["control"] == release["v7_release_sha"]
        and setup["recipe"] == recipe
        and receipts == report["morning_receipts"],
        "HURDLE_COURSE_CLOCK_BASE",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    root = baseline.deployed.ROOT
    clock_path = baseline.serving.obstacle_clock_release_path(root)
    signed = read(clock_path, "release_sha", pins)
    _, _, clocks = clock_module.verify_release(root, signed)
    path = training._manifest_file(clock_path.parent, signed, "clock-history.parquet")
    pins[str(path)] = common.file_sha(path)
    archive = ClockBook(clocks).project(archive)
    reconstructed = []
    for stamp, rows in morning.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(receipts[stamp]["forecast_cutoff"])
        members = native._recent_members(root, day - timedelta(days=LAG), cutoff)
        common.require(
            [native.morning.reference(member) for member in members]
            == receipts[stamp]["formal_sed"],
            "HURDLE_COURSE_CLOCK_MORNING_RECEIPTS",
        )
        extra = []
        for member in members:
            official = native._history_frame(native.sed_history(member))
            finish = official.loc[
                official.track_code.eq(3) & official.result_status.eq("finished")
            ]
            extra.extend(
                clock_module.clock.decode_finishers(
                    member, clock_module.clock.keys(finish)
                )
            )
        history = (
            pd.concat([clocks, clock_module.clock.enrich(extra)], ignore_index=True)
            if extra
            else clocks
        )
        reconstructed.append(ClockBook(history).project(rows))
    return (
        archive,
        pd.concat(reconstructed, ignore_index=True),
        setup,
        recipe,
        receipts,
        control,
        report,
    )


def _forecast(cohort, rows, known, models):
    baseline._align(rows, known, [*KEYS, *LABELS])
    fields = known[
        [
            *KEYS,
            *LABELS,
            "cohort",
            *(
                f"{name}_{head}"
                for name in (CONTROL, "production_v7")
                for head in HEADS
            ),
        ]
    ].reset_index(drop=True)
    anchor = np.asarray(
        [window._anchor(date.fromisoformat(day), 6) for day in rows.race_date]
    )
    columns = {}
    for arm in ARMS:
        output = np.empty((len(rows), len(HEADS)))
        for a in np.unique(anchor):
            take = anchor == a
            target = rows.loc[take]
            model, spec = models[a, arm]
            fit = training._probabilities(model, target, spec)
            output[take] = fit
            if cohort == "morning":
                altered = target.assign(**baseline.deployed.PRICE_MUTATION)
                np.testing.assert_array_equal(
                    fit, training._probabilities(model, altered, spec)
                )
        columns.update({f"{arm}_{h}": v for h, v in zip(HEADS, output.T, strict=True)})
    return fields.assign(**columns)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): common.file_sha(Path(f))
        for f in (
            __file__,
            window.__file__,
            base.__file__,
            finalist.__file__,
            clock_module.__file__,
            clock_module.clock.__file__,
            native.__file__,
            training.__file__,
        )
    }
    archive, morning, previous, recipe, receipts, control, report = _source(pins)
    features = {
        name: [*previous["fixed_features"], *_columns(blocks)]
        for name, blocks in ARMS.items()
    }
    setup = common.seal(
        {
            "inputs": pins,
            "baseline_report_sha": report["report_sha"],
            "control": CONTROL,
            "arms": ARMS,
            "features": features,
            "former_baseline": previous["control"],
            "recipe": recipe,
            "history_lag_days": LAG,
            "model_outcomes_lag_days": 8,
            "same_day_jra_odds_in_input": False,
            "morning_receipts": receipts,
            "selection": "all three point improvements versus incumbent in 2024–25 pooled",
        },
        "registration_sha",
    )
    store.write_json("registration.json", setup)
    models, fits = {}, {}
    for anchor in window.ANCHORS:
        fold = window._fold(archive, anchor, None)
        common.require(
            fold == previous["scheduled_folds"][f"expanding_2007/{anchor}"],
            "HURDLE_COURSE_CLOCK_FOLD",
        )
        fits[str(anchor)] = {}
        for arm, columns in features.items():
            model, spec, detail = finalist._fit(
                archive, fold, recipe, columns, arm, store
            )
            models[anchor, arm] = model, spec
            fits[str(anchor)][arm] = detail
        print(anchor, len(ARMS), flush=True)
    history = {
        str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
        for year in base.YEARS
    }
    history["morning"] = morning
    tape = pd.concat(
        [
            _forecast(period, rows, control.loc[control.cohort.eq(period)], models)
            for period, rows in history.items()
        ],
        ignore_index=True,
    )
    path = store.write_parquet("predictions.parquet", tape)

    def score(periods):
        rows = tape.loc[tape.cohort.isin(periods)]
        probabilities = {
            name: rows[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
            for name in ("production_v7", CONTROL, *ARMS)
        }
        return window._score(rows, probabilities, [(name, CONTROL) for name in ARMS])

    def improved(name, frame):
        return all(
            x["delta"] < 0
            for x in frame["paired_policy_deltas"][f"{name}__vs__{CONTROL}"].values()
        )

    development = score(("2024", "2025"))
    chosen = [n for n in ARMS if improved(n, development)]
    selection = common.seal(
        {"registration_sha": setup["registration_sha"], "candidates": chosen},
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    periods = {period: score((period,)) for period in history}
    qualified = [
        n for n in chosen if all(improved(n, periods[p]) for p in ("2026", "morning"))
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": setup["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "development": development,
                "periods": periods,
                "confirmed": qualified,
                "fits": fits,
                "actual_refits": len(ARMS) * len(window.ANCHORS),
                "prediction_sha": common.file_sha(path),
                "saved_morning_same_day_odds_mutation_invariant": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
