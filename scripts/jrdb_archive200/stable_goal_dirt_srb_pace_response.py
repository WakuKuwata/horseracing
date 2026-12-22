"""Estimate each dirt runner's shared tempo loading from past SRB races."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_srb_pace as evidence
from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_common_pace_noise as common

c, flat, fitting, parent = common.c, common.flat, common.fitting, common.parent
KEYS, HEADS, LABELS = common.KEYS, common.HEADS, common.LABELS
OUT = fitting.OUT.with_name("stable-goal-dirt-srb-pace-response-20261205-v1")
ARMS = ("current", "common_pace_noise", "srb_pace_response")
FIRST = common.frame.FIRST_VALIDATION
STYLE_SHARE = 0.5
MIN_STARTS = 3
MIN_X_DEVIATION = 0.12
SLOPE_RIDGE = 0.45
RESPONSE = "past_signed_pace_response"


def _project(cards, history):
    book = history.sort_values(["horse_id", "race_date"], kind="stable").reset_index(
        drop=True
    )
    by_race = book.groupby("race_id", sort=False)
    # Subtracting the field median cancels the leader's shared final-600 time.
    gap = book.runner_last600_minus_lead
    centered_closing = (
        by_race.runner_last600_minus_lead.transform("median") - gap
    ).clip(-5.0, 5.0)
    solid = by_race.horse_id.transform("size").ge(5)
    book = (
        book.loc[solid]
        .assign(closing=centered_closing.loc[solid])
        .reset_index(drop=True)
    )
    labels = evidence._ordinals(book.race_date)
    pace = book.lead_early_minus_late.to_numpy(float)
    close = book.closing.to_numpy(float)
    rows = cards.reset_index(drop=True)
    days = evidence._ordinals(rows.race_date)
    values = np.full(len(rows), np.nan)
    offsets = book.groupby("horse_id", sort=False).indices
    for horse, positions in rows.groupby("horse_id", sort=False).groups.items():
        group = offsets.get(horse)
        if group is None:
            continue
        past = labels[group]
        for i in positions:
            ceiling = np.searchsorted(past, days[i] - evidence.LAG, side="right")
            floor = max(
                ceiling - evidence.MAX_STARTS,
                np.searchsorted(past, days[i] - evidence.HISTORY_DAYS),
            )
            if ceiling - floor < MIN_STARTS:
                continue
            chosen = group[floor:ceiling]
            weights = np.exp2(-(days[i] - labels[chosen]) / evidence.HALF_LIFE)
            x, y = pace[chosen], close[chosen]
            x, y = (
                x - np.average(x, weights=weights),
                y - np.average(y, weights=weights),
            )
            spread = np.average(x * x, weights=weights)
            if spread >= MIN_X_DEVIATION**2:
                slope = np.average(x * y, weights=weights) / (spread + SLOPE_RIDGE)
                values[i] = np.tanh(slope) * len(chosen) / (len(chosen) + 3)
    return rows[KEYS].assign(**{RESPONSE: values})


def _original(rows, past, proof):
    blocks, checks = [], {}
    for stamp, field in rows.groupby("race_date", sort=True):
        source = proof["recent_real_morning_sources"][stamp]
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(source["cutoff"])
        limit = day - timedelta(days=evidence.LAG)
        history, recovered, _ = evidence._recent(limit, cutoff)
        c.require(
            recovered == source["formal_pairs"], "GOAL_PACE_RESPONSE_DAILY_RECEIPT"
        )
        known = pd.concat([past, *history], ignore_index=True)
        predicted = _project(field, known)
        unavailable = set(known.loc[known.race_date.gt(limit.isoformat()), "race_date"])
        poisoned = known.assign(
            runner_last600_minus_lead=known.runner_last600_minus_lead.where(
                known.race_date.le(limit.isoformat()), 999.0
            )
        )
        pd.testing.assert_frame_equal(
            predicted, _project(field, poisoned), check_exact=True
        )
        blocks.append(predicted)
        checks[stamp] = {
            "late_excluded_dates": sorted(unavailable),
            "authentic_runners": len(field),
            "runners_with_response": int(predicted[RESPONSE].notna().sum()),
        }
    return flat._order(pd.concat(blocks, ignore_index=True)), checks


def _design(rows):
    response = rows[RESPONSE]
    context = response.groupby(rows.race_id, sort=False).transform("mean")
    relative = (response - context).fillna(0).to_numpy(float)
    return (
        common._loading(rows) + STYLE_SHARE * relative[:, None] * common.SLOT[None, :]
    )


def _fit(rows):
    panel = common._cohort(rows)
    log_masses = common._log_masses(panel.p)
    features = _design(rows)
    units = panel.measure(panel.p)[1].sum(axis=0)

    def loss(scale):
        p = common._mixture(panel, log_masses, features, scale)
        errors, _ = panel.measure(p)
        return float(
            (errors.sum(axis=0) / units / common.LOSS_SCALE).sum()
            + common.RIDGE * scale**2
        )

    flexible = minimize_scalar(
        loss, method="bounded", bounds=(0, common.LIMIT), options={"xatol": 0.002}
    )
    c.require(flexible.success, "GOAL_PACE_RESPONSE_OPTIMIZER")
    return min(
        (loss(0), 0),
        (float(flexible.fun), float(flexible.x)),
        (loss(common.LIMIT), common.LIMIT),
    )[1]


def _forecast(rows, scale):
    panel = common._cohort(rows)
    prediction = common._mixture(
        panel, common._log_masses(panel.p), _design(rows), scale
    )
    return rows[
        [*KEYS, *LABELS, *[f"{arm}_{head}" for arm in ARMS[:2] for head in HEADS]]
    ].assign(**{f"{ARMS[2]}_{name}": prediction[:, i] for i, name in enumerate(HEADS)})


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, evidence.__file__, common.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    source = read(evidence.OUT / "inputs.json", "inputs_sha", pins)
    style = read(common.OUT / "raw-report.json", "report_sha", pins)
    file = "archive-past-runs.parquet"
    prior = table(evidence.OUT / "inputs" / file, source["files"][file], pins)
    all_archive, all_actual, _ = common.frame._cohorts(pins)
    archive, actual = all_archive["dirt"], all_actual["dirt"]
    schedule = parent.train.policy()
    windows = [
        parent.train.period(anchor, schedule)
        for anchor in parent.ANCHORS
        if anchor.isoformat() >= FIRST
    ]
    registration = c.seal(
        {
            "hypothesis": "Recent relative closing ability under observed slow or fast early SRB pace can improve the signed style-specific race tempo loading.",
            "block": "Estimate the historical pace/closing slope over at most four starts, after normalizing runner closing against the same past field; the shared leader closing-time term cancels. Add the shrinkage slope to the known style response before joint probability transport.",
            "prior_support": {
                "minimum_starts": MIN_STARTS,
                "minimum_early_late_pace_sd": MIN_X_DEVIATION,
                "slope_ridge": SLOPE_RIDGE,
                "relative_response_share": STYLE_SHARE,
            },
            "scale_objective": "Same quadrature, bounds and loss weights as style-only. One scale per halfyear estimated before anchor.",
            "folds": windows,
            "same_day_jra_odds_in_predictors": False,
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    past, checks = _original(actual, prior, source)
    store.write_json("original-sources.json", c.seal(checks, "receipt_sha"))
    base = flat._join(archive, _project(archive, prior), [RESPONSE])
    morning = flat._join(actual, past, [RESPONSE])
    targets = {}
    for group, rows in (
        ("archive", base.loc[base.race_date.ge(FIRST)]),
        ("morning", morning),
    ):
        name = f"dirt-{group}.parquet"
        fixed = table(common.OUT / name, style["files"][name], pins)
        active = [f"current_{head}" for head in HEADS]
        pd.testing.assert_frame_equal(
            rows[[*KEYS, *active]].reset_index(drop=True),
            fixed[[*KEYS, *active]],
            check_dtype=False,
        )
        targets[group] = flat._order(
            flat._join(rows, fixed, [f"{ARMS[1]}_{head}" for head in HEADS])
        )
    fits, blocks = {}, []
    for w in windows:
        stamp = w["anchor"]
        first = (date.fromisoformat(stamp) - timedelta(days=evidence.LAG)).isoformat()
        learn = base.loc[base.race_date.le(first)]
        target = fitting._rows_for_fold(targets["archive"], w)
        c.require(
            learn.race_date.max() < target.race_date.min()
            and not learn.race_id.isin(actual.race_id).any(),
            "GOAL_PACE_RESPONSE_CHRONOLOGY",
        )
        scale = _fit(learn)
        blocks.append(_forecast(target, scale))
        fits[stamp] = {
            "scale": scale,
            "fit_through": learn.race_date.max(),
            "fit_races": int(learn.race_id.nunique()),
            "runner_response_available": int(learn[RESPONSE].notna().sum()),
        }
        if w == windows[-1]:
            original = _forecast(targets["morning"], scale)
            pd.testing.assert_frame_equal(
                original,
                _forecast(targets["morning"].assign(**parent.ODDS_PROBES), scale),
                check_exact=True,
            )
        print(stamp, "JRDB race tempo response fitted", round(scale, 6), flush=True)
    result = {
        "archive.parquet": flat._order(pd.concat(blocks, ignore_index=True)),
        "morning.parquet": original,
    }
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fits": fits,
                "files": {
                    name: c.file_sha(store.write_parquet(name, rows))
                    for name, rows in result.items()
                },
                "comparisons": {
                    name: {
                        arm: fitting.measure(rows, arms=ARMS, reference=arm)
                        for arm in ARMS[:2]
                    }
                    for name, rows in result.items()
                },
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    read, table = flat.production._doc, flat.production._table
    raw = read(store.root / "raw-report.json", "report_sha", pins)
    dirt = table(store.root / "morning.parquet", raw["files"]["morning.parquet"], pins)
    _, witness, _ = replay.replay._witnesses(pins)
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    name = "turf_original_morning.parquet"
    turf = table(fitting.OUT / name, source["files"][name], pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], witness["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    combined = flat._order(
        pd.concat(
            [turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)],
            ignore_index=True,
        )
    )
    predictions, report = replay.run(combined, ARMS, ARMS[:2], pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": report,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"fit": fit, "native": native}[args.command](args.output), flush=True)
