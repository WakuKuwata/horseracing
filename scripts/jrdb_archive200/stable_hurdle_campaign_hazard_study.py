"""Refit obstacle models on as-of campaign spacing and course attrition features."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_connection_context_study as staff

window, base, finalist, training = staff.window, staff.base, staff.finalist, staff.t
baseline, common, native = staff.baseline, staff.common, staff.native
KEYS, LABELS, HEADS = staff.KEYS, staff.LABELS, staff.HEADS
REFERENCE = staff.REFERENCE
OUT = baseline.ref.ROOT / "stable-hurdle-campaign-hazard-study-20261203-v1"
LAG = native.LAG_DAYS
BLOCKS = {
    "course_attrition": (
        "course_recent_loss_rate",
        "trip_course_attrition",
        "season_course_attrition",
        "field_specific_attrition",
        "course_context_evidence",
    ),
    "horse_attrition": (
        "hazard_match_complete",
        "hazard_match_rank",
        "hazard_rank_above_general",
        "hazard_matched_evidence",
        "hazard_adjusted_noncompletion",
    ),
    "rest_analogue": (
        "rest_match_rank",
        "rest_match_podium",
        "rest_match_complete",
        "rest_rank_above_general",
        "rest_match_evidence",
        "rest_vs_own_norm",
    ),
    "campaign_pressure": (
        "recent_racing_load",
        "recent_jump_load",
        "campaign_speed_change",
        "starts_since_campaign_gap",
        "fatigue_rank_effect",
        "long_gap_recent_rank",
    ),
}
ARMS = {
    **{k: (k,) for k in BLOCKS},
    "race_and_horse_attrition": ("course_attrition", "horse_attrition"),
    "rest_and_campaign": ("rest_analogue", "campaign_pressure"),
    "individual_adaptation": ("horse_attrition", "rest_analogue", "campaign_pressure"),
    "unified_risk_and_rest": tuple(BLOCKS),
}


def _keys(rows):
    season = pd.to_datetime(rows.race_date).dt.month.sub(1).floordiv(3)
    return rows.assign(
        venue_key=pd.to_numeric(rows.venue_code, errors="raise").astype(int),
        trip_key=pd.cut(rows.distance, [0, 3000, 3300, np.inf], labels=False),
        size_key=pd.cut(rows.field_size, [0, 9, 12, np.inf], labels=False),
        season_key=season,
    )


class Campaign:
    def __init__(self, history, horses):
        rows = (
            history.loc[
                history.result_status.isin(native.STARTED)
                & (history.track_code.eq(3) | history.horse_id.isin(horses))
            ]
            .sort_values(KEYS[:2], kind="stable")
            .reset_index(drop=True)
        )
        common.require(not rows.duplicated(KEYS).any(), "HURDLE_CAMPAIGN_RESULT_KEYS")
        self.jump = rows.track_code.eq(3).to_numpy()
        self.days = staff._day(rows)
        self.by_horse = rows.groupby("horse_id", sort=False).indices
        rank = rows.finish_order.to_numpy(float, na_value=np.nan)
        field = rows.field_size.to_numpy(float)
        self.complete = rows.result_status.eq("finished").to_numpy() & np.isfinite(rank)
        self.quality = np.where(
            self.complete, 1 - (rank - 1) / np.maximum(field - 1, 1), 0
        ).clip(0, 1)
        self.podium = self.complete & (rank <= 3)
        hurdles = _keys(rows.loc[self.jump].reset_index(drop=True))
        loss = (~self.complete[self.jump]).astype(float)
        feature_values = np.column_stack((np.ones(len(loss)), loss))
        sites = (
            (("venue_key",), 210),
            (("venue_key", "trip_key"), 440),
            (("venue_key", "season_key"), 520),
            (("size_key",), 240),
        )
        self.hazard = [
            staff.DecayedHistory(hurdles, keys, feature_values, weeks)
            for keys, weeks in sites
        ]
        self.form_hazard = np.zeros(len(rows))
        self.form_hazard[self.jump] = self._course(hurdles)[1]
        self.rest = np.full(len(rows), np.nan)
        for loc in self.by_horse.values():
            jump = loc[self.jump[loc]]
            history_days = self.days[jump]
            prior = np.searchsorted(history_days, history_days - LAG, side="right") - 1
            ok = prior >= 0
            self.rest[jump[ok]] = history_days[ok] - history_days[prior[ok]]

    def _course(self, rows):
        venue, trip, season, field = [x.query(rows) for x in self.hazard]
        course = (venue[:, 1] + 0.12 * 45) / (venue[:, 0] + 45)
        local = (trip[:, 1] + course * 32) / (trip[:, 0] + 32)
        monthly = (season[:, 1] + course * 34) / (season[:, 0] + 34)
        density = (field[:, 1] + 0.12 * 55) / (field[:, 0] + 55)
        return course, local, monthly, density, np.log1p(trip[:, 0])

    def _horse(self, horse, day, event_hazard):
        loc = self.by_horse.get(horse)
        if loc is None:
            return [np.nan] * 17
        end = np.searchsorted(self.days[loc], day - LAG, side="right")
        history = loc[:end]
        if not len(history):
            return [np.nan] * 17
        age = day - self.days[history]
        common.require((age >= LAG).all(), "HURDLE_CAMPAIGN_PRIOR_CUTOFF")
        jump = history[self.jump[history]]
        if not len(jump):
            return [np.nan] * 11 + [np.exp2(-age / 45).sum(), 0, *([np.nan] * 4)]
        span = day - self.days[jump]
        q, finish, podium = self.quality[jump], self.complete[jump], self.podium[jump]
        hazard = self.form_hazard[jump]
        decay = np.exp2(-span / 220)

        def mean(vector, weight, neutral):
            return (vector @ weight + 0.75 * neutral) / (weight.sum() + 0.75)

        form = mean(q, decay, 0.44)
        attrition = decay * np.exp(-abs(hazard - event_hazard) / 0.042)
        risk = [
            mean(finish, attrition, 0.88),
            mean(q, attrition, form),
            mean(q, attrition, form) - form,
            np.log1p(attrition.sum()),
            mean((~finish) - hazard, decay, 0),
        ]
        rest = self.rest[jump]
        known = np.isfinite(rest)
        curr = span[-1]
        if known.any():
            analog = decay[known] * np.exp(
                -np.abs(np.log1p(rest[known] / 28) - np.log1p(curr / 28)) / 0.55
            )
            match = mean(q[known], analog, form)
            timing = [
                match,
                mean(podium[known], analog, 0.25),
                mean(finish[known], analog, 0.88),
                match - form,
                np.log1p(analog.sum()),
                np.log1p(curr) - np.log1p(np.median(rest[known])),
            ]
        else:
            timing = [np.nan] * 6
        prior_pace = np.exp2(-span / 45).sum()
        old = np.flatnonzero(np.diff(self.days[jump]) >= 90)
        campaign_count = len(jump) - (old[-1] + 1 if len(old) else 0)
        if curr >= 90:
            campaign_count = 0
        short = known & (rest <= 35)
        long = known & (rest >= 80)
        cadence = [
            np.exp2(-age / 45).sum(),
            prior_pace,
            prior_pace - np.exp2(-span / 120).sum() * 0.40,
            np.log1p(campaign_count),
            mean(q[short], decay[short], form) - form if short.any() else np.nan,
            mean(q[long], decay[long], form) if long.any() else np.nan,
        ]
        return [*risk, *timing, *cadence]

    def project(self, rows):
        frame = _keys(rows.assign(venue_code=rows.venue))
        course = np.column_stack(self._course(frame))
        records = [
            self._horse(horse, day, risk)
            for horse, day, risk in zip(
                frame.horse_id, staff._day(frame), course[:, 1], strict=True
            )
        ]
        design = np.column_stack((course, np.asarray(records, float)))
        columns = [c for block in BLOCKS.values() for c in block]
        return rows.assign(**dict(zip(columns, design.T, strict=True)))


def _inputs(pins):
    read = baseline.risk.reference._read
    registration = read(window.OUT / "registration.json", "registration_sha", pins)
    report = read(window.OUT / "report.json", "report_sha", pins)
    old = baseline.risk.reference._parquet(
        window.OUT / "predictions.parquet", report["predictions_sha"], pins
    )
    archive, morning, _, recipe, release, receipts = base._load_data(pins)
    common.require(
        registration["registration_sha"] == report["registration_sha"]
        and registration["control"] == release["v7_release_sha"]
        and registration["recipe"] == recipe
        and receipts == report["morning_receipts"],
        "HURDLE_CAMPAIGN_SIGNED_BASE",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    folder, root = baseline.ref.DATA, baseline.deployed.ROOT
    dataset = training._read(folder / "manifest.json", "manifest_sha")
    path = training._manifest_file(folder, dataset, "history.parquet")
    history = pd.read_parquet(path, columns=native.HISTORY)
    keep = set(archive.horse_id) | set(morning.horse_id)
    history = history.loc[history.track_code.eq(3) | history.horse_id.isin(keep)]
    archive = Campaign(history, keep).project(archive)
    am_frames = []
    for stamp, day_rows in morning.groupby("race_date", sort=True):
        receipt = receipts[stamp]
        observed, proof = native.production_history(
            root,
            date.fromisoformat(stamp),
            datetime.fromisoformat(receipt["forecast_cutoff"]),
            history,
            archive_ready_at=datetime.fromisoformat(dataset["archive_ready_at"]),
        )
        common.require(proof == receipt["formal_sed"], "HURDLE_CAMPAIGN_SAVED_RECEIPTS")
        am_frames.append(Campaign(observed, set(day_rows.horse_id)).project(day_rows))
    return (
        archive,
        pd.concat(am_frames, ignore_index=True),
        registration,
        old,
        receipts,
        recipe,
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(p)): common.file_sha(Path(p))
        for p in (
            __file__,
            staff.__file__,
            window.__file__,
            finalist.__file__,
            native.__file__,
        )
    }
    archive, morning, previous, old, receipts, recipe = _inputs(pins)
    features = {
        name: [*previous["fixed_features"], *(c for b in groups for c in BLOCKS[b])]
        for name, groups in ARMS.items()
    }
    registration = common.seal(
        {
            "inputs": pins,
            "reference": REFERENCE,
            "control": previous["control"],
            "features": features,
            "recipe": recipe,
            "history_lag_days": LAG,
            "outcome_cutoff_days": 8,
            "same_day_jra_odds_in_input": False,
            "receipts": receipts,
            "selection": "2024–25 pooled all three; scores also reported by individual year and tested in 2026 and saved AM",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits, models = {}, {}
    for anchor in window.ANCHORS:
        fold = window._fold(archive, anchor, None)
        common.require(
            fold == previous["scheduled_folds"][f"expanding_2007/{anchor}"],
            "HURDLE_CAMPAIGN_FOLD",
        )
        fits[str(anchor)] = {}
        for name, cols in features.items():
            model, spec, detail = finalist._fit(
                archive, fold, recipe, cols, name, store
            )
            models[anchor, name] = model, spec, detail
            fits[str(anchor)][name] = detail

    periods = {
        str(y): archive.loc[archive.race_date.str[:4].eq(str(y))] for y in base.YEARS
    }
    periods["morning"] = morning
    arms = ("production_v7", REFERENCE, *features)
    chunks = []
    for cohort, rows in periods.items():
        signed = old.loc[old.cohort.eq(cohort)]
        baseline._align(rows, signed, [*KEYS, *LABELS])
        frame = signed[
            [*KEYS, *LABELS, "cohort", *(f"{n}_{h}" for n in arms[:2] for h in HEADS)]
        ]
        anchors = np.asarray(
            [window._anchor(date.fromisoformat(day), 6) for day in rows.race_date]
        )
        new = {}
        for name in features:
            values = np.empty((len(rows), len(HEADS)))
            for anchor in np.unique(anchors):
                mask = anchors == anchor
                race = rows.loc[mask]
                model = models[anchor, name]
                values[mask] = base._predict(*model, race)
                if cohort == "morning":
                    np.testing.assert_array_equal(
                        values[mask],
                        base._predict(
                            *model, race.assign(**baseline.deployed.PRICE_MUTATION)
                        ),
                    )
            new.update({f"{name}_{h}": v for h, v in zip(HEADS, values.T, strict=True)})
        chunks.append(frame.assign(**new))
    predictions = pd.concat(chunks, ignore_index=True)
    output_tape = store.write_parquet("predictions.parquet", predictions)

    def score(cohorts):
        data = predictions.loc[predictions.cohort.isin(cohorts)]
        vector = {
            arm: data[[f"{arm}_{h}" for h in HEADS]].to_numpy(float) for arm in arms
        }
        return window._score(data, vector, [(arm, REFERENCE) for arm in features])

    def all_three(result, arm):
        return all(
            v["delta"] < 0
            for v in result["paired_policy_deltas"][f"{arm}__vs__{REFERENCE}"].values()
        )

    dev = score(("2024", "2025"))
    results = {period: score((period,)) for period in periods}
    selected = [arm for arm in features if all_three(dev, arm)]
    latest = [
        arm
        for arm in selected
        if all(all_three(results[y], arm) for y in ("2026", "morning"))
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_count": len(features),
                "learned_tree_fits": len(features) * len(window.ANCHORS),
                "fits": fits,
                "development": dev,
                "periods": results,
                "selected": selected,
                "confirmed": latest,
                "prediction_sha": common.file_sha(output_tape),
                "same_day_odds_mutation_invariant": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
