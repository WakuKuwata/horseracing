"""Fit obstacle rankers with independently constructed prior JRDB form signals."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_base_improvements as prior

window, base, finalist, t = prior.previous, prior.base, prior.finalist, prior.training
baseline, common, native = prior.baseline, prior.common, prior.previous.native
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
OUT = baseline.ref.ROOT / "stable-hurdle-prior-form-study-20261203-v1"
BLOCKS = {
    "opposition": (
        "adjusted_jump_rank",
        "jump_field_level",
        "jump_field_support",
        "beaten_by_stronger_jump",
        "beat_stronger_jump",
        "strong_field_jump_form",
    ),
    "rematch": (
        "current_jump_rivals",
        "past_rival_margin",
        "recent_rival_margin",
        "rival_match_support",
    ),
    "sequence": (
        "jump_rank_volatility",
        "jump_form_trend",
        "jump_form_floor",
        "jump_failure_streak",
        "jump_weighted_failures",
        "jump_form_gap",
        "jump_break_win_rank",
    ),
    "transition": (
        "jump_conversion_previous_flat_count",
        "jump_conversion_switches",
        "jump_conversion_direction",
        "jump_conversion_recent_flat_rank",
        "jump_conversion_prior_success",
        "jump_conversion_gap",
    ),
}
ARMS = {
    **{name: (name,) for name in BLOCKS},
    "field_and_rivals": ("opposition", "rematch"),
    "campaign": ("sequence", "transition"),
    "all_form": tuple(BLOCKS),
}
REFERENCE = prior.REFERENCE
LAG = native.LAG_DAYS
LOOKBACK = 730


class HistoryBook:
    def __init__(self, raw, horses):
        history = raw.loc[
            raw.result_status.isin(native.STARTED)
            & (raw.track_code.eq(3) | raw.horse_id.isin(horses))
        ].sort_values(KEYS[:2], kind="stable")
        day = history.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
        ranks = history.finish_order.to_numpy(float, na_value=np.nan)
        size = history.field_size.to_numpy(float)
        complete = history.result_status.eq("finished").to_numpy(bool) & np.isfinite(
            ranks
        )
        quality = np.where(complete, 1 - (ranks - 1) / np.maximum(size - 1, 1), 0).clip(
            0, 1
        )
        self.history = history.assign(_day=day, _quality=quality, _complete=complete)
        self.by_horse = self.history.groupby("horse_id", sort=False).indices
        self.day = day
        self.quality = quality
        self.complete = complete
        self.jump = history.track_code.eq(3).to_numpy(bool)
        self._difficulty()

    def _difficulty(self):
        jumps = self.history.loc[self.jump, [*KEYS[:3], "_day", "_quality"]]
        prior_days, prior_quality = defaultdict(list), defaultdict(list)
        self.rival = defaultdict(list)
        for _, field in jumps.groupby(KEYS[:2], sort=False):
            day = field._day.iat[0]
            horses = field.horse_id.to_list()
            observed = field._quality.to_numpy()
            strength = np.full(len(field), 0.45)
            support = np.zeros(len(field))
            for i, horse in enumerate(horses):
                days = np.asarray(prior_days[horse], dtype=np.int64)
                eligible = (days <= day - LAG) & (days >= day - LOOKBACK)
                if eligible.any():
                    mass = np.exp2(-(day - days[eligible]) / 230)
                    support[i] = mass.sum()
                    strength[i] = (
                        mass @ np.asarray(prior_quality[horse])[eligible] + 0.9
                    ) / (mass.sum() + 2)
            for i, horse in enumerate(horses):
                other = np.arange(len(horses)) != i
                if not other.any():
                    continue
                level = strength[other].mean()
                known = np.minimum(support[other], 1).mean()
                tougher = other & (strength >= strength[i])
                beaten = (
                    float(np.mean(observed[tougher] > observed[i]))
                    if tougher.any()
                    else np.nan
                )
                beat = (
                    float(np.mean(observed[tougher] < observed[i]))
                    if tougher.any()
                    else np.nan
                )
                difficult = 1 if level >= 0.5 else 0
                opponents = {
                    horses[j]: float(observed[i] - observed[j])
                    for j in np.flatnonzero(other)
                }
                self.rival[horse].append(
                    (
                        day,
                        observed[i] + 0.65 * (level - 0.45),
                        level,
                        known,
                        beaten,
                        beat,
                        difficult,
                        observed[i],
                        opponents,
                    )
                )
            for horse, mark in zip(horses, observed, strict=True):
                prior_days[horse].append(day)
                prior_quality[horse].append(mark)

    def _opposition(self, horse, day, opponents):
        recent = [
            item
            for item in self.rival.get(horse, ())
            if LAG <= day - item[0] <= LOOKBACK
        ]
        if not recent:
            return [np.nan] * len(BLOCKS["opposition"]), [0, np.nan, np.nan, 0]
        weight = np.exp2(-(day - np.asarray([item[0] for item in recent])) / 200)
        stats = np.asarray([item[1:-1] for item in recent], float)

        def mean(x, match):
            valid = match & np.isfinite(x)
            return (
                np.average(x[valid], weights=weight[valid]) if valid.any() else np.nan
            )

        primary = [mean(stats[:, k], weight > 0) for k in range(5)]
        primary.append(mean(stats[:, 6], stats[:, 5] > 0))
        matched = {}
        for part, row in enumerate(recent):
            for rival, margin in row[-1].items():
                if rival in opponents:
                    matched.setdefault(rival, []).append((weight[part], margin))
        if not matched:
            return primary, [0, np.nan, np.nan, 0]
        matches = [item for parts in matched.values() for item in parts]
        mass, margin = map(np.asarray, zip(*matches, strict=True))
        return primary, [
            len(matched),
            np.average(margin, weights=mass),
            np.mean([p[-1][1] for p in matched.values()]),
            mass.sum(),
        ]

    def _sequence(self, horse, day):
        history = self.by_horse.get(horse, np.empty(0, dtype=np.int64))
        recent = history[
            (self.day[history] <= day - LAG) & (self.day[history] >= day - LOOKBACK)
        ]
        if len(recent) == 0:
            return [np.nan] * (len(BLOCKS["sequence"]) + len(BLOCKS["transition"]))
        jump = self.jump[recent]
        flags = self.complete[recent]
        quality = self.quality[recent]
        jump_days = self.day[recent][jump]
        marks = quality[jump]
        jump_flags = flags[jump]
        if len(marks):
            weights = np.exp2(-(day - jump_days) / 120.0)
            last_ok = np.flatnonzero(jump_flags)
            run = (
                (len(jump_flags) - 1 - last_ok[-1]) if len(last_ok) else len(jump_flags)
            )
            gaps = np.diff(jump_days)
            break_scores = marks[1:][gaps >= 75]
            features = [
                np.std(marks),
                np.mean(marks[-2:]) - np.mean(marks[:-2]) if len(marks) > 2 else np.nan,
                np.min(marks),
                run,
                np.average(~jump_flags, weights=weights),
                np.median(gaps) if len(gaps) else np.nan,
                np.mean(break_scores) if len(break_scores) else np.nan,
            ]
        else:
            features = [np.nan] * len(BLOCKS["sequence"])
        flat_positions = np.flatnonzero(~jump)
        jump_positions = np.flatnonzero(jump)
        bridge = jump[1:] & ~jump[:-1]
        after_flat = quality[1:][bridge]
        t1 = (
            len(recent)
            if not len(jump_positions)
            else len(recent) - 1 - jump_positions[-1]
        )
        switch = jump[1:] != jump[:-1]
        t2 = float(switch.sum())
        t3 = float(jump[-1])
        t4 = quality[flat_positions[-1]] if len(flat_positions) else np.nan
        t5 = after_flat.mean() if len(after_flat) else np.nan
        t6 = (
            day - self.day[recent[flat_positions[-1]]]
            if len(flat_positions)
            else np.nan
        )
        return [*features, t1, t2, t3, t4, t5, t6]

    def project(self, rows):
        records = []
        for (stamp, _), race in rows.groupby(KEYS[:2], sort=False):
            day = np.datetime64(stamp, "D").astype(np.int64)
            horses = set(race.horse_id)
            for horse in race.horse_id:
                opposition, rematch = self._opposition(horse, day, horses - {horse})
                records.append([*opposition, *rematch, *self._sequence(horse, day)])
        columns = [item for group in BLOCKS.values() for item in group]
        return pd.concat(
            [rows, pd.DataFrame(records, columns=columns, index=rows.index)], axis=1
        )


def _inputs(pins):
    read = baseline.risk.reference._read
    previous = read(window.OUT / "registration.json", "registration_sha", pins)
    report = read(window.OUT / "report.json", "report_sha", pins)
    old = baseline.risk.reference._parquet(
        window.OUT / "predictions.parquet", report["predictions_sha"], pins
    )
    archive, morning, _, recipe, release, receipts = base._load_data(pins)
    common.require(
        previous["registration_sha"] == report["registration_sha"]
        and previous["control"] == release["v7_release_sha"]
        and previous["recipe"] == recipe
        and receipts == report["morning_receipts"],
        "HURDLE_PRIOR_FORM_SIGNED_BASE",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    data_dir, root = baseline.ref.DATA, baseline.deployed.ROOT
    dataset = t._read(data_dir / "manifest.json", "manifest_sha")
    source = t._manifest_file(data_dir, dataset, "history.parquet")
    raw = pd.read_parquet(source, columns=native.HISTORY)
    archive = HistoryBook(raw, set(archive.horse_id)).project(archive)
    projected = []
    for stamp, rows in morning.groupby("race_date", sort=True):
        receipt = receipts[stamp]
        actual, proof = native.production_history(
            root,
            date.fromisoformat(stamp),
            datetime.fromisoformat(receipt["forecast_cutoff"]),
            raw,
            archive_ready_at=datetime.fromisoformat(dataset["archive_ready_at"]),
        )
        common.require(
            proof == receipt["formal_sed"], "HURDLE_PRIOR_FORM_LIVE_RECEIPTS"
        )
        projected.append(HistoryBook(actual, set(rows.horse_id)).project(rows))
    morning = pd.concat(projected, ignore_index=True)
    return archive, morning, previous, old, receipts, recipe


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(p)): common.file_sha(Path(p))
        for p in (
            __file__,
            prior.__file__,
            window.__file__,
            finalist.__file__,
            t.__file__,
        )
    }
    archive, morning, previous, old, receipts, recipe = _inputs(pins)
    features = {
        name: [
            *previous["fixed_features"],
            *(col for block in blocks for col in BLOCKS[block]),
        ]
        for name, blocks in ARMS.items()
    }
    registered = common.seal(
        {
            "input_files": pins,
            "reference": REFERENCE,
            "reference_release": previous["control"],
            "features": features,
            "recipe": recipe,
            "formal_morning_receipts": receipts,
            "history_cutoff_days": LAG,
            "outcome_cutoff_days": 8,
            "same_day_jra_win_place_odds_used": False,
            "archived_input_limit": previous["archived_input_limit"],
            "years_previously_seen_in_other_studies": True,
            "selection": "2024–2025 pooled improvement on all three, then separate 2026 and saved morning",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    fits, models = {}, {}
    for anchor in window.ANCHORS:
        fold = window._fold(archive, anchor, None)
        common.require(
            fold == previous["scheduled_folds"][f"expanding_2007/{anchor}"],
            "HURDLE_PRIOR_FORM_FOLD",
        )
        fits[str(anchor)] = {}
        for name, columns in features.items():
            model, spec, details = finalist._fit(
                archive, fold, recipe, columns, name, store
            )
            fits[str(anchor)][name] = details
            models[anchor, name] = model, spec, details

    periods = {
        str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
        for year in base.YEARS
    }
    periods["morning"] = morning
    chunks = []
    names = ("production_v7", REFERENCE, *ARMS)
    for cohort, rows in periods.items():
        signed = old.loc[old.cohort.eq(cohort)]
        baseline._align(rows, signed, [*KEYS, *LABELS])
        frame = signed[
            [
                *KEYS,
                *LABELS,
                "cohort",
                *(f"{name}_{head}" for name in names[:2] for head in HEADS),
            ]
        ].copy()
        anchors = np.asarray(
            [window._anchor(date.fromisoformat(day), 6) for day in rows.race_date]
        )
        for name in ARMS:
            probabilities = np.empty((len(rows), len(HEADS)))
            for anchor in np.unique(anchors):
                take = anchors == anchor
                make = models[anchor, name]
                field = rows.loc[take]
                probabilities[take] = base._predict(*make, field)
                if cohort == "morning":
                    np.testing.assert_array_equal(
                        probabilities[take],
                        base._predict(
                            *make, field.assign(**baseline.deployed.PRICE_MUTATION)
                        ),
                    )
            for i, head in enumerate(HEADS):
                frame[f"{name}_{head}"] = probabilities[:, i]
        chunks.append(frame)
    forecasts = pd.concat(chunks, ignore_index=True)
    evidence = store.write_parquet("predictions.parquet", forecasts)

    def score(roles):
        part = forecasts.loc[forecasts.cohort.isin(roles)]
        values = {
            name: part[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
            for name in names
        }
        return window._score(part, values, [(name, REFERENCE) for name in ARMS])

    def improves(name, result):
        return all(
            metric["delta"] < 0
            for metric in result["paired_policy_deltas"][
                f"{name}__vs__{REFERENCE}"
            ].values()
        )

    dev = score(("2024", "2025"))
    shortlist = [name for name in ARMS if improves(name, dev)]
    results = {role: score((role,)) for role in periods}
    approved = [
        name
        for name in shortlist
        if all(
            improves(name, results[role])
            and name in results[role]["all_three_lower_than_v7"]
            for role in ("2026", "morning")
        )
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registered["registration_sha"],
                "candidate_count": len(ARMS),
                "learned_tree_fits": len(ARMS) * len(window.ANCHORS),
                "fits": fits,
                "development": dev,
                "periods": results,
                "shortlist_2024_2025": shortlist,
                "eligible_shadow_candidates": approved,
                "predictions_sha": common.file_sha(evidence),
                "saved_morning_same_day_odds_mutation_invariant": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
