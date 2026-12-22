"""Refit hurdle rankers on recent staffing, partnership and course-specific JRDB signals."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_prior_form_study as prior

window, base, finalist, t = prior.window, prior.base, prior.finalist, prior.t
baseline, common, native = prior.baseline, prior.common, prior.native
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
REFERENCE = prior.REFERENCE
OUT = baseline.ref.ROOT / "stable-hurdle-connection-context-study-20261203-v1"
LAG = native.LAG_DAYS
IDENTITIES = ("jockey_id", "trainer_id")
CARD = [*KEYS, *IDENTITIES, "venue_code", "distance", "field_size"]
BLOCKS = {
    "momentum": tuple(
        f"{role}_{term}"
        for role in ("rider", "coach")
        for term in (
            "recent_exposure",
            "residual_momentum",
            "podium_momentum",
            "finish_momentum",
        )
    ),
    "partnership": (
        "pair_exposure",
        "pair_rank_residual",
        "pair_podium_residual",
        "pair_finish_residual",
        "pair_rank_increment",
        "pair_podium_increment",
    ),
    "horse_connections": tuple(
        f"{role}_horse_{term}"
        for role in ("rider", "coach")
        for term in ("exposure", "rank_residual", "finish_residual")
    ),
    "condition": tuple(
        f"{role}_regime_{term}"
        for role in ("rider", "coach")
        for term in (
            "course_exposure",
            "course_rank_increment",
            "distance_rank_increment",
            "field_finish_increment",
        )
    ),
    "turnover": tuple(
        f"{role}_{term}"
        for role in ("rider", "coach")
        for term in ("same_previous", "rating_change", "previous_days")
    ),
}
ARMS = {
    **{name: (name,) for name in BLOCKS},
    "staff_pairing": ("partnership", "horse_connections", "turnover"),
    "adaptive_staff": ("momentum", "condition", "turnover"),
    "all_connections": tuple(BLOCKS),
}


def _day(frame):
    return frame.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)


class DecayedHistory:
    """Look up exponentially weighted running totals only from available result dates."""

    def __init__(self, rows, keys, values, half_life):
        days = _day(rows)
        self.half_life = half_life
        self.zero = int(days.min())
        enlarged = values * np.exp2((days - self.zero)[:, None] / half_life)
        self.index = {
            key: (days[loc], np.cumsum(enlarged[loc], axis=0))
            for key, loc in rows.groupby(
                list(keys), sort=False, observed=True
            ).indices.items()
        }
        self.keys = list(keys)
        self.width = values.shape[1]

    def query(self, rows):
        days = _day(rows)
        output = np.zeros((len(rows), self.width))
        for key, loc in rows.groupby(
            self.keys, sort=False, observed=True
        ).indices.items():
            stored = self.index.get(key)
            if stored is None:
                continue
            known, cumulative = stored
            pos = np.searchsorted(known, days[loc] - LAG, side="right") - 1
            eligible = pos >= 0
            take = loc[eligible]
            end = pos[eligible]
            common.require(
                (days[take] - known[end] >= LAG).all(), "HURDLE_STAFF_HISTORY_CUTOFF"
            )
            output[take] = cumulative[end] * np.exp2(
                (self.zero - days[take])[:, None] / self.half_life
            )
        return output


def _regimes(frame):
    return frame.assign(
        trip_group=pd.cut(
            frame.distance.astype(float), [0, 3000, 3300, np.inf], labels=False
        ),
        field_group=pd.cut(
            frame.field_size.astype(float), [0, 9, 12, np.inf], labels=False
        ),
        **{c: frame[c].astype("string") for c in ("venue_code", *IDENTITIES)},
    )


class Connections:
    def __init__(self, history):
        rows = (
            history.loc[
                history.track_code.eq(3) & history.result_status.isin(native.STARTED),
                CARD + ["finish_order", "result_status"],
            ]
            .sort_values(KEYS[:2], kind="stable")
            .reset_index(drop=True)
        )
        common.require(
            len(rows) > 0 and not rows.duplicated(KEYS).any(),
            "HURDLE_STAFF_HISTORY_KEYS",
        )
        self.rows = _regimes(rows)
        size = rows.field_size.to_numpy(float)
        ranks = rows.finish_order.to_numpy(float, na_value=np.nan)
        finished = rows.result_status.eq("finished").to_numpy(bool) & np.isfinite(ranks)
        quality = np.where(finished, 1 - (ranks - 1) / np.maximum(size - 1, 1), 0)
        previous = DecayedHistory(
            self.rows,
            ("horse_id",),
            np.column_stack((np.ones(len(rows)), quality)),
            240,
        ).query(self.rows)
        skill = (previous[:, 1] + 1.35) / (previous[:, 0] + 3)
        group = [rows.race_date, rows.race_id]
        rival = pd.Series(skill).groupby(group, sort=False).transform("mean").to_numpy()
        expectation = np.clip(0.45 + 0.75 * (skill - rival), 0.13, 0.82)
        top3 = np.clip(3 / size + 0.65 * (skill - rival), 0.06, 0.8)
        self.residuals = np.column_stack(
            (
                np.ones(len(rows)),
                quality - expectation,
                (finished & (ranks <= 3)) - top3,
                finished.astype(float) - 0.88,
            )
        )

    def _summarize(self, cards, keys, half_life, prior_strength):
        mass, *evidence = (
            DecayedHistory(self.rows, keys, self.residuals, half_life).query(cards).T
        )
        return np.column_stack(
            (
                mass / (mass + prior_strength),
                np.asarray(evidence).T / (mass + prior_strength)[:, None],
            )
        )

    def _last_connections(self, cards, long):
        recent = self.rows.drop_duplicates(["horse_id", "race_date"], keep="last")
        recorded = recent[["horse_id", "race_date", *IDENTITIES]].rename(
            columns={name: f"previous_{name}" for name in IDENTITIES}
        )
        recorded["previous_day"] = pd.to_datetime(recorded.pop("race_date")).astype(
            "datetime64[us]"
        )
        recorded["effective_on"] = recorded.previous_day + pd.Timedelta(days=LAG)
        linked = native.ability._asof(
            cards,
            recorded,
            ["horse_id"],
            pd.to_datetime(cards.race_date).astype("datetime64[us]"),
        )
        elapsed = (pd.to_datetime(cards.race_date) - linked.previous_day).dt.days
        common.require(elapsed.dropna().ge(LAG).all(), "HURDLE_STAFF_CHANGE_CUTOFF")
        result = []
        for name, metrics in zip(IDENTITIES, long, strict=True):
            last = linked[f"previous_{name}"].astype("string")
            lookup = self._summarize(cards.assign(**{name: last}), (name,), 365, 16)
            same = (
                cards[name]
                .eq(last)
                .astype(float)
                .where(cards[name].notna() & last.notna())
            )
            change = metrics[:, 1] - lookup[:, 1]
            result.append(
                np.column_stack(
                    (
                        same,
                        np.where(last.notna(), change, np.nan),
                        np.log1p(elapsed.clip(0, 730)),
                    )
                )
            )
        return np.column_stack(result)

    def project(self, rows, card):
        frame = rows[KEYS].merge(
            card[CARD], on=KEYS, how="left", validate="one_to_one", indicator=True
        )
        common.require(frame._merge.eq("both").all(), "HURDLE_STAFF_CARD_KEYS")
        cards = _regimes(frame.drop(columns="_merge"))
        long = [self._summarize(cards, (name,), 365, 16) for name in IDENTITIES]
        short = [self._summarize(cards, (name,), 65, 9) for name in IDENTITIES]
        momentum = np.column_stack(
            [
                np.column_stack((recent[:, 0], recent[:, 1:] - history[:, 1:]))
                for recent, history in zip(short, long, strict=True)
            ]
        )
        pair = self._summarize(cards, IDENTITIES, 300, 8)
        partnership = np.column_stack(
            (
                pair,
                pair[:, 1:3] - pair[:, 0, None] * (long[0][:, 1:3] + long[1][:, 1:3]),
            )
        )
        combinations, conditions = [], []
        for name, history in zip(IDENTITIES, long, strict=True):
            linked = self._summarize(cards, (name, "horse_id"), 240, 3)
            combinations.append(linked[:, [0, 1, 3]])
            local = self._summarize(cards, (name, "venue_code"), 300, 10)
            trip = self._summarize(cards, (name, "trip_group"), 300, 10)
            field = self._summarize(cards, (name, "field_group"), 300, 10)
            conditions.append(
                np.column_stack(
                    (
                        local[:, 0],
                        local[:, 1] - local[:, 0] * history[:, 1],
                        trip[:, 1] - trip[:, 0] * history[:, 1],
                        field[:, 3] - field[:, 0] * history[:, 3],
                    )
                )
            )
        projected = np.column_stack(
            (
                momentum,
                partnership,
                *combinations,
                *conditions,
                self._last_connections(cards, long),
            )
        )
        names = [column for columns in BLOCKS.values() for column in columns]
        return rows.assign(**dict(zip(names, projected.T, strict=True)))


def _card_inputs(dataset, pins):
    def frames(use_morning):
        reference = dataset[
            "original_morning_manifest" if use_morning else "original_long_manifest"
        ]
        path = Path(reference["path"])
        common.require(
            common.file_sha(path) == reference["sha256"], "HURDLE_STAFF_CARD_MANIFEST"
        )
        pins[str(path)] = reference["sha256"]
        manifest = t._read(path, "manifest_sha")
        entries = (
            [manifest["files"]["features.parquet"]]
            if use_morning
            else [
                item["files"]["features"]
                for _, item in sorted(manifest["years"].items())
            ]
        )
        parts = []
        for entry in entries:
            data = path.parent / entry["path"]
            common.require(
                common.file_sha(data) == entry["sha256"], "HURDLE_STAFF_CARD_BYTES"
            )
            pins[str(data)] = entry["sha256"]
            rows = pd.read_parquet(data, columns=[*CARD, "track_code", "entry_status"])
            parts.append(
                rows.loc[rows.track_code.eq(3) & rows.entry_status.eq("started"), CARD]
            )
        return pd.concat(parts, ignore_index=True)

    return frames(False), frames(True)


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
        "HURDLE_STAFF_SIGNED_BASE",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    folder, root = baseline.ref.DATA, baseline.deployed.ROOT
    dataset = t._read(folder / "manifest.json", "manifest_sha")
    prior_card, saved_card = _card_inputs(dataset, pins)
    path = t._manifest_file(folder, dataset, "history.parquet")
    history = pd.read_parquet(
        path, columns=native.HISTORY, filters=[("track_code", "==", 3)]
    )
    archive = Connections(history).project(archive, prior_card)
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
        common.require(
            proof == receipt["formal_sed"], "HURDLE_STAFF_SAVED_RAW_RECEIPTS"
        )
        book = Connections(observed)
        am_frames.append(
            book.project(day_rows, saved_card.loc[saved_card.race_date.eq(stamp)])
        )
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
            prior.__file__,
            window.__file__,
            finalist.__file__,
            native.__file__,
        )
    }
    archive, morning, previous, old, receipts, recipe = _inputs(pins)
    features = {
        name: [
            *previous["fixed_features"],
            *(c for block in blocks for c in BLOCKS[block]),
        ]
        for name, blocks in ARMS.items()
    }
    registration = common.seal(
        {
            "inputs": pins,
            "reference": REFERENCE,
            "control": previous["control"],
            "features": features,
            "recipe": recipe,
            "morning_formal_receipts": receipts,
            "history_cutoff_days": LAG,
            "outcome_cutoff_days": 8,
            "same_day_jra_odds_in_input": False,
            "selection": "Require all 3 vs half-year base in both 2024 and 2025, then check 2026 and saved morning separately",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits, models = {}, {}
    for anchor in window.ANCHORS:
        fold = window._fold(archive, anchor, None)
        common.require(
            fold == previous["scheduled_folds"][f"expanding_2007/{anchor}"],
            "HURDLE_STAFF_FOLD",
        )
        fits[str(anchor)] = {}
        for name, columns in features.items():
            model, spec, detail = finalist._fit(
                archive, fold, recipe, columns, name, store
            )
            models[anchor, name] = model, spec, detail
            fits[str(anchor)][name] = detail

    periods = {
        str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
        for year in base.YEARS
    }
    periods["morning"] = morning
    contenders = ("production_v7", REFERENCE, *features)
    chunks = []
    for cohort, rows in periods.items():
        signed = old.loc[old.cohort.eq(cohort)]
        baseline._align(rows, signed, [*KEYS, *LABELS])
        frame = signed[
            [
                *KEYS,
                *LABELS,
                "cohort",
                *(f"{n}_{h}" for n in contenders[:2] for h in HEADS),
            ]
        ].copy()
        anchors = np.asarray(
            [window._anchor(date.fromisoformat(day), 6) for day in rows.race_date]
        )
        new = {}
        for name in features:
            values = np.empty((len(rows), len(HEADS)))
            for anchor in np.unique(anchors):
                mask = anchors == anchor
                field = rows.loc[mask]
                model = models[anchor, name]
                values[mask] = base._predict(*model, field)
                if cohort == "morning":
                    np.testing.assert_array_equal(
                        values[mask],
                        base._predict(
                            *model, field.assign(**baseline.deployed.PRICE_MUTATION)
                        ),
                    )
            new.update(
                {
                    f"{name}_{key}": value
                    for key, value in zip(HEADS, values.T, strict=True)
                }
            )
        chunks.append(frame.assign(**new))
    predictions = pd.concat(chunks, ignore_index=True)
    prediction_file = store.write_parquet("predictions.parquet", predictions)

    def score(cohorts):
        selected = predictions.loc[predictions.cohort.isin(cohorts)]
        scores = {
            a: selected[[f"{a}_{head}" for head in HEADS]].to_numpy(float)
            for a in contenders
        }
        return window._score(selected, scores, [(a, REFERENCE) for a in features])

    def improved(result, arm):
        return all(
            m["delta"] < 0
            for m in result["paired_policy_deltas"][f"{arm}__vs__{REFERENCE}"].values()
        )

    yearly = {cohort: score((cohort,)) for cohort in periods}
    candidates = [
        arm
        for arm in features
        if all(improved(yearly[y], arm) for y in ("2024", "2025"))
    ]
    confirmed = [
        arm
        for arm in candidates
        if all(improved(yearly[y], arm) for y in ("2026", "morning"))
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_count": len(features),
                "learned_tree_fits": len(features) * len(window.ANCHORS),
                "fits": fits,
                "development": score(("2024", "2025")),
                "periods": yearly,
                "selection_2024_and_2025": candidates,
                "confirmed_vs_foundation": confirmed,
                "confirmed_vs_v7": [
                    arm
                    for arm in confirmed
                    if all(
                        arm in yearly[y]["all_three_lower_than_v7"]
                        for y in ("2026", "morning")
                    )
                ],
                "predictions_sha": common.file_sha(prediction_file),
                "same_day_odds_mutation_invariant": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
