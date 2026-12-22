"""Project new pre-race obstacle form from the sealed JRDB history and cards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import stable_hurdle_three_year_cycles as study

c, src, training = study.c, study.native, study.training
KEYS = study.KEYS
LAG = src.LAG_DAYS
BLOCKS = {
    "rank_trajectory": (
        "h3_quality_slow",
        "h3_quality_fast",
        "h3_quality_slope",
        "h3_quality_width",
        "h3_quality_floor",
    ),
    "stop_recovery": (
        "h3_unfinished_slow",
        "h3_unfinished_fast",
        "h3_after_failure",
        "h3_recent_completion_gap",
        "h3_vulnerable_field",
    ),
    "distance_course": (
        "h3_local_support",
        "h3_local_quality",
        "h3_local_consistency",
        "h3_nearest_distance",
        "h3_distance_gain",
    ),
    "flat_transition": (
        "h3_flat_fast",
        "h3_flat_stability",
        "h3_change_timing",
        "h3_flat_transition",
        "h3_flat_with_hurdle",
    ),
    "campaign_spacing": (
        "h3_campaign_density",
        "h3_prior_gap_change",
        "h3_fresh_form",
        "h3_rest_context",
        "h3_calendar_match",
    ),
    "opponent_followup": (
        "h3_follow_strength",
        "h3_follow_beaten",
        "h3_follow_ahead",
        "h3_follow_net",
        "h3_follow_support",
    ),
    "jockey_trainer_pair": (
        "h3_pair_support",
        "h3_pair_quality",
        "h3_pair_finish",
        "h3_pair_lift",
        "h3_pair_relative",
    ),
    "connection_specialization": (
        "h3_trainer_course_lift",
        "h3_rider_trip_lift",
        "h3_trainer_novice_interaction",
        "h3_rider_distance_interaction",
    ),
    "stable_rider_switch": (
        "h3_trainer_switch",
        "h3_rider_switch",
        "h3_rider_renewal",
        "h3_stable_transfer_form",
        "h3_rider_after_failure",
    ),
    "cohort_uncertainty": (
        "h3_history_diversity",
        "h3_recent_consensus",
        "h3_form_idm_discord",
        "h3_strength_percentile",
        "h3_novice_exposure",
    ),
}
IDS = ("jockey_id", "trainer_id", "venue_code")
MORNING = src.MORNING


def _days(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


class Ledger:
    """Indexed event history that returns every input before the explicit day cutoff."""

    def __init__(self, rows, column):
        self.rows = rows.sort_values(
            [column, "race_date", "race_id"], kind="stable"
        ).reset_index(drop=True)
        self.day = _days(self.rows.race_date)
        self.identities = pd.Index(self.rows[column].unique())
        identity = self.identities.get_indexer(self.rows[column])
        self.keys = identity * 100000 + self.day
        self.identity = identity

    def previous(self, identities, day, depth):
        identity = self.identities.get_indexer(identities)
        ending = day - LAG
        parent = (
            np.searchsorted(self.keys, 100000 * identity + ending, side="right") - 1
        )
        offsets = parent[:, None] - np.arange(depth)[None, :]
        indices = offsets.clip(0, len(self.day) - 1)
        elapsed = day[:, None] - self.day[indices]
        available = (
            (identity[:, None] >= 0)
            & (offsets >= 0)
            & (self.identity[indices] == identity[:, None])
        )
        c.require(
            not (available & (elapsed < LAG)).any(),
            "HURDLE_ALTERNATIVE_PAST_RESULT_CUTOFF",
        )
        return indices, elapsed.clip(0, 100000), available


def _later(ledger, hurdle):
    by_horse = ledger.rows.groupby("horse_id", sort=False)
    entries = ledger.rows[KEYS].assign(
        follow_day=by_horse.race_date.shift(-1),
        follow_rank=by_horse.quality.shift(-1),
    )
    merged = hurdle.rows[KEYS].merge(
        entries, on=KEYS, validate="one_to_one", how="left"
    )
    later = _days(merged.follow_day.fillna("2260-01-01"))
    return later, merged.follow_rank.to_numpy(float, na_value=np.nan)


def _read_inputs(pins):
    dataset = study.prior.baseline.ref.DATA
    read = study.prior.baseline.risk.reference._read
    manifest = read(dataset / "manifest.json", "manifest_sha", pins)
    history_file = training._manifest_file(dataset, manifest, "history.parquet")
    pins[str(history_file)] = c.file_sha(history_file)
    history = pd.read_parquet(history_file, columns=src.HISTORY)
    history["quality"] = (
        (1 - (history.finish_order - 1) / (history.field_size - 1)).clip(0, 1).fillna(0)
    )
    start_book = read(src.LONG / "manifest.json", "manifest_sha", pins)
    cards = []
    for info in start_book["years"].values():
        record = info["files"]["features"]
        path = src.LONG / record["path"]
        c.require(
            c.file_sha(path) == record["sha256"], "HURDLE_ALTERNATIVE_HISTORICAL_CARD"
        )
        pins[str(path)] = record["sha256"]
        cards.append(
            pd.read_parquet(
                path, columns=[*KEYS, *IDS], filters=[("track_code", "==", 3)]
            )
        )
    morning_doc = read(MORNING / "manifest.json", "manifest_sha", pins)
    spec = morning_doc["files"]["features.parquet"]
    path = MORNING / spec["path"]
    c.require(c.file_sha(path) == spec["sha256"], "HURDLE_ALTERNATIVE_MORNING_CARD")
    pins[str(path)] = spec["sha256"]
    cards.append(
        pd.read_parquet(path, columns=[*KEYS, *IDS], filters=[("track_code", "==", 3)])
    )
    identity = pd.concat(cards, ignore_index=True)
    c.require(
        not identity.duplicated(KEYS).any(), "HURDLE_ALTERNATIVE_AMBIGUOUS_IDENTITY"
    )
    return history, identity


def _mean(signal, weight):
    return (signal * weight).sum(axis=1) / (0.65 + weight.sum(axis=1))


def _history_effects(x, hurdle, flat, day):
    hi, age, h = hurdle.previous(x.horse_id, day, 12)
    fi, fage, f = flat.previous(x.horse_id, day, 8)
    rank = hurdle.rows.quality.to_numpy(float)[hi]
    stop = hurdle.rows.result_status.ne("finished").to_numpy(float)[hi]
    fast, slow = (h * np.exp2(-age / life) for life in (70, 235))
    flat_rank = flat.rows.quality.to_numpy(float)[fi]
    flat_fast = f * np.exp2(-fage / 95)
    flat_form = _mean(flat_rank, flat_fast)
    form = _mean(rank, slow)
    variance = _mean((rank - form[:, None]) ** 2, slow)
    early = _mean(rank, fast)
    robust_age = np.where(h[:, 0], age[:, 0], 420).clip(7, 420)
    old_gap = np.where(h[:, 1], age[:, 1] - age[:, 0], 0).clip(0, 380)
    latest_failed = h[:, 0] * stop[:, 0]
    follow_gap = np.where(f[:, 0], fage[:, 0], 420)
    distance_delta = abs(
        hurdle.rows.distance.to_numpy(float)[hi] - x.distance.to_numpy(float)[:, None]
    )
    same_venue = (
        hurdle.rows.venue_code.astype(int).to_numpy()[hi]
        == x.venue.to_numpy(float)[:, None]
    )
    local = slow * np.exp(-distance_delta / 320) * (0.4 + 0.6 * same_venue)
    nearest = np.where(h, distance_delta, 1500).min(axis=1)
    calendar = np.minimum(age % 365, (-age) % 365)
    consistent_gap = np.exp(-abs(age - robust_age[:, None]) / 65)
    short_weight = (
        x.groupby("race_id", sort=False)
        .jump_starts.transform("median")
        .fillna(0)
        .to_numpy(float)
    )
    changes = {
        "rank_trajectory": (
            form,
            early,
            early - form,
            np.sqrt(variance),
            _mean(np.minimum(rank - form[:, None], 0), slow),
        ),
        "stop_recovery": (
            _mean(stop, slow),
            _mean(stop, fast),
            latest_failed * np.exp(-robust_age / 105),
            early * (1 - _mean(stop, fast)) - form,
            latest_failed * (1 + 1 / (1 + short_weight)),
        ),
        "distance_course": (
            np.log1p(local.sum(axis=1)),
            _mean(rank, local),
            _mean((rank - form[:, None]) ** 2, local),
            nearest,
            _mean(rank, local) - form,
        ),
        "flat_transition": (
            flat_form,
            _mean((flat_rank - flat_form[:, None]) ** 2, flat_fast),
            np.log1p(robust_age) - np.log1p(follow_gap),
            flat_form / (1 + h.sum(axis=1)),
            flat_form * form,
        ),
        "campaign_spacing": (
            np.log1p((h & (age <= 120)).sum(axis=1)),
            np.log1p(robust_age) - np.log1p(old_gap),
            _mean(rank, slow * consistent_gap),
            np.log1p(robust_age) * form,
            _mean(rank, slow * np.exp(-calendar / 48)),
        ),
    }
    return changes, hi, age, h, slow, rank, form, latest_failed


def _rivals(hurdle):
    padded = np.full((len(hurdle.rows), 18), -1, dtype=int)
    for offsets in hurdle.rows.groupby("race_id", sort=False).indices.values():
        c.require(len(offsets) <= 18, "HURDLE_ALTERNATIVE_PAST_ROSTER")
        padded[offsets, : len(offsets)] = offsets
    return padded


def _opponents(rows, day, indices, age, valid, rival, follow_day, follow_rank, rank):
    result = np.empty((len(rows), 5))
    for start in range(0, len(rows), 2000):
        sl = slice(start, start + 2000)
        prev = indices[sl, :6]
        matches = rival[prev]
        lined = matches.clip(min=0)
        linked_day = follow_day[lined]
        after = linked_day - (day[sl, None] - age[sl, :6])[:, :, None]
        observed = valid[sl, :6, None] & (matches >= 0) & (matches != prev[:, :, None])
        observed &= (
            (linked_day <= day[sl, None, None] - LAG)
            & (after > 0)
            & (after < 124)
            & np.isfinite(follow_rank[lined])
        )
        weight = observed * np.exp2(-age[sl, :6, None] / 170 - after.clip(0, 124) / 60)
        record = np.nan_to_num(follow_rank[lined])
        ahead = rank[lined] > rank[prev, None]
        beaten = rank[lined] < rank[prev, None]

        def summarize(w):
            return (w * record).sum(axis=(1, 2)) / (3 + w.sum(axis=(1, 2)))

        a, b = summarize(weight * ahead), summarize(weight * beaten)
        result[sl] = np.column_stack(
            (summarize(weight), b, a, b - a, np.log1p(weight.sum(axis=(1, 2))))
        )
    return tuple(result.T)


def _connection_changes(rows, day, hurdle, hi, used, form, failed, pair):
    pair_ids = rows.jockey_id.fillna("") + ":" + rows.trainer_id.fillna("")
    pos, age, valid = pair.previous(pair_ids, day, 18)
    weight = valid * np.exp2(-age / 260)
    mark = pair.rows.quality.to_numpy(float)[pos]
    pair_level = _mean(mark, weight)
    pair_finish = _mean(
        pair.rows.result_status.eq("finished").to_numpy(float)[pos], weight
    )
    trainer = rows.trainer_id.fillna("").astype(str).to_numpy()
    jockey = rows.jockey_id.fillna("").astype(str).to_numpy()
    prev_trainer = hurdle.rows.trainer_id.fillna("").astype(str).to_numpy()[hi[:, 0]]
    prev_jockey = hurdle.rows.jockey_id.fillna("").astype(str).to_numpy()[hi[:, 0]]
    trainer_switch = (
        (trainer != "") & (prev_trainer != "") & (prev_trainer != trainer) & used[:, 0]
    )
    rider_switch = (
        (jockey != "") & (prev_jockey != "") & (prev_jockey != jockey) & used[:, 0]
    )
    found = (
        pd.Series(pair_level)
        .groupby(rows.race_id, sort=False)
        .transform("median")
        .to_numpy()
    )
    coach = (
        (rows.trainer_venue_jump_top3_rate20 - rows.trainer_jump_top3_rate50)
        .fillna(0)
        .to_numpy(float)
    )
    rider = (
        (rows.jockey_venue_jump_rank_score20 - rows.jockey_jump_rank_score50)
        .fillna(0)
        .to_numpy(float)
    )
    experience = rows.jump_starts.fillna(0).to_numpy(float)
    return {
        "jockey_trainer_pair": (
            np.log1p(weight.sum(axis=1)),
            pair_level,
            pair_finish,
            pair_level
            - (
                rows.trainer_jump_rank_score50.fillna(0).to_numpy()
                + rows.jockey_jump_rank_score50.fillna(0).to_numpy()
            )
            / 2,
            pair_level - found,
        ),
        "connection_specialization": (
            coach * np.log1p(rows.trainer_venue_jump_starts.fillna(0).to_numpy(float)),
            rider * np.log1p(rows.jockey_venue_jump_starts.fillna(0).to_numpy(float)),
            coach / (1 + experience),
            rider * rows.jump_last_distance_delta.fillna(0).abs().to_numpy() / 500,
        ),
        "stable_rider_switch": (
            trainer_switch,
            rider_switch,
            rider_switch * np.log1p(experience),
            trainer_switch * form,
            rider_switch * failed,
        ),
    }


class FormProjection:
    def __init__(self, history, cards, horses):
        hurdle = history.loc[history.track_code.eq(3)]
        self.cards = cards
        all_horses = set(horses) | set(hurdle.horse_id)
        expanded = history.loc[history.horse_id.isin(all_horses)]
        full = Ledger(expanded, "horse_id")
        self.jump = Ledger(hurdle, "horse_id")
        self.flat = Ledger(expanded.loc[expanded.track_code.ne(3)], "horse_id")
        valid = hurdle.jockey_id.notna() & hurdle.trainer_id.notna()
        self.pair = Ledger(
            hurdle.loc[valid].assign(pair=lambda x: x.jockey_id + ":" + x.trainer_id),
            "pair",
        )
        self.rival = _rivals(self.jump)
        self.follow_day, self.follow_rank = _later(full, self.jump)

    def project(self, rows):
        x = rows.merge(self.cards, on=KEYS, how="left", validate="one_to_one")
        day = _days(x.race_date)
        changes, hi, age, h, slow, rank, form, failed = _history_effects(
            x, self.jump, self.flat, day
        )
        changes["opponent_followup"] = _opponents(
            x,
            day,
            hi,
            age,
            h,
            self.rival,
            self.follow_day,
            self.follow_rank,
            self.jump.rows.quality.to_numpy(float),
        )
        changes.update(
            _connection_changes(x, day, self.jump, hi, h, form, failed, self.pair)
        )
        relative = pd.Series(form).groupby(x.race_id, sort=False).rank(pct=True)
        info = slow.sum(axis=1)
        coverage = (
            pd.Series(info).groupby(x.race_id, sort=False).transform("mean").to_numpy()
        )
        disagreement = (relative - x.idm_field_percentile).abs().fillna(0.5).to_numpy()
        changes["cohort_uncertainty"] = (
            info,
            form * coverage,
            disagreement,
            relative.to_numpy(float),
            (1 / (1 + info)) * coverage,
        )
        features = {
            name: value
            for family, values in changes.items()
            for name, value in zip(BLOCKS[family], values, strict=True)
        }
        c.require(
            set(features) == {n for names in BLOCKS.values() for n in names}
            and all(
                np.isfinite(np.asarray(v, dtype=float)).all() for v in features.values()
            ),
            "HURDLE_ALTERNATIVE_NUMERIC",
        )
        return rows.assign(**features)


def prepare(training_rows, official_rows, pins):
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    history, cards = _read_inputs(pins)
    book = FormProjection(
        history, cards, set(training_rows.horse_id) | set(official_rows.horse_id)
    )
    return book.project(training_rows), book.project(official_rows)
