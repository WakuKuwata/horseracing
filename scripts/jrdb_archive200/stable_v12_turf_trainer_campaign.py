"""Compare career and trainer campaign features against current odds-free turf v12."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import native_person_id
from threadpoolctl import threadpool_limits

from . import stable_v12_expanded_morning as expanded
from . import stable_v12_turf_juvenile_lineage as anchor

p, common, v10 = anchor.p, anchor.c, anchor.v10
KEYS, HEADS, METRICS = anchor.keys, anchor.heads, anchor.metrics
LAG, SPELL = anchor.LAG, 84
RAW = ("track_code", "distance", "finish_order", "abnormal_code", "trainer_id")
CARD = ("trainer_id", "distance", "age")
FAMILIES = (
    "phase_context",
    "return_history",
    "within_spell_progress",
    "stable_phase",
    "stable_phase_distance",
    "stable_second_start",
    "return_context",
    "stable_and_horse",
    "all_campaign_signals",
)
SCOPES = ("all", "short", "middle", "long", "campaign", "young", "stable_support")
HOLDOUTS = ("2025", "2026", "morning_original", "morning_additional")


def _formal(member):
    pub = v10.publisher
    day = member.day
    offsets = {f.name: f for f in pub.LAYOUT.fields}
    records, rejected, _ = pub.split_records(member.raw, pub.LAYOUT.data_length)
    common.require(not rejected, "TURF_CAMPAIGN_SED_FRAMING")
    stamp = day.strftime("%Y%m%d").encode()
    rows = []
    for line, _, raw in records:
        rid = pub.race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        common.require(raw[18:26] == stamp, "TURF_CAMPAIGN_SED_DATE")
        track, distance, rank, status, trainer = (
            pub.decode_field(raw, offsets[col], line)
            for col in (*RAW[:-1], "trainer_code")
        )
        if track not in (1, 2) or not (
            status in (0, 3, 4, 5, 6) or (status is None and (rank or 0) > 0)
        ):
            continue
        horse = pub.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=day.year
        )
        rows.append(
            (
                day.isoformat(),
                rid,
                horse,
                int(raw[8:10]),
                track,
                distance,
                rank,
                status,
                native_person_id("trainer", trainer),
            )
        )
    return pd.DataFrame(rows, columns=[*KEYS, *RAW])


def _trip(x):
    return np.digitize(x, [1401, 2001])


def _days(x):
    return x.to_numpy(dtype="datetime64[D]").astype("int64")


def _phase(data, days):
    groups = data.horse_id
    start = data.groupby("horse_id", sort=False).cumcount()
    previous = pd.Series(days, index=data.index).groupby(groups, sort=False).shift()
    previous_spell = (
        start.where(days - previous >= SPELL).groupby(groups, sort=False).ffill()
    )
    return (start - previous_spell).clip(upper=4).fillna(-1).to_numpy(np.int8)


def _horse_reference(data, days, quality):
    """Residualize a stable's prior outcomes against that horse's strictly older turf runs."""
    inputs = pd.DataFrame(
        {"day": days, "rank": np.where(data.track_code.eq(1), quality, np.nan)}
    )
    previous = inputs.groupby(data.horse_id, sort=False)
    total, weights = np.zeros(len(data)), np.zeros(len(data))
    for i in range(1, 7):
        lag = previous.shift(i)
        age = days - lag.day.to_numpy()
        ok = (age >= LAG) & np.isfinite(lag["rank"].to_numpy())
        gain = np.where(
            ok, np.exp2(-np.maximum(np.nan_to_num(age, nan=0.0), 0.0) / 240), 0.0
        )
        total += gain * lag["rank"].fillna(0).to_numpy()
        weights += gain
    return (total + 1.0) / (weights + 2.0)


class CampaignHistory:
    def __init__(self, raw):
        data = raw.sort_values(
            ["horse_id", "race_date", "race_id", "horse_number"], kind="stable"
        )
        data = data.reset_index(drop=True)
        common.require(not data.duplicated(KEYS).any(), "TURF_CAMPAIGN_DUPLICATE_RAW")
        self.days = _days(data.race_date)
        self.track = data.track_code.to_numpy(int)
        self.trip = _trip(data.distance.to_numpy(float))
        self.phase = _phase(data, self.days)
        roster = (
            data.groupby("race_id", sort=False)
            .horse_number.transform("size")
            .to_numpy(float)
        )
        ranks = data.finish_order.to_numpy(float, na_value=np.nan)
        valid = (
            (ranks >= 1)
            & (ranks <= roster)
            & ~data.abnormal_code.isin((3, 4)).to_numpy()
        )
        self.quality = np.where(valid, 1 - (ranks - 1) / np.maximum(roster - 1, 1), 0.0)
        self.residual = self.quality - _horse_reference(data, self.days, self.quality)
        self.horses = data.groupby("horse_id", sort=False).indices
        use = data.track_code.eq(1).to_numpy() & data.trainer_id.notna().to_numpy()
        stable = pd.DataFrame(
            {
                "trainer_id": data.loc[use, "trainer_id"].astype(object),
                "phase": self.phase[use].astype(int),
                "trip": self.trip[use],
                "day": self.days[use] + LAG,
            }
        )
        self.epoch = int(self.days.min())
        weight = np.exp2((stable.day.to_numpy() - self.epoch) / 300)
        stable = stable.assign(w=weight, r=weight * self.residual[use])
        self.books = {}
        for context in (
            ("trainer_id",),
            ("trainer_id", "phase"),
            ("trainer_id", "phase", "trip"),
        ):
            daily = (
                stable.groupby([*context, "day"], sort=False)[["w", "r"]]
                .sum()
                .reset_index()
            )
            daily = daily.sort_values("day", kind="stable")
            daily[["w", "r"]] = daily.groupby(list(context), sort=False)[
                ["w", "r"]
            ].cumsum()
            self.books[context] = daily.astype({"trainer_id": object})

    def _stable_skill(self, cards, context, prior):
        known = cards.trainer_id.notna()
        query = (
            cards.loc[known, [*context, "day"]].sort_values("day", kind="stable").copy()
        )
        result = np.zeros((len(cards), 2))
        if query.empty:
            return result
        query["trainer_id"] = query.trainer_id.astype(object)
        found = pd.merge_asof(query, self.books[context], by=list(context), on="day")
        decay = np.exp2((self.epoch - query.day.to_numpy()) / 300)
        support = found.w.fillna(0.0).to_numpy() * decay
        total = found.r.fillna(0.0).to_numpy() * decay
        result[query.index, 0] = total / (prior + support)
        result[query.index, 1] = support
        return result

    def query(self, rows):
        rows = rows.reset_index(drop=True)
        days = _days(rows.race_date)
        trips = _trip(rows.distance.to_numpy(float))
        phase, gap = np.full(len(rows), -1), np.full(len(rows), 84)
        # Columns are recent turf quality, last-run change, expected phase quality,
        # phase support, early-spell residual, and same-distance phase deviation.
        personal = np.zeros((len(rows), 6))
        for i, (horse, day, trip) in enumerate(
            zip(rows.horse_id, days, trips, strict=True)
        ):
            starts = self.horses.get(horse)
            if starts is None:
                continue
            seen = np.searchsorted(self.days[starts], day - LAG, side="right")
            if not seen:
                continue
            last = starts[seen - 1]
            gap[i] = day - self.days[last]
            if gap[i] >= SPELL:
                phase[i] = 0
            elif self.phase[last] >= 0:
                phase[i] = min(4, self.phase[last] + 1)
            window = starts[max(0, seen - 26) : seen]
            turf = window[self.track[window] == 1]
            if not len(turf):
                continue
            w = np.exp2((self.days[turf] - day) / 380)
            recent = float((w @ self.quality[turf] + 1.0) / (w.sum() + 2.0)) - 0.5
            support = (
                self.phase[turf] == phase[i]
                if phase[i] >= 0
                else np.zeros(len(turf), bool)
            )
            local = support & (self.trip[turf] == trip)
            specific = (
                w[support]
                @ self.residual[turf][support]
                / (float(w[support].sum()) + 2.0)
            )
            by_trip = (
                w[local] @ self.residual[turf][local] / (float(w[local].sum()) + 2.0)
            )
            recent_delta = self.quality[turf[-1]] - 0.5 - recent
            early = (self.phase[turf] >= 0) & (self.phase[turf] <= 2)
            early_result = (
                w[early] @ self.residual[turf][early] / (float(w[early].sum()) + 2.0)
            )
            personal[i] = (
                recent,
                recent_delta,
                specific,
                w[support].sum(),
                early_result,
                by_trip,
            )
        info = pd.DataFrame(
            {"trainer_id": rows.trainer_id, "day": days, "phase": phase, "trip": trips}
        )
        stable = self._stable_skill(info, ("trainer_id",), 14.0)
        phase_skill = self._stable_skill(info, ("trainer_id", "phase"), 8.0)
        route_skill = self._stable_skill(info, ("trainer_id", "phase", "trip"), 7.0)
        comparison = self._stable_skill(
            info.assign(phase=0), ("trainer_id", "phase"), 8.0
        )
        return phase, gap, personal, stable, phase_skill, route_skill, comparison


def _design(panel, card, history):
    phase, gap, personal, stable, phased, distance, initial = history
    ranks = anchor.H.incumbent.previous.form._standardize
    observed = phase >= 0
    returning, second, third = (phase == k for k in (0, 1, 2))
    age = card.age.to_numpy(float, na_value=np.nan)
    trip = card.distance.to_numpy(float, na_value=np.nan)
    maturity = np.clip(np.nan_to_num(age - 4.0), -2, 5)
    age_three = age <= 3
    support = phased[:, 1] >= 3
    stable_effect = (phased[:, 0] - stable[:, 0]) * observed
    trip_effect = (distance[:, 0] - phased[:, 0]) * observed
    log_gap = np.log1p(gap.clip(7, 600)) - np.log1p(50)
    recent, change, reaction, previous, early, own_trip = personal.T
    pieces = {
        "phase_context": np.column_stack([returning, second, third, observed, log_gap]),
        "return_history": np.column_stack(
            [reaction, returning * reaction, second * reaction, np.log1p(previous)]
        ),
        "within_spell_progress": np.column_stack(
            [change * second, change * third, recent * second, early, early * third]
        ),
        "stable_phase": np.column_stack(
            [
                stable_effect,
                stable_effect * returning,
                stable_effect * second,
                stable_effect * third,
                np.log1p(phased[:, 1]),
            ]
        ),
        "stable_phase_distance": np.column_stack(
            [
                trip_effect,
                trip_effect * returning,
                trip_effect * second,
                trip_effect * third,
                own_trip,
            ]
        ),
        "stable_second_start": np.column_stack(
            [
                second * (phased[:, 0] - initial[:, 0]),
                second * stable_effect * change,
                second * reaction,
                third * stable_effect,
            ]
        ),
        "return_context": np.column_stack(
            [
                returning * log_gap,
                returning * maturity,
                second * age_three,
                returning * recent,
                third * age_three,
            ]
        ),
        "stable_and_horse": np.column_stack(
            [
                stable_effect * reaction,
                trip_effect * recent,
                stable_effect * age_three,
                second * stable_effect * early,
                reaction,
                stable_effect,
            ]
        ),
    }
    pieces["all_campaign_signals"] = np.column_stack(list(pieces.values()))
    x = {key: ranks(pd.DataFrame(design), panel) for key, design in pieces.items()}
    field_distance = trip[panel.starts]
    n = panel.sizes
    gates = dict(
        zip(
            SCOPES,
            (
                np.ones(len(n), bool),
                field_distance <= 1400,
                (field_distance > 1400) & (field_distance <= 2000),
                field_distance > 2000,
                np.add.reduceat(returning | second | third, panel.starts) >= 0.35 * n,
                np.add.reduceat(age_three, panel.starts) >= 0.6 * n,
                np.add.reduceat(support, panel.starts) >= 0.6 * n,
            ),
            strict=True,
        )
    )
    return x, gates


def _setup(pins):
    active, baseline, _, cards, _, _, _, clocks, coefficients, _ = anchor._inputs(pins)
    history = p.forecast.dirt.t.HISTORY
    registration = anchor._seal(
        p.ROOT / v10.STUDY / "registration.json", "registration_sha", pins
    )
    ids = pd.read_parquet(
        anchor._checked(
            history, registration["code_and_input_sha"][str(history)], pins
        ),
        columns=[*KEYS, "trainer_id"],
        filters=[("track_code", "==", 1)],
    )
    cards = cards.merge(ids, on=KEYS, validate="one_to_one")
    release = anchor.serving.artifact_root(anchor.ROOT) / "release/manifest.json"
    meta = anchor._seal(release, "release_sha", pins)
    path = release.with_name("form.parquet")
    raw = pd.read_parquet(
        anchor._checked(path, meta["files"][path.name], pins), columns=[*KEYS, *RAW]
    )
    loaded = {}
    archive = CampaignHistory(raw)
    for (surface, split), panel in p._prepared():
        if surface != "turf" or split == "morning":
            continue
        card = panel.rows[KEYS].merge(cards, on=KEYS, validate="one_to_one")
        common.require(
            card.track_code.eq(1).all() and card.distance.gt(0).all(),
            "TURF_CAMPAIGN_HISTORICAL_CARD",
        )
        base = anchor.replay._incumbent(
            panel,
            anchor.H._design(panel, card, clocks)[0][v10.RECIPE["family"]],
            coefficients,
        )
        if split in ("2025", "2026"):
            expected = baseline["holdouts"][split]
            common.require(
                len(base.sizes) == expected["races"]
                and all(
                    abs(
                        base.base[key][0].sum() / base.base[key][1].sum()
                        - expected["candidate"][key]
                    )
                    < 1e-12
                    for key in METRICS
                ),
                "TURF_CAMPAIGN_ARCHIVE_PARITY",
            )
        loaded[split] = (base, *(_design(base, card, archive.query(card))))
    panel, morning, additional, receipts = expanded.load("turf", pins)
    formal_frames, books, pieces = {}, {}, []
    for stamp, group in morning.groupby("race_date", sort=True):
        day, cutoff = (
            date.fromisoformat(stamp),
            datetime.fromisoformat(receipts[stamp]["cutoff"]),
        )
        common.require(
            datetime.fromisoformat(meta["archive_ready_at"]) <= cutoff,
            "TURF_CAMPAIGN_ARCHIVE_CLOCK",
        )
        formal = v10.publisher._recent(day - timedelta(days=LAG), cutoff)
        ref = [v10.publisher.morning.reference(member) for member in formal]
        common.require(
            ref == receipts[stamp]["formal_sed"], "TURF_CAMPAIGN_FORMAL_RECEIPT"
        )
        key = tuple(item["member_sha256"] for item in ref)
        if key and key not in books:
            for digest, member in zip(key, formal, strict=True):
                if digest not in formal_frames:
                    formal_frames[digest] = _formal(member)
            supplement = pd.concat(
                [formal_frames[digest] for digest in key], ignore_index=True
            )
            common.require(
                supplement.race_date.gt(raw.race_date.max()).all(),
                "TURF_CAMPAIGN_DUPLICATE_EDITION",
            )
            books[key] = CampaignHistory(
                pd.concat([raw, supplement], ignore_index=True)
            )
        h = books[key] if key else archive
        raw_data = h.query(group)
        injected = group.assign(
            win_odds=804.0, place_low=1.2, place_high=230.0, market_rank=1
        )
        altered = h.query(injected)
        for left, right in zip(raw_data, altered, strict=True):
            np.testing.assert_array_equal(left, right)
        pieces.append(raw_data)
    data = tuple(np.concatenate(values) for values in zip(*pieces, strict=True))
    x, gates = _design(panel, morning, data)
    loaded["morning"] = (panel, x, gates)
    return active, loaded, additional, receipts


def _score(panel, revised, masks, rule, period):
    gate = masks[rule["scope"]]
    proof, pairs = anchor.replay._outcomes(panel, revised, masks, rule, period)
    if not gate.any():
        return proof, pairs
    loss = np.square(revised[:, 0] - panel.rows.win.to_numpy(float)) - np.square(
        panel.p[:, 0] - panel.rows.win.to_numpy(float)
    )
    proof["winner_brier_delta"] = float(loss[gate[panel.races]].mean())
    proof["all_fields_delta"] = {
        m: float((n - panel.base[m][0]).sum() / d.sum())
        for m, (n, d) in p.accuracy._events(panel.rows, revised, panel.labels).items()
        if m in METRICS
    }
    return proof, pairs


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): common.file_sha(Path(path))
        for path in (__file__, anchor.__file__, v10.__file__)
    }
    active, loaded, additional, receipts = _setup(pins)
    rules = {
        common.digest(r): r
        for r in (
            {"family": f, "penalty": n, "share": s, "scope": g}
            for f, n, s, g in product(
                FAMILIES, (0.04, 0.15, 0.45), (0.2, 0.45, 0.7), SCOPES
            )
        )
    }
    reg = common.seal(
        {
            "active_v12_release_sha": active["release_sha"],
            "source_sha": pins,
            "rules": rules,
            "fit": "2023",
            "select": "2024",
            "checks": HOLDOUTS,
            "cutoff_days": LAG,
            "spell_gap_days": SPELL,
            "saved_cutoffs": receipts,
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    fit_panel, fit_design, _ = loaded["2023"]
    fit = {
        (f, n): anchor.prior.residual._fit(fit_panel, fit_design[f], n)
        for f, n in sorted({(r["family"], r["penalty"]) for r in rules.values()})
    }
    train = loaded["2024"]
    dev = train[0]
    board = {}
    for key, revised in anchor.prior._forecast(*train, fit, rules):
        gate = train[2][rules[key]["scope"]]
        events = p.accuracy._events(dev.rows, revised, dev.labels)
        board[key] = [
            float(events[m][0][gate].sum() / dev.base[m][0][gate].sum() - 1)
            for m in METRICS
        ]

    def order(k):
        return max(board[k]), sum(board[k]), k

    frozen = {
        min((key for key, rule in rules.items() if rule[label] == name), key=order)
        for label, items in (("family", FAMILIES), ("scope", SCOPES))
        for name in items
    }
    locked = {k: rules[k] for k in sorted(frozen)}
    coef_file = store.write_json(
        "coefficients.json",
        {f"{f}/{n}": value.tolist() for (f, n), value in fit.items()},
    )
    selection = common.seal(
        {
            "registration_sha": reg["registration_sha"],
            "frozen": locked,
            "priority_2024": min(frozen, key=order),
            "coefficients_sha": common.file_sha(coef_file),
            "development": board,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    results, vectors, paired = {}, [], {}
    for name in ("2025", "2026", "morning"):
        panel, design, gates = loaded[name]
        for key, revised in anchor.prior._forecast(panel, design, gates, fit, locked):
            rule = locked[key]
            results.setdefault(key, {})
            paired.setdefault(key, {})
            if name == "morning":
                exports = {
                    f"{label}_{head}": y[:, i]
                    for label, y in (("v12", panel.p), ("candidate", revised))
                    for i, head in enumerate(HEADS)
                }
                vectors.append(
                    panel.rows[KEYS].assign(
                        candidate=key,
                        extension=additional[panel.races],
                        applied=gates[rule["scope"]][panel.races],
                        **exports,
                    )
                )
                for period, rows in (
                    ("morning_original", ~additional),
                    ("morning_additional", additional),
                    ("morning_all", np.ones_like(additional)),
                ):
                    separated = {g: v & rows for g, v in gates.items()}
                    proof, paired_days = _score(
                        panel, revised, separated, rule, "morning"
                    )
                    proof["cohort_races"] = int(rows.sum())
                    proof["all_fields_delta"] = {
                        m: float(
                            (n[rows] - panel.base[m][0][rows]).sum() / d[rows].sum()
                        )
                        for m, (n, d) in p.accuracy._events(
                            panel.rows, revised, panel.labels
                        ).items()
                        if m in METRICS
                    }
                    results[key][period], paired[key][period] = proof, paired_days
            else:
                results[key][name], paired[key][name] = _score(
                    panel, revised, gates, rule, name
                )
    forecast = store.write_parquet(
        "morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
    )
    daily = store.write_json("paired-days.json", paired)

    def passes(row, periods):
        return all(
            row[k]["delta"] and max(row[k]["delta"].values()) < 0 for k in periods
        )

    good = [key for key, row in results.items() if passes(row, HOLDOUTS)]
    original = [key for key, row in results.items() if passes(row, HOLDOUTS[:-1])]
    report = common.seal(
        {
            "release_sha": active["release_sha"],
            "same_day_odds_used": False,
            "quote_mutation_invariant": True,
            "registration_sha": reg["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "rules_screened": len(rules),
            "rules_frozen": len(locked),
            "frozen_rules": locked,
            "passes_all": good,
            "passes_before_added": original,
            "results": results,
            "morning_vectors_sha": common.file_sha(forecast),
            "paired_days_sha": common.file_sha(daily),
            "coverage": {
                name: {
                    "races": len(v[0].sizes),
                    "runners": len(v[0].rows),
                    "scopes": {k: int(g.sum()) for k, g in v[2].items()},
                }
                for name, v in loaded.items()
            },
            "limitations": [
                "Historical pre-race cards are retrospective.",
                "Both saved morning groups share previously studied race days.",
                "The extra set contains only nine turf fields.",
            ],
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)
    print(
        "Turf totals",
        len(rules),
        len(locked),
        "passes",
        good,
        "before additional",
        original,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
