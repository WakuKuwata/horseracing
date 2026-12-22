"""Score class-verified collateral dirt form with a D−7 result cutoff against v12."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v11_dirt_race_setup as setup
from . import stable_v12_dirt_bloodline as base
from . import stable_v12_dirt_workload as workload
from . import stable_v12_expanded_morning as expanded

p, publisher, common = base.p, base.publisher, base.common
KEYS, HEADS, METRICS, LAG = base.KEYS, base.HEADS, base.METRICS, base.LAG
RAW = ("distance", "track_code", "finish_order", "finish_time")
CLASS = ("joken_code", "grade_code")
FAMILIES = (
    "next_result",
    "improvement_over_prior",
    "class_confirmation",
    "fast_followup",
    "rivals_behind",
    "rivals_ahead",
    "local_distance",
    "winner_performance",
    "combined",
)
SCOPES = (
    "observed",
    "sprint",
    "middle",
    "long",
    "newcomers",
    "competitive",
    "high_coverage",
)
PENALTIES, SHARES = (0.02, 0.10, 0.30), (0.15, 0.35, 0.65)
PERIODS = ("2025", "2026", "morning_original", "morning_additional", "morning_all")


def _formal(member):
    """Carry class from the same formal SED member as the finishing order."""
    raw = publisher._result_fields(member)[0]
    day = member.day
    offsets = {field.name: field for field in publisher.LAYOUT.fields}
    records, rejected, _ = publisher.split_records(
        member.raw, publisher.LAYOUT.data_length
    )
    common.require(not rejected, "DIRT_COLLATERAL_SED_RECORD")
    extras = []
    for line, _, bits in records:
        rid = publisher.race_id_from_key(bits[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        common.require(
            bits[18:26] == day.strftime("%Y%m%d").encode(), "DIRT_COLLATERAL_SED_DATE"
        )
        horse = publisher.horse_id_from_blood_no(
            bits[10:18].decode("ascii"), race_year=day.year
        )
        grade = tuple(publisher.decode_field(bits, offsets[k], line) for k in CLASS)
        extras.append((day.isoformat(), rid, horse, int(bits[8:10]), *grade))
    class_codes = pd.DataFrame(extras, columns=[*KEYS, *CLASS])
    class_codes["joken_code"] = class_codes.joken_code.astype("string")
    return raw[[*KEYS, *RAW]].merge(
        class_codes, on=KEYS, how="left", validate="one_to_one"
    )


def _ledger(form):
    """Prepare preceding and subsequent same-surface starts for point-in-time queries."""
    f = form.loc[form.track_code.eq(2)].sort_values(
        ["race_date", "race_id", "horse_number"], kind="stable"
    )
    common.require(
        not f.duplicated(KEYS).any() and f.horse_id.notna().all(),
        "DIRT_COLLATERAL_LEDGER_KEYS",
    )
    f = f.reset_index(drop=True)
    day = pd.to_datetime(f.race_date).map(pd.Timestamp.toordinal).to_numpy(int)
    starts = np.r_[
        0, np.flatnonzero(f.race_id.to_numpy()[:-1] != f.race_id.to_numpy()[1:]) + 1
    ]
    ends = np.r_[starts[1:], len(f)]
    sizes = ends - starts
    common.require(sizes.max() <= 18, "DIRT_COLLATERAL_RACE_SIZE")
    field = np.repeat(np.arange(len(starts)), sizes)
    count = sizes[field]
    horse_codes = pd.Index(f.horse_id.unique())
    horse = horse_codes.get_indexer(f.horse_id)
    order = f.finish_order.to_numpy(float, na_value=np.nan)
    grade = setup.class_codes._grade(f).to_numpy(float, na_value=np.nan)
    distance = f.distance.to_numpy(float, na_value=np.nan)
    good = (order >= 1) & (order <= count)
    merit = np.where(good, 0.5 - (order - 1) / np.maximum(1, count - 1), np.nan)
    elapsed = f.finish_time.to_numpy(float, na_value=np.nan)
    clock = pd.Series(
        np.where(
            good & (elapsed > 40) & (elapsed < 270), elapsed * 1000 / distance, np.nan
        )
    )
    clock = (
        ((clock.groupby(field).transform("median") - clock) / 4)
        .clip(-1.5, 1.5)
        .to_numpy()
    )
    chronology = np.lexsort((day, horse))
    packed = horse[chronology] * 1_000_000 + day[chronology]
    common.require((np.diff(packed) > 0).all(), "DIRT_COLLATERAL_HORSE_DAY")
    follow = np.full((len(f), 2), -1, dtype=np.int32)
    prior = np.full((len(f), 2), -1, dtype=np.int32)
    for offset in (1, 2):
        valid = horse[chronology[:-offset]] == horse[chronology[offset:]]
        first, second = chronology[:-offset][valid], chronology[offset:][valid]
        follow[first, offset - 1] = second
        prior[second, offset - 1] = first
    priors = np.where(prior >= 0, merit[np.maximum(prior, 0)], np.nan)
    before = np.nansum(priors, axis=1) / (1 + np.isfinite(priors).sum(axis=1))
    return (
        horse_codes,
        horse,
        day,
        starts[field],
        count,
        chronology,
        packed,
        follow,
        order,
        grade,
        distance,
        merit,
        clock,
        before,
    )


def _project(cards, ledger):
    (
        horse_codes,
        horse,
        race_day,
        starts,
        size,
        seq,
        sorted_day,
        follow,
        order,
        grade,
        distance,
        merit,
        clock,
        before,
    ) = ledger
    focal = horse_codes.get_indexer(cards.horse_id)
    today = pd.to_datetime(cards.race_date).map(pd.Timestamp.toordinal).to_numpy(int)
    trip = cards.distance.to_numpy(float, na_value=np.nan)
    target_grade = setup.class_codes._grade(cards).to_numpy(float, na_value=np.nan)
    features = np.zeros((len(cards), 24))
    for begin in range(0, len(cards), 1200):
        end = min(begin + 1200, len(cards))
        index = slice(begin, end)
        subject = focal[index]
        cutoff = today[index] - LAG
        past_location = np.searchsorted(
            sorted_day, subject * 1_000_000 + cutoff, side="right"
        )[:, None] - np.arange(1, 5)
        matches = seq[np.clip(past_location, 0, len(seq) - 1)]
        age = today[index, None] - race_day[matches]
        valid_match = (
            (past_location >= 0)
            & (subject[:, None] == horse[matches])
            & (age >= LAG)
            & (age <= 540)
            & np.isfinite(merit[matches])
        )
        h = starts[matches, None] + np.arange(18)
        peers = np.minimum(h, len(follow) - 1)
        peer_valid = (
            (np.arange(18) < size[matches, None])
            & valid_match[:, :, None]
            & (horse[peers] != subject[:, None, None])
            & np.isfinite(merit[peers])
        )
        subsequent = follow[peers]
        observed_run = np.maximum(subsequent, 0)
        gap = race_day[observed_run] - race_day[peers, None]
        available = (
            peer_valid[:, :, :, None]
            & (subsequent >= 0)
            & (gap >= 1)
            & (gap <= 150)
            & (race_day[observed_run] <= cutoff[:, None, None, None])
            & np.isfinite(merit[observed_run])
        )
        known_level = np.isfinite(grade[observed_run]) & np.isfinite(grade[peers, None])
        up = np.where(
            known_level, np.clip(grade[observed_run] - grade[peers, None], -2, 2), 0
        )
        rank = merit[observed_run]
        weight = np.where(available, np.exp(-gap / 110), 0.0)

        def flow(values, gates=True):
            use = available & gates & np.isfinite(values)
            w = np.where(use, weight, 0.0)
            # Each past field is shrunk independently so a field with many rematches does not dominate.
            return np.sum(w * np.where(use, values, 0), axis=(-2, -1)) / (
                2.5 + w.sum(axis=(-2, -1))
            )

        behind = (order[peers] > order[matches, None])[..., None]
        ahead = (order[peers] < order[matches, None])[..., None]
        finish_top = (order[observed_run] <= 3).astype(float)
        confirmed = finish_top - 3 / np.maximum(size[observed_run], 3)
        superior = (grade[observed_run] >= grade[peers, None]) & known_level
        comparable = (
            np.abs(distance[observed_run] - trip[index, None, None, None]) <= 240
        )
        target_class = grade[observed_run] >= target_grade[index, None, None, None]
        summary = np.stack(
            (
                flow(rank),
                flow(rank - before[peers, None]),
                flow(rank + 0.13 * up, known_level),
                flow(confirmed, superior),
                flow(rank, gap <= 60),
                flow(rank, behind),
                flow(rank, ahead),
                flow(rank + 0.1 * up, comparable),
                flow(confirmed, target_class),
                flow(clock[observed_run]),
            ),
            axis=-1,
        )
        age_weight = np.where(valid_match, np.exp2(-age / 155), 0)
        average = np.sum(summary * age_weight[..., None], axis=1) / (
            0.65 + age_weight.sum(axis=1, keepdims=True)
        )
        latest = summary[:, 0]
        coverage = np.sum(available.any(axis=-1), axis=(1, 2))
        graded = np.sum((available & known_level).any(axis=-1), axis=(1, 2))
        valid_rank = np.where(valid_match, merit[matches], 0.0)
        difference = np.sum(virtual_weight := age_weight * (valid_rank + 0.5), axis=1)
        reinforced = np.sum(summary[:, :, 0] * virtual_weight, axis=1) / (
            0.65 + age_weight.sum(axis=1)
        )
        features[index] = np.column_stack(
            (
                average,
                latest,
                np.log1p(coverage),
                np.log1p(graded),
                difference,
                reinforced,
            )
        )
    return features


def _design(panel, cards, x):
    overall, delta, higher, hit, fast, behind, ahead, near, matched, clock = x[:, :10].T
    (
        last,
        last_delta,
        last_higher,
        last_hit,
        last_fast,
        last_behind,
        last_ahead,
        last_near,
        last_matched,
        last_clock,
    ) = x[:, 10:20].T
    support, graded, own, reinforced = x[:, -4:].T
    relative = np.log(np.maximum(panel.sizes[panel.races] * panel.p[:, 0], 1e-9)).clip(
        -2, 2
    )
    families = {
        "next_result": (overall, last, clock, last_clock, fast * own),
        "improvement_over_prior": (
            delta,
            last_delta,
            delta * relative,
            last_delta - delta,
        ),
        "class_confirmation": (
            higher,
            hit,
            matched,
            last_higher,
            last_hit,
            last_matched,
            graded * higher,
        ),
        "fast_followup": (fast, last_fast, fast - overall, last_fast - last),
        "rivals_behind": (behind, last_behind, behind * own, reinforced),
        "rivals_ahead": (ahead, last_ahead, ahead - behind, relative * ahead),
        "local_distance": (near, last_near, near - overall, matched * near),
        "winner_performance": (reinforced, overall * own, higher * own, behind * delta),
    }
    families["combined"] = (
        overall,
        delta,
        higher,
        hit,
        fast,
        behind,
        ahead,
        near,
        matched,
        clock,
        last,
        last_delta,
        last_higher,
        last_behind,
        last_near,
        reinforced,
    )
    normalize = base.research.old.transfer._standardize
    matrices = {
        name: normalize(pd.DataFrame(np.column_stack(cols)), panel)
        for name, cols in families.items()
    }
    trip = cards.distance.to_numpy(float, na_value=np.nan)[panel.starts]
    level = setup.class_codes._grade(cards).to_numpy(float, na_value=np.nan)[
        panel.starts
    ]
    supported = support > 0
    support_share = np.add.reduceat(supported, panel.starts) / panel.sizes
    observed = support_share >= 0.35
    scopes = {
        "observed": observed,
        "sprint": observed & (trip <= 1400),
        "middle": observed & (trip > 1400) & (trip <= 1800),
        "long": observed & (trip > 1800),
        "newcomers": observed & (level <= 1),
        "competitive": observed & (level >= 2),
        "high_coverage": support_share >= 0.75,
    }
    return matrices, scopes


def _prepare(pins):
    (
        active,
        before,
        now,
        cards,
        _,
        _,
        signed,
        _,
        coefficient,
        draw,
        pace,
        ratings,
        known,
        history,
    ) = base._setup()
    pins.update(known)
    raw_path = base.research.old.ARCHIVE.with_name("form.parquet")
    raw = pd.read_parquet(
        base.ref_verify(raw_path, history["files"][raw_path.name], pins),
        columns=[*KEYS, *RAW],
    )
    class_path = p.forecast.dirt.t.HISTORY
    class_data = pd.read_parquet(
        base.ref_verify(class_path, pins[str(class_path)], pins),
        columns=[*KEYS, *CLASS],
    )
    raw = raw.merge(class_data, on=KEYS, how="left", validate="one_to_one")
    raw["joken_code"] = raw.joken_code.astype("string")
    ledger = _ledger(raw)
    inputs, coverage = {}, {}
    for (surface, period), original in p._prepared():
        if surface != "dirt" or period == "morning":
            continue
        card = original.rows[KEYS].merge(
            cards, on=KEYS, how="left", validate="one_to_one"
        )
        card = card.merge(
            class_data[KEYS + ["grade_code"]],
            on=KEYS,
            how="left",
            validate="one_to_one",
        )
        panel = workload._panel(
            original,
            card,
            period,
            signed,
            before,
            now,
            coefficient,
            draw,
            pace,
            ratings,
        )
        x = _project(card, ledger)
        inputs[period] = (
            panel,
            *_design(panel, card, x),
            np.ones(len(panel.sizes), bool),
        )
        coverage[period] = {
            "races": len(panel.sizes),
            "runner_matches": int((x[:, -4] > 0).sum()),
        }
        print(period, coverage[period], flush=True)
    panel, card, extra, receipts = expanded.load("dirt", pins)
    early_projections = []
    previous = {}
    for stamp, block in card.groupby("race_date", sort=False):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
        members = publisher._recent(day - timedelta(days=LAG), cutoff)
        refs = [publisher.morning.reference(m) for m in members]
        common.require(
            refs == receipts[stamp]["formal_sed"], "DIRT_COLLATERAL_SAVED_HISTORY"
        )
        fingerprints = tuple(ref["member_sha256"] for ref in refs)
        if fingerprints not in previous:
            fresh = [_formal(m) for m in members]
            previous[fingerprints] = (
                _ledger(pd.concat([raw, *fresh], ignore_index=True))
                if fresh
                else ledger
            )
        early_projections.append(_project(block, previous[fingerprints]))
    x = np.concatenate(early_projections)
    design, eligible = _design(panel, card, x)
    mutated = card.assign(
        win_odds=2, place_odds=1.5, ref_win=3, ref_place=4, popularity=100
    )
    second_design, second_gate = _design(panel, mutated, x)
    for group, repeated in ((design, second_design), (eligible, second_gate)):
        for key in group:
            np.testing.assert_array_equal(group[key], repeated[key])
    for name, mask in (
        ("morning_original", ~extra),
        ("morning_additional", extra),
        ("morning_all", np.ones_like(extra)),
    ):
        inputs[name] = panel, design, eligible, mask
        coverage[name] = {
            "races": int(mask.sum()),
            "runner_matches": int((x[mask[panel.races], -4] > 0).sum()),
        }
        print(name, coverage[name], flush=True)
    return active, inputs, receipts, coverage


def _events(panel, prob):
    events = p.accuracy._events(panel.rows, prob, panel.labels)
    truth = panel.rows.win.to_numpy(float)
    return {
        **events,
        "win_brier": (
            np.add.reduceat((prob[:, 0] - truth) ** 2, panel.starts),
            panel.sizes,
        ),
    }


def _metrics(events, anchor, mask, days, detailed):
    summary = {}
    for metric in (*METRICS, "win_brier"):
        numerator, denominator = events[metric]
        old_num = anchor[metric][0]
        exposure = denominator[mask].sum()
        if exposure == 0:
            summary[metric] = {"delta": None, "relative": None}
            continue
        old_loss = old_num[mask].sum()
        delta = (numerator - old_num)[mask]
        value = {
            "delta": float(delta.sum() / exposure),
            "relative": float(delta.sum() / max(old_loss, 1e-12)),
        }
        if detailed:
            value["by_day"] = {
                day: [
                    float(delta[days[mask] == day].sum()),
                    int(denominator[mask][days[mask] == day].sum()),
                ]
                for day in sorted(set(days[mask]))
            }
            if len(value["by_day"]) >= 2:
                actual = np.array(list(value["by_day"].values()))
                g = np.random.default_rng(18099).integers(
                    0, len(actual), (2500, len(actual))
                )
                resample = actual[g].sum(axis=1)
                value["paired_day95"] = np.quantile(
                    resample[:, 0] / np.maximum(resample[:, 1], 1), (0.025, 0.975)
                ).tolist()
        summary[metric] = value
    return summary


def _passes(results, rule, metrics=METRICS):
    return all(
        results[rule][m]["delta"] is not None and results[rule][m]["delta"] < 0
        for m in metrics
    )


def _compare(item, models, rules, detailed=False):
    panel, features, scopes, period = item
    anchor = _events(panel, panel.p)
    adjusted = {
        (f, penalty): panel._balanced(features[f] @ models[f, penalty])
        for f, penalty in sorted({(v["family"], v["penalty"]) for v in rules.values()})
    }
    board, vectors = {}, []
    revised_cache = {}
    for key, rule in rules.items():
        v = rule["family"], rule["penalty"]
        apply = period & scopes[rule["scope"]]
        if detailed:
            prob = np.where(
                apply[panel.races, None],
                panel.p + rule["share"] * (adjusted[v] - panel.p),
                panel.p,
            )
            panel.check(prob)
            np.testing.assert_array_equal(
                prob[~apply[panel.races]], panel.p[~apply[panel.races]]
            )
            vectors.append((key, apply, prob))
            events = _events(panel, prob)
        else:
            if (v, rule["share"]) not in revised_cache:
                prob = panel.p + rule["share"] * (adjusted[v] - panel.p)
                revised_cache[v, rule["share"]] = _events(panel, prob)
            events = revised_cache[v, rule["share"]]
        loss = _metrics(events, anchor, apply, panel.days, detailed)
        row = {"races_applied": int(apply.sum()), "metrics": loss}
        if detailed:
            row["whole_field_metrics"] = _metrics(
                events, anchor, period, panel.days, detailed=False
            )
            days = sorted(set(panel.days[apply]))
            row["leave_one_day_all_three"] = {
                day: len(days) > 1
                and all(
                    sum(
                        values[0]
                        for date, values in loss[m].get("by_day", {}).items()
                        if date != day
                    )
                    < 0
                    for m in METRICS
                )
                for day in days
            }
        board[key] = row
    return board, vectors


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    active, inputs, receipts, coverage = _prepare(pins)
    rules = {
        common.digest(r): r
        for r in (
            dict(family=f, penalty=s, share=w, scope=g)
            for f, s, w, g in product(FAMILIES, PENALTIES, SHARES, SCOPES)
        )
    }
    protocol = common.seal(
        {
            "release_sha": active["release_sha"],
            "fit": 2023,
            "select": 2024,
            "holdouts": list(PERIODS),
            "past_results_lag_days": LAG,
            "same_day_odds_used": False,
            "morning_receipts": receipts,
            "input_sha": pins,
            "rules": rules,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    train, x, _, _ = inputs["2023"]
    models = {
        (f, v): base.research.old.residual._fit(train, x[f], v)
        for f, v in product(FAMILIES, PENALTIES)
    }
    coefficient_path = store.write_json(
        "coefficients.json", {f"{f}/{v}": c.tolist() for (f, v), c in models.items()}
    )
    dev, _ = _compare(inputs["2024"], models, rules)
    dev_path = store.write_json("development.json", dev)

    def order(key):
        values = [dev[key]["metrics"][m]["relative"] for m in METRICS]
        return (
            (np.inf, np.inf, key) if None in values else (max(values), sum(values), key)
        )

    selected = sorted(
        {
            min((k for k, v in rules.items() if v[group] == value), key=order)
            for group, opts in (("family", FAMILIES), ("scope", SCOPES))
            for value in opts
        }
    )
    fixed = {k: rules[k] for k in selected if dev[k]["races_applied"]}
    selection = common.seal(
        {
            "registration_sha": protocol["registration_sha"],
            "fixed": fixed,
            "development_sha": common.file_sha(dev_path),
            "coefficient_sha": common.file_sha(coefficient_path),
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    scores, vector_frames = {}, []
    for period in PERIODS:
        scores[period], vectors = _compare(inputs[period], models, fixed, True)
        if period == "morning_all":
            panel = inputs[period][0]
            for key, apply, prob in vectors:
                vector_frames.append(
                    panel.rows[KEYS].assign(
                        candidate=key,
                        applied=apply[panel.races],
                        **{
                            f"{tag}_{h}": arr[:, i]
                            for tag, arr in (("v12", panel.p), ("candidate", prob))
                            for i, h in enumerate(HEADS)
                        },
                    )
                )
    holdouts = {
        period: {k: v["metrics"] for k, v in s.items()} for period, s in scores.items()
    }
    conjunction = {
        "past_and_original": [
            k for k in fixed if all(_passes(holdouts[s], k) for s in PERIODS[:3])
        ],
        "past_and_both_morning_groups": [
            k for k in fixed if all(_passes(holdouts[s], k) for s in PERIODS[:4])
        ],
        "all_four_in_both_morning_groups": [
            k
            for k in fixed
            if all(
                _passes(holdouts[s], k, (*METRICS, "win_brier")) for s in PERIODS[:4]
            )
        ],
    }
    vector_path = store.write_parquet(
        "morning-vectors.parquet", pd.concat(vector_frames, ignore_index=True)
    )
    report = common.seal(
        {
            "release_sha": active["release_sha"],
            "registration_sha": protocol["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "same_day_odds_used": False,
            "quote_mutation_invariant": True,
            "rules_screened": len(rules),
            "rules_fixed": len(fixed),
            "frozen_rules": fixed,
            "coverage": coverage,
            "holdout_scores": scores,
            "conjunction": conjunction,
            "morning_vectors_sha": common.file_sha(vector_path),
            "limits": [
                "Archived card capture is reconstructed.",
                "Both saved morning sets reuse calendar dates.",
                "Coverage and follow-up can favor frequently raced horses; grade missing stays unknown.",
            ],
        },
        "report_sha",
    )
    print(f"{len(rules)} screened / {len(fixed)} fixed: {conjunction}", flush=True)
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
