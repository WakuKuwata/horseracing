"""Evaluate age-adjusted turf form and lagged, native bloodline suitability against flat v12."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_opponent_weight_release as v12
from . import stable_turf_clock_release as v10
from . import stable_v10_turf_kyi_connections as prior
from . import stable_v11_turf_kyi_followthrough as replay
from .stable_v7_residual_morning_parity import _morning_raw

p, c, serving, ROOT = prior.p, prior.common, prior.serving, prior.root
keys, heads, metrics = prior.keys, prior.heads, prior.metrics
H = v10.research
LAG = H.LAG
ID = ("sire_line", "damsire_line")
CARD = tuple(
    dict.fromkeys(
        (*H.CARD, *ID, "sex_code", "form_surface_starts", "form_last_same_surface")
    )
)
FAMILY = (
    "development",
    "juvenile_burden",
    "exposure_trajectory",
    "distance_growth",
    "venue_line",
    "age_trip_line",
    "line_transfer",
    "line_vs_form",
    "growth_with_recovery",
    "progression_disagreement",
    "combined",
)
SCOPES = (
    "all",
    "short",
    "middle",
    "long",
    "young_field",
    "limited_turf_history",
    "line_support",
)
PENALTIES, SHARES = (0.025, 0.10, 0.32), (0.20, 0.45, 0.70)
CHECK = ("2025", "2026", "morning")


def _seal(path, key, pins):
    return prior._sealed(path, key, pins)


def _checked(path, digest, pins):
    found = c.file_sha(path)
    c.require(found == digest, "V12_TURF_LINEAGE_SOURCE")
    pins[str(path)] = found
    return path


def _trip(distance):
    return np.digitize(distance, [1450, 1750, 2100, 2450])


def _metadata(cards):
    return cards[[*keys, *ID, "age", "carried_weight"]].assign(
        class_strength=H._grade(cards), old_weight=cards.carried_weight
    )


def _ledger(raw, card):
    active = raw.loc[raw.track_code.eq(1)].merge(
        card, on=keys, how="left", validate="one_to_one"
    )
    by_race = active.groupby("race_id", sort=False)
    size = by_race.horse_number.transform("size")
    rank = active.finish_order.where(
        active.finish_order.between(1, size) & ~active.abnormal_code.isin((3, 4))
    )
    finish = 1 - (rank - 1) / (size - 1).where(size > 1)
    clock = (
        active.finish_time.where(rank.notna() & active.finish_time.between(40, 280))
        / active.distance
    ) * 1000
    time = (clock.groupby(active.race_id).transform("median") - clock).clip(-4, 4)
    age_load = (by_race.age.transform("mean") - active.age).clip(-3, 3)
    weight = active.old_weight - by_race.old_weight.transform("median")
    mature = active.age.ge(4).where(active.age.notna())
    mature_outcomes = finish.where(mature.eq(True))
    mature_rival = mature_outcomes.groupby(active.race_id).transform("mean")
    strength = (
        0.65 * finish
        + 0.20 * (0.5 + time.fillna(0) / 8)
        + 0.15 * (active.class_strength.fillna(2) / 7)
    )
    return active[["horse_id", "distance", *ID]].assign(
        past_day=pd.to_datetime(active.race_date),
        venue_code=active.race_id.str[4:6],
        juvenile=active.age.le(3).where(active.age.notna()),
        trip=_trip(active.distance.to_numpy(float)),
        strength=strength,
        finish=finish,
        relative_clock=time,
        burden=weight,
        age_load=age_load,
        mature_match=(finish - mature_rival).where(mature.ne(True)),
        age_observed=active.age.notna().astype(float),
    )


def _lineage(cards, results, labels):
    cutoff = pd.Timedelta(days=LAG)
    epoch = pd.Timestamp("2007-01-01")
    result = results.dropna(subset=[*labels, "strength"]).copy()
    ready = result.past_day + cutoff
    weight = np.exp2((ready - epoch).dt.days.to_numpy() / 420.0)
    data = result[list(labels)].assign(
        available=ready,
        n=weight,
        s=weight * (result.strength - 0.48),
        clock=weight * result.relative_clock.fillna(0),
    )
    accum = (
        data.groupby([*labels, "available"], as_index=False)[["n", "s", "clock"]]
        .sum()
        .sort_values("available")
    )
    accum[["n", "s", "clock"]] = accum.groupby(list(labels), sort=False)[
        ["n", "s", "clock"]
    ].cumsum()
    known = cards[list(labels)].notna().all(axis=1)
    query = (
        cards.loc[known, list(labels)]
        .assign(at=pd.to_datetime(cards.loc[known, "race_date"]))
        .sort_values("at")
    )
    query, accum = (f.astype(dict.fromkeys(labels, object)) for f in (query, accum))
    joined = pd.merge_asof(
        query,
        accum,
        left_on="at",
        right_on="available",
        by=list(labels),
        direction="backward",
    )
    c.require(
        (joined.available.dropna() <= joined.loc[joined.available.notna(), "at"]).all(),
        "V12_TURF_LINEAGE_D7",
    )
    decay = np.exp2(-(joined["at"] - epoch).dt.days.to_numpy() / 420.0)
    support = joined.n.fillna(0).to_numpy() * decay
    out = np.full((len(cards), 3), np.nan)
    out[query.index] = np.column_stack(
        (
            joined.s.to_numpy() * decay / (support + 12),
            joined.clock.to_numpy() * decay / (support + 12),
            np.log1p(support),
        )
    )
    return out


def _development(cards, past):
    idx = (
        cards[["horse_id", "venue_code", "race_date", "distance"]]
        .rename(columns={"distance": "target_distance", "venue_code": "target_venue"})
        .assign(row=np.arange(len(cards)))
    )
    linked = idx.merge(past, on="horse_id", validate="many_to_many")
    age = (pd.to_datetime(linked.race_date) - linked.past_day).dt.days
    take = linked.loc[age.between(LAG, 580) & linked.finish.notna()].assign(age=age)
    take = (
        take.sort_values(["row", "past_day"], ascending=[True, False], kind="stable")
        .groupby("row", sort=False)
        .head(9)
    )
    age = take.age.to_numpy()
    weights = np.exp2(-age / 150.0)
    affinity = np.exp(-np.abs(take.target_distance - take.distance) / 550.0).to_numpy()
    same = take.target_venue.eq(take.venue_code).to_numpy(bool)
    metrics = (
        "strength",
        "finish",
        "relative_clock",
        "age_load",
        "mature_match",
        "burden",
    )
    mean = H.incumbent.previous.weighted
    places = mean(take, metrics, weights, len(cards))
    local = mean(take, metrics, weights * affinity * (1 + same), len(cards))
    young = mean(
        take,
        metrics,
        weights * take.juvenile.eq(True).to_numpy(bool, na_value=False),
        len(cards),
    )
    trail = take.groupby("row", sort=False).cumcount().to_numpy()
    early = mean(take, metrics, weights * (trail >= 2), len(cards))
    late = mean(take, metrics, weights * (trail < 2), len(cards))
    n = np.bincount(take.row.to_numpy(int), minlength=len(cards))
    return places, local, young, late - early, n


def _design(panel, cards, horse, lines):
    normal = prior.normalize

    def std(x):
        return normal(pd.DataFrame(x), panel)

    def terms(*x):
        return std(np.column_stack(x))

    avg, local, young, growth, count = horse
    rating, local, early, growth = (std(x) for x in (avg, local, young, growth))
    n = count / (count + 4)
    young_now = cards.age.le(3).fillna(False).to_numpy(bool)
    weight, frame = std(cards[["carried_weight", "frame"]]).T
    window = np.clip(
        (cards.previous_days_ago.to_numpy(float, na_value=np.nan) - 30) / 80, -0.4, 1.5
    )
    rest = np.nan_to_num(window, nan=0.0)
    freshness = std(cards[["workout_relative_index", "workout_fresh_index"]])
    v = std(np.log(np.maximum(panel.p, 1e-12)))
    sire_venue, dam_venue, sire_age, dam_age = (std(x) for x in lines)
    prior_strength = terms(
        0.6 * sire_venue[:, 0] + 0.4 * dam_venue[:, 0],
        0.6 * sire_age[:, 0] + 0.4 * dam_age[:, 0],
    )
    changed = cards.form_last_same_surface.eq(0).fillna(False).to_numpy(bool)
    cohorts = (
        rating,
        growth * n[:, None],
        early * young_now[:, None],
        local,
        sire_venue,
        dam_venue,
        sire_age,
        dam_age,
    )
    packs = (
        terms(
            early,
            growth,
            early[:, 4] * young_now,
            growth[:, 0] * young_now,
            early[:, 2] * (1 - n),
        ),
        terms(
            early[:, 3:6],
            early[:, 0] * weight,
            early[:, 4] * young_now,
            rating[:, 5] * weight,
            early[:, 0] * frame,
        ),
        terms(
            growth,
            n * growth[:, 0],
            n * growth[:, 2],
            (1 - n) * local[:, 0],
            growth[:, 4] * v[:, 0],
        ),
        terms(local, local - rating, growth[:, 2] * local[:, 0], local[:, 2] * (1 - n)),
        terms(
            sire_venue, dam_venue, prior_strength[:, 0], prior_strength[:, 0] * (1 - n)
        ),
        terms(
            sire_age, dam_age, prior_strength[:, 1], prior_strength[:, 1] * young_now
        ),
        terms(
            prior_strength,
            prior_strength[:, 0] * changed,
            prior_strength[:, 1] * changed,
            prior_strength[:, 1] * (1 - n),
            sire_age[:, 1] * young_now,
            dam_age[:, 1] * young_now,
        ),
        terms(
            prior_strength,
            prior_strength[:, 0] * v[:, 0],
            prior_strength[:, 1] * v[:, 1],
            prior_strength[:, 0] - rating[:, 0],
            prior_strength[:, 1] * local[:, 2],
        ),
        terms(
            growth,
            rest * growth[:, 0],
            freshness[:, 0] * growth[:, 2],
            rest * early[:, 0],
            freshness[:, 1] * early[:, 4],
        ),
        terms(
            rating[:, 0],
            growth[:, 0],
            growth[:, 2],
            growth[:, 0] * v[:, 0],
            growth[:, 2] * v[:, 2],
            early[:, 0] * v[:, 0],
        ),
        terms(
            *cohorts,
            prior_strength,
            n * growth[:, 0],
            (1 - n) * prior_strength[:, 1],
            early[:, 0] * young_now,
            rest * growth[:, 0],
        ),
    )
    support = np.nan_to_num(lines[0][:, 2], nan=0.0)
    distance = cards.distance.to_numpy(float)[panel.starts]
    gates = (
        np.ones(len(distance), bool),
        distance <= 1400,
        (distance > 1400) & (distance <= 2000),
        distance > 2000,
        np.add.reduceat(young_now, panel.starts) >= 0.60 * panel.sizes,
        np.add.reduceat(count < 3, panel.starts) >= 0.4 * panel.sizes,
        np.add.reduceat(support >= np.log1p(12), panel.starts) >= 0.6 * panel.sizes,
    )
    return (
        dict(zip(FAMILY, packs, strict=True)),
        dict(zip(SCOPES, gates, strict=True)),
        int(np.isfinite(lines[0][:, 2]).sum()),
    )


def _inputs(pins):
    deployment = (
        serving.artifact_root(ROOT) / "deployment/dirt-opponent-weight-20261202-v1"
    )
    receipt = _seal(deployment / "receipt.json", "receipt_sha", pins)
    flight = _seal(deployment / "preflight.json", "preflight_sha", pins)
    active = serving.release_for(
        ROOT, date.fromisoformat(receipt["effective_date"]), now=datetime.now(UTC)
    )
    manifest = _seal(v12.release_path(ROOT), "release_sha", pins)
    c.require(
        active == receipt["flat"]
        and active["release_sha"] == manifest["release_sha"] == flight["release_sha"]
        and flight["turf_exact_v11"] is True,
        "V12_TURF_ROUTE",
    )
    v12.verify_release(ROOT, manifest)
    v11 = _seal(v12.parent_release.release_path(ROOT), "release_sha", pins)
    previous = _seal(v10.release_path(ROOT), "release_sha", pins)
    c.require(
        manifest["parent_release_sha"] == v11["release_sha"]
        and v11["parent_release_sha"] == previous["release_sha"],
        "V12_TURF_NUMERIC_PARENT",
    )
    coef, meta, archive = v10.verify_release(ROOT, previous)
    ev = _seal(
        v10.release_path(ROOT).with_name("evaluation.json"), "evaluation_sha", pins
    )
    baseline_path = v10.release_path(ROOT).with_name("morning-predictions.parquet")
    baseline = pd.read_parquet(
        _checked(baseline_path, previous["files"][baseline_path.name], pins)
    )
    raw_path = serving.artifact_root(ROOT) / "release/form.parquet"
    reg = _seal(p.ROOT / v10.STUDY / "registration.json", "registration_sha", pins)
    historically = p.forecast.dirt.t.HISTORY
    saved = p.forecast.c.REPLAY.with_name("morning-features.parquet")
    cards, saved_cards = [
        pd.read_parquet(
            _checked(f, reg["code_and_input_sha"][str(f)], pins),
            columns=[*keys, *CARD],
            filters=[("track_code", "==", 1)],
        )
        for f in (historically, saved)
    ]
    raw = pd.read_parquet(
        _checked(raw_path, archive["files"][raw_path.name], pins),
        columns=[*keys, *H.RAW],
        filters=[("track_code", "==", 1)],
    )
    paths = p.forecast.c.MORNING
    _checked(paths, reg["code_and_input_sha"][str(paths)], pins)
    capture = v10.publisher.rank._manifest(paths, "jrdb-morning-dataset-v1")
    members = _morning_raw(capture, sorted(baseline.race_date.unique()))
    receipts = {}
    editions = {}
    cached = {}
    native = (
        "track_code",
        "distance",
        "venue_code",
        "age",
        "frame",
        "carried_weight",
        "joken_code",
        *ID,
    )
    for stamp, bundle in sorted(members.items()):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(capture["days"][stamp]["cutoff"])
        c.require(
            datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "V12_TURF_ARCHIVE_CLOCK",
        )
        actual = v10._actual_cards(day, cutoff, bundle)[[*keys, *native]]
        expected = baseline.loc[baseline.race_date.eq(stamp), keys].merge(
            saved_cards, on=keys, validate="one_to_one"
        )
        checked = expected[keys].merge(actual, on=keys, validate="one_to_one")
        pd.testing.assert_frame_equal(
            expected[list(native)],
            checked[list(native)],
            check_dtype=False,
            check_exact=True,
        )
        formal = v10.publisher._recent(day - timedelta(days=LAG), cutoff)
        chosen = [v10.publisher.morning.reference(member) for member in formal]
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": chosen,
            "native_card_runners": len(checked),
        }
        editions[stamp] = tuple(ref["member_sha256"] for ref in chosen)
        for sha, m in zip(editions[stamp], formal, strict=True):
            if sha not in cached:
                cached[sha] = H._saved_sed(m)
    c.require(
        not baseline[keys].duplicated().any()
        and sum(x["native_card_runners"] for x in receipts.values()) == 692,
        "V12_TURF_MORNING_SCOPE",
    )
    old = _metadata(cards)
    ledger = _ledger(raw, old)
    saved_ledger = {(): ledger}
    for edition in set(editions.values()) - {()}:
        raw_p = pd.concat([cached[x] for x in edition], ignore_index=True)
        c.require(
            raw_p.race_date.gt(raw.race_date.max()).all(), "V12_TURF_FORMAL_DUPLICATION"
        )
        saved_ledger[edition] = pd.concat(
            [ledger, _ledger(raw_p, old)], ignore_index=True
        )
    clocks = H._clock_facts(raw, meta)
    return (
        active,
        ev,
        baseline,
        cards,
        saved_cards,
        ledger,
        {d: saved_ledger[e] for d, e in editions.items()},
        clocks,
        coef,
        receipts,
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    active, ev, saved, cards, mcards, ledger, morning, clocks, coef, receipts = _inputs(
        pins
    )
    panels, designs, masks, cov = {}, {}, {}, {}
    for (surface, split), panel in p._prepared():
        if surface != "turf":
            continue
        frame = panel.rows[keys].merge(
            mcards if split == "morning" else cards,
            on=keys,
            validate="one_to_one",
            how="left",
        )
        c.require(
            frame.track_code.eq(1).all() and frame.distance.gt(0).all(),
            "V12_TURF_CARD_ROSTER",
        )
        if split == "morning":
            np.testing.assert_array_equal(
                panel.rows[keys].to_numpy(object), saved[keys].to_numpy(object)
            )
            np.testing.assert_allclose(
                panel.p, saved[[f"baseline_{h}" for h in heads]], atol=1e-12, rtol=0.0
            )
            base = p.Panel(
                panel.rows.assign(
                    **{h: saved[f"candidate_{h}"].to_numpy() for h in heads}
                )
            )
            bits = [
                _development(f.reset_index(drop=True), morning[stamp])
                for stamp, f in frame.groupby("race_date", sort=True)
            ]
            horse = tuple(
                pd.concat(xs, ignore_index=True)
                if isinstance(xs[0], pd.DataFrame)
                else np.concatenate(xs)
                for xs in zip(*bits, strict=True)
            )
        else:
            base = replay._incumbent(
                panel, H._design(panel, frame, clocks)[0][v10.RECIPE["family"]], coef
            )
            horse = _development(frame, ledger)
        if split in CHECK:
            reference = ev["holdouts"][split]
            c.require(
                len(base.sizes) == reference["races"]
                and all(
                    abs(
                        base.base[m][0].sum() / base.base[m][1].sum()
                        - reference["candidate"][m]
                    )
                    < 1e-12
                    for m in metrics
                ),
                "V12_TURF_ARCHIVED_V10_PARITY",
            )
        frame = frame.assign(
            juvenile=frame.age.le(3).where(frame.age.notna()),
            trip=_trip(frame.distance.to_numpy(float)),
        )
        line = [
            _lineage(frame, ledger, g)
            for g in (
                (*ID[:1], "venue_code"),
                (*ID[1:], "venue_code"),
                (*ID[:1], "juvenile", "trip"),
                (*ID[1:], "juvenile", "trip"),
            )
        ]
        designs[split], masks[split], observed = _design(base, frame, horse, line)
        if split == "morning":
            shock = frame.assign(
                win_odds=999.0, place_odds=1.04, top2_popularity=30, ref_win=1.01
            )
            x, g, _ = _design(base, shock, horse, line)
            for k, m in designs[split].items():
                np.testing.assert_array_equal(x[k], m)
            for k, m in masks[split].items():
                np.testing.assert_array_equal(g[k], m)
        panels[split] = base
        cov[split] = {
            "races": len(base.sizes),
            "runners": len(base.p),
            "lineage_known": observed,
            "days": len(set(base.days)),
        }
        print(split, cov[split], flush=True)
    rules = {
        c.digest([f, r, m, g]): {"family": f, "penalty": r, "share": m, "scope": g}
        for f, r, m, g in product(FAMILY, PENALTIES, SHARES, SCOPES)
    }
    registration = c.seal(
        {
            "active_v12_release_sha": active["release_sha"],
            "source_sha": pins,
            "rules": rules,
            "fit": 2023,
            "select": 2024,
            "frozen_before_evaluation": list(CHECK),
            "saved_cutoffs": receipts,
            "archive_d7": LAG,
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits = {
        (f, n): prior.residual._fit(panels["2023"], designs["2023"][f], n)
        for f, n in product(FAMILY, PENALTIES)
    }
    co = store.write_json(
        "coefficients.json", {f"{f}/{n}": v.tolist() for (f, n), v in fits.items()}
    )
    dev = panels["2024"]
    board = {}
    for k, v in prior._forecast(dev, designs["2024"], masks["2024"], fits, rules):
        gate = masks["2024"][rules[k]["scope"]]
        events = p.accuracy._events(dev.rows, v, dev.labels)
        board[k] = [
            float(
                (events[m][0] - dev.base[m][0])[gate].sum() / dev.base[m][0][gate].sum()
            )
            for m in metrics
        ]

    def order(k):
        return max(board[k]), sum(board[k]), k

    keep = {
        min((k for k, r in rules.items() if r[tag] == v), key=order)
        for tag, opts in (("family", FAMILY), ("scope", SCOPES))
        for v in opts
    }
    locked = {k: rules[k] for k in sorted(keep)}
    selection = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "shortlist": locked,
            "best_2024": min(keep, key=order),
            "coefficients_sha": c.file_sha(co),
            "relative_2024": board,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    print("selection frozen", len(locked), flush=True)
    results, vectors, paired = {}, [], {}
    for period in CHECK:
        panel = panels[period]
        for k, v in prior._forecast(
            panel, designs[period], masks[period], fits, locked
        ):
            r = locked[k]
            g = masks[period][r["scope"]]
            doc, _pair = replay._outcomes(panel, v, masks[period], r, period)
            results.setdefault(k, {})[period] = doc
            paired.setdefault(k, {})[period] = _pair
            if period == "morning":
                vectors.append(
                    panel.rows[keys].assign(
                        candidate=k,
                        applied=g[panel.races],
                        **{
                            f"{name}_{h}": vals[:, i]
                            for name, vals in (("v12", panel.p), ("candidate", v))
                            for i, h in enumerate(heads)
                        },
                    )
                )
    pfile = store.write_json("paired-days.json", paired)
    vfile = store.write_parquet(
        "morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
    )
    eligible = [
        k
        for k, row in results.items()
        if all(row[s]["delta"] and max(row[s]["delta"].values()) < 0 for s in CHECK)
    ]
    return store.write_json(
        "report.json",
        c.seal(
            {
                "active_v12_release_sha": active["release_sha"],
                "v12_turf_fixture_exact": True,
                "selection_sha": selection["selection_sha"],
                "rules_screened": len(rules),
                "rules_fixed": len(locked),
                "best_2024": selection["best_2024"],
                "rules": locked,
                "coverage": cov,
                "results": results,
                "passes_every_period": eligible,
                "same_day_odds_used": False,
                "market_mutation_invariance": True,
                "paired_days_sha": c.file_sha(pfile),
                "morning_vectors_sha": c.file_sha(vfile),
                "limitations": [
                    "Archive pre-race cards do not carry independently verified historical capture timestamps.",
                    "Lineage history ends at the sealed archived metadata. Captured eligible formal SED adds horse outcomes only.",
                    "The signed saved-morning fields were examined in prior research rounds.",
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
