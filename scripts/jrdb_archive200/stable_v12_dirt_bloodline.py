"""Test leave-horse-out JRDB bloodline suitability against the released dirt v12."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_opponent_release as v11
from . import stable_dirt_opponent_weight_release as v12
from . import stable_v9_dirt_kyi_followup as intervals

research, p, publisher, common, ROOT, serving = (
    v11.research,
    v11.p,
    v11.publisher,
    v11.common,
    v11.ROOT,
    v11.serving,
)
KEYS, HEADS, METRICS = v11.KEYS, v11.HEADS, v11.METRICS
CHECK, LAG = ("2025", "2026", "morning"), research.LAG
LINE = ("sire_line", "damsire_line")
RAW_CARD = ("track_code", "distance", "frame", "age", "sex_code", "joken_code", *LINE)
CURRENT = (
    "form_surface_starts",
    "form_last_same_surface",
    "form_last_distance_gap",
    "form_surface_top3_mean3",
    "previous_days_ago",
    "last5_clock_sd",
    "workout_relative_index",
)
CARD = tuple(dict.fromkeys([*v11.research.CARD, *RAW_CARD, *CURRENT]))
FAMILIES = (
    "sire_base",
    "damsire_base",
    "dirt_transfer",
    "trip_band",
    "course",
    "young",
    "first_dirt",
    "clock_variance",
    "readiness",
    "recent_line",
    "family_disagreement",
    "combined",
)
SCOPES = (
    "all_dirt",
    "short",
    "middle",
    "long",
    "novice_fields",
    "surface_switch_fields",
    "line_supported",
)
PENALTIES, SHARES = (0.025, 0.12, 0.5), (0.125, 0.35, 0.65)
MOMENTS = ("rank", "win_residual", "place_residual", "relative_clock", "clock_square")
EPOCH = pd.Timestamp("2007-01-01")


def _setup():
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    now = datetime.now(UTC)
    act = ref_input(
        serving.dirt_opponent_weight_activation_path(ROOT), "active_sha", pins
    )
    deployed = (
        serving.artifact_root(ROOT) / "deployment/dirt-opponent-weight-20261202-v1"
    )
    receipt = ref_input(deployed / "receipt.json", "receipt_sha", pins)
    flight = ref_input(deployed / "preflight.json", "preflight_sha", pins)
    manifest = ref_input(v12.release_path(ROOT), "release_sha", pins)
    v12.verify_release(ROOT, manifest)
    assert (
        act
        == receipt["flat"]
        == serving.release_for(ROOT, date.fromisoformat(act["effective_date"]), now=now)
    )
    common.require(
        act["release_sha"] == manifest["release_sha"] == flight["release_sha"]
        and flight["turf_exact_v11"]
        and flight["same_day_odds_invariant"],
        "DIRT_BLOODLINE_V12_RELEASE",
    )
    previous = ref_input(v11.release_path(ROOT), "release_sha", pins)
    coeff, _, ledger_path, history = v11.verify_release(ROOT, previous)
    common.require(
        previous["release_sha"] == manifest["parent_release_sha"],
        "DIRT_BLOODLINE_V11_PARENT",
    )
    ref_verify(ledger_path, previous["files"][ledger_path.name], pins)
    proof = ref_input(v12.STUDY / "rank-weight-report.json", "report_sha", pins)
    parent = ref_input(p.ROOT / v11.STUDY / "report.json", "report_sha", pins)
    origin = ref_input(
        research.old.PARITY / "historical-report.json", "report_sha", pins
    )
    control = ref_input(p.forecast.c.REPLAY, "morning_sha", pins)
    baseline = ref_input(p.INPUT / "report.json", "report_sha", pins)
    for split in p.SPLITS:
        path = p.roi._pinned(p.INPUT, baseline, f"{split}/forecasts.parquet")
        pins[str(path)] = common.file_sha(path)
    archive = p.forecast.dirt.t.HISTORY
    morning = p.forecast.c.REPLAY.with_name("morning-features.parquet")
    source = ref_verify(archive, origin["research_feature_parquet_sha"], pins)
    raw_file = ref_verify(
        research.old.ARCHIVE.with_name("form.parquet"),
        history["files"]["form.parquet"],
        pins,
    )
    archive_cols = list(
        dict.fromkeys(
            [
                *KEYS,
                *CARD,
                "field_size",
                "finish_order",
                "win",
                "top3",
                "training_eligible",
            ]
        )
    )
    hist = pd.read_parquet(
        source, columns=archive_cols, filters=[("track_code", "in", [1, 2])]
    )
    saved = pd.read_parquet(
        ref_verify(morning, control["files"][morning.name]["sha256"], pins),
        columns=[*KEYS, *CARD],
    )
    vectors = pd.read_parquet(
        ref_verify(
            v12.release_path(ROOT).with_name("morning-predictions.parquet"),
            manifest["files"]["morning-predictions.parquet"],
            pins,
        )
    )
    raw_manifest = ref_verify(p.forecast.c.MORNING, control["morning_manifest"], pins)
    raw = pd.read_parquet(raw_file, columns=[*KEYS, "finish_time"])
    draw_receipt = serving.dirt_draw_activation(ROOT, now=now)
    identity = serving.turf_identity_activation(ROOT, now=now)
    pace_receipt = serving.dirt_pace_activation(ROOT, now=now)
    a = research.draw.load(ROOT, draw_receipt, identity)
    b = research.pace.load(ROOT, pace_receipt, draw_receipt)
    ledger = pd.read_parquet(ledger_path)
    return (
        act,
        parent,
        proof,
        hist,
        raw,
        saved,
        vectors,
        raw_manifest,
        coeff,
        a,
        b,
        ledger,
        pins,
        history,
    )


def ref_input(path, kind, pins):
    return research._input(path, kind, pins)


def ref_verify(path, digest, pins):
    return research._verify(path, digest, pins)


def _positions(dates):
    dates = pd.to_datetime(dates)
    return (dates - EPOCH).dt.days.to_numpy(np.int64)


def _contexts(rows):
    return rows.assign(
        surface=rows.track_code.astype("string"),
        venue=rows.race_id.str[4:6],
        band=pd.cut(
            rows.distance.astype(float),
            (0, 1400, 1800, np.inf),
            labels=["short", "middle", "long"],
        ).astype("string"),
        juvenile=np.where(rows.age.fillna(-1).between(2, 3), "young", "older"),
    )


def _historical(rows, raw):
    values = _contexts(rows).merge(raw, on=KEYS, how="left", validate="one_to_one")
    eligible = values.training_eligible.fillna(False).to_numpy(bool)
    values = values.loc[eligible].copy()
    n = values.field_size.to_numpy(float)
    prior = values.form_surface_top3_mean3.to_numpy(float, na_value=np.nan)
    counts = np.nan_to_num(
        values.form_surface_starts.to_numpy(float, na_value=np.nan), nan=0.0
    )
    reliability = np.where(np.isfinite(prior), counts / (counts + 4.0), 0.0)
    chance = 3.0 / n
    advantage = reliability * (np.nan_to_num(prior, nan=0.0) - chance)
    finish_order = values.finish_order.to_numpy(float, na_value=np.nan)
    finish_order = np.where(np.isfinite(finish_order), finish_order, n)
    normalized = (1 - 2 * (finish_order - 1) / (n - 1)).clip(-1.0, 1.0)
    times = (
        values.finish_time.where(values.finish_time.between(40, 280))
        * 1000
        / values.distance
    )
    field_med = times.groupby(values.race_id).transform("median")
    clock = ((field_med - times) / 4).clip(-2.0, 2.0)
    values = values.assign(
        rank=normalized,
        clock_seen=clock.notna().astype(float),
        relative_clock=clock.fillna(0.0),
        clock_square=clock.fillna(0.0) ** 2,
        win_residual=values.win.to_numpy(float) - 1 / n - 0.22 * advantage,
        place_residual=values.top3.to_numpy(float) - chance - 0.6 * advantage,
    )
    assert np.isfinite(values[list(MOMENTS)].to_numpy(float)).all()
    return values[
        [*KEYS, *LINE, "surface", "band", "venue", "juvenile", *MOMENTS, "clock_seen"]
    ]


def _history_matrix(frame, cols, half, force=None):
    """Return exponentially decayed outcome sums from preceding archived dates only."""
    source, target = frame
    available = source[list(cols)].notna().all(axis=1)
    fields = source.loc[available, [*cols, "race_date", *MOMENTS, "clock_seen"]].copy()
    query = target[list(cols)].copy()
    if force:
        for k, v in force.items():
            query[k] = v
    known = query.notna().all(axis=1)
    query = query.loc[known].copy()
    columns = ("weight", *MOMENTS, "clock_seen")
    weights = np.exp2(_positions(fields.race_date) / half)
    fields.loc[:, [*MOMENTS, "clock_seen"]] *= weights[:, None]
    fields = fields.assign(weight=weights, available=_positions(fields.race_date) + LAG)
    for key in cols:
        codes, _ = pd.factorize(pd.concat([fields[key], query[key]], ignore_index=True))
        fields[key], query[key] = codes[: len(fields)], codes[len(fields) :]
    daily = (
        fields.groupby([*cols, "available"], as_index=False, sort=False)[list(columns)]
        .sum()
        .sort_values("available")
    )
    daily[list(columns)] = daily.groupby(list(cols), sort=False)[list(columns)].cumsum()
    dates = _positions(target.race_date)
    query = query.assign(
        date=dates[known], row=np.flatnonzero(known.to_numpy())
    ).sort_values("date")
    measured = pd.merge_asof(
        query,
        daily,
        by=list(cols),
        left_on="date",
        right_on="available",
        direction="backward",
    )
    common.require(
        (
            measured.available.dropna() <= measured.date[measured.available.notna()]
        ).all(),
        "DIRT_BLOODLINE_FUTURE_RESULT",
    )
    out = np.zeros((len(target), len(columns)))
    out[measured.row.to_numpy(np.int64)] = (
        measured[list(columns)].fillna(0.0).to_numpy(float)
        * np.exp2(-measured.date.to_numpy() / half)[:, None]
    )
    return out


def _line_stats(frame, line, context=(), half=500.0, prior=5.0, forced=None):
    cols = (line, *context)
    total = _history_matrix(frame, cols, half, forced)
    own = _history_matrix(frame, (*cols, "horse_id"), half, forced)
    n, rank, win, place, clock, square, seen = (total - own).T
    n, seen = np.maximum(n, 0.0), np.maximum(seen, 0.0)
    average_clock = clock / (seen + prior)
    return np.column_stack(
        [
            rank / (n + prior),
            win / (n + prior),
            place / (n + prior),
            average_clock,
            np.sqrt(np.maximum(square / (seen + prior) - average_clock**2, 0)),
            np.log1p(n),
        ]
    )


def _design(panel, rows, history):
    fields = _contexts(rows)
    data = history, fields
    dirt = [_line_stats(data, id, ("surface",)) for id in LINE]
    turf = [_line_stats(data, id, ("surface",), forced={"surface": "1"}) for id in LINE]
    trip = [_line_stats(data, id, ("surface", "band"), prior=6.0) for id in LINE]
    course = [_line_stats(data, id, ("surface", "venue"), prior=7.0) for id in LINE]
    juvenile = [_line_stats(data, id, ("surface", "juvenile")) for id in LINE]
    newer = [_line_stats(data, id, ("surface",), half=200.0) for id in LINE]
    unique = np.column_stack
    count = np.nan_to_num(
        fields.form_surface_starts.to_numpy(float, na_value=np.nan), nan=0.0
    )
    fresh = (1 / (1 + count))[:, None]
    moved = fields.form_last_same_surface.eq(0).fillna(False).to_numpy(bool)
    young = fields.age.fillna(0).between(2, 3).to_numpy(bool)
    equip = fields[
        ["previous_days_ago", "last5_clock_sd", "workout_relative_index"]
    ].to_numpy(float, na_value=np.nan)
    readiness = research.old.transfer._standardize(pd.DataFrame(equip), panel)
    reliability = unique([v[:, 5] for v in dirt])
    base = unique([a[:, :4] for a in dirt])
    transition = unique(
        [(a[:, :4] - b[:, :4]) * fresh for a, b in zip(dirt, turf, strict=True)]
    )
    specific = unique([x[:, :4] - y[:, :4] for x, y in zip(trip, dirt, strict=True)])
    region = unique([x[:, :4] - y[:, :4] for x, y in zip(course, dirt, strict=True)])
    coming = unique([a[:, :4] * fresh for a in juvenile])
    volatility = unique([a[:, [3, 4]] for a in dirt] + [a[:, [3, 4]] for a in trip])
    timely = unique([x[:, :4] - y[:, :4] for x, y in zip(newer, dirt, strict=True)])
    signed = base[:, :4] - base[:, 4:]
    joined = (
        dirt[0],
        dirt[1],
        unique([transition, transition * moved[:, None]]),
        unique([base, specific]),
        unique([base, region]),
        unique([coming, coming * young[:, None]]),
        unique([base * fresh, transition * moved[:, None], reliability * fresh]),
        unique([volatility, volatility * readiness[:, 1:2], volatility * fresh]),
        unique([base * fresh, base * readiness[:, 2:3], base * readiness[:, 0:1]]),
        unique([timely, timely * fresh, timely * moved[:, None]]),
        unique([signed, signed * fresh, signed * readiness[:, 2:3]]),
        unique(
            [
                base,
                transition * moved[:, None],
                specific,
                region,
                coming,
                timely,
                volatility,
                base * readiness[:, 2:3],
            ]
        ),
    )
    design = dict(
        zip(
            FAMILIES,
            (
                research.old.transfer._standardize(pd.DataFrame(x), panel)
                for x in joined
            ),
            strict=True,
        )
    )
    distance = fields.distance.to_numpy(float)[panel.starts]
    gates = (
        np.ones(len(distance), bool),
        distance <= 1400,
        (distance > 1400) & (distance <= 1800),
        distance > 1800,
        np.add.reduceat(count < 2, panel.starts) >= 0.35 * panel.sizes,
        np.add.reduceat(moved, panel.starts) >= 0.20 * panel.sizes,
        np.add.reduceat(reliability.min(axis=1) >= np.log1p(8), panel.starts)
        >= 0.60 * panel.sizes,
    )
    return (
        design,
        dict(zip(SCOPES, gates, strict=True)),
        {"known_line_runners": int(fields[list(LINE)].notna().all(axis=1).sum())},
    )


def _actual_cards(rows, path, archive):
    original = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    dates = sorted(rows.race_date.unique())
    captures = research._morning_raw(original, dates)
    receipts = {}
    for stamp in dates:
        when = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(original["days"][stamp]["cutoff"])
        common.require(
            datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "DIRT_BLOODLINE_ARCHIVE_LATE",
        )
        actual = publisher.morning.build_features(when, captures[stamp], cutoff)
        wanted = rows.loc[rows.race_date.eq(stamp), [*KEYS, *RAW_CARD]]
        checked = wanted[KEYS].merge(
            actual[[*KEYS, *RAW_CARD]], on=KEYS, how="left", validate="one_to_one"
        )
        pd.testing.assert_frame_equal(
            wanted.reset_index(drop=True), checked, check_exact=True, check_dtype=False
        )
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "captured_card_runners": len(checked),
            "source_member_sha": {
                k: publisher.morning.reference(v)["member_sha256"]
                for k, v in captures[stamp].items()
            },
        }
    return receipts


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    (
        a,
        report11,
        report12,
        historic,
        raw,
        saved,
        vectors,
        manifest,
        coeff,
        draw,
        pace,
        ledger,
        pins,
        archive,
    ) = _setup()
    history = _historical(historic, raw)
    book = research.old.previous.previous
    panels, terms, scopes, coverage, cards = {}, {}, {}, {}, {}
    for (surface, period), original in p._prepared():
        if surface != "dirt":
            continue
        is_morning = period == "morning"
        rows = original.rows[KEYS].merge(
            (saved if is_morning else historic)[[*KEYS, *CARD]],
            on=KEYS,
            validate="one_to_one",
            how="left",
        )
        assert rows.track_code.eq(2).all()
        if is_morning:
            np.testing.assert_array_equal(
                rows[KEYS].to_numpy(object), vectors[KEYS].to_numpy(object)
            )
            previous, prob = (
                vectors[[f"{tag}_{head}" for head in HEADS]].to_numpy(float)
                for tag in ("candidate", "v12")
            )
            receipts = _actual_cards(rows, manifest, archive)
        else:
            failures = {}
            drawn = research.draw.apply(
                rows, original.sizes, original.p, draw, on_fallback=failures.update
            )
            parent = research.pace.apply(
                rows, original.sizes, drawn, pace, on_fallback=failures.update
            )
            common.require(not failures, "BLOODLINE_HISTORICAL_PARENT_FALLBACK")
            base = p.Panel(
                original.rows.assign(**dict(zip(HEADS, parent.T, strict=True)))
            )
            current = research._design(base, rows, research._project(rows, ledger))[0][
                v11.RECIPE["family"]
            ]
            previous = parent + 0.65 * (base._balanced(current @ coeff) - parent)
            prob = parent + (0.95 / 0.65) * (previous - parent)
            if period in CHECK:
                signed = report11["frozen_checks"][period][v11.RULE]["results"][
                    "all_dirt"
                ]
                old, mid = book._events(base, parent), book._events(base, previous)
                assert all(
                    abs(
                        (mid[m][0] - old[m][0]).sum() / mid[m][1].sum()
                        - signed[m]["delta"]
                    )
                    < 1e-12
                    for m in METRICS
                )
        panel = p.Panel(original.rows.assign(**dict(zip(HEADS, prob.T, strict=True))))
        if period in CHECK:
            before, after = book._events(panel, previous), book._events(panel, prob)
            signed = report12["scores"][period][v12.RULE]["delta"]
            assert all(
                abs((after[m][0] - before[m][0]).sum() / after[m][1].sum() - signed[m])
                < 1e-12
                for m in METRICS
            )
        panels[period], cards[period] = panel, rows

    all_panels = p.Panel(
        pd.concat([panel.rows for panel in panels.values()], ignore_index=True)
    )
    all_cards = all_panels.rows[KEYS].merge(
        pd.concat(cards.values(), ignore_index=True),
        on=KEYS,
        validate="one_to_one",
        how="left",
    )
    all_terms, all_gates, _ = _design(all_panels, all_cards, history)
    for period, panel in panels.items():
        rows = cards[period]
        runner_mask = all_cards.race_date.isin(panel.days).to_numpy()
        race_mask = runner_mask[all_panels.starts]
        np.testing.assert_array_equal(
            all_cards.loc[runner_mask, KEYS].to_numpy(object),
            rows[KEYS].to_numpy(object),
        )
        terms[period] = {k: v[runner_mask] for k, v in all_terms.items()}
        scopes[period] = {k: v[race_mask] for k, v in all_gates.items()}
        coverage[period] = {
            "races": len(panel.sizes),
            "runners": len(rows),
            "scopes": {k: int(v.sum()) for k, v in scopes[period].items()},
            "known_line_runners": int(rows[list(LINE)].notna().all(axis=1).sum()),
        }
        if period == "morning":
            perturbed = rows.assign(
                win_odds=99.9,
                place_odds=500.0,
                place_low=10.0,
                place_high=100.0,
                ref_win=50.0,
                ref_place=15.0,
                kijun_odds=10.0,
                popularity=1,
            )
            terms2, gates2, _ = _design(panel, perturbed, history)
            for key, x in terms2.items():
                np.testing.assert_array_equal(x, terms[period][key])
            for key, x in gates2.items():
                np.testing.assert_array_equal(x, scopes[period][key])
        print(period, coverage[period], flush=True)

    definitions = (
        {"family": f, "penalty": n, "share": w, "scope": g}
        for f, n, w, g in product(FAMILIES, PENALTIES, SHARES, SCOPES)
    )
    rules = {common.digest(d): d for d in definitions}
    registration = common.seal(
        {
            "active_v12_release_sha": a["release_sha"],
            "source_sha": pins,
            "rules": rules,
            "fit": 2023,
            "select": 2024,
            "confirm": list(CHECK),
            "lag_days": LAG,
            "morning_sources": receipts,
            "same_day_odds_used": False,
            "latest_pedigree_archive_result": history.race_date.max(),
            "spec": "Recency-weighted line outcomes conditional on surface, distance, venue, age, and early exposure; subtract the target horse prior contributions.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    evaluate = research.old.previous.evaluate
    fits = {
        (f, n): research.old.residual._fit(panels["2023"], terms["2023"][f], n)
        for f, n in product(FAMILIES, PENALTIES)
    }
    co = store.write_json(
        "coefficients.json", {f"{k}/{pen}": v.tolist() for (k, pen), v in fits.items()}
    )
    dev = panels["2024"]
    board = evaluate(dev, terms["2024"], scopes["2024"], fits, rules)
    bases = book._summaries(book._events(dev, dev.p), scopes["2024"])

    def rank(key):
        gate = rules[key]["scope"]
        rel = [
            board[key]["results"][gate][m]["delta"] / bases[gate][m] for m in METRICS
        ]
        return max(rel), sum(rel), key

    winners = {
        k: {
            s: min((code for code, r in rules.items() if r[k] == s), key=rank)
            for s in opts
        }
        for k, opts in (("family", FAMILIES), ("scope", SCOPES))
    }
    fixed = {
        k: rules[k] for k in sorted({x for d in winners.values() for x in d.values()})
    }
    development = store.write_json("development.json", board)
    selection = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "best": min(rules, key=rank),
            "by_group": winners,
            "fixed": fixed,
            "coefficients_sha": common.file_sha(co),
            "development_sha": common.file_sha(development),
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    print(f"{len(rules)} evaluated, {len(fixed)} frozen in 2024", flush=True)
    scores = {
        s: evaluate(panels[s], terms[s], scopes[s], fits, fixed, detailed=True)
        for s in CHECK
    }
    paired, vectors = {}, []
    for k, r in fixed.items():
        paired[k] = {}
        for period in CHECK:
            panel = panels[period]
            gate = scopes[period][r["scope"]]
            alt = panel._balanced(
                terms[period][r["family"]] @ fits[r["family"], r["penalty"]]
            )
            pred = np.where(
                gate[panel.races, None], panel.p + r["share"] * (alt - panel.p), panel.p
            )
            panel.check(pred)
            paired[k][period] = research.old._paired(panel, gate, pred)
            if period == "morning":
                vectors.append(
                    panel.rows[KEYS].assign(
                        candidate=k,
                        applied=gate[panel.races],
                        **{
                            f"{label}_{head}": array[:, j]
                            for label, array in [("v12", panel.p), ("candidate", pred)]
                            for j, head in enumerate(HEADS)
                        },
                    )
                )
    paired_path = store.write_json("candidate-paired-days.json", paired)
    vector_path = store.write_parquet(
        "morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "active_release_sha": a["release_sha"],
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "rules_screened": len(rules),
                "frozen_count": len(fixed),
                "frozen_rules": fixed,
                "coverage": coverage,
                "frozen_checks": scores,
                "historical_2025_2026_pooled": {
                    k: intervals._combine_days(x) for k, x in paired.items()
                },
                "all_three_2025_2026_morning": [
                    k
                    for k, r in fixed.items()
                    if all(research._success(scores[s][k], r) for s in CHECK)
                ],
                "all_three_2025_2026": [
                    k
                    for k, r in fixed.items()
                    if all(research._success(scores[s][k], r) for s in CHECK[:2])
                ],
                "morning_vectors_sha": common.file_sha(vector_path),
                "paired_days_sha": common.file_sha(paired_path),
                "same_day_odds_used": False,
                "market_mutation_invariant": True,
                "signed_v12_baseline": True,
                "limitations": [
                    "Saved meeting dates were used in earlier research. Archival pre-race acquisition timestamps are unproven.",
                    "Bloodline stats use a frozen available archive and discard seven recent days and the same horse from its line. Target going was excluded due to incomplete native capture.",
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
