"""Replay race spacing and section-level effort hypotheses against the dirt v12 release."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_dirt_bloodline as parent

research, p, publisher, common = (
    parent.research,
    parent.p,
    parent.publisher,
    parent.common,
)
KEYS, HEADS, METRICS, CHECK, LAG = (
    parent.KEYS,
    parent.HEADS,
    parent.METRICS,
    parent.CHECK,
    parent.LAG,
)
RAW = (
    "distance",
    "track_code",
    "finish_order",
    "abnormal_code",
    "finish_time",
    "first_3f",
    "last_3f",
    "corner_4",
)
CARD = ("distance", "track_code", "age", "carried_weight")
FAMILIES = (
    "workload",
    "recovery",
    "split_drift",
    "result_drift",
    "spacing",
    "early_late_resilience",
    "trip_load",
    "surface_load",
    "combined",
)
SCOPES = (
    "available",
    "sprint",
    "middle",
    "long",
    "fast_turnover",
    "compressed",
    "broad_form",
)
PENALTIES, SHARES = (0.035, 0.15, 0.5), (0.15, 0.35, 0.65)
SUMMARY = (
    "recent",
    "middle",
    "long",
    "work",
    "late_work",
    "gap",
    "spacing",
    "tight",
    "recent_km",
    "older_km",
    "same_dirt",
    "other",
    "course",
)


def _facts(form):
    common.require(not form.duplicated(KEYS).any(), "DIRT_WORKLOAD_RESULT_KEYS")
    sizes = form.groupby("race_id", sort=False).horse_id.transform("size")
    finite = form.finish_order.ge(1)
    denominator = (sizes - 1).clip(lower=1)
    finish = ((sizes - form.finish_order) / denominator - 0.5).where(finite)

    def gap(values, limit):
        delta = values.groupby(form.race_id, sort=False).transform("median") - values
        return (delta / limit).clip(-2.0, 2.0)

    first = gap(form.first_3f.where(form.first_3f.between(28.0, 55.0)), 2.0)
    last = gap(form.last_3f.where(form.last_3f.between(28.0, 55.0)), 2.0)
    clock = gap(
        form.finish_time.where(form.finish_time.between(45.0, 260.0))
        / form.distance
        * 1000.0,
        4.0,
    )
    middle = (
        (form.finish_time - form.first_3f - form.last_3f)
        / (form.distance - 1200).where(form.distance >= 1600)
        * 1000.0
    )
    middle = gap(middle.where(middle.between(42.0, 85.0)), 4.0)
    corner = (sizes - form.corner_4) / denominator
    gain = (((sizes - form.finish_order) / denominator) - corner).where(
        finite & form.corner_4.gt(0)
    )
    return form[[*KEYS, "distance", "track_code"]].assign(
        ordinal=pd.to_datetime(form.race_date).map(pd.Timestamp.toordinal),
        clock=clock,
        first=first,
        last=last,
        middle=middle,
        finish=finish,
        gain=gain,
    )


def _mean(values, mask):
    known = np.isfinite(values) & mask[:, None]
    count = known.sum(axis=0)
    return (np.where(known, values, 0.0).sum(axis=0) + 0.0) / (count + 2.0)


def _project(cards, facts):
    common.require(not facts.duplicated(KEYS).any(), "DIRT_WORKLOAD_DUPLICATE_PRIOR")
    summary = np.zeros((len(cards), len(SUMMARY)))
    measurements = np.zeros((len(cards), 4, 6))
    facts = facts.sort_values(["horse_id", "race_date"], kind="stable")
    numbers = facts[
        [
            "ordinal",
            "distance",
            "track_code",
            "first",
            "middle",
            "last",
            "clock",
            "finish",
            "gain",
        ]
    ].to_numpy(float)
    venue = facts.race_id.str[4:6].to_numpy()
    histories = facts.groupby("horse_id", sort=False).indices
    forecast_dates = pd.to_datetime(cards.race_date).map(pd.Timestamp.toordinal)
    for index, (horse, day, trip, course) in enumerate(
        zip(
            cards.horse_id,
            forecast_dates,
            cards.distance,
            cards.race_id.str[4:6],
            strict=True,
        )
    ):
        record = histories.get(horse)
        if record is None:
            continue
        until = np.searchsorted(numbers[record, 0], day - LAG, side="right")
        if not until:
            continue
        used = record[max(0, until - 22) : until]
        history = numbers[used]
        days = day - history[:, 0]
        within = days <= 365
        days, history, used = days[within], history[within], used[within]
        if not len(days):
            continue
        common.require(days.min() >= LAG, "DIRT_WORKLOAD_FUTURE_RESULT")
        recent, middle, older = (days <= d for d in (28, 63, 140))
        distance = history[:, 1]
        dirt = history[:, 2] == 2
        local = (np.abs(distance - trip) <= 200.0) & dirt
        same_venue = (venue[used] == course) & dirt
        last = history[-1]
        gap = days[-1]
        spacing = days[-2] - gap if len(days) >= 2 else gap
        tight = np.sum(np.diff(-days[-6:]) <= 16)
        km = distance / 1000.0
        summary[index] = (
            recent.sum(),
            middle.sum(),
            older.sum(),
            km[recent].sum(),
            km[middle].sum(),
            gap,
            spacing,
            tight,
            last[1] / 1000.0,
            km[older].sum(),
            dirt[middle].sum(),
            (~dirt & middle).sum(),
            same_venue[older].sum(),
        )
        values = history[:, 3:]
        measurements[index, 0] = _mean(values, middle)
        measurements[index, 1] = _mean(values, ~middle)
        measurements[index, 2] = _mean(values, local)
        measurements[index, 3] = np.nan_to_num(values[-1], nan=0.0)
    return summary, measurements


def _design(panel, cards, summary, measures):
    (
        recent,
        mid,
        long,
        work,
        late_work,
        gap,
        spacing,
        tight,
        last_km,
        total_km,
        dirt,
        other,
        course,
    ) = summary.T
    first, middle, last, clock, place, gain = measures[:, 0].T
    shift = measures[:, 0] - measures[:, 1]
    contrast = measures[:, 0] - measures[:, 2]
    first_last, middle_last, last_last, clock_last, place_last, gain_last = measures[
        :, 3
    ].T
    trip = cards.distance.to_numpy(float)
    age = cards.age.to_numpy(float, na_value=np.nan)
    rest = np.log1p(gap) / 4.0
    young = age <= 3
    route = (trip - last_km * 1000.0) / 400.0
    prior = np.log(np.maximum(panel.sizes[panel.races] * panel.p[:, 0], 1e-6)).clip(
        -2.0, 2.0
    )
    groups = {
        "workload": (recent, mid, long, work, late_work, total_km, recent * young),
        "recovery": (
            rest * place_last,
            rest * clock_last,
            rest * last_last,
            rest * first_last,
            rest * middle_last,
            work * last_last,
            work * gain_last,
        ),
        "split_drift": (
            shift[:, 0],
            shift[:, 1],
            shift[:, 2],
            shift[:, 3],
            (shift[:, 0] - shift[:, 2]) * work,
            (shift[:, 1] - shift[:, 2]) * rest,
        ),
        "result_drift": (
            shift[:, 4],
            shift[:, 5],
            clock_last - clock,
            place_last - place,
            gain_last - gain,
            shift[:, 4] * young,
            shift[:, 5] * prior,
        ),
        "spacing": (
            rest,
            np.log1p(spacing),
            tight,
            np.log1p(spacing) - np.log1p(gap),
            tight * young,
            tight * clock_last,
            tight * shift[:, 4],
        ),
        "early_late_resilience": (
            first * last,
            first_last * last_last,
            middle * last,
            (first - last) * work,
            (middle_last - last_last) * rest,
            (first_last - last_last) * prior,
        ),
        "trip_load": (
            route * work,
            route * last_last,
            route * shift[:, 3],
            contrast[:, 2],
            contrast[:, 3],
            contrast[:, 4] * young,
            course * shift[:, 4],
        ),
        "surface_load": (
            dirt,
            other,
            other * shift[:, 4],
            other * first_last,
            other * gain_last,
            (dirt - other) * shift[:, 0],
            other * rest,
        ),
    }
    groups["combined"] = tuple(term for terms in groups.values() for term in terms)
    geometry = research.old.transfer._standardize
    design = {
        name: geometry(pd.DataFrame(np.column_stack(terms)), panel)
        for name, terms in groups.items()
    }
    start_trip = trip[panel.starts]

    def share(mask):
        return np.add.reduceat(mask, panel.starts) / panel.sizes

    eligible = share(gap > 0.0) >= 0.60
    scopes = {
        "available": eligible,
        "sprint": eligible & (start_trip <= 1400),
        "middle": eligible & (start_trip > 1400) & (start_trip <= 1800),
        "long": eligible & (start_trip > 1800),
        "fast_turnover": eligible & (share((gap > 0) & (gap <= 25)) >= 0.35),
        "compressed": eligible & (share(mid >= 3) >= 0.25),
        "broad_form": eligible & (share(long >= 4) >= 0.40),
    }
    return design, scopes


def _panel(
    original,
    fields,
    period,
    signed,
    evidence11,
    evidence12,
    coefficients,
    draw,
    pace,
    ledger,
):
    book = research.old.previous.previous
    if period == "morning":
        np.testing.assert_array_equal(
            original.rows[KEYS].to_numpy(object), signed[KEYS].to_numpy(object)
        )
        v11, v12 = (
            signed[[f"{tag}_{head}" for head in HEADS]].to_numpy(float)
            for tag in ("candidate", "v12")
        )
    else:
        failures = {}
        drawn = research.draw.apply(
            fields, original.sizes, original.p, draw, on_fallback=failures.update
        )
        v10 = research.pace.apply(
            fields, original.sizes, drawn, pace, on_fallback=failures.update
        )
        common.require(not failures, "DIRT_WORKLOAD_PARENT_FALLBACK")
        first = p.Panel(original.rows.assign(**dict(zip(HEADS, v10.T, strict=True))))
        data = research._design(first, fields, research._project(fields, ledger))[0][
            parent.v11.RECIPE["family"]
        ]
        v11 = v10 + parent.v11.RECIPE["share"] * (
            first._balanced(data @ coefficients) - v10
        )
        if period in CHECK:
            base, middle = book._events(first, v10), book._events(first, v11)
            goal = evidence11["frozen_checks"][period][parent.v11.RULE]["results"][
                "all_dirt"
            ]
            common.require(
                all(
                    abs(
                        (middle[m][0] - base[m][0]).sum() / middle[m][1].sum()
                        - goal[m]["delta"]
                    )
                    < 1e-12
                    for m in METRICS
                ),
                "DIRT_WORKLOAD_V11_REPLAY",
            )
        v12, failures = parent.v12.apply(fields, original.sizes, v10, v11)
        common.require(not failures, "DIRT_WORKLOAD_V12_FALLBACK")
    panel = p.Panel(original.rows.assign(**dict(zip(HEADS, v12.T, strict=True))))
    if period in CHECK:
        before, after = book._events(panel, v11), book._events(panel, v12)
        goal = evidence12["scores"][period][parent.v12.RULE]["delta"]
        common.require(
            all(
                abs((after[m][0] - before[m][0]).sum() / after[m][1].sum() - goal[m])
                < 1e-12
                for m in METRICS
            ),
            "DIRT_WORKLOAD_V12_REPLAY",
        )
    return panel


def _capture(cards, path, archive, raw_facts, evidence11):
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    raw = research._morning_raw(manifest, sorted(cards.race_date.unique()))
    profiles, receipts = [], {}
    v11_reg = common.sealed(
        common.read(p.ROOT / parent.v11.STUDY / "registration.json"), "registration_sha"
    )
    common.require(
        v11_reg["registration_sha"] == evidence11["registration_sha"],
        "DIRT_WORKLOAD_V11_RECEIPT",
    )
    for stamp, group in cards.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        common.require(
            datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "DIRT_WORKLOAD_ARCHIVE_LATE",
        )
        build = publisher.morning.build_features(day, raw[stamp], cutoff)
        actual = group[KEYS].merge(
            build[[*KEYS, *CARD]], on=KEYS, how="left", validate="one_to_one"
        )
        pd.testing.assert_frame_equal(
            group[[*KEYS, *CARD]].reset_index(drop=True),
            actual,
            check_dtype=False,
            check_exact=True,
        )
        formal = publisher._recent(day - timedelta(days=LAG), cutoff)
        refs = [publisher.morning.reference(item) for item in formal]
        common.require(
            refs == v11_reg["morning_sources"][stamp]["formal_sed"],
            "DIRT_WORKLOAD_FORMAL_SED",
        )
        additions = [
            _facts(publisher._result_fields(item)[0][[*KEYS, *RAW]]) for item in formal
        ]
        allowed = pd.concat([raw_facts, *additions], ignore_index=True)
        profiles.append(
            _project(actual, allowed.loc[allowed.horse_id.isin(group.horse_id)])
        )
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": refs,
            "exact_raw_card_rows": len(group),
        }
    return tuple(
        np.concatenate(parts) for parts in zip(*profiles, strict=True)
    ), receipts


def _prepare():
    (
        active,
        report11,
        report12,
        archived,
        _,
        saved,
        signed,
        manifest,
        coeff,
        draw,
        pace,
        ledger,
        pins,
        archive,
    ) = parent._setup()
    raw_path = research.old.ARCHIVE.with_name("form.parquet")
    raw_facts = _facts(pd.read_parquet(raw_path, columns=[*KEYS, *RAW]))
    panels, designs, scopes, coverage = {}, {}, {}, {}
    for (surface, period), original in p._prepared():
        if surface != "dirt":
            continue
        is_morning = period == "morning"
        source = saved if is_morning else archived
        # Carry weight is present on the signed release card even though this challenger does not use it.
        cols = list(dict.fromkeys([*research.CARD, *CARD]))
        cards = original.rows[KEYS].merge(
            source[[*KEYS, *cols]], on=KEYS, how="left", validate="one_to_one"
        )
        common.require(
            cards.track_code.eq(2).all() and cards.distance.gt(0).all(),
            "DIRT_WORKLOAD_TARGET_CARD",
        )
        panel = _panel(
            original,
            cards,
            period,
            signed,
            report11,
            report12,
            coeff,
            draw,
            pace,
            ledger,
        )
        panels[period] = panel
        if is_morning:
            data, receipts = _capture(cards, manifest, archive, raw_facts, report11)
            mixed = cards.assign(
                win_odds=1.03,
                place_low=10.0,
                place_high=500.0,
                ref_win=1.0,
                ref_place=10.0,
                kijun_odds=20.0,
                place_odds=2.0,
                popularity=16,
            )
            other = _design(panel, mixed, *data)
        else:
            possible = raw_facts.loc[raw_facts.horse_id.isin(cards.horse_id)]
            data = _project(cards, possible)
        designs[period], scopes[period] = _design(panel, cards, *data)
        if is_morning:
            for a, b in zip((designs[period], scopes[period]), other, strict=True):
                for k in a:
                    np.testing.assert_array_equal(a[k], b[k])
        coverage[period] = {
            "races": len(panel.starts),
            "runners": len(panel.p),
            "has_dated_history": int(np.sum(data[0][:, 5] > 0)),
            "by_scope": {k: int(v.sum()) for k, v in scopes[period].items()},
        }
        print(period, coverage[period], flush=True)
    pins[str(Path(__file__))] = common.file_sha(Path(__file__))
    return active, panels, designs, scopes, coverage, receipts, pins


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    active, panels, design, scopes, coverage, receipts, pins = _prepare()
    book = research.old.previous.previous
    evaluate = research.old.previous.evaluate
    rules = {
        common.digest(rule): rule
        for rule in (
            {"family": f, "penalty": n, "share": a, "scope": g}
            for f, n, a, g in product(FAMILIES, PENALTIES, SHARES, SCOPES)
        )
    }
    reg = common.seal(
        {
            "release_sha": active["release_sha"],
            "inputs": pins,
            "rules": rules,
            "fit": 2023,
            "select": 2024,
            "confirm": list(CHECK),
            "morning_receipts": receipts,
            "past_results_lag_days": LAG,
            "same_day_odds_used": False,
            "hypotheses": list(FAMILIES),
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    fitted = {
        (f, n): research.old.residual._fit(panels["2023"], design["2023"][f], n)
        for f, n in product(FAMILIES, PENALTIES)
    }
    coeff = store.write_json(
        "coefficients.json", {f"{f}/{n}": x.tolist() for (f, n), x in fitted.items()}
    )
    dev = panels["2024"]
    activity = evaluate(dev, design["2024"], scopes["2024"], fitted, rules)
    old = book._summaries(book._events(dev, dev.p), scopes["2024"])

    def rank(key):
        gate = rules[key]["scope"]
        rel = [
            activity[key]["results"][gate][m]["delta"] / old[gate][m] for m in METRICS
        ]
        return max(rel), sum(rel), key

    best = {
        group: {
            v: min((k for k, rule in rules.items() if rule[group] == v), key=rank)
            for v in values
        }
        for group, values in (("family", FAMILIES), ("scope", SCOPES))
    }
    shortlist = {
        k: rules[k]
        for k in sorted({key for group in best.values() for key in group.values()})
    }
    activity_path = store.write_json("development.json", activity)
    selection = common.seal(
        {
            "registration_sha": reg["registration_sha"],
            "rule_by_group": best,
            "fixed": shortlist,
            "best": min(rules, key=rank),
            "coefficients_sha": common.file_sha(coeff),
            "development_sha": common.file_sha(activity_path),
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    print(f"{len(rules)} screened and {len(shortlist)} fixed", flush=True)
    results = {
        period: evaluate(
            panels[period],
            design[period],
            scopes[period],
            fitted,
            shortlist,
            detailed=True,
        )
        for period in CHECK
    }
    rows, paired, win_brier = [], {}, {}
    for key, rule in shortlist.items():
        paired[key], win_brier[key] = {}, {}
        for period in CHECK:
            panel = panels[period]
            gate = scopes[period][rule["scope"]]
            usable = gate[panel.races]
            alt = panel._balanced(
                design[period][rule["family"]] @ fitted[rule["family"], rule["penalty"]]
            )
            prob = np.where(
                usable[:, None], panel.p + rule["share"] * (alt - panel.p), panel.p
            )
            panel.check(prob)
            np.testing.assert_array_equal(prob[~usable], panel.p[~usable])
            paired[key][period] = research.old._paired(panel, gate, prob)
            truth = panel.rows.win.to_numpy(float)
            loss = (prob[:, 0] - truth) ** 2 - (panel.p[:, 0] - truth) ** 2
            win_brier[key][period] = (
                float(loss[usable].mean()) if usable.any() else None
            )
            if period == "morning":
                rows.append(
                    panel.rows[KEYS].assign(
                        candidate=key,
                        applied=usable,
                        **{
                            f"{tag}_{head}": matrix[:, i]
                            for tag, matrix in (("v12", panel.p), ("candidate", prob))
                            for i, head in enumerate(HEADS)
                        },
                    )
                )
    vector_path = store.write_parquet(
        "morning-vectors.parquet", pd.concat(rows, ignore_index=True)
    )
    paired_path = store.write_json("paired-days.json", paired)
    passes = [
        k
        for k, rule in shortlist.items()
        if all(research._success(results[s][k], rule) for s in CHECK)
    ]
    return store.write_json(
        "report.json",
        common.seal(
            {
                "release_sha": active["release_sha"],
                "selection_sha": selection["selection_sha"],
                "registration_sha": reg["registration_sha"],
                "rules_screened": len(rules),
                "rules_fixed": len(shortlist),
                "coverage": coverage,
                "frozen_rules": shortlist,
                "frozen_checks": results,
                "all_three": passes,
                "all_three_historical": [
                    k
                    for k, r in shortlist.items()
                    if all(research._success(results[s][k], r) for s in CHECK[:2])
                ],
                "pooled_historical": {
                    k: parent.intervals._combine_days(x) for k, x in paired.items()
                },
                "win_brier_delta": win_brier,
                "market_mutation_invariant": True,
                "same_day_odds_used": False,
                "exact_signed_v12_morning": True,
                "v12_historical_score_parity": True,
                "morning_vectors_sha": common.file_sha(vector_path),
                "paired_days_sha": common.file_sha(paired_path),
                "limitations": [
                    "The original saved morning evaluation dates were reused.",
                    "Archived cards are reconstructed and their original pre-race acquisition times are not verified.",
                    "Race distance and spacing are effort proxies. Training mileage and exertion are unavailable.",
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
