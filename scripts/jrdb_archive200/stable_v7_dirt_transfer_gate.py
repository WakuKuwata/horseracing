"""Test race-wide gates on the two frozen JRDB dirt probability corrections."""

from __future__ import annotations

import argparse
from itertools import islice, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_dirt_transfer_replay as replay
from . import stable_v7_dirt_transfer_search as prior

probe, common, keys, core = prior.probe, prior.common, prior.keys, prior.core
METRICS = prior.METRICS
ACCURACY = probe.accuracy
SOURCE = replay.EXPERIMENT
VINTAGE = probe.ROOT / "stable-v7-dirt-transfer-replay-20261202-v2"
BASE = ("v7", "draw", "form")
SCREENS = ("2024", "2025")
CHECKS = ("2022", "2026", "morning")
GUARDS = (
    "debut",
    "maiden",
    "non_debut_maiden_sparse",
    "dirt_sparse",
    "dirt_missing",
    "dirt_stale",
    "splits_sparse",
    "favored_dirt_sparse",
    "turf_switches",
    "long_distance",
    "small_field",
    "diffuse_field",
    "thin_form_or_debut",
    "long_or_sparse",
)
SCALES = (0.0, 0.25, 0.5, 0.75)


def _rules():
    rules = [
        dict(family=family, guard=gate, scale=share, action=action)
        for family, names in (
            ("career", GUARDS[:6]),
            ("pace", GUARDS[6:8]),
            ("conditions", GUARDS[8:12]),
            ("joint", GUARDS[12:]),
        )
        for gate, share, action in product(
            names, SCALES, ("draw", "form", "both", "only_elsewhere_form")
        )
    ]
    rules.extend(
        dict(family="constant", guard="all", scale=share, action=action)
        for share, action in product(SCALES, ("draw", "form", "both"))
    )
    rules.extend(
        dict(
            family="debut_and_form",
            guard=gate,
            scale=share,
            action="form",
            debut_draw_scale=debut,
        )
        for gate, share, debut in product(GUARDS[1:12], SCALES, (0.0, 0.5))
    )
    return [{**r, "id": common.digest(r)} for r in rules]


def _context(panel, cards, sides):
    rows = panel.rows[keys].merge(cards, on=keys, validate="one_to_one", sort=False)
    common.require(len(rows) == len(panel.rows), "DIRT_GATE_CARD_JOIN_INCOMPLETE")
    common.require(
        list(rows[keys].itertuples(index=False, name=None))
        == list(panel.rows[keys].itertuples(index=False, name=None)),
        "DIRT_GATE_CARD_ORDER_CHANGED",
    )
    if all(isinstance(x, str) for x in sides):
        by_day = [
            prior._asof(part, sides[day])
            for day, part in rows.groupby("race_date", sort=True)
        ]
        past = {
            side: pd.concat([item[side] for item in by_day]).reindex(rows.index)
            for side in (1, 2)
        }
    else:
        past = prior._asof(rows, sides)
    turf, dirt = past[1], past[2]
    starts, sizes = panel.starts, panel.sizes
    code = rows.joken_code.astype("string").str.strip().to_numpy(str, na_value="")
    distance = rows.distance.to_numpy(float)
    common.require(
        np.array_equal(code, code[starts][panel.races])
        and np.array_equal(distance, distance[starts][panel.races])
        and np.isfinite(distance).all(),
        "DIRT_GATE_RACE_CONTEXT_NOT_CONSTANT",
    )
    count = dirt["count"].fillna(0)

    def fraction(values):
        return np.add.reduceat(np.asarray(values, dtype=int), starts) / sizes

    sparse = fraction(count.le(2)) >= 0.5
    missing = fraction(count.eq(0)) >= 0.25
    stale = fraction(dirt.days.le(180)) <= 0.5
    splits = fraction(dirt.mean_early.notna() & dirt.mean_late.notna()) < 0.75
    turf_last = turf.days.fillna(np.inf).lt(dirt.days.fillna(np.inf))
    ranked = np.lexsort((panel.rows.horse_number, -panel.p[:, 0], panel.races))
    favored = (
        np.sum(count.to_numpy()[ranked[starts[:, None] + np.arange(3)]] <= 2, axis=1)
        >= 2
    )
    debut, maiden = code[starts] == "A1", code[starts] == "A3"
    known = np.isin(code[starts], list(prior.CLASS_FROM_JOKEN))
    long = distance[starts] > 1800
    guards = {
        "all": np.ones(len(sizes), dtype=bool),
        "debut": debut,
        "maiden": maiden,
        "non_debut_maiden_sparse": maiden & sparse,
        "dirt_sparse": sparse,
        "dirt_missing": missing,
        "dirt_stale": stale,
        "splits_sparse": splits,
        "favored_dirt_sparse": favored,
        "turf_switches": fraction(turf_last) >= 0.2,
        "long_distance": long,
        "small_field": sizes <= 11,
        "diffuse_field": panel.gates["diffuse"],
        "thin_form_or_debut": splits | missing | debut,
        "long_or_sparse": long | sparse,
    }
    return guards, known


def _arrays(panel, draw, design, rule, coefficients):
    p = draw.p + rule["share"] * (
        draw._balanced(design[rule["family"]] @ coefficients) - draw.p
    )
    return dict(zip(BASE, (panel.p, draw.p, p), strict=True))


def _load_fixed(panel, path):
    columns = {
        ref: [f"{src}_{head}" for head in probe.HEADS]
        for ref, src in zip(BASE, ("v7", "draw", replay.RULE), strict=True)
    }
    from_disk = pd.read_parquet(path, columns=[*keys, *sum(columns.values(), [])])
    common.require(
        list(from_disk[keys].itertuples(index=False, name=None))
        == list(panel.rows[keys].itertuples(index=False, name=None)),
        "DIRT_GATE_LABEL_FORECAST_KEYS_CHANGED",
    )
    values = {name: from_disk[cols].to_numpy(float) for name, cols in columns.items()}
    common.require(np.array_equal(values["v7"], panel.p), "DIRT_GATE_V7_CHANGED")
    return values


def _evaluate(panel, anchors, context, rules, *, confirmation=False):
    guards, known = context
    for p in anchors.values():
        panel.check(p)
    references = {
        name: ACCURACY._events(panel.rows, p, panel.labels)
        for name, p in anchors.items()
    }
    baselines = {k: ACCURACY._summarize(v) for k, v in references.items()}
    v7 = anchors["v7"]
    draw = anchors["draw"] - v7
    form = anchors["form"] - anchors["draw"]
    results, predictions = [], {}
    for rule in rules:
        flag = guards[rule["guard"]]
        action, scale = rule["action"], rule["scale"]
        if action == "only_elsewhere_form":
            flag = ~flag
        weight = np.where(flag, scale, 1.0)
        draw_share = weight if action in ("draw", "both") else np.ones(len(flag))
        form_share = weight if action != "draw" else np.ones(len(flag))
        if "debut_draw_scale" in rule:
            draw_share = np.where(guards["debut"], rule["debut_draw_scale"], draw_share)
        draw_share = np.where(known, draw_share, 0.0)
        p = v7 + draw_share[panel.races, None] * (
            draw + form_share[panel.races, None] * form
        )
        panel.check(p)
        ev = ACCURACY._events(panel.rows, p, panel.labels)
        metrics = ACCURACY._summarize(ev)
        touched = (
            np.maximum.reduceat(
                np.max(np.abs(p - anchors["form"]), axis=1), panel.starts
            )
            > 1e-12
        )
        item = {
            **rule,
            "prediction_sha": core._hash(p),
            "races_changed_vs_form": int(touched.sum()),
            "days_changed_vs_form": len(set(panel.days[touched])),
            "metrics": metrics,
            "delta": {
                ref: {m: metrics[m] - ref_scores[m] for m in METRICS}
                for ref, ref_scores in baselines.items()
            },
        }
        if confirmation:
            item["day95"] = {
                name: {
                    m: interval
                    for m, interval in ACCURACY._day_bounds(
                        ev, base, panel.days
                    ).items()
                    if m in METRICS
                }
                for name, base in references.items()
            }
            item["by_context_vs_form"] = {
                cohort: {
                    "races": int(mask.sum()),
                    **{
                        m: float(
                            (ev[m][0] - references["form"][m][0])[mask].sum()
                            / ev[m][1][mask].sum()
                        )
                        if ev[m][1][mask].sum() > 0
                        else None
                        for m in METRICS
                    },
                }
                for cohort, mask in guards.items()
            }
            item["leave_one_day_out_all_three_vs_form"] = sum(
                all(
                    (ev[m][0] - references["form"][m][0])[panel.days != day].sum() < 0
                    for m in METRICS
                )
                for day in np.unique(panel.days)
            )
            predictions[rule["id"]] = p
        results.append(item)
    return {
        "baselines": baselines,
        "rules": results,
        "days": len(set(panel.days)),
        "races": len(panel.sizes),
        "runners": len(panel.rows),
        "known_class_races": int(known.sum()),
        "coverage": {name: int(mask.sum()) for name, mask in guards.items()},
    }, predictions


def _order(item, baselines):
    ratios = [
        item["delta"][ref][m] / baselines[ref][m]
        for ref in ("v7", "draw", "form")
        for m in METRICS
    ]
    return max(ratios), sum(ratios), item["id"]


def _write_predictions(store, period, panel, predictions):
    values = {
        f"{name}_{col}": p[:, i]
        for name, p in predictions.items()
        for i, col in enumerate(probe.HEADS)
    }
    return store.write_parquet(
        f"{period}/predictions.parquet", panel.rows[keys].assign(**values)
    )


def run(output):
    store = ArtifactStore(output.resolve())
    load, pinned = probe.roi._sealed, probe.roi._pinned
    report = load(SOURCE / "report.json", "report_sha")
    select = load(pinned(SOURCE, report, "selection.json"), "selection_sha")
    common.require(
        select["selection_sha"] == report["selection_sha"],
        "DIRT_GATE_PREVIOUS_SELECTION_CHANGED",
    )
    fixed_rule = next(rule for rule in select["rules"] if rule["id"] == replay.RULE)
    raw = json.loads(pinned(SOURCE, report, "coefficients.json").read_text())
    matching = next(
        t
        for t in raw
        if all(t[k] == fixed_rule[k] for k in ("anchor", "family", "penalty"))
    )
    coefficients = np.asarray(matching["coefficients"])
    stream = probe._prepared()
    dev = {
        period: panel
        for (surface, period), panel in islice(stream, len(probe.SURFACES) * 3)
        if surface == "dirt" and period in SCREENS
    }
    common.require(tuple(dev) == SCREENS, "DIRT_GATE_DEVELOPMENT_ORDER_CHANGED")
    draw, draw_sha = prior._draw_baseline(dev)
    form, archive, historical, morning_cards, pins = prior._raw_features()
    rules = _rules()
    registration = common.seal(
        {
            "code_sha": {
                Path(file).name: common.file_sha(Path(file))
                for file in (__file__, prior.__file__, replay.__file__, probe.__file__)
            },
            "sources": pins,
            "previous_transfer_sha": report["report_sha"],
            "previous_draw_sha": draw_sha,
            "parents": {"draw": prior.DRAW, "form": replay.RULE},
            "screening": SCREENS,
            "confirmation": CHECKS,
            "rules": rules,
            "past_result_lag_days": prior.ability.LAG,
            "actual_current_race_market_prices_used": False,
            "selection": "2024 retain at most 3 distinct recipes per family, with >=30 changed races and >=12 days. 2025 freeze one eligible recipe per family by maximum base-relative deterioration, then aggregate difference; exclude blends with fewer than 30 changed races or 12 changed days.",
            "cohort_status": "Previously evaluated retrospective and saved morning cohorts. The recipes see no case-level outcomes from confirmation before selection. No prospective holdout.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    horses = set().union(*(set(p.rows.horse_id) for p in dev.values()))
    history = form.loc[form.seen_on.lt(pd.Timestamp("2026-01-01"))]
    sides = {side: prior._facts(side, history, horses) for side in (1, 2)}
    tests = rules
    lookup = {r["id"]: r for r in rules}
    distinct_predictions = {}
    for period, panel in dev.items():
        design, _, _ = prior._design(panel, historical, sides)
        anchors = _arrays(panel, draw[period], design, fixed_rule, coefficients)
        earlier = common.read(pinned(SOURCE, report, f"{period}/results.json"))
        expected = next(
            t["prediction_sha"] for t in earlier["rules"] if t["id"] == replay.RULE
        )
        common.require(
            core._hash(anchors["form"]) == expected,
            "DIRT_GATE_FORM_REPRODUCTION_CHANGED",
        )
        board, _ = _evaluate(panel, anchors, _context(panel, historical, sides), tests)
        store.write_json(f"{period}/results.json", board)
        distinct_predictions[period] = len(
            {r["prediction_sha"] for r in board["rules"]}
        )
        tests = []
        for family in dict.fromkeys(x["family"] for x in rules):
            eligible = sorted(
                (
                    r
                    for r in board["rules"]
                    if r["family"] == family
                    and r["races_changed_vs_form"] >= 30
                    and r["days_changed_vs_form"] >= 12
                ),
                key=lambda x: _order(x, board["baselines"]),
            )
            unique = {}
            for result in eligible:
                unique.setdefault(result["prediction_sha"], result)
            tests.extend(
                lookup[r["id"]]
                for r in islice(unique.values(), 3 if period == "2024" else 1)
            )
        print(
            period,
            len(board["rules"]),
            "candidates scored;",
            len(tests),
            "retained",
            flush=True,
        )
    selected = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "rules": tests,
            "confirmation_outcomes_read_before_freeze": False,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    common.require(tests, "DIRT_GATE_NO_DEVELOPMENT_CANDIDATES")

    future = {period: panel for (surface, period), panel in stream if surface == "dirt"}
    common.require(tuple(future) == CHECKS[1:], "DIRT_GATE_CONFIRMATION_ORDER_CHANGED")
    ref, morning_form, proof = prior._prepare_form(form, archive, future)
    vintage_report = load(replay.VINTAGE / "report.json", "report_sha")
    replay_report = load(VINTAGE / "report.json", "report_sha")
    fit = load(VINTAGE / "fit.json", "fit_sha")
    common.require(
        replay_report["fit_sha"] == fit["fit_sha"]
        and fit["vintage_report_sha"] == vintage_report["report_sha"]
        and fit["study_sha"] == report["report_sha"]
        and fit["rule"] == fixed_rule
        and fit["draw_rule"]["id"] == prior.DRAW,
        "DIRT_GATE_2022_FROZEN_REPLAY_CHANGED",
    )
    vintage_file = pinned(replay.VINTAGE, vintage_report, "dirt/forecasts.parquet")
    common.require(
        common.file_sha(vintage_file) == fit["vintage_file_sha"],
        "DIRT_GATE_2022_REFERENCE_CHANGED",
    )
    vintage_predictions = VINTAGE / "predictions.parquet"
    common.require(
        common.file_sha(vintage_predictions) == replay_report["forecasts_sha"],
        "DIRT_GATE_2022_PREDICTION_CHANGED",
    )
    vintage = probe.Panel(pd.read_parquet(vintage_file))
    older = {
        side: prior._facts(side, form, set(vintage.rows.horse_id)) for side in (1, 2)
    }
    evidence = {}
    for period, panel in {"2022": vintage, **future}.items():
        path = (
            vintage_predictions
            if period == "2022"
            else pinned(SOURCE, report, f"{period}/predictions.parquet")
        )
        cards, runs = {
            "2022": (historical, older),
            "2026": (historical, ref),
            "morning": (morning_cards, morning_form),
        }[period]
        anchors = _load_fixed(panel, path)
        board, predictions = _evaluate(
            panel, anchors, _context(panel, cards, runs), tests, confirmation=True
        )
        store.write_json(f"{period}/results.json", board)
        _write_predictions(store, period, panel, {**anchors, **predictions})
        evidence[period] = board
        print(
            period,
            board["races"],
            "races;",
            len(board["rules"]),
            "finalists scored",
            flush=True,
        )
    passes = {
        ref: {
            period: [
                r["id"] for r in board["rules"] if max(r["delta"][ref].values()) < 0
            ]
            for period, board in evidence.items()
        }
        for ref in BASE
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selected["selection_sha"],
                "trial_count": len(rules),
                "distinct_development_predictions": distinct_predictions,
                "finalist_count": len(tests),
                "2022_refit_replay_sha": replay_report["report_sha"],
                "2022_original_as_of_proven": False,
                "2026_original_as_of_proven": False,
                "morning_form_proof": proof,
                "fresh_future_holdout": False,
                "evidence": evidence,
                "passes": passes,
                "all_three_every_period_vs_v7": sorted(
                    set.intersection(*(set(x) for x in passes["v7"].values()))
                ),
                "all_three_every_period_vs_every_reference": sorted(
                    set.intersection(
                        *(set(x) for ref in passes.values() for x in ref.values())
                    )
                ),
                "outputs": {
                    str(path.relative_to(store.root)): common.file_sha(path)
                    for path in store.root.rglob("*")
                    if path.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
