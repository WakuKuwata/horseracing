"""Compare lagged JRDB dirt and turf form as additions to frozen dirt forecasts."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from itertools import islice, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.normalize import CLASS_FROM_JOKEN
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import ability_ablation as ability
from . import stable_forecast as deployed
from . import stable_v7_feature_residual as residual

probe, common, keys = residual.probe, residual.common, residual.KEYS
core = residual.forecast.c
SOURCE = probe.ROOT / "stable-v7-feature-residual-20261202-v1"
DRAW = "52587f2635851cc0acb746443397ebb5b311a35100902f5a0279e5ca4850edd6"
TRAIN, SCREEN, SELECT = "2023", "2024", "2025"
CONFIRM = ("2026", "morning")
METRICS = ("winner_nll", "top2_brier", "place_brier")
PENALTIES = (0.03, 0.12, 0.48)
SHARES = (0.20, 0.45, 0.70)
FAMILIES = (
    "observed_experience",
    "dirt_only_form",
    "turf_only_form",
    "turf_support_when_dirt_sparse",
    "pace_transfer",
    "distance_and_recency",
    "early_workout",
    "combined_transfer",
)
SCOPES = ("all_dirt", "debut_or_maiden", "sparse_dirt_field", "turf_switch_field")
CURRENT = [
    "distance",
    "joken_code",
    "cyb_workout_index",
    "cyb_finish_index",
    "cha_workout_days_ago",
    "idm",
]
PAST = [
    "track_code",
    "distance",
    "finish_order",
    "finish_time",
    "first_3f",
    "last_3f",
    "corner_1",
]
PAST_SCORES = ("finish", "clock", "early", "late", "position_gain")


def _field_scores(rows):
    rows = rows.sort_values(keys).reset_index(drop=True).copy()
    common.require(not rows.duplicated(keys).any(), "DIRT_TRANSFER_FORM_DUPLICATED")
    groups = rows.groupby(keys[:2], sort=False)
    counts = groups.horse_number.transform("size").sub(1).where(lambda x: x > 0)
    rows["finish"] = (rows.finish_order - 1) / counts
    clock = rows.finish_time.where(rows.finish_time.gt(0) & rows.finish_order.notna())
    rows["clock"] = (
        clock - clock.groupby([rows.race_date, rows.race_id]).transform("min")
    ) / (rows.distance / 1000)
    for name, col in (("early", "first_3f"), ("late", "last_3f")):
        split = rows[col].where(rows[col].between(20, 65) & rows.finish_order.notna())
        group = split.groupby([rows.race_date, rows.race_id])
        rows[name] = (group.rank() - 1) / counts.where(
            group.transform("count").eq(counts + 1)
        )
    rows["position_gain"] = (
        rows.corner_1.where(rows.corner_1.between(1, counts + 1)) - rows.finish_order
    ) / counts
    rows["seen_on"] = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    rows["effective_on"] = rows.seen_on + pd.Timedelta(days=ability.LAG)
    return rows[
        ["horse_id", "track_code", "distance", "seen_on", "effective_on", *PAST_SCORES]
    ]


def _facts(side, history, horses):
    frame = history.loc[
        history.track_code.eq(side) & history.horse_id.isin(horses)
    ].copy()
    frame = frame.sort_values(["horse_id", "seen_on"]).reset_index(drop=True)
    common.require(
        not frame.duplicated(["horse_id", "seen_on"]).any(),
        "DIRT_TRANSFER_HORSE_HISTORY_AMBIGUOUS",
    )
    group = frame.groupby("horse_id", sort=False)
    frame["count"] = group.cumcount() + 1
    frame[[f"mean_{name}" for name in PAST_SCORES]] = (
        group[list(PAST_SCORES)]
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(0)
        .reindex(frame.index)
        .to_numpy()
    )
    return frame.drop(columns=["track_code", *PAST_SCORES])


def _raw_features():
    prior_path = core.refine.RELEASE / "manifest.json"
    archive = core._sealed(prior_path, "release_sha")
    packaged = prior_path.with_name("form.parquet")
    common.require(
        common.file_sha(packaged) == archive["files"]["form.parquet"],
        "DIRT_TRANSFER_ARCHIVE_CHANGED",
    )
    archived = _field_scores(pd.read_parquet(packaged, columns=[*keys, *PAST]))
    v7 = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    history = residual.forecast.dirt.t.HISTORY
    morning = core.REPLAY.with_name("morning-features.parquet")
    morning_receipt = core._sealed(core.REPLAY, "morning_sha")
    common.require(
        common.file_sha(history) == v7["sources"][str(history)]
        and common.file_sha(core.REPLAY) == v7["sources"][str(core.REPLAY)]
        and common.file_sha(morning)
        == morning_receipt["files"][morning.name]["sha256"],
        "DIRT_TRANSFER_CARD_CHANGED",
    )
    history_rows = pd.read_parquet(history, columns=[*keys, *CURRENT])
    morning_rows = pd.read_parquet(morning, columns=[*keys, *CURRENT])
    return (
        archived,
        archive,
        history_rows,
        morning_rows,
        {
            str(path): common.file_sha(path)
            for path in (
                prior_path,
                packaged,
                history,
                morning,
                core.REPLAY,
                core.MORNING,
            )
        },
    )


def _prepare_form(archived, archive, panels):
    targets = pd.concat([p.rows[keys] for p in panels.values()], ignore_index=True)
    horses = set(targets.horse_id)
    historic = {side: _facts(side, archived, horses) for side in (1, 2)}
    manifest = core.refine.rank._manifest(core.MORNING, "jrdb-morning-dataset-v1")
    proof, saved, sources = {}, {}, {}
    for stamp, rows in panels["morning"].rows.groupby("race_date", sort=True):
        cutoff = deployed.dt.datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        day = date.fromisoformat(stamp)
        end = day - timedelta(days=ability.LAG)
        common.require(
            deployed.dt.datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "DIRT_TRANSFER_ARCHIVE_TOO_LATE",
        )
        members = deployed._recent(end, cutoff)
        for member in members:
            if member.source_id not in saved:
                saved[member.source_id] = _field_scores(
                    deployed._result_fields(member)[0][[*keys, *PAST]]
                )
        appended = [saved[m.source_id] for m in members]
        available = (
            pd.concat([archived, *appended], ignore_index=True)
            if appended
            else archived
        )
        sources[stamp] = {
            side: _facts(side, available, set(rows.horse_id)) for side in (1, 2)
        }
        proof[stamp] = {
            "cutoff": cutoff.isoformat(),
            "last_eligible_result_date": end.isoformat(),
            "extra_formal_sed": [core.morning.reference(m) for m in members],
        }
    return historic, sources, proof


def _asof(rows, sides):
    day = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    observed = {}
    for side, facts in sides.items():
        found = ability._asof(rows, facts, ["horse_id"], day)
        available = found.seen_on.notna()
        age = (day - found.seen_on).dt.days
        common.require(
            age[available].ge(ability.LAG).all(), "DIRT_TRANSFER_RESULT_LEAKAGE"
        )
        observed[side] = found.drop(columns="seen_on").assign(days=age)
    return observed


def _standardize(frame, panel):
    values = frame.to_numpy(float, na_value=np.nan)
    present = np.isfinite(values)
    observed = np.where(present, values, 0)
    n = np.maximum(np.add.reduceat(present, panel.starts, axis=0), 1)
    mean = np.add.reduceat(observed, panel.starts, axis=0) / n
    centered = np.where(present, values - mean[panel.races], 0.0)
    spread = np.sqrt(np.add.reduceat(centered**2, panel.starts, axis=0) / n)
    return np.clip(centered / np.maximum(spread[panel.races], 1e-8), -3, 3)


def _design(panel, cards, sides):
    rows = panel.rows[keys].merge(cards, on=keys, validate="one_to_one", sort=False)
    common.require(len(rows) == len(panel.rows), "DIRT_TRANSFER_CARD_JOIN_INCOMPLETE")
    if isinstance(sides, dict) and all(isinstance(k, str) for k in sides):
        items = [
            _asof(part, sides[stamp])
            for stamp, part in rows.groupby("race_date", sort=True)
        ]
        prior = {
            side: pd.concat([item[side] for item in items]).reindex(rows.index)
            for side in (1, 2)
        }
    else:
        prior = _asof(rows, sides)
    turf, dirt = prior[1], prior[2]
    turf_count, dirt_count = turf["count"].fillna(0), dirt["count"].fillna(0)
    none = turf_count.eq(0) & dirt_count.eq(0)
    turf_last = turf.days.fillna(np.inf).lt(dirt.days.fillna(np.inf))
    older_surface_supported = (1 / (1 + dirt_count)) * np.exp(-turf.days / 365)
    workout_age = rows.cha_workout_days_ago.clip(lower=0)
    workout_weight = np.exp(-workout_age / 10)
    dirt_gap, turf_gap = (
        (rows.distance - dirt.distance).abs(),
        (rows.distance - turf.distance).abs(),
    )
    pressure = (
        pd.Series(dirt.mean_early.fillna(turf.mean_early).le(0.25))
        .groupby(rows.race_id)
        .transform("mean")
    )
    groups = {
        "observed_experience": pd.DataFrame(
            {
                "dirt": np.log1p(dirt_count),
                "turf": np.log1p(turf_count),
                "no_form": none,
                "first_dirt_after_turf": turf_count.gt(0) & dirt_count.eq(0),
                "dirt_return": dirt_count.gt(0) & turf_last,
            }
        ),
        "dirt_only_form": dirt[[f"mean_{key}" for key in PAST_SCORES]],
        "turf_only_form": turf[[f"mean_{key}" for key in PAST_SCORES]],
        "turf_support_when_dirt_sparse": turf[
            [f"mean_{key}" for key in PAST_SCORES]
        ].mul(older_surface_supported, axis=0),
        "pace_transfer": pd.DataFrame(
            {
                "turf_early": turf.mean_early * older_surface_supported * pressure,
                "turf_late": turf.mean_late * older_surface_supported * pressure,
                "dirt_early": dirt.mean_early * pressure,
                "dirt_late": dirt.mean_late * pressure,
                "different_pace": (dirt.mean_early - turf.mean_early)
                * older_surface_supported,
                "turf_gain_under_pressure": turf.mean_position_gain
                * older_surface_supported
                * pressure,
            }
        ),
        "distance_and_recency": pd.DataFrame(
            {
                "dirt_rest": np.log1p(dirt.days),
                "turf_rest": np.log1p(turf.days),
                "dirt_trip": dirt_gap,
                "turf_trip": turf_gap,
                "dirt_finish_and_trip": dirt.mean_finish * np.exp(-dirt_gap / 600),
                "transfer_finish_and_trip": turf.mean_finish
                * np.exp(-turf_gap / 600)
                * older_surface_supported,
            }
        ),
        "early_workout": pd.DataFrame(
            {
                "fresh_workout": rows.cyb_workout_index * workout_weight,
                "fresh_finish": rows.cyb_finish_index * workout_weight,
                "weak_history_workout": rows.cyb_workout_index / (1 + dirt_count),
                "unraced_workout": rows.cyb_workout_index.where(none),
                "unraced_finish": rows.cyb_finish_index.where(none),
                "unraced_idm": rows.idm.where(none),
            }
        ),
    }
    designs = {name: _standardize(frame, panel) for name, frame in groups.items()}
    designs["combined_transfer"] = np.concatenate(list(designs.values()), axis=1)
    code = rows.joken_code.astype("string").str.strip().to_numpy(dtype=str, na_value="")
    common.require(
        np.array_equal(code, code[panel.starts][panel.races]),
        "DIRT_TRANSFER_CLASS_DIFFERS_WITHIN_FIELD",
    )
    active = np.isin(code[panel.starts], list(CLASS_FROM_JOKEN))
    sparse = (
        np.add.reduceat(dirt_count.le(2).to_numpy(dtype=int), panel.starts) * 2
        >= panel.sizes
    )
    switches = (
        np.add.reduceat(turf_last.to_numpy(dtype=int), panel.starts) * 5 >= panel.sizes
    )
    gates = dict(
        zip(
            SCOPES,
            (
                np.ones(len(panel.sizes), dtype=bool),
                active & np.isin(code[panel.starts], ("A1", "A3")),
                sparse,
                switches,
            ),
            strict=True,
        )
    )
    support = {
        "races": len(panel.sizes),
        "runners": len(rows),
        "no_prior_observed": int(none.sum()),
        "dirt_history": int(dirt_count.gt(0).sum()),
        "turf_history": int(turf_count.gt(0).sum()),
        "turf_only_history": int((turf_count.gt(0) & dirt_count.eq(0)).sum()),
        "races_by_gate": {k: int(v.sum()) for k, v in gates.items()},
    }
    return designs, gates, support


def _draw_baseline(panels):
    report = probe.roi._sealed(SOURCE / "report.json", "report_sha")
    selection = probe.roi._sealed(
        probe.roi._pinned(SOURCE, report, "selection.json"), "selection_sha"
    )
    common.require(
        selection["selected"]["dirt"]["draw_and_weight"] == DRAW,
        "DIRT_TRANSFER_DRAW_RECIPE_CHANGED",
    )
    spec = next(
        t
        for t in json.loads(probe.roi._pinned(SOURCE, report, "rules.json").read_text())
        if t["id"] == DRAW
    )
    coefficients = next(
        t["coefficients"]
        for t in json.loads(
            probe.roi._pinned(SOURCE, report, "dirt/coefficients.json").read_text()
        )
        if t["family"] == spec["family"] and t["penalty"] == spec["penalty"]
    )
    inputs, _ = residual._feature_inputs()
    fixed = {}
    for period, panel in panels.items():
        x = residual._design(
            panel, inputs["morning" if period == "morning" else "historical"]
        )[spec["family"]]
        values = panel.p + spec["share"] * (
            panel._balanced(x @ np.asarray(coefficients)) - panel.p
        )
        if period in (SELECT, *CONFIRM):
            expected = next(
                t
                for t in report["surfaces"]["dirt"]["periods"][period]["finalists"]
                if t["id"] == DRAW
            )
            common.require(
                probe._score_values(panel, spec, values)["prediction_sha"]
                == expected["prediction_sha"],
                "DIRT_TRANSFER_DRAW_PREDICTION_CHANGED",
            )
        fixed[period] = probe.Panel(
            panel.rows.assign(**dict(zip(probe.HEADS, values.T, strict=True)))
        )
    return fixed, report["report_sha"]


def _cases():
    rows = [
        {
            "anchor": anchor,
            "family": family,
            "penalty": penalty,
            "share": share,
            "scope": scope,
        }
        for anchor, family, penalty, share, scope in product(
            ("v7", "draw"), FAMILIES, PENALTIES, SHARES, SCOPES
        )
    ]
    return [{**row, "id": common.digest(row)} for row in rows]


def _score(panels, designs, gates, fitted, rules, *, detailed=False):
    main = panels["v7"]
    event = {k: p.base for k, p in panels.items()}
    base = {k: probe.accuracy._summarize(v) for k, v in event.items()}
    adjusted, forecasts, board = {}, {}, []
    for rule in rules:
        anchor = panels[rule["anchor"]]
        name = rule["anchor"], rule["family"], rule["penalty"]
        if name not in adjusted:
            adjusted[name] = anchor._balanced(designs[rule["family"]] @ fitted[name])
        gate = gates[rule["scope"]]
        candidate = anchor.p + rule["share"] * (adjusted[name] - anchor.p)
        values = np.where(gate[anchor.races, None], candidate, anchor.p)
        anchor.check(values)
        observations = probe.accuracy._events(main.rows, values, main.labels)
        scores = probe.accuracy._summarize(observations)
        info = {
            **rule,
            "races_adjusted": int(gate.sum()),
            "days_adjusted": len(set(main.days[gate])),
            "delta": {
                p: {m: scores[m] - ref[m] for m in METRICS} for p, ref in base.items()
            },
            "prediction_sha": core._hash(values),
        }
        if detailed:
            info["day95"] = {
                k: {
                    m: interval
                    for m, interval in probe.accuracy._day_bounds(
                        observations, ev, main.days
                    ).items()
                    if m in METRICS
                }
                for k, ev in event.items()
            }
            info["leave_one_day_out_all_three_vs_v7"] = sum(
                all(
                    (observations[m][0] - event["v7"][m][0])[main.days != day].sum() < 0
                    for m in METRICS
                )
                for day in np.unique(main.days)
            )
            forecasts[rule["id"]] = values
        board.append(info)
    return {
        "baselines": base,
        "rules": board,
        "days": len(set(main.days)),
        "races": len(main.sizes),
    }, forecasts


def _order(rule, baselines):
    relative = [
        rule["delta"][name][metric] / refs[metric]
        for name, refs in baselines.items()
        for metric in METRICS
    ]
    return max(relative), sum(relative), rule["id"]


def run(output):
    store = ArtifactStore(output.resolve())
    stream = iter(probe._prepared())
    v7 = {
        period: panel
        for (surface, period), panel in islice(stream, len(probe.SURFACES) * 3)
        if surface == "dirt"
    }
    common.require(
        tuple(v7) == (TRAIN, SCREEN, SELECT), "DIRT_TRANSFER_DEVELOPMENT_ORDER_CHANGED"
    )
    draw, draw_sha = _draw_baseline(v7)
    form, archive, historical, mornings, pins = _raw_features()
    development_horses = set().union(*(set(p.rows.horse_id) for p in v7.values()))
    prior = {
        side: _facts(
            side,
            form.loc[form.seen_on.lt(pd.Timestamp("2026-01-01"))],
            development_horses,
        )
        for side in (1, 2)
    }
    designs, gates, support = {}, {}, {}
    for period, panel in v7.items():
        designs[period], gates[period], support[period] = _design(
            panel, historical, prior
        )
    rules = _cases()
    registry = common.seal(
        {
            "source_pins": pins,
            "method_sha": common.file_sha(Path(__file__)),
            "draw_report_sha": draw_sha,
            "v7_forecast_sha": probe.roi._sealed(
                probe.INPUT / "report.json", "report_sha"
            )["report_sha"],
            "rules": rules,
            "features": FAMILIES,
            "date_lag_days": ability.LAG,
            "fit": TRAIN,
            "screen": SCREEN,
            "select": SELECT,
            "confirmation": CONFIRM,
            "actual_current_race_market_prices_used": False,
            "historical_as_of_proven": False,
            "status": "Existing research cohorts. Only original morning inputs and past SED meet observed availability checks.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registry)
    panel = {period: {"v7": v7[period], "draw": draw[period]} for period in v7}
    fitted = {
        (anchor, family, penalty): residual._fit(
            panel[TRAIN][anchor], designs[TRAIN][family], penalty
        )
        for anchor, family, penalty in product(("v7", "draw"), FAMILIES, PENALTIES)
    }
    print(len(fitted), "fit combinations completed", flush=True)
    store.write_json(
        "coefficients.json",
        [
            {"anchor": a, "family": f, "penalty": p, "coefficients": x.tolist()}
            for (a, f, p), x in fitted.items()
        ],
    )
    screen, _ = _score(panel[SCREEN], designs[SCREEN], gates[SCREEN], fitted, rules)
    store.write_json(f"{SCREEN}/results.json", screen)
    lookup = {t["id"]: t for t in rules}
    possible = [
        r
        for r in screen["rules"]
        if r["races_adjusted"] >= 60 and r["days_adjusted"] >= 20
    ]
    semifinal = []
    for anchor, family in product(("v7", "draw"), FAMILIES):
        region = [
            r for r in possible if r["anchor"] == anchor and r["family"] == family
        ]
        semifinal.extend(
            lookup[r["id"]]
            for r in sorted(region, key=lambda x: _order(x, screen["baselines"]))[:2]
        )
    select, _ = _score(panel[SELECT], designs[SELECT], gates[SELECT], fitted, semifinal)
    store.write_json(f"{SELECT}/results.json", select)
    choices = {}
    for anchor, family in product(("v7", "draw"), FAMILIES):
        region = [
            r
            for r in select["rules"]
            if r["anchor"] == anchor and r["family"] == family
        ]
        if region:
            choices[f"{anchor}/{family}"] = min(
                region, key=lambda x: _order(x, select["baselines"])
            )["id"]
    chosen = [lookup[t] for t in dict.fromkeys(choices.values())]
    selection = common.seal(
        {
            "registration_sha": registry["registration_sha"],
            "choices": choices,
            "rules": chosen,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    v7 = {period: panel for (surface, period), panel in stream if surface == "dirt"}
    common.require(tuple(v7) == CONFIRM, "DIRT_TRANSFER_CONFIRMATION_ORDER_CHANGED")
    draw, _ = _draw_baseline(v7)
    panel = {period: {"v7": v7[period], "draw": draw[period]} for period in v7}
    prior, observed, proof = _prepare_form(form, archive, v7)
    for period, view in v7.items():
        morning = period == "morning"
        designs[period], gates[period], support[period] = _design(
            view, mornings if morning else historical, observed if morning else prior
        )
    results = {}
    for period in CONFIRM:
        summary, predictions = _score(
            panel[period], designs[period], gates[period], fitted, chosen, detailed=True
        )
        store.write_json(f"{period}/results.json", summary)
        items = {"v7": v7[period].p, "draw": draw[period].p, **predictions}
        cols = {
            f"{name}_{col}": p[:, i]
            for name, p in items.items()
            for i, col in enumerate(probe.HEADS)
        }
        store.write_parquet(
            f"{period}/predictions.parquet", v7[period].rows[keys].assign(**cols)
        )
        results[period] = summary
        print(period, len(chosen), summary["races"], flush=True)
    passes = {
        p: {
            ref: [t["id"] for t in b["rules"] if max(t["delta"][ref].values()) < 0]
            for ref in ("v7", "draw")
        }
        for p, b in results.items()
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registry["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "development_candidates": len(rules),
                "distinct_screen_predictions": len(
                    {r["prediction_sha"] for r in screen["rules"]}
                ),
                "fit_count": len(fitted),
                "finalists": len(chosen),
                "coverage": support,
                "evidence": results,
                "formal_sed_morning_proof": proof,
                "passes": passes,
                "passes_every_holdout_against_both": sorted(
                    set.intersection(
                        *(set(v) for a in passes.values() for v in a.values())
                    )
                ),
                "fresh_future_holdout": False,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
