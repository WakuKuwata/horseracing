"""Compare coherent pre-race rank adjustments against the registered v12 and v4."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_opponent_weight_release as v12
from . import stable_v11_dirt_rank_weights as previous

ROOT, common, serving, probe, audit = previous.ROOT, previous.common, previous.serving, previous.p, previous.audit
v11, v10, v4 = previous.v11, previous.v10, previous.v4
DEPLOYMENT = serving.artifact_root(ROOT) / "deployment/dirt-opponent-weight-20261202-v1"
PERIODS = ("2024", "2025", "2026", "morning")
GATES = ("all", "close_leaders", "small", "large", "diffuse")
PROFILES = {
    "winning_given_top3": (1., -.35, -.35, 0.),
    "second_vs_third": (0., 1., -1., 0.),
    "top3_vs_rest": (1., 1., 1., -1.),
    "late_rank_shape": (0., -.25, 1., -.25),
}
MAGNITUDES = (-.06, -.025, .025, .06)


def _panel(rows, p):
    return v10.prior._panel(rows, p)


def _manifest(module, pins):
    path = module.release_path(ROOT)
    return audit._sealed(path, "release_sha", pins)


def _saved(module, manifest, pins):
    path = module.release_path(ROOT).with_name("morning-predictions.parquet")
    return audit._table(path, manifest["files"][path.name], pins)


def _p(frame, prefix):
    return previous._probability(frame, prefix)


def _require_scores(panel, expected, reason):
    actual = audit._metrics(panel)
    common.require(all(abs(actual[k]-expected[k]) <= 1e-12 for k in probe.METRICS), reason)


def _baselines(pins):
    receipt = audit._sealed(DEPLOYMENT / "receipt.json", "receipt_sha", pins)
    preflight = audit._sealed(DEPLOYMENT / "preflight.json", "preflight_sha", pins)
    now, when = datetime.now(UTC), date.fromisoformat(receipt["effective_date"])
    flat, obstacle = serving.release_for(ROOT, when, now=now), serving.obstacle_release_for(ROOT, when, now=now)
    common.require(flat == receipt["flat"] and obstacle == receipt["obstacle"]
                   and preflight["turf_exact_v11"] is True and preflight["same_day_odds_invariant"] is True, "DEPTH_ACTIVE_ROUTES")
    dirt, parent, turf, jump = (_manifest(m, pins) for m in (v12, v11, v10.clock, v4))
    common.require(dirt["release_sha"] == flat["release_sha"] and jump["release_sha"] == obstacle["release_sha"]
                   and dirt["parent_release_sha"] == parent["release_sha"]
                   and parent["parent_release_sha"] == turf["release_sha"], "DEPTH_RELEASE_CHAIN")
    v12.verify_release(ROOT, dirt)
    slope_dirt, _, ledger_path, _ = v11.verify_release(ROOT, parent)
    slope_turf, metadata, history = v10.clock.verify_release(ROOT, turf)
    v4.verify_release(ROOT, jump)
    signed_dirt, signed_turf, signed_jump = (_saved(m, rel, pins) for m, rel in ((v12, dirt), (v10.clock, turf), (v4, jump)))
    assert len(signed_dirt) == 697 and len(signed_turf) == 692 and len(signed_jump) == 65
    scores_11, _, _, _ = v11._study()
    weights = audit._sealed(v12.STUDY / "rank-weight-report.json", "report_sha", pins)
    turf_ancillary = audit._sealed(v10.clock.release_path(ROOT).with_name("evaluation.json"), "evaluation_sha", pins)
    jump_ancillary = audit._sealed(v4.release_path(ROOT).with_name("evaluation.json"), "evaluation_sha", pins)
    form = serving.artifact_root(ROOT) / "release/form.parquet"
    common.require(common.file_sha(form) == history["files"][form.name] == turf["archive_form_sha"], "DEPTH_FORM_HASH")
    pins[str(form)] = turf["archive_form_sha"]
    past_turf = v10.clock.research._clock_facts(pd.read_parquet(form, columns=[*probe.KEYS, *v10.clock.research.RAW],
            filters=[("track_code", "==", 1)]), metadata)
    source = probe.forecast.dirt.t.HISTORY
    parity = audit._sealed(audit.DIRT_PARITY / "historical-report.json", "report_sha", pins)
    common.require(common.file_sha(source) == parity["research_feature_parquet_sha"], "DEPTH_ARCHIVED_CARDS")
    pins[str(source)] = parity["research_feature_parquet_sha"]
    cards_turf = pd.read_parquet(source, columns=[*probe.KEYS, *v10.clock.research.CARD], filters=[("track_code", "==", 1)])
    cards_dirt = pd.read_parquet(source, columns=[*probe.KEYS, *v11.research.CARD], filters=[("track_code", "==", 2)])
    pins[str(ledger_path)] = parent["files"][ledger_path.name]
    ledger = pd.read_parquet(ledger_path)
    p9 = serving.dirt_pace_activation(ROOT, now=now)
    p8 = serving.dirt_draw_activation(ROOT, now=now)
    p7 = serving.turf_identity_activation(ROOT, now=now)
    draw = v11.research.draw.load(ROOT, p8, p7)
    pace = v11.research.pace.load(ROOT, p9, p8)
    outputs = {name: {} for name in ("turf", "dirt", "obstacle")}
    for (surface, period), panel in probe._prepared():
        if period not in PERIODS:
            continue
        if period == "morning":
            signed, prefix = (signed_turf, "candidate") if surface == "turf" else (signed_dirt, "v12")
            np.testing.assert_array_equal(panel.rows[probe.KEYS].to_numpy(object), signed[probe.KEYS].to_numpy(object))
            projected = _panel(panel.rows, _p(signed, prefix))
        elif surface == "turf":
            fields = panel.rows[probe.KEYS].merge(cards_turf, on=probe.KEYS, validate="one_to_one")
            projected = _panel(panel.rows, v10._project(fields, panel, past_turf, slope_turf)[0])
        else:
            fields = panel.rows[probe.KEYS].merge(cards_dirt, on=probe.KEYS, validate="one_to_one")
            fallback = {}
            before = v11.research.draw.apply(fields, panel.sizes, panel.p, draw, on_fallback=fallback.update)
            ancestor = v11.research.pace.apply(fields, panel.sizes, before, pace, on_fallback=fallback.update)
            common.require(not fallback, "DEPTH_DIRT_ANCESTOR_FALLBACK")
            deck = _panel(panel.rows, ancestor)
            form_dirt = v11.research._project(fields, ledger)
            candidate = v11.research._design(deck, fields, form_dirt)[0][v11.RECIPE["family"]]
            prev = ancestor+v11.RECIPE["share"]*(deck._balanced(candidate@slope_dirt)-ancestor)
            older = _panel(panel.rows, prev)
            if period != "2024":
                expected = scores_11["frozen_checks"][period][v11.RULE]["results"]["all_dirt"]
                _require_scores(older, {m: audit._metrics(deck)[m]+expected[m]["delta"] for m in probe.METRICS},
                                "DEPTH_DIRT_ARCHIVED_V11_SCORE")
            values, failure = v12.apply(fields, deck.sizes, ancestor, prev)
            common.require(not failure, "DEPTH_DIRT_PRODUCTION_FALLBACK")
            projected = _panel(panel.rows, values)
        if surface == "turf" and period != "2024":
            _require_scores(projected, turf_ancillary["holdouts"][period]["candidate"], "DEPTH_TURF_SCORE")
        if surface == "dirt" and period != "2024":
            last = _panel(panel.rows, _p(signed_dirt, "candidate")) if period == "morning" else older
            expected = weights["scores"][period][v12.RULE]["delta"]
            _require_scores(projected, {m: audit._metrics(last)[m]+expected[m] for m in probe.METRICS}, "DEPTH_DIRT_SCORE")
        outputs[surface][period] = projected

    study_folder = probe.ROOT / v4.STUDY
    study = audit._sealed(study_folder / "report.json", "report_sha", pins)
    archives = audit._table(study_folder / "recent_pooled-predictions.parquet", study["prediction_files"]["recent_pooled"], pins)
    morning = audit._table(study_folder / "morning-predictions.parquet", study["prediction_files"]["morning"], pins)
    np.testing.assert_array_equal(signed_jump[probe.KEYS].to_numpy(object), morning[probe.KEYS].to_numpy(object))
    for period in PERIODS:
        cohort = morning if period == "morning" else archives.loc[archives.race_date.str.startswith(period)]
        prob = _p(signed_jump, "candidate") if period == "morning" else _p(cohort, v4.RULE[:12])
        panel = _panel(cohort, prob)
        _require_scores(panel, jump_ancillary["holdouts"][period]["metrics"]["candidate"], "DEPTH_HURDLE_SCORE")
        outputs["obstacle"][period] = panel
    return flat, obstacle, outputs


def _structure(panel):
    mass, prob = panel.mass, panel.p
    eps = 1e-10
    race_log = np.log(np.maximum(mass, eps))
    signals = {
        "winning_given_top3": race_log[:, 0]-np.log(np.maximum(prob[:, 2]-prob[:, 0], eps)),
        "second_vs_third": race_log[:, 1]-race_log[:, 2],
        "top3_vs_rest": np.log(np.maximum(prob[:, 2], eps))-race_log[:, 3],
        "late_rank_shape": race_log[:, 2]-np.log(np.maximum(prob[:, 1], eps)),
    }
    signals = {k: np.clip(v-(np.add.reduceat(v, panel.starts)/panel.sizes)[panel.races], -3, 3)
               for k, v in signals.items()}
    ranking = np.lexsort((panel.rows.horse_number.to_numpy(), -prob[:, 0], panel.races))
    gap = prob[ranking[panel.starts], 0]-prob[ranking[panel.starts+1], 0]
    entropy = -np.add.reduceat(prob[:, 0]*np.log(np.maximum(prob[:, 0], eps)), panel.starts)/np.log(panel.sizes)
    gates = dict(zip(GATES, (np.ones(len(gap), bool), gap <= .04, panel.sizes <= 11, panel.sizes >= 14, entropy >= .83), strict=True))
    return signals, gates


def _check(panel, rules, *, detail=False):
    signals, masks = _structure(panel)
    months, cache = {}, {}
    for key, r in rules.items():
        scope = masks[r["scope"]]
        if not scope.any():
            continue
        name, shift = r["family"], r["magnitude"]
        if (name, shift) not in cache:
            cache[name, shift] = panel._balanced(shift*signals[name][:, None]*np.array(PROFILES[name]))
        values = np.where(scope[panel.races, None], cache[name, shift], panel.p)
        panel.check(values)
        revised = probe.accuracy._events(panel.rows, values, panel.labels)
        old, new = ({k: (x[scope], d[scope]) for k, (x, d) in entry.items()} for entry in (panel.base, revised))
        x, y = map(probe.accuracy._summarize, (old, new))
        delta = {k: y[k]-x[k] for k in probe.METRICS}
        result = {"races": int(scope.sum()), "delta": delta, "relative_worst": max(delta[k]/x[k] for k in probe.METRICS)}
        if detail:
            days = panel.days[scope]
            unique = np.unique(days)
            result["days"] = len(unique)
            intervals = probe.accuracy._day_bounds(new, old, days) if len(unique) > 1 else {}
            result["paired_day95"] = {k: intervals.get(k) for k in probe.METRICS}
            result["leave_one_day_all_three"] = sum(
                all((new[k][0]-old[k][0])[days != d].sum() < 0 for k in probe.METRICS) for d in unique
            )
        months[key] = result
    return months


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    store = ArtifactStore(output.resolve())
    flat, obstacle, panels = _baselines(pins)
    rules = {common.digest([f, s, m]): {"family": f, "scope": s, "magnitude": m}
             for f, s, m in product(PROFILES, GATES, MAGNITUDES)}
    registration = common.seal({"rules": rules, "source_sha": pins, "flat_release_sha": flat["release_sha"],
                    "obstacle_release_sha": obstacle["release_sha"], "selection": "2024 only", "same_day_odds_used": False}, "registration_sha")
    store.write_json("depth-registration.json", registration)
    result = {}
    for surface, periods in panels.items():
        dev = _check(periods["2024"], rules)
        by_group = {(k, g): min((x for x in dev if rules[x][k] == g), key=lambda x: (dev[x]["relative_worst"], x))
                    for k, groups in (("family", PROFILES), ("scope", GATES)) for g in groups
                    if any(rules[x][k] == g for x in dev)}
        fixed = {x: rules[x] for x in sorted(set(by_group.values()))}
        store.write_json(f"{surface}-depth-selection.json", common.seal({"shortlist": fixed, "development": dev,
                        "registration_sha": registration["registration_sha"]}, "selection_sha"))
        scores = {period: _check(periods[period], fixed, detail=True) for period in PERIODS[1:]}
        eligible = [k for k in fixed if all(k in x and max(x[k]["delta"].values()) < 0 for x in scores.values())]
        result[surface] = {"rules_tested": len(dev), "shortlist": fixed, "scores": scores, "passed": eligible,
                           "coverage": {k: audit._coverage(v) | {"baseline_metrics": audit._metrics(v)} for k, v in periods.items()}}
    return store.write_json("depth-report.json", common.seal({"results": result, "flat_release_sha": flat["release_sha"],
                   "obstacle_release_sha": obstacle["release_sha"], "source_sha": pins, "same_day_odds_used": False}, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(run(cli.parse_args().output))
