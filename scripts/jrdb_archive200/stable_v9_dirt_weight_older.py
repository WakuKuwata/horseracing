"""Test the previously frozen dirt pace weights on earlier year-vintage fits."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v7_dirt_feature_combinations as draw_study
from . import stable_v7_dirt_transfer_replay as vintage22
from . import stable_v7_probability_candidates_older as vintage
from . import stable_v8_dirt_followup as previous
from . import stable_v9_dirt_pace_weight_study as weight

audit, draw, pace, probe = weight.audit, weight.draw, weight.pace, weight.probe
common, serving, root = audit.common, audit.serving, audit.ROOT
PREVIOUS_WEIGHTS = probe.ROOT / "stable-v9-v3-followup-20261202-v1/dirt-pace-weight"
EARLIER_CHECK = probe.ROOT / "stable-v8-dirt-followup-adoption-review-20261202-v1/report.json"


def _project(panel, source):
    fields = panel.rows[probe.KEYS].merge(source, on=probe.KEYS, how="left", validate="one_to_one")
    common.require(fields.distance.gt(0).all() and fields.track_code.eq(draw.TRACK_CODE).all(), "DIRT_OLDER_CARD")
    raw = fields[list(pace.RAW_FEATURES)].to_numpy(float, na_value=np.nan)
    design = np.concatenate([pace.design(block) for block in np.split(raw, panel.starts[1:])])
    draw_x = previous.transfer._standardize(fields[list(draw.FEATURES)], panel)
    return fields, draw_x, design


def _draw(fields, panel, coefficients):
    missing = {}
    p = draw.apply(fields, panel.sizes, panel.p, coefficients, on_fallback=missing.update)
    common.require(not missing, "DIRT_OLDER_DRAW_FALLBACK")
    return p


def _panel(panel, p):
    return probe.Panel(panel.rows.assign(**dict(zip(probe.HEADS, p.T, strict=True))))


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    evidence = audit._sealed(root / audit.DEPLOYMENT, "receipt_sha", pins)
    registered = serving.release_for(root, date.fromisoformat(evidence["effective_date"]), now=datetime.now(UTC))
    prior = audit._sealed(PREVIOUS_WEIGHTS / "weight-report.json", "report_sha", pins)
    select = audit._sealed(PREVIOUS_WEIGHTS / "weight-selection.json", "selection_sha", pins)
    earlier = audit._sealed(EARLIER_CHECK, "report_sha", pins)
    common.require(registered == evidence["dirt"] and prior["production_release_sha"] == registered["release_sha"]
                   and prior["selected"] == select["selected"] and select["registration_sha"] == prior["registration_sha"]
                   and earlier["rule_id"] == pace.RULE, "DIRT_OLDER_RULE_BINDING")
    rules = {key: prior["rules"][key] for key in prior["improve_three_on_every_holdout"]}
    by_surface, archives, history_sha = vintage._older_panels()
    y22 = audit._sealed(vintage22.VINTAGE / "report.json", "report_sha", pins)
    f22 = "dirt/forecasts.parquet"
    panel22 = probe.Panel(audit._table(vintage22.VINTAGE / f22, y22["outputs"][f22], pins))
    common.require(earlier["old_source_pins"] == {"historical_matrix_sha": history_sha,
                   "vintage_2020_21": archives, "vintage_2022": y22["report_sha"]}, "DIRT_OLDER_SOURCE_BINDING")
    panels = {**{y: by_surface["dirt", y] for y in vintage.EARLY}, "2022": panel22}
    path = probe.forecast.dirt.t.HISTORY
    common.require(common.file_sha(path) == history_sha, "DIRT_OLDER_HISTORY_PIN")
    pins[str(path)] = history_sha
    cards = pd.read_parquet(path, columns=[*probe.KEYS, "track_code", "distance", *pace.RAW_FEATURES])
    inputs = {y: _project(panel, cards) for y, panel in panels.items()}
    results = {}
    for fit, test in (("2020", "2021"), ("2021", "2022")):
        train, holdout = panels[fit], panels[test]
        common.require((date.fromisoformat(holdout.days.min()) - date.fromisoformat(train.days.max())).days >= 8,
                       "DIRT_OLDER_TRAIN_AFTER_TEST")
        fit_fields, x, z = inputs[fit]
        test_fields = inputs[test][0]
        draw_fit = previous.residual._fit(train, x, draw_study.PENALTY)
        fit_base = _panel(train, _draw(fit_fields, train, draw_fit))
        pace_fit = previous.residual._fit(fit_base, z, earlier["rule"]["penalty"])
        before = _draw(test_fields, holdout, draw_fit)
        failed = {}
        incumbent = pace.apply(test_fields, holdout.sizes, before, pace_fit, on_fallback=failed.update)
        common.require(not failed, "DIRT_OLDER_PACE_FALLBACK")
        masks = weight._scope(holdout, test_fields)
        archived = earlier["old_annual_recipe"][test]
        check = weight._evaluate(holdout, before, incumbent, masks["all_middle"], detail=False)
        common.require(check["races"] == archived["eligible_races"]
                       and all(abs(check["delta"][m] - archived["middle"][m]["delta"]) <= 1e-11 for m in probe.METRICS),
                       "DIRT_OLDER_VINTAGE_PARITY")
        results[test] = {
            key: weight._evaluate(holdout, incumbent,
                                  weight._values(holdout, before, incumbent, masks[r["scope"]], r["weight"]),
                                  masks[r["scope"]], detail=True)
            for key, r in rules.items()
        }
    passed = [key for key in rules if all(max(board[key]["delta"].values()) < 0 for board in results.values())]
    return ArtifactStore(output.resolve()).write_json("older-dirt-weight.json", common.seal({
        "production_release_sha": registered["release_sha"], "source_sha": pins,
        "source_selection_sha": select["selection_sha"], "rules": rules, "results": results,
        "best_scope_all": prior["selected"]["all_middle"], "all_three_in_both": passed,
        "same_day_odds_used": False, "baseline": "v9 45% pace recipe with earlier chronological coefficients",
        "fitting": {"2021": "2020", "2022": "2021"},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
