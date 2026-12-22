"""Check frozen v11 rank weights on earlier chronological recipe refits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v9_dirt_weight_older as parents
from . import stable_v11_dirt_rank_weights as ranks

p, audit, common, v11, ROOT = ranks.p, ranks.audit, ranks.common, ranks.v11, ranks.ROOT
REPORT = p.ROOT / "stable-v11-v4-continuation-20261202-v1/rank-weight-report.json"


def _pace(panel, fields, before, coefficients):
    failure = {}
    result = v11.research.pace.apply(fields, panel.sizes, before, coefficients, on_fallback=failure.update)
    common.require(not failure, "V11_RANK_OLDER_PACE_FALLBACK")
    return parents._panel(panel, result)


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    report = audit._sealed(REPORT, "report_sha", pins)
    manifest = audit._sealed(v11.release_path(ROOT), "release_sha", pins)
    _, _, ledger_path, _ = v11.verify_release(ROOT, manifest)
    common.require(manifest["release_sha"] == report["flat_release_sha"], "V11_RANK_OLDER_RELEASE")
    earlier = audit._sealed(p.ROOT / v11.STUDY / "older-2021-2022-diagnostic.json", "audit_sha", pins)
    common.require(earlier["audit_sha"] == v11.OLDER_SHA, "V11_RANK_OLDER_REFERENCE")
    rules = {k: report["frozen"][k] for k in report["passes"]}
    years, _, history_sha = parents.vintage._older_panels()
    y22 = audit._sealed(parents.vintage22.VINTAGE / "report.json", "report_sha", pins)
    file = "dirt/forecasts.parquet"
    bars = {**{k: years["dirt", k] for k in parents.vintage.EARLY},
            "2022": p.Panel(audit._table(parents.vintage22.VINTAGE / file, y22["outputs"][file], pins))}
    source = p.forecast.dirt.t.HISTORY
    common.require(common.file_sha(source) == history_sha == earlier["sources"][str(source)], "V11_RANK_OLDER_CARD")
    pins[str(source)] = history_sha
    archive = pd.read_parquet(source, columns=[*p.KEYS, "track_code", "distance", *v11.research.pace.RAW_FEATURES])
    assembled = {year: parents._project(panel, archive) for year, panel in bars.items()}
    pins[str(ledger_path)] = manifest["files"][ledger_path.name]
    ledger = pd.read_parquet(ledger_path)
    feats = {year: v11.research._project(fields, ledger) for year, (fields, _, _) in assembled.items()}
    results = {}
    for fit, test in (("2020", "2021"), ("2021", "2022")):
        train, held = bars[fit], bars[test]
        common.require(train.days.max() < held.days.min(), "V11_RANK_OLDER_TIME")
        card, x, z = assembled[fit]
        sample = assembled[test][0]
        residual = parents.previous.residual
        draw = residual._fit(train, x, parents.draw_study.PENALTY)
        train_draw, test_draw = parents._draw(card, train, draw), parents._draw(sample, held, draw)
        pace = residual._fit(parents._panel(train, train_draw), z, .04)
        train_10, test_10 = _pace(train, card, train_draw, pace), _pace(held, sample, test_draw, pace)
        family = v11.RECIPE["family"]
        term_fit = v11.research._design(train_10, card, feats[fit])[0][family]
        term_test, gates, _ = v11.research._design(test_10, sample, feats[test])
        coefficients = residual._fit(train_10, term_fit, v11.RECIPE["penalty"])
        exposed = test_10.p + v11.RECIPE["share"] * (test_10._balanced(term_test[family] @ coefficients)-test_10.p)
        test_11 = parents._panel(held, exposed)
        known = earlier["results"][test][v11.RULE]
        common.require(len(test_11.sizes) == known["races"] and all(
                       abs(audit._metrics(test_11)[m]-audit._metrics(test_10)[m]-known["delta"][m]) < 1e-11
                       for m in p.METRICS), "V11_RANK_OLDER_ANCHOR_DRIFT")
        results[test] = ranks._score((test_11, test_10.p, gates), rules)
    both = [key for key in rules if all(max(board[key]["delta"].values()) < 0 for board in results.values())]
    return ArtifactStore(output.resolve()).write_json("rank-weight-older.json", common.seal({
        "source_sha": pins, "rules": rules, "old_v11_65_reproduced": True, "scores": results,
        "fit_to_test": {"2020": "2021", "2021": "2022"}, "passes_both": both, "same_day_odds_used": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
