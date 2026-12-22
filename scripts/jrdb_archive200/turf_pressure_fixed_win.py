"""Walk-forward evaluation of a places-only adjustment in high-pressure turf races."""
from datetime import timedelta
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import turf_pressure_separate_heads as separate
from . import turf_pressure_specialist as specialist

base = specialist.base
KEYS, LABELS, HEADS = specialist.KEYS, specialist.LABELS, specialist.HEADS
STAGES, RACE = specialist.STAGES, specialist.RACE
OUT = specialist.ROOT / "turf-pressure-fixed-win-v1"
SCORER = specialist.ROOT / "step23-market-evaluation-v1" / "evaluate.py"
SOURCES = {2021: "turf-pressure-holdout-2021-v1", **separate.SOURCES, **specialist.SOURCES}


def columns(stage, arm):
    return [f"{stage}_{arm}_{name}" for name in HEADS]


def load(pins):
    parts = []
    for year, folder in SOURCES.items():
        directory = specialist.ROOT / folder
        name = "v14-analogue-report.json" if year == 2021 else "corrected-report.json"
        report = base.flat.production._doc(directory/name, "report_sha", pins)
        raw = base.flat.production._doc(directory/"raw-report.json", "report_sha", pins)
        assert raw["report_sha"] == report["raw_report_sha"]
        path = base.flat._checked_file(directory/specialist.TAPE, report["files"][specialist.TAPE], pins)
        names = [col for s in STAGES for col in columns(s, "control")]
        part = pd.read_parquet(path, columns=[*KEYS, *LABELS, "training_anchor", *names])
        assert part.race_date.str.startswith(str(year)).all() and part.race_date.str[:7].nunique() == 12
        anchor = np.where(part.race_date.str[5:7].lt("07"), f"{year}-01-01", f"{year}-07-01")
        assert (part.training_anchor == anchor).all() and part.place_training_eligible.all()
        for stamp in part.training_anchor.unique():
            assert raw["fits"][stamp]["calibration"]["last_day"] < stamp
        cutoffs = report.get("correction_fits_through", {})
        assert max(cutoffs.values(), default=report.get("correction_labels_through")) < f"{year}-01-01"
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    paths, _, _ = base._load_source(pins)
    cards = pd.read_parquet(paths["training_full.parquet"], columns=[*KEYS, "track_code", base.EARLY],
                            filters=[("track_code", "=", 1), ("race_date", ">=", "2021-01-01"),
                                     ("race_date", "<", "2026-01-01")])
    assert len(cards) == len(rows)
    projected, info = specialist.closer.add_features(cards, pins)
    joined = rows.merge(projected, on=KEYS, validate="one_to_one")
    assert len(joined) == len(rows)
    return base.flat._order(joined), info


def forecast(rows, stage, plan, weights):
    fields = rows[[*KEYS, *plan["features"], *columns(stage, "control")]]
    x = specialist.design(fields, plan)
    prior = fields[columns(stage, "control")].to_numpy(float)
    shift = np.column_stack((x @ weights, np.zeros(len(rows))))
    return separate.remaining_forecast(prior, prior[:, 0], shift, separate.Layout.create(fields))


def fold(rows, stamp, period, plan):
    last = (pd.Timestamp(stamp) - timedelta(days=plan["label_lag_days"])).date().isoformat()
    train = rows.loc[rows.active & rows.race_date.between(period["train_from"], last)]
    target = rows.loc[rows.training_anchor.eq(stamp)].copy()
    active = target.loc[target.active]
    assert train.race_date.max() <= last < stamp <= target.race_date.min()
    assert train.race_id.nunique() > 50 and active.race_id.nunique() > 30
    proof = dict(first=train.race_date.min(), last=train.race_date.max(), cutoff=last,
                 races=int(train.race_id.nunique()), heads=len(train), active=int(active.race_id.nunique()))
    layout = separate.Layout.create(train)
    x = specialist.design(train, plan)
    depth = train.groupby(RACE, sort=False).place.transform("sum").to_numpy(int)
    assert np.isin(depth, [2, 3]).all()
    changed = active.assign(**base.PRICE_AND_LABEL_PROBES)
    for stage in STAGES:
        control, candidate = columns(stage, "control"), columns(stage, "candidate")
        prior = train[control].to_numpy(float)
        weights, opt = separate._fit_remaining(
            prior, prior[:, 0], layout, x, train.top2.to_numpy(float),
            train.place.to_numpy(float), depth, plan["remain"])
        assert opt["objective"] <= opt["zero"] and np.isfinite(weights).all()
        pred = forecast(active, stage, plan, weights)
        np.testing.assert_array_equal(pred, forecast(changed, stage, plan, weights))
        neutral = forecast(active, stage, plan, np.zeros_like(weights))
        np.testing.assert_allclose(neutral, active[control].to_numpy(), rtol=0, atol=1e-9)
        target[candidate] = target[control].to_numpy()
        target.loc[target.active, candidate] = pred
        before, after = target[control].to_numpy(float), target[candidate].to_numpy(float)
        assert before[:, 0].tobytes() == after[:, 0].tobytes()
        assert before[~target.active].tobytes() == after[~target.active].tobytes()
        assert np.isfinite(after).all() and (np.diff(after, axis=1) >= -1e-12).all()
        assert ((after >= 0) & (after <= 1)).all()
        totals = target.groupby(RACE)[candidate].sum().to_numpy()
        assert np.max(abs(totals - [1, 2, 3])) < 1e-8
        proof[stage] = dict(weights=weights.tolist(), optimizer=opt, max_mass_error=float(
            np.max(abs(totals - [1, 2, 3]))), changed_top2=int((before[:, 1] != after[:, 1]).sum()),
            changed_top3=int((before[:, 2] != after[:, 2]).sum()))
    print(stamp, proof["races"], proof["active"], flush=True)
    return target, proof


def fit(plan):
    files = [Path(__file__), Path(separate.__file__), Path(specialist.__file__), SCORER,
             Path(specialist.closer.old.__file__), OUT/"protocol.json"]
    pins = {str(p.resolve()): base.c.file_sha(p.resolve()) for p in files}
    rows, info = load(pins)
    gate_cols = [*KEYS, specialist.closer.RIVAL, specialist.closer.CLOSING, specialist.closer.GAIN]
    rows["active"] = specialist.gate(rows[gate_cols], plan)
    assert rows.groupby(RACE).active.nunique().eq(1).all()
    fits, parts = {}, []
    for period in plan["periods"].values():
        anchors = pd.date_range(period["start"], period["stop"], freq="6MS", inclusive="left")
        for stamp in anchors.strftime("%Y-%m-%d"):
            part, fits[stamp] = fold(rows, stamp, period, plan)
            parts.append(part)
    tape = OUT/"paired.parquet"
    names = [key for stage in STAGES for arm in ("control", "candidate") for key in columns(stage, arm)]
    base.flat._order(pd.concat(parts, ignore_index=True))[[*KEYS, *LABELS, "active", "training_anchor",
                                                           *names]].to_parquet(tape, index=False)
    receipt = dict(sha=base.c.file_sha(tape), fits=fits, projection=info, pins=pins,
                   win_bitwise=True, outside_gate_bitwise=True, inference_odds_label_invariant=True)
    (OUT/"fitting.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    return receipt


def summarize(rows, market, scorer):
    result = dict(races=int(rows.race_id.nunique()), runners=len(rows), days=int(rows.race_date.nunique()),
                  market_races=int(market.race_id.nunique()), market_runners=len(market),
                  proper=scorer["proper_scores"](rows, STAGES), market=scorer["market_scores"](market, STAGES))
    for stage in STAGES:
        assert result["proper"][stage]["win"]["candidate_minus_control"] == 0
        gap = result["market"][stage]
        cells = [gap["groups"][g]["heads"][h] for g in ("model_higher", "model_lower")
                 for h in ("top2", "place")]
        for arm in ("control", "candidate"):
            gap[f"placing_error_{arm}"] = float(np.mean([abs(c[f"{arm}_residual"]) for c in cells]))
        # The other two cells (win) are identical in each bootstrap draw.
        for group in ("model_higher", "model_lower"):
            assert gap["groups"][group]["heads"]["win"]["absolute_calibration_error_delta"] == 0
        gap["placing_error_delta"] = gap["placing_error_candidate"] - gap["placing_error_control"]
        assert abs(1.5*gap["absolute_error_macro_delta"] - gap["placing_error_delta"]) < 1e-12
        gap["placing_error_day_95"] = [v*1.5 for v in gap["absolute_error_macro_paired_day_95"]]
    return result


def evaluate(plan, receipt):
    tape = OUT/"paired.parquet"
    assert base.c.file_sha(tape) == receipt["sha"]
    scorer = runpy.run_path(str(SCORER))
    mapping = {f"{s}_{a}_{h}_probability": f"{a}_{s}_{h}" for s in STAGES
               for a in ("control", "candidate") for h in ("win", "top2", "top3")}
    results = {"sha": receipt["sha"], "production_changed": False}
    for label, period in plan["periods"].items():
        begin, stop = period["start"], period["stop"]
        rows = scorer["load_pair"](tape, begin, stop, mapping, STAGES)
        assert len(rows) == period["heads"] and rows.race_id.nunique() == period["races"]
        assert rows.race_date.str[:7].nunique() == 12 * (int(stop[:4])-int(begin[:4]))
        with TemporaryDirectory() as temp:
            market, audit = scorer["market_panel"](
                rows, {"surface": "turf", "from": begin, "until_exclusive": stop},
                Path(temp)/"incumbent.parquet", "corrected")
        out = {"market_audit": audit}
        for part, frame, prices in (("all", rows, market), ("active", rows[rows.active], market[market.active])):
            block = summarize(frame, prices, scorer)
            block["halves"] = {stamp: scorer["proper_scores"](half, STAGES)
                               for stamp, half in frame.groupby("training_anchor")}
            if stop[:4] != str(int(begin[:4])+1):
                block["years"] = {year: summarize(v, prices[prices.race_date.str.startswith(year)], scorer)
                                  for year, v in frame.groupby(frame.race_date.str[:4])}
            out[part] = block
        results[label] = out
        print(label, "scored", flush=True)
    (OUT/"evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


@threadpool_limits.wrap(limits=1)
def main():
    plan = json.loads((OUT/"protocol.json").read_text())
    receipt = fit(plan)
    evaluate(plan, receipt)


if __name__ == "__main__":
    main()
