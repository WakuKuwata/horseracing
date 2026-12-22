"""Fit an odds-free finishing-order correction only in crowded turf fields."""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import step23_market_turf as base
from . import turf_closer_response_features as closer
from .stable_v7_probability_probe import Panel

KEYS, LABELS, HEADS = base.KEYS, base.LABELS, base.HEADS
RACE = KEYS[:2]
STAGES = ("raw", "corrected")
SOURCES = {
    2023: "turf-closer-holdout-2023-v1",
    2024: "turf-lead-holdout-2024-v1",
    2025: "turf-start-refinement-2025-v1",
}
TAPE = "historical-corrected-paired-predictions.parquet"
ROOT = base.OUT.parent
OUT = ROOT / "turf-pressure-specialist-v1"


def load_data(pins):
    tapes = []
    for year, directory in SOURCES.items():
        parent = ROOT/directory
        report = base.flat.production._doc(parent/"corrected-report.json","report_sha",pins)
        path = base.flat._checked_file(parent/TAPE, report["files"][TAPE], pins)
        cols = [f"{state}_control_{head}" for state in STAGES for head in HEADS]
        tape = pd.read_parquet(path,columns=[*KEYS,*LABELS,"training_anchor",*cols])
        assert tape.race_date.str.startswith(str(year)).all()
        assert tape.training_anchor.nunique() == 2 and tape.race_date.str[:7].nunique() == 12
        tapes.append(tape)
    tape = base.flat._order(pd.concat(tapes,ignore_index=True))
    assert not tape.duplicated(KEYS).any()
    fields, _, _ = base._load_source(pins)
    cards = pd.read_parquet(fields["training_full.parquet"], columns=[*KEYS,"track_code",base.EARLY],
                           filters=[("race_date",">=","2023-01-01"),("race_date","<","2026-01-01"),("track_code","=",1)])
    assert len(cards) == len(tape)
    features, info = closer.add_features(cards,pins)
    rows = tape.merge(features,on=KEYS,validate="one_to_one")
    assert len(rows) == len(tape)
    return base.flat._order(rows), info


def gate(rows, plan):
    groups = [rows[c] for c in RACE]
    fields = [closer.GAIN,closer.CLOSING,closer.RIVAL]
    known = rows[fields].notna().all(axis=1)
    count = known.groupby(groups).transform("sum")
    size = known.groupby(groups).transform("size")
    strength = rows[closer.RIVAL].groupby(groups).transform("median")
    rule = plan["gate"]
    return (strength.ge(rule["median_rival_forward_share_at_least"]) &
            count.ge(rule["both_response_and_pressure_known_minimum"]) &
            count.ge(rule["both_response_and_pressure_known_share_at_least"]*size))


def design(rows, plan):
    linear = rows[plan["features"]].astype(float)
    groups = [rows[c] for c in RACE]
    center = linear.groupby(groups).transform("mean")
    dev = (linear-center).fillna(0)
    n = linear.notna().groupby(groups).transform("sum")
    scale = dev.pow(2).groupby(groups).transform("sum").div(n.where(n.gt(0))).pow(.5)
    return dev.div(scale.where(scale.gt(1e-8))).fillna(0).clip(-2.5,2.5).to_numpy()


def panelize(rows, stage):
    mapping = {f"{stage}_control_{head}": head for head in HEADS}
    # Matching keys and signed historic finish events only.
    return Panel(rows[[*KEYS,*LABELS,*mapping]].rename(columns=mapping))


def fit_loss(panel, features, penalty, weights):
    w = weights.reshape(features.shape[1],3)
    shift = np.column_stack((features@w, np.zeros(len(features))))
    balanced = panel._balanced(shift)
    mass = np.diff(np.column_stack((np.zeros(len(features)),balanced,np.ones(len(features)))),axis=1)
    target = panel.outcomes
    # With fixed row/column totals, dual normalizer derivatives cancel.
    loss = -float(np.sum(np.log(np.maximum(mass,1e-15))*target) / len(features))
    gradient = features.T@(mass[:, :3]-target[:, :3])/len(features)
    return loss+.5*penalty*float(weights@weights), gradient.ravel()+penalty*weights


def _fit(panel, features, plan):
    penalty = plan["correction"]["penalty"]
    n = features.shape[1]*3
    bounds = [tuple(plan["correction"]["coefficient_bounds"])]*n
    func = lambda w: fit_loss(panel,features,penalty,w)
    result = minimize(func,np.zeros(n),jac=True,method="L-BFGS-B",bounds=bounds,
                     options={"maxiter":200,"ftol":1e-12,"gtol":1e-8})
    base.c.require(result.success and np.isfinite(result.x).all() and abs(result.fun) < 2,"TURF_SPECIALIST_OPTIMIZATION")
    return result.x.reshape(-1,3), {"iterations":int(result.nit),"objective":float(result.fun),
                                    "initial_objective":func(np.zeros(n))[0]}


def _apply(active, stage, plan, slopes):
    inputs = base.flat._order(active[[*KEYS,*plan["features"],
                                      *(f"{stage}_control_{head}" for head in HEADS)]])
    p = inputs[[f"{stage}_control_{head}" for head in HEADS]].to_numpy(float)
    sizes = inputs.groupby(RACE,sort=False).size().to_numpy()
    starts = np.r_[0,sizes.cumsum()[:-1]]
    x = design(inputs,plan)
    shifts = np.column_stack((x@slopes,np.zeros(len(x))))
    # Reuse the balancing implementation with only prediction-time state.
    from types import SimpleNamespace
    view = SimpleNamespace(
        p=p, mass=np.diff(np.column_stack((np.zeros(len(p)),p,np.ones(len(p)))),axis=1),
        rows_by_size={n: starts[sizes==n,None]+np.arange(n) for n in np.unique(sizes)},
        starts=starts,
    )
    result = Panel._balanced(view,shifts)
    Panel.check(view,result)
    return inputs[KEYS].assign(**{f"{stage}_candidate_{k}": result[:,i] for i,k in enumerate(HEADS)})


def _chrono_trial(rows, anchor, plan):
    until = (anchor-timedelta(days=plan["train_label_lag_days"])).isoformat()
    start = anchor.isoformat()
    stop = date(anchor.year,7,1).isoformat() if anchor.month==1 else date(anchor.year+1,1,1).isoformat()
    training = rows.loc[rows.race_date.between(plan["train_start"],until) & rows.active].copy()
    target = rows.loc[rows.race_date.ge(start) & rows.race_date.lt(stop)].copy()
    assert training.race_date.max() <= until < target.race_date.min()
    assert training.race_id.nunique()>=30 and target.loc[target.active].race_id.nunique()>=10
    active = target.loc[target.active].copy()
    halves = {}
    for stage in STAGES:
        panel = panelize(training,stage)
        aligned = panel.rows[KEYS].merge(training[[*KEYS,*plan["features"]]],on=KEYS,validate="one_to_one")
        x = design(aligned,plan)
        w, diagnostics = _fit(panel,x,plan)
        predicted = _apply(active,stage,plan,w)
        poisoned = _apply(active.assign(jra_win_odds=1e9,jra_place_odds=.01,finish_order=0),stage,plan,w)
        pd.testing.assert_frame_equal(predicted,poisoned,check_exact=True)
        target = target.merge(predicted,on=KEYS,how="left",validate="one_to_one")
        for head in HEADS:
            col=f"{stage}_candidate_{head}"
            control = target[f"{stage}_control_{head}"]
            target[col] = target[col].where(target.active,control)
            assert target[col].notna().all()
            np.testing.assert_array_equal(target.loc[~target.active,col],control.loc[~target.active])
        halves[stage] = {"coefficients":w.tolist(),**diagnostics}
    print(start, training.race_id.nunique(), active.race_id.nunique(), flush=True)
    return target, {"fit_first":training.race_date.min(),"fit_last":training.race_date.max(),
                    "fit_races":int(training.race_id.nunique()),"fit_runners":len(training),
                    "activation_races":int(active.race_id.nunique()),"target_races":int(target.race_id.nunique()),
                    "target_runners":len(target),"stage":halves}


@threadpool_limits.wrap(limits=1)
def run(output):
    plan_path = output/"protocol.json"
    plan = json.loads(plan_path.read_text())
    pins = {str(path.resolve()): base.c.file_sha(path.resolve()) for path in
            [Path(__file__),Path(closer.__file__),plan_path]}
    rows, projection = load_data(pins)
    rows["active"] = gate(rows,plan)
    grouped = rows.groupby(RACE).active.nunique()
    assert grouped.eq(1).all()
    details, pieces = {}, []
    for anchor in plan["anchors"]:
        frame, details[anchor] = _chrono_trial(rows,date.fromisoformat(anchor),plan)
        pieces.append(frame)
    prediction = base.flat._order(pd.concat(pieces,ignore_index=True))
    assert prediction.race_id.nunique() == 3103 and len(prediction) == 41648
    keep = [*KEYS,*LABELS,"active",*(f"{state}_{arm}_{head}" for state in STAGES for arm in ("control","candidate") for head in HEADS)]
    path = output/"paired-forecasts.parquet"
    prediction[keep].to_parquet(path,index=False)
    report = {"files": {path.name:base.c.file_sha(path.resolve())}, "source_pins":pins,
              "projection":projection,"fit":details,"copied_gate_outside_bitwise":True,"same_day_actual_odds_mutation_bitwise":True}
    (output/"fitting.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    run(parser.parse_args().output.resolve())
