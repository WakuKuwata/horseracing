"""Two limited rolling refits. The incident correction always remains in force."""

import datetime as dt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt as d

g, c = d.g, d.c
ROOT = d.out.parent.with_name("rolling-variants-v1")
OUT = ROOT / "dirt"
NAMES = ("opp3", "noincident3")
KEYS = d.keys
EVENTS = ["win", "top2", "place"]
PLAN = Path(__file__).with_name("variants.json")


def frame(panel, values):
    return d.stock.PriorFitPanel(panel, values)


def refit(rows, cards, opponent, reference, refresh):
    def at(key):
        return frame(rows, rows[d.cols(key)].to_numpy(float))

    p9 = at("v9")
    if refresh:
        p7, p8 = at("v7"), at("v8")
        card, x8, x9 = g.dirt.parents._project(p7, cards)
        draw = g.pooling.residual._fit(p7, x8, g.dirt.parents.draw_study.PENALTY)
        pace = g.pooling.residual._fit(p8, x9, 0.04)
    else:
        card = rows[KEYS].merge(cards, on=KEYS, how="left", validate="one_to_one")
        draw, pace = reference.draw, reference.pace
    x11 = g._opponent(p9, card, opponent)
    b11 = g.pooling.residual._fit(p9, x11, g.product.RECIPE["penalty"])
    return g.Correction(draw, pace, b11, reference.incident)


def projections(rows, before, after):
    field = rows.groupby("race_id")
    two_paid = field.horse_number.transform("size").lt(8)
    assert (
        rows.place_training_eligible.all()
        and field.place.transform("sum").eq(np.where(two_paid, 2, 3)).all()
    )
    block = rows[KEYS + EVENTS].copy()
    for name, values in [("base", before), ("new", after)]:
        block[name + "_win"] = values[:, 0]
        block[name + "_top2"] = values[:, 1]
        block[name + "_place"] = np.where(two_paid, values[:, 1], values[:, 2])
    return block


def sample(bank, start):
    lo = start.replace(year=start.year - 3)
    hi = start - dt.timedelta(days=8)
    past = pd.concat(bank, ignore_index=True)
    past = past.loc[past.race_date.between(str(lo), str(hi))].reset_index(drop=True)
    assert not past.duplicated(KEYS).any() and past.race_date.str[:7].nunique() == 36
    return past


def compare_races(rows, card, profile, formal, weights, expected):
    upper = d.f.graph.upper
    args = dict(
        v8=weights.draw,
        v9=weights.pace,
        v12=weights.opponent,
        v13=next(iter(weights.incident.values())),
    )
    stages, held = upper._apply(args, card, rows, profile, formal, "shared")
    assert not held
    delta = np.abs(stages["v13"] - expected).max()
    assert delta < 1e-10
    return float(delta)


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    old = c.read(d.out / "replay.json")
    assert old["source"] == c.file_sha(d.out / "source.json") and old[
        "predictions"
    ] == c.file_sha(d.out / "predictions.parquet")
    assert old["code"] == c.file_sha(d.__file__)
    previous = pd.read_parquet(d.out / "predictions.parquet")
    cards, _, base, opponent, formal = d.load()
    raw = d.witness("raw")
    live = d.deployed()
    audit = dict(
        protocol=c.file_sha(PLAN),
        source=c.file_sha(d.out / "replay.json"),
        code=c.file_sha(__file__),
        folds={},
        files={},
        odds_invariance=True,
        prior_rows={},
        price_predictors=False,
    )
    bank = {"annual": [], "fixed": [], "updated": []}
    outputs = {mode: {name: [] for name in NAMES} for mode in ("annual", "fixed")}
    for year in range(2021, 2027):
        root = d.dated(year, base, raw, cards, audit)
        annual = d.fixed(year)
        current = root.rows[KEYS + d.labels].copy()
        current[d.cols("v7")] = root.p
        prior = {"annual": annual}
        if year >= 2025:
            prior["fixed"] = live
        pred = {
            key: d.revised(root, w, cards, opponent, formal) for key, w in prior.items()
        }
        if year < 2025:
            pred["fixed"] = pred["annual"]
        for mode in ["annual", "fixed"]:
            p = current.copy()
            p[d.cols("v9")] = pred[mode]["v9"]
            bank[mode].append(p)
        if year < 2024:
            # Dated v8 and v9 from the original full rolling run, rebuilt
            # here on the exact same v7. No incident model enters v11 training.
            for month in (1, 7):
                anchor = dt.date(year, month, 1)
                ix = (current.race_date.str[5:7].lt("07") == (month == 1)).to_numpy()
                part = current.loc[ix].reset_index(drop=True)
                if year == 2021:
                    stages = {k: pred["annual"][k][ix] for k in ("v8", "v9")}
                else:
                    coef = d.stock._from_weights(
                        old["folds"][str(anchor)]["coefficients"]
                    )
                    panel = frame(part, root.p[ix])
                    card, _, _ = g.dirt.parents._project(panel, cards)
                    p8 = g.dirt.parents._draw(card, panel, coef.draw)
                    stages = {
                        "v8": p8,
                        "v9": g.dirt._pace(panel, card, p8, coef.pace).p,
                    }
                for k in ["v8", "v9"]:
                    part[d.cols(k)] = stages[k]
                bank["updated"].append(part)
            print("history", year, len(current), flush=True)
            continue
        for month in (1, 7):
            start = dt.date(year, month, 1)
            ix = (current.race_date.str[5:7].lt("07") == (month == 1)).to_numpy()
            rows = current.loc[ix].reset_index(drop=True)
            panel = frame(rows, root.p[ix])
            rows[d.f.graph.upper.lower.columns("v7", "shared")] = panel.p
            card = d.f.graph.upper._input_card(rows, cards)
            profiles = g.product.research._project(card, opponent)
            stamp = str(start)
            audit["folds"][stamp] = {}
            witness = previous.loc[previous.race_id.isin(rows.race_id)].reset_index(
                drop=True
            )
            pd.testing.assert_frame_equal(
                rows[KEYS + EVENTS],
                witness[KEYS + EVENTS],
                check_dtype=False,
                check_exact=True,
            )
            for mode, control in prior.items():
                for name in NAMES:
                    refresh = name == "noincident3"
                    past = sample(bank["updated" if refresh else mode], start)
                    orig = old["folds"][stamp]
                    assert (
                        len(past) == orig["rows"]
                        and past.race_date.max()
                        == orig["last"]
                        < stamp
                        <= rows.race_date.min()
                    )
                    weights = refit(past, cards, opponent, control, refresh)
                    if refresh:
                        for k in ["draw", "pace", "opponent"]:
                            np.testing.assert_allclose(
                                getattr(weights, k),
                                orig["coefficients"][k],
                                rtol=0,
                                atol=1e-12,
                            )
                    after = d.revised(panel, weights, cards, opponent, formal)
                    if refresh and mode == "annual":
                        complete = rows[KEYS + d.labels + d.cols("v7")].copy()
                        for k in ("v8", "v9"):
                            complete[d.cols(k)] = after[k]
                        bank["updated"].append(complete)
                    if not refresh:
                        np.testing.assert_array_equal(after["v9"], pred[mode]["v9"][ix])
                    before = pred[mode]["v13"][ix]
                    block = projections(rows, before, after["v13"])
                    baseline = "live" if mode == "fixed" else "base"
                    np.testing.assert_allclose(
                        block[["base_" + k for k in EVENTS]],
                        witness[[baseline + "_" + k for k in EVENTS]],
                        rtol=0,
                        atol=1e-12,
                    )
                    max_delta = (
                        compare_races(
                            rows, card, profiles, formal, weights, after["v13"]
                        )
                        if mode == "fixed"
                        else None
                    )
                    outputs[mode][name].append(block)
                    audit["folds"][stamp][mode + "_" + name] = dict(
                        first=past.race_date.min(),
                        last=past.race_date.max(),
                        learn_races=past.race_id.nunique(),
                        test_races=rows.race_id.nunique(),
                        max_race_delta=max_delta,
                        coefficients=d.record(weights),
                    )
            print("completed", start, flush=True)
    for mode, arms in outputs.items():
        for name, batches in arms.items():
            path = OUT / (name + ("_annual" if mode == "annual" else "") + ".parquet")
            result = pd.concat(batches, ignore_index=True)
            assert not result.duplicated(KEYS).any() and result.race_id.nunique() == (
                4417 if mode == "annual" else 2838
            )
            result.to_parquet(path, index=False)
            audit["files"][path.name] = c.file_sha(path)
    audit["pins"] = d.pins
    c.write(OUT / "report.json", c.seal(audit, "report_sha"))


if __name__ == "__main__":
    run()
