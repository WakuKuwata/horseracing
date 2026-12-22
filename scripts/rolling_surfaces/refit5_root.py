"""Refit dirt conditional winning on consistent rolling 10%-blended predictions."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import (
    refit5_root_fit as early,
    gap_five_dirt_fit as mid,
    four_check_dirt_fit as late,
)
from . import retention_inputs as ri, dirt_win33_predict as win
from .refit5_root_fit import OUT, K, H, c
from .retention_inputs import d, g, cv, v


def inputs(frame):
    pieces = []
    hashes = {}
    projection = c.file_sha(d.out / "projected.parquet")
    cfg = early.direct.train.policy()
    spec = early.direct.root.contracts({}, cfg)[0][2]
    for day in pd.date_range("2018-01-01", "2025-07-01", freq="2QS-JAN"):
        key = str(day.date())
        module = early if day.year <= 2021 else mid if day.year <= 2023 else late
        arm = "four" if module is mid else "locked"
        tag = arm + "_1"
        assert module.EXTRAS[arm] == ["cyb_course_slope"] and module.ARMS[arm] == (0,)
        path = module.OUT / (key + ".parquet")
        rec = c.sealed(c.read(path.with_suffix(".json")), "stage_sha")
        assert rec["sha"] == c.file_sha(path) and rec["code"] == c.file_sha(
            module.__file__
        )
        assert rec["odds_invariant"] and rec["source"]["projection"] == projection
        assert rec["rules"] == early.direct.train.period(day.date(), cfg)
        assert rec["calibration"] <= rec["rules"]["results_through"] < key
        model = module.OUT / f"{key}-{tag}.txt"
        assert rec["models"][tag]["sha"] == c.file_sha(model)
        assert rec["models"][tag]["spec"] == c.file_sha(model.with_suffix(".json"))
        meta = c.read(model.with_suffix(".json"))
        assert meta["numeric"] == spec["numeric"] + ["cyb_course_slope"]
        assert meta["categorical"] == spec["categorical"]
        batch = pd.read_parquet(path, columns=K + ["field_size", tag]).rename(
            columns={tag: "logit1"}
        )
        assert batch.race_date.between(
            key, rec["rules"]["next_anchor"], inclusive="left"
        ).all()
        pieces.append(batch)
        hashes[key] = rec["stage_sha"]
    tape = frame[K].merge(pd.concat(pieces), on=K, validate="1:1")
    np.testing.assert_array_equal(tape[K], frame[K])
    np.testing.assert_array_equal(
        tape.field_size, tape.groupby("race_id").horse_number.transform("size")
    )
    before = frame[H].to_numpy(float)
    locked, limited = win.update(tape, before, win.win(tape), 10)
    for price in (1.1, 999.9):
        probe = tape.assign(
            **dict.fromkeys(set(d.f.parent.ODDS_PROBES) | {"odds10_place"}, price)
        )
        np.testing.assert_array_equal(
            locked, win.update(probe, before, win.win(probe), 10)[0]
        )
    np.testing.assert_array_equal(locked[:, 1:], before[:, 1:])
    assert np.diff(locked, axis=1).min() >= 0
    variant = frame.copy()
    variant[H] = locked
    return variant, hashes, limited


def cols(arm, stage):
    return [f"{arm}_{stage}_{e}" for e in ("win", "top2", "place")]


def conversions(original, variant, history):
    design = cv.features(original, history)
    x = design.to_numpy(float)
    assert np.isfinite(x).all()
    ref = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    reports = {}
    out = {k: [] for k in ("conversion", "fixed", "control_conversion")}
    for day in pd.date_range("2021-01-01", "2025-07-01", freq="2QS-JAN"):
        key = str(day.date())
        start = str((day - pd.DateOffset(years=3)).date())
        cutoff = str((day - pd.Timedelta(days=8)).date())
        stop = str((day + pd.DateOffset(months=6)).date())
        fitmask = original.race_date.between(start, cutoff)
        testmask = original.race_date.between(key, stop, inclusive="left")
        learn = variant.loc[fitmask]
        assert learn.race_date.str[:7].nunique() == 36
        assert learn.race_date.max() <= cutoff < original.loc[testmask].race_date.min()
        fitted = cv.train(learn, x[fitmask], 3, False)
        record = ref["folds"][key]
        assert (
            record["last"] == learn.race_date.max()
            and record["first"] == learn.race_date.min()
        )
        for arm in out:
            feed = original if arm == "control_conversion" else variant
            query = feed.loc[testmask, K + H + ["age"]]
            model = fitted if arm == "conversion" else record["fit"]
            after = cv.predict(query, x[testmask], 3, False, model)
            for price in (1.1, 999.9):
                probe = query.assign(
                    **dict.fromkeys(
                        set(d.f.parent.ODDS_PROBES) | {"odds10_place"}, price
                    )
                )
                np.testing.assert_array_equal(
                    after, cv.predict(probe, x[testmask], 3, False, model)
                )
            small = query.groupby("race_id").horse_id.transform("size").lt(8)
            after[small.to_numpy()] = query.loc[small, H].to_numpy(float)
            out[arm].append(after)
        reports[key] = dict(
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            races=learn.race_id.nunique(),
            fit=fitted,
        )
    return {k: np.vstack(v) for k, v in out.items()}, reports, ref["input_sha"]


def parity(result):
    for year in ("2022", "2023", "2024", "2025"):
        early_year = year < "2024"
        path = (mid.OUT if early_year else late.OUT) / (year + ".parquet")
        record = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
        assert record["sha"] == c.file_sha(path) and record["odds_invariant"]
        target = result[result.race_date.str.startswith(year)].sort_values(K)
        actual = pd.read_parquet(path).sort_values(K)
        np.testing.assert_array_equal(target[K], actual[K])
        small = target.groupby("race_id").horse_id.transform("size").lt(8).to_numpy()
        for local, prior in [
            ("locked", "four" if early_year else "locked"),
            ("control", "control"),
        ]:
            raw = target[cols(local, "raw")].to_numpy(float, copy=True)
            raw[small, 2] = raw[small, 1]
            np.testing.assert_allclose(
                raw, actual[cols(prior, "raw")], rtol=0, atol=1e-10
            )


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def main():
    cards, legacy, stock, _, _ = d.load()
    rows, history = cv.source()
    original = d.flat._order(
        pd.concat(
            [ri.warmup(legacy, cards), rows[rows.race_date.lt("2026")]],
            ignore_index=True,
        )
    )
    stock = stock[stock.race_date.lt("2026")].reset_index(drop=True)
    variant, hashes, limited = inputs(original)
    print("locked heads ready", limited, flush=True)
    raw, folds, ref = conversions(original, variant, history)
    active = original.race_date.ge("2021")
    pd.testing.assert_frame_equal(
        original.loc[active, K + d.labels].reset_index(drop=True),
        stock[K + d.labels],
        check_exact=True,
        check_dtype=False,
    )
    raw["control"] = original.loc[active, H].to_numpy(float)
    raw["locked"] = variant.loc[active, H].to_numpy(float)
    panel = v.frame(stock, stock[d.cols("stock")].to_numpy(float))
    result = stock[K + d.labels].copy()
    for arm, p in raw.items():
        mixed = g.replace_global(panel, cards, stock[d.cols("old")].to_numpy(float), p)
        result[cols(arm, "raw")] = p
        result[cols(arm, "v7")] = mixed.p
    parity(result)
    path = OUT / "roots.parquet"
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                odds_invariant=True,
                folds=folds,
                code=c.file_sha(__file__),
                limited=limited,
                heads=hashes,
                control=ref,
                races=result.race_id.nunique(),
                runners=len(result),
            ),
            "root_sha",
        ),
    )
    print(path, len(result), flush=True)


if __name__ == "__main__":
    main()
