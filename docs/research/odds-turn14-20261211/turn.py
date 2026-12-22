"""Annual pre-race models of holding position and getting past the third-corner leader."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "odds-dual-20261211"
sys.path.insert(0, str(PREV))
from learn import KEY, old, folder, sha, lgb, prev  # noqa: E402

OUT = folder("turn14")
ONE = OUT.parent / "odds-onewin-20261211-v2"
CLASS = "maiden debut_win attempt win_front win_gain win_margin win_trip win_surface days_win win_winners win_observed n_one direct_up last_one l_finish l_gap l_credit l_front l_kick l_winners l_observed l_hard l_resist ease ease_mean rise shorten same_surface days_one".split()
SKILLS = "rapid front3 keep keep_from3 step over3 finish3 follow pass3 pass4 reach_win pass_win stay_close withstand change34".split()


def raw():
    h = old.outcomes()
    r = h.race_id

    def label(a, valid):
        return a.astype(float).where(valid)

    valid = h.s3.notna() & h.s4.notna()
    finish = h.finish.gt(0)
    front = h.s3.le(3)
    behind = h.s3.between(2, 3)
    keep = front & h.s4.le(h.s3)
    leader = h.s3.eq(1)
    mark = h.finish.where(leader & finish).groupby(r).transform("min")
    mark4 = h.s4.where(leader).groupby(r).transform("min")
    h["rapid"] = label(h.gap.le(0.2), h.gap.notna())
    h["front3"] = label(front, h.s3.notna())
    h["keep"] = label(keep, valid)
    h["keep_from3"] = label(keep, front & valid)
    h["step"] = label(h.s4.lt(h.s3), behind & valid)
    h["over3"] = label(h.s4.lt(mark4), behind & valid & mark4.notna())
    h["finish3"] = label(h.finish.le(3), keep & finish)
    h["follow"] = label(behind & keep, valid)
    h["pass3"] = label(h.finish.lt(mark), behind & finish & mark.notna())
    h["pass4"] = label(h.finish.lt(mark), behind & keep & finish & mark.notna())
    h["reach_win"] = h.won.where(keep)
    h["other_win"] = h.won.where(~keep & valid)
    h["pass_win"] = h.won.where(behind & keep)
    h["stay_close"] = label(
        h.seconds_back.le(0.5), front & finish & h.seconds_back.notna()
    )
    h["withstand"] = label(
        keep & h.finish.between(1, 3), valid & h.fight.eq(1) & h.rapid.eq(1)
    )
    h["change34"] = (h.s3 - h.s4).where(front & valid).clip(-8, 2)
    h["lead3finish"] = mark
    return h


def panel():
    q, inputs = prev.panels()
    h = raw()
    inputs["history"] = sha(folder("stretch") / "history.parquet")
    conf = json.loads((ONE / "features.json").read_text())
    inputs["class"] = sha(ONE / "panel.parquet")
    assert inputs["class"] == next(
        v for k, v in conf["hashes"].items() if k.endswith("panel.parquet")
    )
    a = pd.read_parquet(
        ONE / "panel.parquet",
        columns=KEY + CLASS + "win_day l_day last_day l_known".split(),
    )
    for k in ["win_day", "l_day", "last_day"]:
        assert (a[k].isna() | (a[k] < pd.to_datetime(a.race_date))).all()
    assert (a.l_known.isna() | (a.l_known <= pd.to_datetime(a.race_date))).all()
    a = a.rename(columns={k: "c_" + k for k in a if k not in KEY})
    orig = old.CHANNELS
    try:
        old.CHANNELS = {**orig, "turn": SKILLS}
        history, g = old.lag(q, h)
    finally:
        old.CHANNELS = orig
    for k in ["rapid", "front3", "keep", "pass3"]:
        rate = history[k + "_rate"].fillna(0)
        history["opp_" + k] = rate.groupby(q.race_id).transform("sum") - rate
        g["turn"].append("opp_" + k)
    targets = SKILLS + [
        "known4",
        "other_win",
        "lead3finish",
        "fight",
        "gap",
        "surge",
        "tested",
        "resisted",
    ]
    truth = h[KEY + targets + ["s3", "known"]].rename(
        columns={k: "y_" + k for k in targets + ["s3", "known"]}
    )
    z = (
        q.join(history)
        .merge(a, on=KEY, how="left", validate="1:1")
        .merge(truth, on=KEY, how="left", validate="1:1")
    )
    assert z[KEY].equals(q[KEY])
    assert np.allclose(z.s3, z.y_s3, equal_nan=True) and np.allclose(
        z.s4, z.y_known4, equal_nan=True
    )
    assert z.c_n_one.notna().equals(z.cls.eq(2))
    assert (
        z.y_known.fillna(pd.Timestamp("2100-01-01"))
        .eq(z.available.fillna(pd.Timestamp("2100-01-01")))
        .all()
    )
    base = sum(prev.GROUPS.values(), []) + sum((g[k] for k in orig), [])
    block = ["c_" + k for k in CLASS]
    return z, inputs, base, g["turn"], block


def main():
    OUT.mkdir(exist_ok=True)
    z, inputs, base, turn, cls = panel()
    full = base + turn + cls
    assert len(set(full)) == len(full) and all(not k.startswith("y_") for k in full)
    tasks = {
        k: (k, full) for k in "rapid front3 keep step pass3 reach_win other_win".split()
    }
    for k in ["keep", "reach_win", "other_win"]:
        tasks["base_" + k] = (k, base)
    tasks["noclass_win"] = ("reach_win", base + turn)
    pred = []
    folds = []
    imp = []
    for year in range(2021, 2027):
        tr = z.available.lt(pd.Timestamp(year, 1, 1))
        te = z.evaluate & z.year.eq(year)
        assert z.loc[tr, "year"].max() < year and not (tr & te).any()
        out = z.loc[
            te,
            KEY
            + turn
            + cls
            + "c_win_day c_last_day c_l_day c_l_known age field_size venue trip_change hill straight".split(),
        ].copy()
        for name, (target, cols) in tasks.items():
            mask = tr & z["y_" + target].notna()
            y = z.loc[mask, "y_" + target].to_numpy(float)
            ds = lgb.Dataset(
                z.loc[mask, cols].to_numpy(np.float32, na_value=np.nan),
                label=y,
                feature_name=cols,
                categorical_feature=["venue"],
            )
            model = lgb.train(prev.CONFIG, ds, num_boost_round=40)
            out[name] = model.predict(
                z.loc[te, cols].to_numpy(np.float32, na_value=np.nan), num_threads=1
            )
            folds.append(
                dict(
                    year=year,
                    task=name,
                    train=len(y),
                    positive=int(y.sum()),
                    test=len(out),
                    last=z.loc[mask, "race_date"].max(),
                )
            )
            if name in ("keep", "pass3", "reach_win", "other_win"):
                model.save_model(str(OUT / f"{name}-{year}.txt"))
                for k, v in zip(cols, model.feature_importance(importance_type="gain")):
                    imp.append(dict(year=year, model=name, feature=k, gain=v))
        pred.append(out)
        print(year, len(out), flush=True)
    p = pd.concat(pred, ignore_index=True)
    assert len(p) == 59600 and not p.duplicated(KEY).any()
    p.to_parquet(OUT / "pred.parquet", index=False)
    z.loc[z.evaluate, KEY + [k for k in z if k.startswith("y_")]].to_parquet(
        OUT / "facts.parquet", index=False
    )
    pd.DataFrame(imp).to_csv(HERE / "importance.csv", index=False)
    (HERE / "fit.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                base=base,
                turn=turn,
                cls=cls,
                folds=folds,
                config=prev.CONFIG,
                code=sha(HERE / "turn.py"),
                pred=sha(OUT / "pred.parquet"),
                facts=sha(OUT / "facts.parquet"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
