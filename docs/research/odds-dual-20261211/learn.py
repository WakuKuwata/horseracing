"""Year-forward estimation of leader, second and other winning routes."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "odds-escape-20261211"
sys.path.insert(0, str(PREV))
import train as old  # noqa: E402
from train import KEY, folder, sha, prev, lgb  # noqa: E402

OUT = folder("dual")
EXTRA = {
    "position": "onlead cover p2early second swap from_behind".split(),
    "save": "off_speed sit_out relax controlled reserve2 smooth_finish".split(),
    "finish2": "takeover defend peer_clear press2 sweep2 secwin margin2".split(),
}
LABELS = "onlead first_win second secgiven secwin otherwin takeover defend peer_clear cover relax controlled press2 sweep2 reserve2 smooth_finish sit_out".split()


def labels():
    h = old.outcomes()
    r = h.race_id
    a = h.s4.eq(1)
    b = h.s4.eq(2)
    ok = h.s4.notna()
    fin = h.finish.gt(0)

    # In older races more than one leader can be recorded. Require beating every finishing leader.
    def mark(y, valid):
        return y.astype(float).where(valid)

    h["onlead"] = mark(a, ok)
    h["first_win"] = h.won.where(a)
    h["second"] = mark(b, ok)
    h["secgiven"] = mark(b, ok & ~a)
    h["secwin"] = h.won.where(b)
    h["otherwin"] = h.won.where(ok & ~(a | b))
    early = h.s3.notna()
    gap = h.gap.notna()
    tucked = h.gap.gt(0.2) & h.s3.gt(1)
    h["cover"] = mark(b & tucked, ok & gap & early)
    h["p2early"] = mark(b, early & h.s3.between(2, 3) & ok)
    h["swap"] = mark(b, early & h.s3.eq(1) & ok)
    h["from_behind"] = mark(b, early & h.s3.gt(3) & ok)
    h["off_speed"] = mark(tucked, early & gap)
    h["sit_out"] = mark(tucked, early & gap & b & h.fight.eq(1))
    h["relax"] = mark(tucked, b & gap & early)
    h["reserve2"] = h.reserve.where(b)
    h["smooth_finish"] = mark(h.surge.round(7).ge(0), b & h.surge.notna())
    h["controlled"] = mark(
        tucked & h.surge.round(7).ge(0), b & gap & early & h.surge.notna()
    )
    lead_finish = h.finish.where(a & fin).groupby(r).transform("min")
    back = h.finish.where(h.s4.gt(2) & fin).groupby(r).transform("min")
    best2 = h.finish.where(b & fin).groupby(r).transform("min")
    h["takeover"] = mark(h.finish.lt(lead_finish), b & fin & lead_finish.notna())
    h["defend"] = mark(h.finish.lt(back), b & fin & back.notna())
    h["peer_clear"] = mark(
        h.finish.eq(best2), b & fin & b.groupby(r).transform("sum").gt(1)
    )
    h["press2"] = h.resisted.where(b)
    h["sweep2"] = mark(
        h.takeover.eq(1) & h.defend.eq(1), h.defend.notna() & h.takeover.notna()
    )
    h["margin2"] = h.seconds_back.clip(0, 5).where(b & fin)
    h["peers"] = b.groupby(r).transform("sum").where(b)
    return h


def features(q, h):
    original = old.CHANNELS
    try:
        old.CHANNELS = {**original, **EXTRA}
        v, g = old.lag(q, h)
    finally:
        old.CHANNELS = original
    for k in ["second", "cover", "onlead", "defend", "takeover", "relax"]:
        rate = v[k + "_rate"].fillna(0)
        v["rivals_" + k] = rate.groupby(q.race_id).transform("sum") - rate
        g["position"].append("rivals_" + k)
    v["both_n"] = v[["head_win_n", "secwin_n"]].min(axis=1)
    v["either_rate"] = v.onlead_rate + v.second_rate
    v["both_success"] = v[["head_win_rate", "secwin_rate"]].min(axis=1, skipna=False)
    g["position"] += ["both_n", "either_rate", "both_success"]
    return v, g


def main():
    OUT.mkdir(exist_ok=True)
    q, inputs = prev.panels()
    inputs["history"] = sha(folder("stretch") / "history.parquet")
    h = labels()
    lag, g = features(q, h)
    outcome = LABELS + ["known4", "peers", "known", "won"]
    ref = h[KEY + outcome].rename(columns={"won": "check_win"})
    z = q.join(lag).merge(ref, on=KEY, how="left", validate="1:1")
    assert z[KEY].equals(q[KEY]) and np.allclose(z.known4, z.s4, equal_nan=True)
    assert (
        z.known.fillna(pd.Timestamp("21000101"))
        .eq(z.available.fillna(pd.Timestamp("21000101")))
        .all()
    )
    assert z.check_win.dropna().eq(z.loc[z.check_win.notna(), "won"]).all()
    assert z.secwin.notna().equals(z.s4.eq(2))
    base = sum(prev.GROUPS.values(), []) + sum((g[k] for k in old.CHANNELS), [])
    full = base + sum((g[k] for k in EXTRA), [])
    assert set(full).isdisjoint(
        outcome + ["s3", "s4", "available", "year", "evaluate"]
    ) and len(full) == len(set(full))
    train_tasks = {
        k: (k, full)
        for k in "onlead first_win secgiven secwin otherwin takeover defend relax controlled press2 sit_out reserve2".split()
    }
    train_tasks.update({"base_" + k: (k, base) for k in ["secgiven", "secwin"]})
    preds = []
    logs = []
    imp = []
    for year in range(2021, 2027):
        tr = z.available.lt(pd.Timestamp(year, 1, 1))
        te = z.evaluate & z.year.eq(year)
        assert z.loc[tr, "year"].max() < year
        res = z.loc[
            te,
            KEY
            + "secwin_n secwin_rate both_n both_success cover_rate relax_rate takeover_rate defend_rate press2_n press2_rate".split(),
        ].copy()
        for name, (task, cols) in train_tasks.items():
            mask = tr & z[task].notna()
            y = z.loc[mask, task].to_numpy(float)
            ds = lgb.Dataset(
                z.loc[mask, cols].to_numpy(np.float32, na_value=np.nan),
                label=y,
                feature_name=cols,
                categorical_feature=["venue"],
            )
            model = lgb.train(prev.CONFIG, ds, num_boost_round=40)
            apply = te & z.distance.gt(1200) if task == "reserve2" else te
            res.loc[apply[te].to_numpy(), name] = model.predict(
                z.loc[apply, cols].to_numpy(np.float32, na_value=np.nan), num_threads=1
            )
            logs.append(
                dict(
                    year=year,
                    task=name,
                    train=len(y),
                    positive=int(y.sum()),
                    test=int(apply.sum()),
                    last=z.loc[mask, "race_date"].max(),
                )
            )
            if name in ("onlead", "first_win", "secgiven", "secwin"):
                model.save_model(str(OUT / f"{name}-{year}.txt"))
                for k, v in zip(cols, model.feature_importance(importance_type="gain")):
                    imp.append(dict(year=year, task=name, feature=k, gain=v))
        preds.append(res)
        print(year, len(res), flush=True)
    p = pd.concat(preds, ignore_index=True)
    assert len(p) == 59600 and not p.duplicated(KEY).any()
    p.to_parquet(OUT / "pred.parquet", index=False)
    z.loc[z.evaluate, KEY + LABELS + ["known4", "peers"]].to_parquet(
        OUT / "facts.parquet", index=False
    )
    pd.DataFrame(imp).to_csv(HERE / "importance.csv", index=False)
    (HERE / "fit.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                base=base,
                extra={k: g[k] for k in EXTRA},
                folds=logs,
                config=prev.CONFIG,
                code=sha(HERE / "learn.py"),
                prev=sha(PREV / "train.py"),
                pred=sha(OUT / "pred.parquet"),
                facts=sha(OUT / "facts.parquet"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
