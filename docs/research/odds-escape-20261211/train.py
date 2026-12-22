"""Learn prior-only route probabilities from first/last 600m and positional records."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "odds-hold-20261211"
sys.path.insert(0, str(PREV))
import fit as prev  # noqa: E402
from fit import KEY, sha, folder, lgb  # noqa: E402

OUT = folder("escape")
CHANNELS = {
    "early": [
        "clear",
        "near",
        "pace_cost",
        "cheap",
        "quiet",
        "steady",
        "pressed_top",
        "duel_front",
        "avoid_duel",
        "loose_lead",
    ],
    "reserve": [
        "late_gain",
        "late_rank3",
        "burst",
        "reserve",
        "relaunch",
        "middle_rel",
        "middle_kick",
    ],
    "pressure": [
        "tested",
        "resisted",
        "finish_gap",
        "head_win",
        "keep_first",
        "front_place",
        "press_win",
        "catcher",
    ],
}


def outcomes():
    path = folder("stretch") / "history.parquet"
    spec = json.loads((folder("stretch") / "raw.json").read_text())
    assert sha(path) == next(
        v for k, v in spec["hashes"].items() if k.endswith("history.parquet")
    )
    h = (
        pd.read_parquet(path)
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert not h.duplicated(KEY).any()
    race = h.race_id

    def rel(s):
        return s - s.groupby(race).transform("median")

    def label(a, ok):
        return pd.Series(a, index=h.index, dtype=float).where(ok)

    near = h.gap.le(0.2)
    count = near.groupby(race).transform("sum")
    early = h.s3.le(3)
    front = h.s4.le(3)
    lead = h.s4.eq(1)
    valid = h.s4.notna() & h.s3.notna() & h.gap.notna()
    calm = count.le(2)
    h["near"] = label(near, h.gap.notna())
    h["clear"] = label(near & count.eq(1), h.gap.notna())
    h["pace_cost"] = (-rel(h["first"] / 10)).where(early).clip(-3, 3)
    h["cheap"] = label(early & front & calm, valid)
    h["quiet"] = label(early & calm, valid & lead)
    h["steady"] = label(front, early & valid)
    h["pressed_top"] = label(front, early & valid & ~calm)
    h["duel_front"] = label(front, valid & near & ~calm)
    h["avoid_duel"] = label(early & front & ~near, valid & ~calm)
    h["loose_lead"] = label(lead & calm, valid)
    h["late_gain"] = h.surge.where(front).clip(-3, 3)
    h["late_rank3"] = label(h.late_rank.le(3), front & h.late_rank.notna())
    h["burst"] = label(h.surge.round(7).ge(0.3), front & h.surge.notna())
    # For >1200 m, compute a non-overlapping middle section in seconds per 600 m.
    mid = (
        (h.clock - h["first"] / 10 - h.endtime)
        * 600
        / (h.meters - 1200).where(h.meters > 1200)
    )
    mid = mid.round(7)
    mid = mid.where(mid.between(28, 50))
    h["middle_rel"] = rel(mid).where(front).clip(-3, 3)
    h["middle_kick"] = (mid - h.endtime).where(front).clip(-5, 5)
    h["reserve"] = label(
        (mid > h["first"] / 10) & (mid - h.endtime).round(7).ge(0.3),
        mid.notna() & front,
    )
    h["relaunch"] = label(h.reserve.eq(1) & early, mid.notna() & lead & h.s3.notna())
    # A faster finisher from further back who finishes within 0.3s on either side.
    ix = pd.factorize(race)[0]
    lookup = np.full((ix.max() + 1, 18), -1, dtype=int)
    lookup[ix, h.groupby("race_id").cumcount()] = h.index
    tested = np.zeros(len(h), bool)
    stood = np.zeros(len(h), bool)
    for j in range(0, len(h), 24000):
        i = slice(j, j + 24000)
        ids = lookup[ix[i]]

        def diff(k):
            v = h[k].to_numpy(float)
            return v[ids] - v[i, None]

        close = (
            (ids >= 0)
            & (diff("s4") > 0)
            & (diff("endtime") < 0)
            & (np.abs(diff("seconds_back")) <= 0.30001)
            & (h.finish.to_numpy()[ids] > 0)
        )
        tested[i] = close.any(1)
        stood[i] = ((diff("finish") > 0) | ~close).all(1)
    possible = front & h.finish.gt(0) & h.endtime.notna() & h.seconds_back.notna()
    h["tested"] = label(tested, possible)
    h["resisted"] = label(stood, possible & tested)
    h["finish_gap"] = h.seconds_back.clip(0, 5).where(front)
    h["head_win"] = h.won.where(lead)
    h["keep_first"] = label(lead, valid & h.s3.eq(1))
    h["front_place"] = label(h.finish.between(1, 3), possible)
    h["press_win"] = h.won.where(possible & tested)
    h["catcher"] = label(
        h.late_rank.le(3) & h.finish.between(1, 3) & ~front,
        h.s4.notna() & h.late_rank.notna(),
    )
    h["head"] = label(lead, h.s4.notna())
    h["fought"] = label(~calm, lead & valid)
    h["stayed"] = label(early, lead & valid)
    h["known4"] = h.s4
    return h


def lag(q, h):
    h = h.sort_values(["horse_id", "date"]).reset_index(drop=True)
    assert h.groupby("horse_id").known.diff().dropna().ge(pd.Timedelta(0)).all()
    a = q[["horse_id", "race_date"]].assign(seq=q.index)
    a["day"] = pd.to_datetime(a.race_date).astype("datetime64[ns]")
    b = h[["horse_id", "known"]].assign(last=h.index)
    b["known"] = b.known.astype("datetime64[ns]")
    t = (
        pd.merge_asof(
            a.sort_values("day"),
            b.sort_values(["known", "last"]),
            by="horse_id",
            left_on="day",
            right_on="known",
            allow_exact_matches=False,
        )
        .sort_values("seq")
        .reset_index(drop=True)
    )
    ids = pd.factorize(pd.concat([h.horse_id, t.horse_id], ignore_index=True))[0]
    groups = {k: [] for k in CHANNELS}
    store = {}
    idx = t["last"].fillna(-1).to_numpy(int)[:, None] - np.arange(8)
    usable = (idx >= 0) & (ids[idx] == ids[len(h) :, None])
    assert ((h.date.to_numpy()[idx] < t.day.to_numpy()[:, None]) | ~usable).all()
    assert ((h.known.to_numpy()[idx] < t.day.to_numpy()[:, None]) | ~usable).all()
    store["history_size"] = usable.sum(1)
    for g, keys in CHANNELS.items():
        for k in keys:
            v = np.where(usable, h[k].to_numpy(float)[idx], np.nan)
            n = np.isfinite(v).sum(1)
            for suffix, value in [
                ("n", n),
                ("rate", np.nansum(v, axis=1) / np.where(n > 0, n, np.nan)),
            ]:
                name = k + "_" + suffix
                store[name] = value
                groups[g].append(name)
    a = pd.DataFrame(store)
    a["history_size"] = usable.sum(1)
    # Leave out the target horse from the field summaries.
    for group, feature in [
        ("early", "near_rate"),
        ("early", "clear_rate"),
        ("early", "cheap_rate"),
        ("pressure", "catcher_rate"),
        ("reserve", "burst_rate"),
    ]:
        val = a[feature].fillna(0)
        a["others_" + feature] = val.groupby(q.race_id).transform("sum") - val
        groups[group].append("others_" + feature)
    return a, groups


def main():
    OUT.mkdir(exist_ok=True)
    q, inputs = prev.panels()
    inputs["history"] = sha(folder("stretch") / "history.parquet")
    h = outcomes()
    hist, groups = lag(q, h)
    aux = "head head_win cheap quiet burst reserve relaunch tested resisted fought stayed known4".split()
    z = q.join(hist).merge(h[KEY + aux], on=KEY, how="left", validate="1:1")
    assert z[KEY].equals(q[KEY]) and np.allclose(z.known4, z.s4, equal_nan=True)
    assert z.head_win.notna().equals(z.s4.eq(1))
    z["holdout"] = z.won.where(z["head"].eq(0))
    z["leader_burst"] = z.burst.where(z["head"].eq(1))
    z["front_resist"] = z.resisted.where(z.reach.eq(1))
    baseline = sum(prev.GROUPS.values(), [])
    tasks = {
        target: (target, list(groups))
        for target in [
            "head",
            "head_win",
            "holdout",
            "cheap",
            "quiet",
            "leader_burst",
            "relaunch",
            "front_resist",
        ]
    }
    for k in groups:
        tasks["no_" + k] = ("head_win", [c for c in groups if c != k])
    pred = []
    rec = []
    imp = []
    for year in range(2021, 2027):
        tr = z.available.lt(pd.Timestamp(year, 1, 1))
        te = z.evaluate & z.year.eq(year)
        assert z.loc[tr, "year"].max() < year
        res = z.loc[
            te,
            KEY
            + [
                "history_size",
                "near_rate",
                "others_near_rate",
                "others_catcher_rate",
                "cheap_rate",
                "reserve_rate",
                "resisted_rate",
                "resisted_n",
                "head_win_n",
                "head_win_rate",
            ],
        ].copy()
        for name, (label, features) in tasks.items():
            cols = baseline + sum((groups[k] for k in features), [])
            assert set(cols).isdisjoint(
                aux + ["s3", "s4", "won", "available", "evaluate"]
            )
            if label == "relaunch":
                te2 = te & z.distance.gt(1200)
            else:
                te2 = te
            mask = tr & z[label].notna()
            y = z.loc[mask, label].to_numpy(float)
            ds = lgb.Dataset(
                z.loc[mask, cols].to_numpy(np.float32, na_value=np.nan),
                label=y,
                feature_name=cols,
                categorical_feature=["venue"],
            )
            model = lgb.train(prev.CONFIG, ds, num_boost_round=40)
            res.loc[te2[te].to_numpy(), name] = model.predict(
                z.loc[te2, cols].to_numpy(np.float32, na_value=np.nan), num_threads=1
            )
            rec.append(
                dict(
                    year=year,
                    task=name,
                    train=len(y),
                    wins=int(y.sum()),
                    test=int(te2.sum()),
                    last=z.loc[mask, "race_date"].max(),
                )
            )
            if name in ("head", "head_win"):
                model.save_model(str(OUT / f"{name}-{year}.txt"))
                for k, v in zip(cols, model.feature_importance(importance_type="gain")):
                    imp.append(dict(year=year, task=name, feature=k, gain=v))
        pred.append(res)
        print(year, len(res), flush=True)
    p = pd.concat(pred, ignore_index=True)
    assert len(p) == 59600 and not p.duplicated(KEY).any()
    p.to_parquet(OUT / "pred.parquet", index=False)
    z.loc[z.evaluate, KEY + aux + ["leader_burst", "front_resist"]].to_parquet(
        OUT / "facts.parquet", index=False
    )
    pd.DataFrame(imp).to_csv(HERE / "importance.csv", index=False)
    (HERE / "fit.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                features=groups,
                baseline=baseline,
                config=prev.CONFIG,
                tasks=tasks,
                folds=rec,
                code=sha(HERE / "train.py"),
                pred=sha(OUT / "pred.parquet"),
                facts=sha(OUT / "facts.parquet"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
