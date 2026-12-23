"""診断:v44 と市場の食い違いの調べ直し(2026-12-23・何度も見た 2024〜26 年・方向の参考だけ)。

登録版(v33)の上に v36 の形・v44 の点数を足した値と、3 時点の市場(10 時・発走の約 17 分前・確定)を比べる。
- size  :勝ち馬 NLL と、市場と混ぜた NLL。混ぜる重みは、採点する年を除いた 2 年で決める。
- where :10 時の市場を混ぜると良くなる分(市場が知っていて v44 が知らない分)が、どんな馬・レースにあるか。1 頭ごとの 1 着の BCE の差で分ける。
- last  :食い違いが、同じ馬・騎手・調教師の次の走や、同じ日の他の馬にも続くか(続くなら、まだ取り出せる情報)。

採否には使わない。オッズは物差しとしてだけ使う。

    live/.venv/bin/python -m scripts.stable_base2007.gap_again tape
    live/.venv/bin/python -m scripts.stable_base2007.gap_again report
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import deep_confirm as DC
from . import entry_measure as E
from . import flow_measure as F
from . import market_gap as G
from . import run_years as Y
from . import second_stage_registered as R
from . import skb_after
from . import skb_measure as M
from . import weight_measure as WM
from . import years_confirm as YC
from .build import require

HOME = G.ROOT / "artifacts/stable-base2007/gap-again"
MARKETS = {"10h": "t10_win", "17min": "tyb_win", "final": "fin_win"}
HEADS = ("win", "top2", "top3")


def tape(path=HOME / "tape.parquet"):
    require(not path.exists(), "GAP_TAPE_EXISTS")
    registered = R.tape()[0]
    old = registered.loc[registered.track.ne("obstacle") & registered.half.isin(Y.LATE)].reset_index(drop=True)
    s = pd.concat([pd.read_parquet(E.scored(h)) for h in Y.LATE], ignore_index=True)
    s = s.set_index(R._key(s)).reindex(R._key(old))[["win", "place"]].to_numpy(float)
    parts = [(old, F.values(old, "new_", Y.LATE, {"base": M.home("base")}, WM.text(old))["base"], s)]
    rows, v36, x, t, new = YC.material()
    parts.append((rows, v36, DC.scored(json.loads((YC.FIXED / "fixed.json").read_text()), YC.FIXED, x, t, new)))
    out = []
    for q, before, score in parts:
        require(np.isfinite(score).all(), "GAP_TAPE_SCORES")
        after = skb_after.direct(q, before, pd.DataFrame(score, columns=["win", "top3"]), 1.0)
        out.append(q[["race_date", "race_id", "horse_id", "horse_number", "track", "half", "win", "top3"]].assign(
            **{f"v36_{h}": before[:, i] for i, h in enumerate(HEADS)}, **{f"v44_{h}": after[:, i] for i, h in enumerate(HEADS)}))
    d = pd.concat(out, ignore_index=True)
    p = pd.read_parquet(G.PANEL, columns=["race_id", "horse_number", *MARKETS.values()]).astype({"race_id": str, "horse_number": int})
    d = d.astype({"race_id": str, "horse_id": str, "horse_number": int}).merge(p, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path, index=False)
    return len(d)


def softmax(score, code, n):
    peak = np.full(n, -np.inf)
    np.maximum.at(peak, code, score)
    e = np.exp(score - peak[code])
    return e / np.bincount(code, e, n)[code]


def load():
    d = pd.read_parquet(HOME / "tape.parquet")
    whole = (d[list(MARKETS.values())] >= 1).all(axis=1).groupby(d.race_id).transform("all")
    d = d[whole & d.groupby("race_id").win.transform("sum").eq(1)].reset_index(drop=True)
    d["year"] = d.race_id.str[:4]
    code, n = pd.factorize(d.race_id)[0], d.race_id.nunique()
    for k in ("v36", "v44"):
        d[k] = softmax(np.log(d[f"{k}_win"].to_numpy()), code, n)
    for k, c in MARKETS.items():
        d[k] = softmax(-np.log(d[c].to_numpy(float)), code, n)
    return d


def mixed(d, arms):
    """(probability of every horse, weights by year) of the best mix of `arms`, weights from the other years."""
    x, out, weights = np.log(d[list(arms)].to_numpy(float)), np.zeros(len(d)), {}
    for y in sorted(d.year.unique()):
        fit, own = d.year.ne(y).to_numpy(), d.year.eq(y).to_numpy()
        c, won = pd.factorize(d.race_id[fit])[0], d.win[fit].eq(1).to_numpy()
        w = minimize(lambda w, c=c, won=won, z=x[fit]: -np.log(softmax(z @ w, c, c[-1] + 1)[won]).mean(), np.full(len(arms), 1 / len(arms)), method="Nelder-Mead").x
        c = pd.factorize(d.race_id[own])[0]
        out[own], weights[y] = softmax(x[own] @ w, c, c[-1] + 1), w.round(2).tolist()
    return out, weights


def spread(values, day, draws=4000):
    """mean and 95% interval, resampling whole days."""
    code, days = pd.factorize(day)
    total, count = np.bincount(code, values), np.bincount(code)
    pick = np.random.default_rng(20261223).integers(0, len(days), (draws, len(days)))
    return [float(np.mean(values)), *np.quantile(total[pick].sum(1) / count[pick].sum(1), [.025, .975]).tolist()]


def traits(d):
    """What is known about every horse before the day (the columns of roi-loop round 18 and the race table), cut into bands."""
    key = ["race_id", "horse_id"]
    x = pd.read_parquet(E.COLUMNS).astype(dict.fromkeys(key, str))
    r = pd.read_parquet(E.RACES, columns=[*key, "distance", "going_code", "age", "sex", "k_gekiso_index", "k_kijun_popularity", "k_pred_pace"]).astype(dict.fromkeys(key, str))
    q = d[key].merge(x, on=key, how="left", validate="one_to_one").merge(r, on=key, how="left", validate="one_to_one")
    require(q.a_frame.notna().mean() > .99, "GAP_TRAITS")
    n, band = d.groupby("race_id").horse_id.transform("size"), lambda v, *cuts: pd.cut(v, [-np.inf, *cuts, np.inf]).astype(str)
    runs = np.expm1(q.b_horse_n).round()
    return pd.DataFrame({
        "芝ダート": d.track, "距離": band(q.distance, 1300, 1700, 2100), "頭数": band(n, 9, 12, 15), "馬場": q.going_code.astype(str),
        "過去の平地の走数": band(runs, 0, 2, 5, 10, 20), "年齢": q.age.astype(str), "性": q.sex.astype(str),
        "前走からの日数": band(q.a_rest_days, 14, 35, 70, 120, 200), "入厩から何走目": band(q.a_nyukyu_nth, 0, 1, 2, 4), "入厩からの日数": band(q.a_nyukyu_days, 14, 21, 35),
        "乗り替わり": q.a_jockey_change.astype(str), "クラスの動き": band(q.a_class_move, -.3, .3), "斤量の増減": band(q.a_carried_chg, -1.1, -.1, .1, 1.1),
        "地方・外国の所属": q.a_local.astype(str), "ブリンカーの変更": q.a_blinker_chg.astype(str), "枠": q.a_frame.astype(str), "条件": q.a_class_code.astype(str),
        "騎手の見込みとの差": band(q.b_jockey_exc_year, -.02, -.005, .005, .02), "調教師の見込みとの差": band(q.b_trainer_exc_year, -.02, -.005, .005, .02),
        "騎手と調教師の組の数": band(np.expm1(q.b_pair_n), 2, 10, 50), "v44 の 1 着確率": band(d.v44, .01, .03, .07, .15, .3), "10 時の人気": band(d.groupby("race_id")["10h"].rank(ascending=False), 1, 3, 6, 10),
        "月": d.race_date.astype(str).str[5:7]})


def bce(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def where(d, market="10h"):
    """For every trait: how much of the market's extra knowledge sits there (share of the BCE gain against the share of the horses)."""
    best, _ = mixed(d, ("v44", market))
    y, t, day = d.win.to_numpy(float), traits(d), d.race_date.astype(str)
    gain = bce(d.v44.to_numpy(), y) - bce(best, y)
    print(f"--- {market}: every horse {gain.mean() * 1e4:.2f}e-4 (x1e-4 per horse; positive = the market still knows more)")
    gap = np.log(best) - np.log(d.v44)
    out = []
    for name, v in t.items():
        for k, i in d.groupby(v.to_numpy()).indices.items():
            if len(i) >= 400:
                g, low, high = spread(gain[i], day.iloc[i])
                out.append((name, k, len(i), g * 1e4, low * 1e4, high * 1e4, gain[i].sum() / gain.sum() / (len(i) / len(d)), y[i].sum() / d.v44.to_numpy()[i].sum(),
                            y[i].sum() / best[i].sum(), gap.iloc[i].std()))
    return pd.DataFrame(out, columns=["trait", "band", "horses", "gain", "low", "high", "times", "act/v44", "act/mix", "gap_sd"])


def last(d):
    """Does what the market saw and v44 did not come back for the same horse, person or day?"""
    for m in ("10h", "final"):
        g = np.log(d[m]) - np.log(d.v44)
        q = d.assign(gap=g - g.groupby(d.race_id).transform("mean"), day=pd.to_datetime(d.race_date))
        r = pd.read_parquet(E.COLUMNS.parent / "raw_KYI.parquet", columns=["race_id", "horse_id", "jockey", "trainer"]).astype({"race_id": str, "horse_id": str})
        q = q.merge(r, on=["race_id", "horse_id"], how="left", validate="one_to_one").sort_values(["day", "race_id"], kind="stable")
        before = q.groupby("horse_id")[["gap", "day"]].shift()
        near = (q.day - before.day).dt.days
        print(f"--- {m}: gap sd {q.gap.std():.3f}; same horse, next run: r = {q.gap.corr(before.gap):.3f}", {k: round(q.gap[(near > a) & (near <= b)].corr(before.gap), 3) for k, a, b in (("<=21d", 0, 21), ("22-60d", 21, 60), (">60d", 60, 999))})
        for who in ("jockey", "trainer"):
            by = q.groupby([who, "day"]).gap
            others = (by.transform("sum") - q.gap) / (by.transform("size") - 1).replace(0, np.nan)
            daily = by.mean().reset_index().sort_values([who, "day"])
            daily["before"] = daily.groupby(who).gap.transform(lambda s: s.shift().rolling(12, min_periods=4).mean())
            past = q[[who, "day"]].merge(daily[[who, "day", "before"]], on=[who, "day"], how="left").before.to_numpy()
            print(f"  {who}: other mounts on the same day r = {q.gap.corr(others):.3f}; the same {who}'s last 12 days r = {q.gap.corr(pd.Series(past, index=q.index)):.3f}")
        change = q.day.dt.strftime("%Y%m%d") + q.race_id.str[4:6] + q.track
        inner = q.horse_number / q.groupby("race_id").horse_id.transform("size")
        slope = pd.DataFrame({"k": change, "race": q.race_id, "xy": (inner - inner.groupby(q.race_id).transform("mean")) * q.gap}).groupby(["k", "race"]).xy.sum().reset_index()
        slope["before"] = slope.groupby("k").xy.shift()
        print(f"  inside/outside lean of the gap, from race to race of the same course and day: r = {slope.xy.corr(slope.before):.3f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("tape", "report", "where", "last"))
    command = p.parse_args(argv).command
    if command == "tape":
        print(tape())
        return
    d = load()
    if command == "last":
        last(d)
        return
    if command == "where":
        for m in ("10h", "final"):
            w = where(d, m)
            w.to_csv(HOME / f"where-{m}.csv", index=False)
            print(w.round(2).to_string(index=False))
        return
    won = d.win.eq(1).to_numpy()
    day = d.race_date[won].astype(str)
    print("races", int(won.sum()))
    nll = {k: -np.log(d[k][won].to_numpy()) for k in ("v36", "v44", *MARKETS)}
    for k, v in nll.items():
        print(k, round(v.mean(), 4), v.astype(float) @ np.ones(len(v)) and pd.Series(v).groupby(d.year[won].to_numpy()).mean().round(4).to_dict())
    print("v44-v36", np.round(spread(nll["v44"] - nll["v36"], day), 4))
    for m in MARKETS:
        for v in ("v36", "v44"):
            q, w = mixed(d, (v, m))
            b = -np.log(q[won])
            print(f"{v}+{m}", round(b.mean(), 4), "minus model", np.round(spread(b - nll[v], day), 4), "minus market", np.round(spread(b - nll[m], day), 4), w)


if __name__ == "__main__":
    main()
