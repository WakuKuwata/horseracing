"""全部の馬の過去走を一度に解いた「能力の点数」(研究用・本番では使わない)。過去のオッズも当日のオッズも読まない。

1 走の値 = 勝ち馬との着差(1km あたりの秒・3 秒で打ち切り・符号は大きいほど良い)。対象の日の 7 日以上前・過去 3 年の平地だけを使い、
  1 走の値 = レースの差 + 馬の力 + 馬の芝/ダートのずれ(+ 斤量・年齢の効き + 馬の距離の傾き)
を、新しい走ほど重くした縮小つきの最小二乗で解く。レースの差は縮めずに消すので、相手の強さはその相手の全部の走(後の走も)から決まる。

- plain:馬の力 + 芝/ダートのずれ
- full :plain に、斤量(1kg あたり・全馬共通)と年齢 × 四半期(全馬共通)を足す。点数には今回の斤量と年齢を入れる
- wide :full に、馬ごとの距離の傾き(log 距離)を足す
- own  :plain から「レースの差」を外し、レース平均との差だけで解く(相手を見ない対照)

重みの半減日数と縮小の強さは、2009〜2011 年の着差そのものの当たり方だけで選ぶ(`tune`)。予測の採点には使っていない年と物差し。

    live/.venv/bin/python -m scripts.stable_base2007.ability tune
    live/.venv/bin/python -m scripts.stable_base2007.ability build --arm plain
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import sparse

from scripts.validation_ledger import ROOT

from . import run_pool as RP
from .build import require

HOME = ROOT / "artifacts/stable-base2007/ability"
ARMS = ("plain", "full", "wide", "own")
LAG, SPAN, AGES = 7, 1096, 17
LOOSE = 10.0  # weight and age, shared by every horse (tens of thousands of runs each)
START = {"half": 365.0, "horse": 1.0, "surface": 3.0, "distance": 3.0}
GRID = (("half", (180.0, 365.0, 730.0)), ("horse", (0.25, 0.5, 1.0, 2.0)), ("surface", (0.5, 1.0, 2.0, 4.0)), ("distance", (0.125, 0.25, 0.5, 1.0)))


def runs(form=RP.FORM, card=RP.CARD, since="2006-01-01"):
    """Every flat start in day order: `gap` is nan where the horse did not finish properly."""
    key = ["race_id", "horse_id"]
    r = pd.read_parquet(form, columns=[*key, "race_date", "distance", "track_code", "finish_order", "abnormal_code", "finish_time"])
    r = r.loc[r.race_date.ge(since) & r.track_code.isin([1, 2])].astype(dict.fromkeys(key, str))
    c = pd.read_parquet(card, columns=[*key, "carried_weight", "age"]).astype(dict.fromkeys(key, str))
    return prepared(r.merge(c, on=key, how="left", validate="one_to_one"))


def prepared(r):
    good = r.finish_order.gt(0) & r.abnormal_code.eq(0) & r.finish_time.gt(0)
    t = r.finish_time.where(good)
    r = r.assign(gap=-((t - t.groupby(r.race_id).transform("min")) / r.distance * 1000).clip(upper=3), day=days(r.race_date))
    quarter = (pd.to_datetime(r.race_date).dt.month - 1) // 3
    year = pd.to_datetime(r.race_date).dt.year
    born = (year - r.age).groupby(r.horse_id).transform("min")  # about 5% of the runs have no card of their own
    age = r.age.fillna(year - born).fillna(4)
    r["age_bin"] = np.where(age >= 6, AGES - 1, (age.clip(2, 5) - 2) * 4 + quarter).astype(int)
    kg = r.carried_weight.where(r.carried_weight.between(40, 70))
    r["kg"] = ((kg - kg.groupby(r.race_id).transform("mean")) / 2).fillna(0.0)
    return r.sort_values(["day", "race_id", "horse_id"], kind="stable").reset_index(drop=True)


def days(x):
    return pd.to_datetime(x).to_numpy().astype("datetime64[D]").astype(int)


def design(r, arm):
    """(sparse rows x effects, slices of the effects). One column block per kind of effect."""
    horse, n = pd.factorize(r.horse_id)[0], r.horse_id.nunique()
    one, i = np.ones(len(r)), np.arange(len(r))
    blocks = [("horse", horse, one, n), ("surface", horse + n * r.track_code.eq(2).to_numpy(), one, 2 * n)]
    if arm in ("full", "wide"):
        blocks += [("shared", np.zeros(len(r), int), r.kg.to_numpy(float), 1), ("shared", r.age_bin.to_numpy(), one, AGES)]
    if arm == "wide":
        blocks.append(("distance", horse, np.log(r.distance.to_numpy(float) / 1600), n))
    rows, columns, values, penalty, size = [], [], [], [], 0
    for name, column, value, width in blocks:
        rows.append(i)
        columns.append(column + size)
        values.append(value)
        penalty.append((name, width))
        size += width
    x = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(len(r), size))
    return x, penalty


def solve(x, y, code, w, penalty, start, centred, *, tolerance=1e-11, steps=2000):
    """Weighted ridge by conjugate gradients (scaled by the diagonal); with `centred` every race has its own free level."""
    if centred:
        code = code - code.min()
        total = np.bincount(code, w)
        level = lambda u: u - (np.bincount(code, w * u) / np.where(total > 0, total, 1))[code]  # noqa: E731
    else:
        level = lambda u: u  # noqa: E731
    back = x.T.tocsr()
    left = lambda v: back @ (w * level(x @ v)) + penalty * v  # noqa: E731
    right = back @ (w * level(y))
    scale = 1 / (back.power(2) @ w + penalty)
    b, r = start.copy(), right - left(start)
    z = scale * r
    p, rz, enough = z.copy(), r @ z, tolerance * (right @ (scale * right))
    for _ in range(steps):
        if rz <= enough:
            return b
        q = left(p)
        a = rz / (p @ q)
        b += a * p
        r -= a * q
        z = scale * r
        rz, before = r @ z, rz
        p = z + rz / before * p
    raise SystemExit("ABILITY_NOT_CONVERGED")


def scores(r, arm, setting, dates):
    """The score of every row whose day is in `dates`, from runs at least LAG days before it (nan elsewhere)."""
    x, blocks = design(r, arm)
    held = np.concatenate([np.full(n, setting.get(k, LOOSE)) for k, n in blocks])
    day, code = r.day.to_numpy(), pd.factorize(r.race_id)[0]
    y = r.gap.to_numpy(float)
    if arm == "own":
        y = y - r.gap.groupby(r.race_id).transform("mean").to_numpy()
    b, out = np.zeros(x.shape[1]), np.full(len(r), np.nan)
    for d in np.unique(dates):
        first, last = np.searchsorted(day, [d - LAG - SPAN + 1, d - LAG + 1])
        use = first + np.flatnonzero(np.isfinite(y[first:last]))
        b = solve(x[use], y[use], code[use], .5 ** ((d - day[use]) / setting["half"]), held, b, arm != "own")
        i, j = np.searchsorted(day, [d, d + 1])
        out[i:j] = x[i:j] @ b
    return out


def fit_of(r, s):
    """Share of the within-race variance of the gap that the score explains (best slope)."""
    ok = np.isfinite(s) & r.gap.notna().to_numpy()
    q = pd.DataFrame({"y": r.gap.to_numpy(float), "s": s, "race": r.race_id.to_numpy()})[ok]
    q = q[["y", "s"]] - q.groupby("race")[["y", "s"]].transform("mean")
    return float((q.y @ q.s) ** 2 / (q.y @ q.y) / (q.s @ q.s))


def tune(r=None, every=4):
    """Pick the settings one after the other on the gaps of 2009-2011 (every fourth race day)."""
    r = runs() if r is None else r
    r = r.loc[r.race_date.lt("2012-01-01")].reset_index(drop=True)
    dates = np.unique(r.day[r.race_date.ge("2009-01-01")])[::every]
    chosen, tried = dict(START), []
    for name, values in GRID:
        arm, best = "wide" if name == "distance" else "plain", {}
        for v in values:
            best[v] = fit_of(r, scores(r, arm, {**chosen, name: v}, dates))
            tried.append([arm, name, v, best[v]])
        chosen[name] = max(best, key=best.get)
    return {"chosen": chosen, "tried": tried, "dates": len(dates), "grid": [[k, list(v)] for k, v in GRID]}


def build(arm, home=HOME, since="2011-12-01"):
    file = home / f"{arm}.parquet"
    require(not file.exists(), "ABILITY_EXISTS")
    r, setting = runs(), json.loads((home / "setting.json").read_text())["chosen"]
    s = scores(r, arm, setting, r.day[r.race_date.ge(since)])
    k = np.isfinite(s)
    r.loc[k, ["race_date", "race_id", "horse_id"]].assign(ability=s[k]).to_parquet(file, index=False)
    return int(k.sum())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("tune")
    sub.add_parser("build").add_argument("--arm", required=True, choices=ARMS)
    a, began = p.parse_args(argv), time.time()
    if a.command == "tune":
        require(not (HOME / "setting.json").exists(), "ABILITY_SETTING_EXISTS")
        out = tune()
        HOME.mkdir(parents=True, exist_ok=True)
        (HOME / "setting.json").write_text(json.dumps(out, indent=1))
        print(out["chosen"], *out["tried"], sep="\n")
    else:
        print(a.arm, build(a.arm))
    print(round(time.time() - began), "s")


if __name__ == "__main__":
    main()
