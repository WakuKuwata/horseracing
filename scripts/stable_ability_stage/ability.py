"""全部の馬の過去走を一度に解いた「能力の点数」と、その足し方。研究のモジュール(stable_base2007.ability)は読み込まない。オッズは読まない。

- 1 走の値 = 勝ち馬との着差(1km あたりの秒・3 秒で打ち切り・大きいほど良い)。過去走の表(stable_run_pool.runs)の time_gap をそのまま使う。
- 対象の日の 7 日以上前・過去 3 年の平地の全部の走を、1 走 = レースの差 + 馬の力 + 馬の芝/ダートのずれ として、新しい走ほど重くした縮小つきの最小二乗で解く。
  レースの差は縮めずに消すので、相手の強さはその相手の全部の走(後の走も)から決まる。毎回ゼロから解く(1 日 1 秒ほど)。
- 足し方:1 着の点数に s·log(今の 1 着) + b·点数、着内の点数に t·logit(今の 3 着以内) + d·点数。和は今と同じ。
  期間内に走った馬が 1 頭もいないレースと、確率の順序が崩れるレースは、今の値のまま。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require
from scripts.stable_text_stage import formula

LAG, SPAN, HALF, HORSE, SURFACE = 7, 1096, 365.0, 0.5, 1.0
TOLERANCE, STEPS = 1e-11, 2000
HEADS = formula.HEADS


def _days(x):
    return pd.to_datetime(x).to_numpy().astype("datetime64[D]").astype(int)


def solve(table, day):
    """Every horse with a run in the window: horse_id -> strength, turf, dirt (its shift on each surface), runs."""
    d, when = int(np.datetime64(day, "D").astype(int)), _days(table.day)
    t = table.loc[(when > d - LAG - SPAN) & (when <= d - LAG), ["day", "race_id", "horse_id", "track_code", "time_gap"]]
    t = t.sort_values(["day", "race_id", "horse_id"], kind="stable")
    require(len(t) > 0 and t.track_code.isin([1, 2]).all() and np.isfinite(t.time_gap.to_numpy(float)).all()
            and not t.duplicated(["race_id", "horse_id"]).any(), "ABILITY_RUNS")
    horse, names = pd.factorize(t.horse_id)
    race, n = pd.factorize(t.race_id)[0], len(names)
    side, y = n + horse + n * t.track_code.eq(2).to_numpy(), t.time_gap.to_numpy(float)
    w = 0.5 ** ((d - _days(t.day)) / HALF)
    total, held = np.bincount(race, w), np.r_[np.full(n, HORSE), np.full(2 * n, SURFACE)]

    def level(u):
        return u - (np.bincount(race, w * u) / total)[race]

    def back(u):
        return np.bincount(horse, u, 3 * n) + np.bincount(side, u, 3 * n)

    right, scale = back(w * level(y)), 1 / (back(w) + held)
    b, r = np.zeros(3 * n), right.copy()
    z = scale * r
    p, rz = z.copy(), r @ z
    enough = TOLERANCE * rz
    for _ in range(STEPS):
        if rz <= enough:
            return pd.DataFrame({"strength": b[:n], "turf": b[n:2 * n], "dirt": b[2 * n:], "runs": np.bincount(horse, minlength=n)}, index=names)
        q = back(w * level(p[horse] + p[side])) + held * p
        a = rz / (p @ q)
        b += a * p
        r -= a * q
        z = scale * r
        rz, before = r @ z, rz
        p = z + rz / before * p
    raise RuntimeError("ABILITY_NOT_CONVERGED")


def race_scores(solved, horses, track_code):
    """(the score of each of `horses` less the race's mean, how many runs each has in the window)."""
    require(track_code in (1, 2), "ABILITY_SURFACE")
    own = solved.reindex(horses)
    score = (own.strength + own["turf" if track_code == 1 else "dirt"]).fillna(0.0).to_numpy(float)
    return score - score.mean(), own.runs.fillna(0).astype(int).to_numpy()


def displayed(parent, note, weights):
    """(the race's horses with the three probabilities moved, kept as the parent?). `parent`: v44's or v45's horses."""
    require([h["horse_id"] for h in parent] == [h["horse_id"] for h in note["horses"]], "ABILITY_RUNNERS")
    same, now = [dict(h) for h in parent], pd.DataFrame(parent)
    win = now[HEADS[0]].to_numpy(float)
    if note["reason"] or not any(h["runs"] for h in note["horses"]) or win.min() <= 0:
        return same, True
    x, p = np.array([h["ability"] for h in note["horses"]]), np.clip(now[HEADS[2]].to_numpy(float), 1e-9, 1 - 1e-9)
    score = {k: weights[k][0] * v + weights[k][1] * x for k, v in (("win", np.log(win)), ("top3", np.log(p / (1 - p))))}
    out, stats = formula.apply(now.assign(race_id="race"), score, 1.0)
    if stats["races_kept_as_parent"]:
        return same, True
    return [{**h, **{k: float(out.loc[i, k]) for k in HEADS}} for i, h in enumerate(parent)], False
