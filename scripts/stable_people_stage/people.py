"""騎手と調教師を切り離して解いた「能力の点数」と、その足し方。研究のモジュール(stable_base2007)は読み込まない。オッズは読まない。

- 1 走の値と使う走は v48(stable_ability_stage.ability)と同じ:勝ち馬との着差・対象の日の 7 日以上前・過去 3 年の平地の全部の走。
- 1 走 = レースの差 + 馬の力 + 馬の芝/ダートのずれ + 騎手 + 調教師 として、新しい走ほど重くした縮小つきの最小二乗で一度に解く。
  点数は、今回の騎手と調教師も足した合計。期間内に走りのない騎手・調教師・馬は 0。毎回ゼロから解く。
- 足し方:**v44 の値**から、1 着の点数に s·log(v44 の 1 着) + a·v48 の点数 + b·この点数、着内の点数も同じ形。重みは確認の前に固定した 1 組。
  期間内に走った馬が 1 頭もいないレースと、確率の順序が崩れるレースは、v48 の値のまま。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import require
from scripts.stable_ability_stage.ability import HEADS, HORSE, LAG, SPAN, STEPS, SURFACE, TOLERANCE, _days
from scripts.stable_text_stage import formula

HALF, JOCKEY, TRAINER = 180.0, 5.0, 1.25
PEOPLE = ("jockey_id", "trainer_id")
COLUMNS = ["day", "race_id", "horse_id", "track_code", "time_gap", *PEOPLE]


def window(table, day):
    """The runs that are read for a race day."""
    d, when = int(np.datetime64(day, "D").astype(int)), _days(table.day)
    return table.loc[(when > d - LAG - SPAN) & (when <= d - LAG)]


def solve(table, day):
    """{"horse": strength, turf, dirt (its shift on each surface) and runs of every horse with a run in the window, "jockey_id", "trainer_id": effects}."""
    d = int(np.datetime64(day, "D").astype(int))
    t = window(table, day)[COLUMNS].sort_values(["day", "race_id", "horse_id"], kind="stable")
    require(len(t) > 0 and t.track_code.isin([1, 2]).all() and np.isfinite(t.time_gap.to_numpy(float)).all()
            and not t.duplicated(["race_id", "horse_id"]).any() and t[[*PEOPLE]].notna().all(axis=None), "PEOPLE_RUNS")
    horse, names = pd.factorize(t.horse_id)
    who = {k: pd.factorize(t[k]) for k in PEOPLE}
    race, n = pd.factorize(t.race_id)[0], len(names)
    start = np.cumsum([3 * n, *(len(ids) for _, ids in who.values())])
    parts = (horse, n + horse + n * t.track_code.eq(2).to_numpy(), *(first + code for first, (code, _) in zip(start, who.values(), strict=False)))
    size, y = int(start[-1]), t.time_gap.to_numpy(float)
    w = 0.5 ** ((d - _days(t.day)) / HALF)
    total = np.bincount(race, w)
    held = np.repeat([HORSE, SURFACE, JOCKEY, TRAINER], [n, 2 * n, *np.diff(start)])

    def level(u):
        return u - (np.bincount(race, w * u) / total)[race]

    def back(u):
        return sum(np.bincount(k, u, size) for k in parts)

    right, scale = back(w * level(y)), 1 / (back(w) + held)
    b, r = np.zeros(size), right.copy()
    z = scale * r
    p, rz = z.copy(), r @ z
    enough = TOLERANCE * rz
    for _ in range(STEPS):
        if rz <= enough:
            out = {"horse": pd.DataFrame({"strength": b[:n], "turf": b[n:2 * n], "dirt": b[2 * n:3 * n], "runs": np.bincount(horse, minlength=n)}, index=names)}
            return out | {k: pd.Series(b[i:j], index=who[k][1]) for k, i, j in zip(PEOPLE, start[:-1], start[1:], strict=True)}
        q = back(w * level(sum(p[k] for k in parts))) + held * p
        a = rz / (p @ q)
        b += a * p
        r -= a * q
        z = scale * r
        rz, before = r @ z, rz
        p = z + rz / before * p
    raise RuntimeError("PEOPLE_NOT_CONVERGED")


def race_scores(solved, cards, track_code):
    """(the score of each row of `cards` (horse_id, jockey_id, trainer_id) less the race's mean, how many runs each horse has in the window)."""
    require(track_code in (1, 2), "PEOPLE_SURFACE")
    own = solved["horse"].reindex(cards.horse_id)
    score = (own.strength + own["turf" if track_code == 1 else "dirt"]).fillna(0.0).to_numpy(float)
    for k in PEOPLE:
        score = score + solved[k].reindex(cards[k]).fillna(0.0).to_numpy(float)
    return score - score.mean(), own.runs.fillna(0).astype(int).to_numpy()


def displayed(parent, base, note, weights):
    """(the race's horses, kept as the parent?). `parent`: v48's or v49's horses, what stays when nothing is moved; `base`: v44's or v45's,
    which the three terms are added to; `note`: this race's record with both scores."""
    ids = [h["horse_id"] for h in parent]
    require(ids == [h["horse_id"] for h in base] == [h["horse_id"] for h in note["horses"]], "PEOPLE_RUNNERS")
    same, now = [dict(h) for h in parent], pd.DataFrame(base)
    win = now[HEADS[0]].to_numpy(float)
    if note["reason"] or not any(h["runs"] for h in note["horses"]) or win.min() <= 0:
        return same, True
    x, p = np.array([[h["ability"], h["people"]] for h in note["horses"]]), np.clip(now[HEADS[2]].to_numpy(float), 1e-9, 1 - 1e-9)
    score = {k: weights[k][0] * v + x @ np.asarray(weights[k][1:]) for k, v in (("win", np.log(win)), ("top3", np.log(p / (1 - p))))}
    out, stats = formula.apply(now.assign(race_id="race"), score, 1.0)
    if stats["races_kept_as_parent"]:
        return same, True
    return [{**h, **{k: float(out.loc[i, k]) for k in HEADS}} for i, h in enumerate(parent)], False
