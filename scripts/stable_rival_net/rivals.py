"""過去走の相手の強さも読む 2 本目のニューラルネットの点数の計算と、足し方。研究のモジュール(race_net2)は読み込まない。当日のオッズは読まない。

1 本目(stable_race_net.net)と同じ読み方・同じ形のネットに、次の 2 つだけを足したもの:
- 馬ごとに 1 列:今の能力(v48 と同じ解き方・対象の日の 7 日以上前・過去 3 年の走だけ。引き算の前の値)。
- 過去走ごとに 3 列:その走の相手の能力の平均・自分を除く上位 3 頭の平均・相手の強さで直した自分の値。どれも対象の日の時点で解き直した能力で見る。
  3 年より前の走は、この 3 列だけ不明(0)にする。
過去走の数は 12 走まで数える(読む中身は新しい 8 走)。数は学習のときと同じ半分の精度に丸める。
足し方は v56 と同じ形に 1 列(rivals)を足したもの:v44(か v45)の値から、確認の前に固定した重みで一度に足し直す。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_morning184 import common as c
from scripts.stable_ability_stage import ability
from scripts.stable_people_stage.people import HEADS
from scripts.stable_race_net import net
from scripts.stable_text_stage import formula

COUNTED, FIELD = 12, 5  # runs counted; runners a past race needs for its three best others
LEVEL = ["rival_mean", "rival_best3", "own_value"]
ITEMS = net.ITEMS + len(LEVEL)
STRENGTH = "ability"  # the column of a runner's own solved strength


def _half(a):
    return a.astype("float16").astype("float32")  # as the learning rows were kept


def strengths(solved, horses, track_code):
    """The solved strength of each horse on the surface of `track_code` (one value or one per horse); 0 for a horse without a run in the window."""
    own = solved.reindex(horses)
    return (own.strength + np.where(np.asarray(track_code) == 1, own.turf, own.dirt)).fillna(0.0).to_numpy(float)


def levels(table, solved, day, races):
    """LEVEL of every run of `races` in the window, by (race_id, horse_id), as the solve of the target day sees it."""
    d, when = int(np.datetime64(day, "D").astype(int)), ability._days(table.day)
    t = table.loc[(when > d - ability.LAG - ability.SPAN) & (when <= d - ability.LAG) & table.race_id.isin(races), ["race_id", "horse_id", "track_code", "time_gap"]]
    t = t.assign(h=strengths(solved, t.horse_id, t.track_code)).reset_index(drop=True)
    race, g = t.race_id, t.groupby("race_id").h
    n, rank = g.transform("size"), g.rank(method="first", ascending=False)
    best4, fourth = (t.h.where(use).groupby(race).transform("sum") for use in (rank.le(4), rank.eq(4)))
    three = np.where(rank.le(3), best4 - t.h, best4 - fourth) / 3
    mean = ((g.transform("sum") - t.h) / (n - 1).where(n > 1))
    value = np.column_stack([mean, np.where(n >= FIELD, three, np.nan), t.time_gap - (t.time_gap - t.h).groupby(race).transform("mean")])
    return pd.DataFrame(value, columns=LEVEL, index=pd.MultiIndex.from_frame(t[["race_id", "horse_id"]]))


def counted(table, horses, day):
    """How many usable runs each horse has, at most COUNTED."""
    t = table.loc[table.horse_id.isin(horses) & (table.day <= pd.Timestamp(day) - pd.Timedelta(days=ability.LAG)), "horse_id"]
    return t.value_counts().clip(upper=COUNTED)


def tensor(people, race, day, found, scale):
    """(n x RUNS x ITEMS, n x RUNS of 1 where there is a run, the days of the runs). `scale`: {"items": as v42's, "level": [[mean, sd], ...]}."""
    r, there, days = net.tensor(people, race, day, found["past"], scale["items"])
    more, own = np.zeros((*there.shape, len(LEVEL)), "float32"), dict(tuple(found["past"].groupby("horse_id", sort=False)))
    for i, horse in enumerate(people.horse_id):
        if not days[i]:
            continue
        k = len(days[i])
        v = found["levels"].reindex(pd.MultiIndex.from_arrays([own[horse].race_id, np.repeat(horse, k)])).to_numpy(float)
        v = np.clip((v - np.array([m for m, _ in scale["level"]])) / np.array([w for _, w in scale["level"]]), -4, 4)
        more[i, :k], r[i, :k, -1] = np.nan_to_num(v), (found["counts"][horse] - 4) / 3
    return _half(np.concatenate([r, more], axis=2)), there, days


def columns(rows, strength, spec):
    return _half(net.columns(rows.assign(**{STRENGTH: np.asarray(strength, "float32")}), spec))


# ---------------------------------------------------------------- the form
def reason(people, mix, first, own):
    """Why nothing is added to a race, or None: this version's own reason, v56's, v54's and v50's."""
    return own["reason"] or net.reason(people, mix, first)


def displayed(parent, base, people, mix, first, own, weights):
    """(the race's horses, kept as the parent?). `parent`: v56's or v57's horses, what stays when nothing is moved; `base`: v44's or v45's,
    which every term is added to; `weights`: {"win", "top3"} -> [scale, ability, people, mix, net, rivals]."""
    ids, notes = [h["horse_id"] for h in parent], (people, mix, first, own)
    c.require(ids == [h["horse_id"] for h in base] and all(ids == [h["horse_id"] for h in t["horses"]] for t in notes), "RIVAL_NET_RUNNERS")
    same, now = [dict(h) for h in parent], pd.DataFrame(base)
    win = now[HEADS[0]].to_numpy(float)
    if reason(*notes) or win.min() <= 0:
        return same, True
    x = np.array([[h["ability"], h["people"], m["mix"], v["net"], w["rivals"]] for h, m, v, w in zip(*(t["horses"] for t in notes), strict=True)])
    p = np.clip(now[HEADS[2]].to_numpy(float), 1e-9, 1 - 1e-9)
    moved = {k: weights[k][0] * v + x @ np.asarray(weights[k][1:]) for k, v in (("win", np.log(win)), ("top3", np.log(p / (1 - p))))}
    out, stats = formula.apply(now.assign(race_id="race"), moved, 1.0)
    if stats["races_kept_as_parent"]:
        return same, True
    return [{**h, **{k: float(out.loc[i, k]) for k in HEADS}} for i, h in enumerate(parent)], False
