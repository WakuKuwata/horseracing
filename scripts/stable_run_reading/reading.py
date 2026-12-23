"""過去走の表(v40 の表 + 1 走ごとの中身 26 列)と、1 レース分の点数。研究のモジュールは読み込まない。当日のオッズは読まない。

- v40 と同じ走りを、同じ読み方(stable_run_pool.runs)で読み、同じ成績のファイルに付いてくる流れ(SRB)・馬体重・通過順と、
  翌週に届く短評(SKB)を足す。朝の締切までに保存に届いていた版だけを読む。通信はしない。
- 流れや短評が届いていない・読めない日は、その分だけ「不明」にする(理由を残す)。
- 流れの「ふだんとの差」は、同じ場・馬場・距離の、前の日までの平均と比べる。平均のもと(合計と数)は一式の cells にあり、毎週足していく。
- 「相手のその後」は、過去走で一緒に走った馬が、対象の 7 日以上前までに走った次の 1 走から作る(自分の次走は除く)。
- 点数 = v40 と同じ重みつき平均の足し算(40 項目)+ 1 走ごとの木の値を同じ重みで平均したもの。
"""

from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import split_records

from scripts.jrdb_archive200 import candidate_sources, morning_dataset
from scripts.jrdb_morning184.common import require
from scripts.stable_run_pool import runs as base
from scripts.stable_text_stage.text import RECORD as SKB_RECORD
from scripts.stable_text_stage.text import SED_RECORD, _records, clean

SRB_RECORD = 850
FLOW = ["gap4", "lane", "move", "shape", "ag_pace", "ag_race", "ag_day", "ag_lane4", "ag_straight"]
WORDS = ["skb_r_slow_start", "skb_r_pulled", "skb_r_blocked", "skb_r_wide", "skb_r_faded", "skb_r_held_on", "skb_r_kick", "skb_r_no_room_to_spare",
         "skb_r_dull", "skb_r_position", "skb_against_pace", "skb_p_not_ready", "skb_p_nervous"]
BODY, PLACE, RIVALS = ["bw_diff", "bw_field"], ["early", "gain"], ["rival_idm", "rival_residual"]
STORED = [*FLOW, *WORDS, *BODY, *PLACE]  # what the table keeps beside v40's own columns
NEW = [*STORED, "strength", *RIVALS]
ITEMS = [*base.ITEMS, *NEW]
TODAY = ["longer", "today_distance", "today_turf", "today_size", "runs"]
FIELDS = [*base.FIELDS, *STORED]
CELL = ["venue", "track", "distance"]
CELLS = [*CELL, "shape_sum", "shape_n", "front_sum", "front_n"]
KINDS, SHRINK, FAR = ("win", "top3"), 2.0, 10 ** 7
MIN_CELL, MIN_FIELD, WEIGHTS_KG = 20, 6, (300, 700)

BIAS = {"1": -1.0, "2": 0.0, "3": 1.0}  # 1 = the better ground, 3 = the worse
STEP = {"": 1, ",": 1, "-": 2, "=": 5}
TOKEN = re.compile(r"\(([^)]*)\)|(\d+)|([,\-=])")
PADDOCK = {"not_ready": "余裕残|余裕あり|お釣り|重め|重目|重く|太め|太い", "nervous": "煩い|発汗|力む|引っ掛|イレ込|入れ込"}
RACE = {
    "slow_start": "出遅|S一息|ダッシュ付か|アオ|出負|躓|立ち遅", "pulled": "掛り|掛か|引っ掛|折り合い欠",
    "blocked": "不利|挟|詰ま|狭|接触|ぶつ|壁|捌け|捌き手間|進路|窮屈|前が", "wide": "外回|外々|大外",
    "faded": "後退|余力な|バッタリ|脚上が|踏ん張れ|一杯|失速", "held_on": "渋太|食い下|粘|踏ん張(?!れ|りが効か)|バテず|押し切|凌",
    "kick": "鋭|差し切|追い込|突き抜|脚伸ば|良く伸|グイ|抜け出", "no_room_to_spare": "余裕な|追走手間|追走に余裕",
    "dull": "伸びず|伸びはな|伸びもな|伸びな|脚もな|脚はな|見所な",
}
PLACES = (("先手|逃げ|ハナ", 0.0), ("番手", 0.15), ("好位|先行|先団", 0.3), ("中団", 0.55), ("馬群", 0.65), ("後方", 0.85), ("シンガリ", 1.0))
FRONT, BACK = "先行有利|先行決着|前残", "差し|追込|追い込み|決め手|切れ勝負|消耗"


# ---------------------------------------------------------------- one day's files
def _number(data, at, size):
    raw = data[at - 1:at - 1 + size].decode("ascii", errors="replace").strip()
    try:
        return float(raw) if raw else np.nan
    except ValueError:
        return np.nan


def corner(text):
    """The order at one corner -> horse number: (distance behind the leader in steps, how many horses inside). A number twice: nothing."""
    out, gap, mark, first = {}, 0, "", True
    for group, one, sign in TOKEN.findall(text.replace("*", "").replace(" ", "")):
        if sign:
            mark = sign
            continue
        gap, mark, first = (0 if first else gap + STEP[mark]), "", False
        for i, horse in enumerate(int(v) for v in (group.split(",") if group else [one]) if v):
            if horse in out:
                return {}
            out[horse] = (gap, i)
    return out


def pace(laps, distance):
    """The leader's last 600 m less the average 600 m before it, in seconds; missing when the laps do not fit the distance."""
    v = [laps[i:i + 3].strip() for i in range(0, 54, 3)]
    n = 0 if np.isnan(distance) else int(np.ceil(distance / 200))
    if n < 5 or any(not x.isdigit() or int(x) == 0 for x in v[:n]) or any(x.strip("0") for x in v[n:]):
        return np.nan
    t = [int(x) / 10 for x in v[:n]]
    return sum(t[-3:]) - sum(t[:-3]) / (distance - 600) * 600


def runners(sed, srb, day):
    """Every flat runner of one day (stopped and fallen ones too, for the flow of the race) with what the race file says of it."""
    race = {}
    if srb is not None:
        records, rejected, _ = split_records(srb, SRB_RECORD)
        require(records and not rejected, "RUN_READING_SRB_FRAMING")
        race = {d[:8]: d for *_, d in records}
    order = {k: [corner(d[a:a + 64].decode("ascii", "replace")) for a in (190, 254)] for k, d in race.items()}
    out = []
    for race_id, horse_id, d in _records(sed, SED_RECORD, day, "SED"):
        track, how = _number(d, 67, 1), _number(d, 143, 1)
        if horse_id is None or track not in (1, 2) or not (np.isnan(how) or how in (0, 5, 6)):
            continue
        weight, change = _number(d, 333, 3), d[335:338].decode("ascii", "replace").replace(" ", "")
        weight = weight if WEIGHTS_KG[0] <= weight <= WEIGHTS_KG[1] else np.nan
        change = float(change) if change.lstrip("+-").isdigit() and not np.isnan(weight) and abs(float(change)) < 100 else np.nan
        row = {"race_id": race_id, "horse_id": horse_id, "venue": race_id[4:6], "track": int(track), "distance": _number(d, 63, 4),
               "order": _number(d, 141, 2), "corner4": _number(d, 315, 2), "corners": [_number(d, at, 2) for at in (309, 311, 313)],
               "weight": weight, "change": change, "gap4": np.nan, "lane": np.nan, "move": np.nan, "raw_shape": np.nan, "ag_lane4": np.nan, "ag_straight": np.nan}
        s = race.get(d[:8])
        if s is not None:
            c3, c4 = (c.get(int(_number(d, 9, 2))) for c in order[d[:8]])
            row["gap4"] = c4[0] if c4 else np.nan
            row["lane"] = np.mean([c[1] for c in (c3, c4) if c]) if c3 or c4 else np.nan
            row["move"] = c3[0] - c4[0] if c3 and c4 else np.nan
            row["raw_shape"] = pace(s[8:62].decode("ascii", "replace"), row["distance"])
            for name, code, at in (("ag_lane4", _number(d, 370, 1), 332), ("ag_straight", _number(d, 216, 1), 337)):
                if 1 <= code <= 5:
                    row[name] = BIAS.get(s[at + int(code) - 1:at + int(code)].decode("ascii", "replace"), np.nan)
        out.append(row)
    require(out, "RUN_READING_NO_FLAT_RUNNERS")
    return pd.DataFrame(out)


def flow(r, cells):
    """(the runners with FLOW, the cells with this day added). `cells`: sums of the earlier days by venue, track and distance."""
    r = r.copy()
    ok = r.corner4.ge(1) & r.order.ge(1)
    r["_a"], r["_b"] = r.corner4.where(ok).groupby(r.race_id).rank(), r.order.where(ok).groupby(r.race_id).rank()
    n = ok.groupby(r.race_id).transform("sum")
    rel = ((r._a - 1) / (n - 1) - 0.5).where(n >= MIN_FIELD)
    d = r[ok & (n >= MIN_FIELD)]
    da, db = (d[k] - d.groupby("race_id")[k].transform("mean") for k in ("_a", "_b"))
    k = pd.DataFrame({"id": d.race_id, "ab": da * db, "aa": da * da, "bb": db * db}).groupby("id").sum()
    race = r.drop_duplicates("race_id").set_index("race_id")[[*CELL, "raw_shape"]]
    race["raw_front"] = k.ab / np.sqrt((k.aa * k.bb).where(lambda v: v > 0))  # the order at the last corner against the finish
    known = race[CELL].merge(cells, on=CELL, how="left", validate="many_to_one").set_index(race.index)
    for name in ("shape", "front"):
        race[name] = race[f"raw_{name}"] - (known[f"{name}_sum"] / known[f"{name}_n"]).where(known[f"{name}_n"] >= MIN_CELL)
    group, own = race.groupby(["venue", "track"]).front, race.front.notna()
    race["day"] = (group.transform("sum") - race.front.fillna(0)) / (group.transform("count") - own).replace(0, np.nan)
    for name in ("shape", "front", "day"):
        r[name] = r.race_id.map(race[name])
    r["ag_pace"], r["ag_race"], r["ag_day"] = -r["shape"] * rel, r.front * rel, r.day * rel
    today = race.groupby(CELL).agg(shape_sum=("raw_shape", "sum"), shape_n=("raw_shape", "count"),
                                   front_sum=("raw_front", "sum"), front_n=("raw_front", "count")).reset_index()
    cells = pd.concat([cells, today], ignore_index=True).groupby(CELL, as_index=False).sum()
    return r, cells[CELLS]


def words(raw, day):
    """The fixed words of every runner's comments: race_id, horse_id and WORDS."""
    rows = [{"race_id": race, "horse_id": horse, **{k: clean(d[at - 1:at + 39].decode("cp932", errors="ignore"))
                                                   for k, at in (("paddock", 114), ("gear", 194), ("race", 234))}}
            for race, horse, d in _records(raw, SKB_RECORD, day, "SKB") if horse is not None]
    require(rows, "RUN_READING_SKB_EMPTY")
    t = pd.DataFrame(rows)
    require(not t.duplicated(["race_id", "horse_id"]).any(), "RUN_READING_SKB_KEYS")
    for prefix, column, patterns in (("p", "paddock", PADDOCK), ("r", "race", RACE)):
        for name, pattern in patterns.items():
            t[f"skb_{prefix}_{name}"] = t[column].str.contains(f"(?:{pattern})", regex=True).astype(float).where(t[column].ne(""))
    place, first = pd.Series(np.nan, index=t.index), pd.Series(np.inf, index=t.index)
    for pattern, value in PLACES:  # the first position named in the comment
        at = t.race.str.extract(f"^(.*?)(?:{pattern})")[0].str.len().astype(float).fillna(np.inf)
        place, first = place.where(at >= first, value), np.minimum(first, at)
    t["skb_r_position"] = place
    t["skb_against_pace"] = (t.gear.str.contains(FRONT, regex=True).astype(float) - t.gear.str.contains(BACK, regex=True).astype(float)) * (place - 0.5)
    return t[["race_id", "horse_id", *WORDS]]


def one_day(table, ran, said, cells):
    """`table`: v40's rows of the day, `ran`: runners(), `said`: words() or None -> (the same rows with STORED, the cells after the day)."""
    r, cells = flow(ran, cells)
    t = table.merge(r[["race_id", "horse_id", *FLOW, "order", "corner4", "corners", "weight", "change"]], on=["race_id", "horse_id"],
                    how="left", validate="one_to_one")
    require(t.order.notna().all(), "RUN_READING_RUNNERS")
    corners = pd.DataFrame(t.corners.tolist(), index=t.index)
    corners = corners.where(corners.gt(0))
    fourth, field = t.corner4.where(t.corner4.gt(0)), (t.n - 1).clip(lower=1)
    t["early"] = 0.5 - (corners[0].fillna(corners[1]).fillna(corners[2]) - 1) / field
    t["gain"] = (fourth - t.order) / field
    t["bw_diff"], t["bw_field"] = t.change.clip(-20, 20), t.weight - t.groupby("race_id").weight.transform("mean")
    if said is None:
        t[WORDS] = np.nan
    else:
        t = t.merge(said, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    return typed(t), cells


def typed(t):
    return pd.concat([base.typed(t), t[STORED].astype(float).reset_index(drop=True)], axis=1)[FIELDS]


# ---------------------------------------------------------------- the days after the bundle's table
def _saved(root, after, until, cutoff):
    """{kind: {day: the newest version that had arrived by `cutoff`}}; SRB travels inside the SED file."""
    def include(record):
        day = record.get("day")
        return (record["kind"] in {"SED", "SKB"} and record["variant"] == "daily" and day is not None
                and after.isoformat() < day <= until.isoformat())

    versions, out = defaultdict(list), {"SED": {}, "SRB": {}, "SKB": {}}
    for _, members in candidate_sources.archive_members(root, set(out), lambda _: False, include=include):
        for m in members:
            versions[m.kind, m.day].append(m)
    for (kind, day), group in versions.items():
        newest = morning_dataset.latest_before(group, cutoff)
        if newest is not None:
            out[kind][day] = newest
    return out


def recent(root, after, until, cutoff, predicted, cells):
    """v40's rows of the days in (after, until] with STORED, what is lacking on which day, and what was read."""
    table, missing, files = base.recent(root, after, until, cutoff, predicted)
    saved, tables, missing, read = _saved(root, after, until, cutoff), [], dict(missing), []
    for f in files:
        day = dt.date.fromisoformat(f["day"])
        sed = saved["SED"][day]
        require(sed.raw_sha256 == f["member_sha256"], "RUN_READING_OTHER_RESULTS")
        own, lacks, found = table.loc[table.day.eq(pd.Timestamp(day))].reset_index(drop=True), [], {}
        for kind, why, take in (("SRB", "FLOW", lambda raw, sed=sed, day=day: runners(sed.raw, raw, day)),
                                ("SKB", "COMMENTS", lambda raw, day=day: words(raw, day))):
            try:
                found[kind] = take(saved[kind][day].raw) if day in saved[kind] else None
                lacks += [] if found[kind] is not None else [f"NO_{why}"]
            except (ValueError, RuntimeError, UnicodeError):
                found[kind] = None
                lacks.append(f"{why}_UNREADABLE")
        ran = found["SRB"] if found["SRB"] is not None else runners(sed.raw, None, day)
        made, cells = one_day(own, ran, found["SKB"], cells)
        tables.append(made)
        if lacks:
            missing[day] = "+".join([*([missing[day]] if day in missing else []), *lacks])
        read.append({**f, "comments_sha256": saved["SKB"][day].raw_sha256 if found["SKB"] is not None else None, "flow": found["SRB"] is not None})
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=FIELDS), missing, read


# ---------------------------------------------------------------- what the runners of a race did next
class Followers:
    """How much better the other runners of a past race did in their next flat run, from the whole table."""

    def __init__(self, table):
        t = table.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
        self.table, horse = t, t.horse_id.to_numpy()
        day = t.day.to_numpy().astype("datetime64[D]").astype(np.int64)
        self.code = pd.factorize(t.race_id)[0].astype(np.int64)
        after = np.r_[horse[1:] == horse[:-1], False]
        follow = np.where(after, np.minimum(np.arange(len(t)) + 1, len(t) - 1), 0)
        self.when = np.where(after, day[follow], FAR - 1)
        idm, residual = t.idm.to_numpy(float), t.residual.to_numpy(float)
        self.better = np.column_stack([np.clip(idm[follow] - idm, -30, 30) / 10, residual[follow]])
        self.better[~after] = np.nan
        order = np.lexsort((self.when, self.code))
        self.keys, v = self.code[order] * FAR + self.when[order], self.better[order]
        self.sums = np.zeros((len(t) + 1, 4))
        self.sums[1:, :2], self.sums[1:, 2:] = np.cumsum(np.nan_to_num(v), 0), np.cumsum(np.isfinite(v), 0)

    def past(self, horses, day):
        """The runs of `horses` usable on `day` (at most RUNS each, newest first within a horse) with STORED and RIVALS."""
        last = pd.Timestamp(day) - pd.Timedelta(days=base.LAG_DAYS)
        t = self.table
        i = np.flatnonzero((t.horse_id.isin(horses) & (t.day <= last)).to_numpy())[::-1]
        i = i[pd.Series(t.horse_id.to_numpy()[i]).groupby(t.horse_id.to_numpy()[i]).cumcount().to_numpy() < base.RUNS]
        cut = int(np.datetime64(last.date(), "D").astype(np.int64))
        begin, end = np.searchsorted(self.keys, self.code[i] * FAR), np.searchsorted(self.keys, self.code[i] * FAR + cut, side="right")
        total, mine = self.sums[end] - self.sums[begin], (self.when[i] <= cut)[:, None]
        count = total[:, 2:] - np.isfinite(self.better[i]) * mine
        value = (total[:, :2] - np.nan_to_num(self.better[i]) * mine) / (count + SHRINK)
        out = t.iloc[i].reset_index(drop=True)
        out[RIVALS] = np.where(count > 0.5, value, np.nan)
        return out.assign(strength=out.level)


# ---------------------------------------------------------------- one race
def scaled(t, scale):
    return np.clip(np.column_stack([((t[i].to_numpy(float) - scale[i]["off"]) / scale[i]["unit"] - scale[i]["mean"]) / scale[i]["sd"]
                                    for i in ITEMS]), -base.CLIP, base.CLIP)


def score(weights, booster, value, context, today):
    """One horse: (the additive score of its runs, the trees' score), both with the learned weights of the runs."""
    c, m, heads = len(base.CONTEXT), len(ITEMS), base.HEADS
    theta, kappa, beta = weights[:heads * c].reshape(heads, c), weights[heads * c:heads * c + heads], weights[heads * c + heads:].reshape(heads, m)
    known, zero, total, share = np.isfinite(value), np.nan_to_num(value), 0.0, np.zeros(len(value))
    for h in range(heads):
        e = np.exp(np.clip(context @ theta[h], -15, 15))
        total += float(((e @ zero) / (e @ known + np.exp(kappa[h]))) @ beta[h])
        share += e / (e.sum() + np.exp(kappa[h])) / heads
    if booster is None:
        return total, 0.0
    x = np.concatenate([value, context, today], axis=1).astype("float32")
    return total, float(share @ booster.predict(x, raw_score=True, num_threads=1))


def race_scores(people, race, day, past, model, boosters):
    """`people`: horse_id, jockey_id of one race's runners; `race`: track_code, distance, venue, level, size; `past`: Followers.past.
    Returns ({"win", "top3"} additive scores, the same of the trees, the days of the runs used)."""
    own = dict(tuple(past.loc[past.horse_id.isin(people.horse_id)].groupby("horse_id", sort=False)))
    added, trees = ({k: np.zeros(len(people)) for k in KINDS} for _ in range(2))
    days = []
    for i, horse in enumerate(people.to_dict("records")):
        t = own.get(horse["horse_id"])
        days.append([] if t is None else [str(d.date()) for d in t.day])
        if t is None:
            continue
        value, context = scaled(t, model["scale"]), base.closeness(horse, race, day, t)
        today = np.column_stack([np.log(race["distance"] / t.distance.to_numpy(float)), *(np.full(len(t), float(v)) for v in (
            race["distance"], race["track_code"] == 1, race["size"], len(t)))])
        for k in KINDS:
            added[k][i], trees[k][i] = score(np.asarray(model["weights"][k][base.CARRY:], float), boosters[k], value, context, today)
    return added, trees, days
