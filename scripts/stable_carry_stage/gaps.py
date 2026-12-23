"""過去のレースの「市場と予測の食い違い」と、そこから作る 4 列。研究のモジュールは読み込まない。当日のオッズは読まない。

- 1 走の食い違い = log(確定オッズの確率) − log(その日の朝の予測の 1 着の確率)。同じレースの中で平均 0。確定オッズが 1 頭でも欠けたレースは使わない。
- 確定オッズ・騎手・調教師は、常駐の保存(jrdb-archive200)が取った成績(SED)から読む。朝の締切までに届いていた版だけ。通信はしない。
- 予測は、本番が毎朝保存している v33 の値。v33 の前の日の分は一式に入れてある。
- どちらかが欠けた日の走りは、ないものとして続ける(列は、残りの走りだけで作る)。
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_scrape.jrdb.decode import decode_field
from horseracing_scrape.jrdb.layout.sed import LAYOUT

from scripts.jrdb_morning184.common import require
from scripts.stable_text_stage import text

LAG_DAYS, WINDOW, SHRINK, RUNS = 7, 365, 50, 3
COLUMNS = ["mc_last", "mc_mean3", "mc_jockey", "mc_trainer"]
FIELDS = ["day", "race_id", "horse_id", "jockey_id", "trainer_id", "gap"]
PREDICTED = ["day", "race_id", "horse_id", "win_probability"]
SED = {f.name: f for f in LAYOUT.fields if f.name in ("final_win_odds", "jockey_code", "trainer_code")}


def results(raw, day):
    """One row per runner of one day's results: final win odds, jockey and trainer (named as on the morning cards)."""
    out = []
    for race, horse, line in text._records(raw, text.SED_RECORD, day, "SED"):
        if horse is None:
            continue
        odds, jockey, trainer = (decode_field(line, SED[k], 0) for k in ("final_win_odds", "jockey_code", "trainer_code"))
        out.append((race, horse, np.nan if odds is None else float(odds), f"jrdb:jockey:{jockey}", f"jrdb:trainer:{trainer}"))
    require(out, "CARRY_STAGE_SED_EMPTY")
    t = pd.DataFrame(out, columns=["race_id", "horse_id", "odds", "jockey_id", "trainer_id"])
    require(not t.duplicated(["race_id", "horse_id"]).any(), "CARRY_STAGE_SED_KEYS")
    return t


def gap(race, probability, odds):
    """log market share - log prediction, centred within the race; missing for a race with any missing price."""
    race, odds = np.asarray(race), np.asarray(odds, float)
    inverse = pd.Series(1.0 / np.where(odds >= 1, odds, np.nan))
    d = np.log(inverse) - np.log(pd.Series(np.asarray(probability, float)))
    return (d - d.groupby(race).transform("mean")).where(inverse.notna().groupby(race).transform("all")).to_numpy()


def one_day(day, predicted, results_of_day):
    """The runs of one day: every runner of the morning forecasts, joined with the results."""
    t = predicted.merge(results_of_day, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    t["gap"] = gap(t.race_id, t.win_probability, t.odds)
    return t.loc[t.gap.notna()].assign(day=pd.Timestamp(day))[FIELDS].reset_index(drop=True)


# ---------------------------------------------------------------- the days after the bundle's table
def recorded(root, day, cutoff):
    """v33's own values as saved on the morning of `day` (empty without any)."""
    rows = []
    for path in sorted((s.artifact_root(root) / day.isoformat() / s.DIRT_EXACT_MODEL).glob("*.json")):
        value = s.read_forecast(path, day, path.stem, now=cutoff)
        rows += [(day, path.stem, h["horse_id"], h["win_probability"]) for h in value["horses"]]
    return pd.DataFrame(rows, columns=PREDICTED)


def recent(root, after, until, cutoff, predicted):
    """Runs of the days in (after, until], the days left out with the reason, and what was read.
    `predicted`: the bundle's own forecasts of the days before v33 was in service."""
    saved, tables, missing, files = text._saved(root, after, until, cutoff)["SED"], [], {}, []
    for day, member in sorted(saved.items()):
        own = predicted.loc[predicted.day.eq(pd.Timestamp(day))]
        source = "bundle" if len(own) else "v33"
        own = own if len(own) else recorded(root, day, cutoff)
        if own.empty:
            missing[day] = "NO_FORECAST"
            continue
        try:
            table = one_day(day, own.drop(columns="day"), results(member.raw, day))
        except (ValueError, RuntimeError, UnicodeError):
            missing[day] = "UNREADABLE"
            continue
        tables.append(table)
        files.append({"day": day.isoformat(), "member_sha256": member.raw_sha256, "available_at": member.available_at,
                      "forecast": source, "races": int(own.race_id.nunique()), "races_used": int(table.race_id.nunique()), "runs": len(table)})
    for path in s.artifact_root(root).glob("20*-*-*"):
        day = dt.date.fromisoformat(path.name)
        if after < day <= until and day not in saved and (path / s.DIRT_EXACT_MODEL).is_dir():
            missing[day] = "NO_RESULTS"
    require(until - max([*saved, after]) <= dt.timedelta(days=text.STALE_DAYS), "CARRY_STAGE_COLLECTOR_STOPPED")
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=FIELDS), missing, files


# ---------------------------------------------------------------- one race
def columns(people, day, runs):
    """`people`: horse_id, jockey_id, trainer_id of one race's runners -> the four columns (centred; missing where nothing is known)
    and the days of the horse's runs that were used. Same rule as the study's market_carry."""
    last = pd.Timestamp(day) - pd.Timedelta(days=LAG_DAYS)
    known = runs.loc[runs.day <= last]
    mine = known.loc[known.horse_id.isin(people.horse_id)].sort_values(["horse_id", "day"], kind="stable")
    own = {h: g.iloc[::-1][:RUNS] for h, g in mine.groupby("horse_id", sort=False)}
    year = known.loc[known.day > last - pd.Timedelta(days=WINDOW)]
    person = {}
    for who in ("jockey_id", "trainer_id"):
        g = year.loc[year[who].isin(people[who])].groupby(who).gap
        person[who] = g.sum() / (g.size() + SHRINK)
    out = pd.DataFrame({
        "mc_last": [float(own[h].gap.iloc[0]) if h in own else np.nan for h in people.horse_id],
        "mc_mean3": [float(own[h].gap.mean()) if h in own else np.nan for h in people.horse_id],
        "mc_jockey": people.jockey_id.map(person["jockey_id"]).to_numpy(float),
        "mc_trainer": people.trainer_id.map(person["trainer_id"]).to_numpy(float)})
    return out - out.mean(), [[str(d.date()) for d in own[h].day] if h in own else [] for h in people.horse_id]
