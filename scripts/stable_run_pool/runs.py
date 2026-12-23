"""過去走の表と、1 レース分の点数。研究のモジュール(stable_base2007.run_pool)は読み込まない。当日のオッズは読まない。

- 1 走の値は、終わったレースの成績(SED)・その日の出馬表の IDM(KYI・相手の強さ)・その日の朝の予測から作る。
  朝の締切までに常駐の保存(jrdb-archive200)に届いていた版だけを読む。通信はしない。
- 予測がない日の走りは「市場との食い違い」と「着順の残差」だけを、なしとして使う。成績がない日の走りは使わない。
- 点数 = 重みつき平均した値 × 係数の和。重み = exp(近さ × θ)。係数と目盛りは一式の model.json に固定してある。
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_scrape.jrdb.decode import decode_field
from horseracing_scrape.jrdb.layout.kyi import LAYOUT as KYI_LAYOUT
from horseracing_scrape.jrdb.layout.sed import LAYOUT as SED_LAYOUT

from scripts.jrdb_archive200 import candidate_sources, morning_dataset
from scripts.jrdb_morning184.common import require
from scripts.stable_carry_stage.gaps import gap
from scripts.stable_text_stage.text import SED_RECORD, STALE_DAYS, _records

LAG_DAYS, RUNS, HEADS, CLIP = 7, 8, 2, 4.0
ITEMS = ["idm", "soten", "ten", "agari", "pace", "finish", "time_gap", "last3f", "popularity", "gap", "residual"]
CONTEXT = ["same_surface", "distance", "same_venue", "days", "order", "class_gap", "same_jockey", "trouble", "field_gap"]
FACTS = ["day", "race_id", "horse_id", "jockey_id", "track_code", "distance", "level", "n", "trouble"]
FIELDS = [*FACTS, *ITEMS]
PREDICTED = ["day", "race_id", "horse_id", "win_probability", "top3_probability"]
CARRY = 4  # the market-gap columns learned together with the score come first in the coefficients
NAMED = {"distance": "distance", "track_code": "track_code", "finish_order": "finish_order", "abnormal_code": "abnormal_code",
         "finish_time": "finish_time", "last_3f": "last_3f", "final_win_odds": "odds", "jockey_code": "jockey_code"}
SED = {name: f for f in SED_LAYOUT.fields if (name := NAMED.get(f.name))}
INDEX = {"idm": (183, 3), "soten": (186, 3), "deokure": (195, 3), "furi": (201, 3), "ten": (224, 5), "agari": (229, 5), "pace": (234, 5)}
KYI_IDM = next(f for f in KYI_LAYOUT.fields if f.name == "idm")


# ---------------------------------------------------------------- one day of finished races
def _number(data, at, size):
    try:
        return float(data[at - 1:at - 1 + size].decode("ascii", errors="replace"))
    except ValueError:
        return np.nan


def _float(v):
    return np.nan if v is None else v.total_seconds() if isinstance(v, dt.timedelta) else float(v)


def results(raw, day):
    """One row per runner of one day's results."""
    out = []
    for race, horse, line in _records(raw, SED_RECORD, day, "SED"):
        if horse is None:
            continue
        row = {k: decode_field(line, f, 0) for k, f in SED.items()}
        out.append({"race_id": race, "horse_id": horse, **{k: _float(v) for k, v in row.items() if k != "jockey_code"},
                    "jockey_id": f"jrdb:jockey:{row['jockey_code']}", **{k: _number(line, *at) for k, at in INDEX.items()}})
    require(out, "RUN_POOL_SED_EMPTY")
    t = pd.DataFrame(out)
    require(not t.duplicated(["race_id", "horse_id"]).any(), "RUN_POOL_SED_KEYS")
    return t


def cards(raw, day):
    """{(race, horse): IDM before the race} of one day's cards. The card has no day of its own: its runners are matched by race and horse."""
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key

    records, rejected, _ = split_records(raw, KYI_LAYOUT.record_length - 2)
    require(records and not rejected, "RUN_POOL_KYI_FRAMING")
    out = {}
    for *_, data in records:
        race = race_id_from_key(data[:8].decode("ascii"), file_year=day.year)
        horse = horse_id_from_blood_no(data[10:18].decode("ascii"), race_year=day.year)
        idm = decode_field(data, KYI_IDM, 0)
        if race is not None and horse is not None and idm is not None:
            out[race, horse] = float(idm)
    return out


def one_day(day, found, before, predicted):
    """The flat finishers of one day as rows of the runs table. `found`: results(); `before`: cards() or None;
    `predicted`: race_id, horse_id, win_probability, top3_probability of that morning, or None."""
    t = found.copy()
    t["gap"] = t["residual"] = t["card"] = np.nan
    if predicted is not None and len(predicted):
        p = predicted.merge(found[["race_id", "horse_id", "odds", "finish_order"]], on=["race_id", "horse_id"], how="left", validate="one_to_one")
        p["gap"] = gap(p.race_id, p.win_probability, p.odds)
        p["residual"] = p.finish_order.between(1, 3).astype(float) - p.top3_probability
        t = t.drop(columns=["gap", "residual"]).merge(p[["race_id", "horse_id", "gap", "residual"]], on=["race_id", "horse_id"], how="left")
    if before is not None:
        t["card"] = [before.get(k, np.nan) for k in zip(t.race_id, t.horse_id, strict=True)]
    t = t.loc[t.track_code.isin([1, 2]) & t.finish_order.gt(0) & t.abnormal_code.eq(0)].reset_index(drop=True)
    race = t.race_id
    mean = lambda x: x.groupby(race).transform("mean")  # noqa: E731
    price = np.log(1 / t.odds.where(t.odds >= 1))
    t["level"], t["n"] = mean(t.card), t.groupby("race_id").horse_id.transform("size")
    t["finish"] = 0.5 - (t.finish_order - 1) / (t.n - 1).clip(lower=1)
    t["time_gap"] = -((t.finish_time - t.finish_time.groupby(race).transform("min")) / t.distance * 1000).clip(upper=3)
    t["last3f"] = (mean(t.last_3f) - t.last_3f).clip(-3, 3)
    t["popularity"] = price - mean(price)
    t["trouble"] = ((t.deokure.fillna(0) > 0) | (t.furi.fillna(0) > 0)).astype(float)
    return typed(t.assign(day=pd.Timestamp(day))[FIELDS])


def typed(t):
    t = t.astype({**{k: float for k in ("level", "n", "trouble", "distance", *ITEMS)}, "track_code": int,
                  **{k: str for k in ("race_id", "horse_id", "jockey_id")}})
    return t.assign(day=pd.to_datetime(t.day).to_numpy("datetime64[ns]"))[FIELDS].reset_index(drop=True)


# ---------------------------------------------------------------- the days after the bundle's table
def _saved(root, after, until, cutoff):
    """{kind: {day: the newest version that had arrived by `cutoff`}} for the days in (after, until]."""
    def include(record):
        day = record.get("day")
        return (record["kind"] in {"SED", "KYI", "PACI"} and record["variant"] == "daily" and day is not None
                and after.isoformat() < day <= until.isoformat())

    versions, out = defaultdict(list), {"SED": {}, "KYI": {}}
    for _, members in candidate_sources.archive_members(root, set(out), lambda _: False, include=include):
        for m in members:
            versions[m.kind, m.day].append(m)
    for (kind, day), group in versions.items():
        newest = morning_dataset.latest_before(group, cutoff)
        if newest is not None:
            out[kind][day] = newest
    return out


def recorded(root, day, cutoff):
    """v33's own values as saved on the morning of `day` (empty without any)."""
    rows = []
    for path in sorted((s.artifact_root(root) / day.isoformat() / s.DIRT_EXACT_MODEL).glob("*.json")):
        value = s.read_forecast(path, day, path.stem, now=cutoff)
        rows += [(day, path.stem, h["horse_id"], h["win_probability"], h["top3_probability"]) for h in value["horses"]]
    return pd.DataFrame(rows, columns=PREDICTED)


def recent(root, after, until, cutoff, predicted):
    """Runs of the days in (after, until], what is lacking on which day, and what was read."""
    saved, tables, missing, files = _saved(root, after, until, cutoff), [], {}, []
    for day, member in sorted(saved["SED"].items()):
        own = predicted.loc[predicted.day.eq(pd.Timestamp(day))]
        source = "bundle" if len(own) else "v33"
        own = own if len(own) else recorded(root, day, cutoff)
        try:
            found = results(member.raw, day)
        except (ValueError, RuntimeError, UnicodeError):
            missing[day] = "UNREADABLE"
            continue
        try:
            before = cards(saved["KYI"][day].raw, day) if day in saved["KYI"] else None
        except (ValueError, RuntimeError, UnicodeError):
            before = None
        lacks = [w for w, bad in (("NO_CARD", before is None), ("NO_FORECAST", own.empty)) if bad]
        if lacks:
            missing[day] = "+".join(lacks)
        table = one_day(day, found, before, own.drop(columns="day") if len(own) else None)
        tables.append(table)
        files.append({"day": day.isoformat(), "member_sha256": member.raw_sha256, "available_at": member.available_at,
                      "card_sha256": None if before is None else saved["KYI"][day].raw_sha256, "forecast": source if len(own) else None,
                      "races": int(table.race_id.nunique()), "runs": len(table)})
    for path in s.artifact_root(root).glob("20*-*-*"):
        day = dt.date.fromisoformat(path.name)
        if after < day <= until and day not in saved["SED"] and (path / s.DIRT_EXACT_MODEL).is_dir():
            missing[day] = "NO_RESULTS"
    require(until - max([*saved["SED"], after]) <= dt.timedelta(days=STALE_DAYS), "RUN_POOL_COLLECTOR_STOPPED")
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=FIELDS), missing, files


# ---------------------------------------------------------------- one race
def scaled(t, scale):
    """The items in the units they were learned in: ((raw - off) / unit - mean) / sd, cut at +-CLIP; missing stays missing."""
    return np.clip(np.column_stack([((t[i].to_numpy(float) - scale[i]["off"]) / scale[i]["unit"] - scale[i]["mean"]) / scale[i]["sd"]
                                    for i in ITEMS]), -CLIP, CLIP)


def closeness(people, race, day, t):
    """The CONTEXT columns of the runs `t` of one horse (newest first) against today's race."""
    days = (pd.Timestamp(day) - t.day).dt.days.to_numpy(float)
    require((days >= LAG_DAYS).all(), "RUN_POOL_TOO_NEW")
    return np.column_stack([
        (t.track_code.to_numpy() == race["track_code"]).astype(float),
        -np.abs(np.log(t.distance.to_numpy(float) / race["distance"])) * 5,
        (t.race_id.str[4:6].to_numpy() == race["venue"]).astype(float),
        -np.log(np.clip(days, 7, 1500) / 60),
        -np.arange(len(t)) / 3.0,
        -np.abs(np.nan_to_num(t.level.to_numpy(float) - race["level"])) / 10,
        (t.jockey_id.to_numpy() == people["jockey_id"]).astype(float),
        t.trouble.to_numpy(float),
        -np.abs(t.n.to_numpy(float) - race["size"]) / 5,
    ])


def score(weights, value, context):
    """One horse: the pooled score of its runs (0 without any)."""
    c, m = len(CONTEXT), len(ITEMS)
    theta, kappa, beta = weights[:HEADS * c].reshape(HEADS, c), weights[HEADS * c:HEADS * c + HEADS], weights[HEADS * c + HEADS:].reshape(HEADS, m)
    known, value = np.isfinite(value), np.nan_to_num(value)
    out = 0.0
    for h in range(HEADS):
        e = np.exp(np.clip(context @ theta[h], -15, 15))
        out += float(((e @ value) / (e @ known + np.exp(kappa[h]))) @ beta[h])
    return out


def race_scores(people, race, day, table, model):
    """`people`: horse_id, jockey_id of one race's runners; `race`: track_code, distance, venue, level, size.
    Returns ({"win", "top3"} scores per runner, the days of the runs used)."""
    last = pd.Timestamp(day) - pd.Timedelta(days=LAG_DAYS)
    known = table.loc[table.horse_id.isin(people.horse_id) & (table.day <= last)].sort_values(["horse_id", "day", "race_id"], kind="stable")
    own = {h: g.iloc[::-1][:RUNS] for h, g in known.groupby("horse_id", sort=False)}
    out, days = {k: np.zeros(len(people)) for k in ("win", "top3")}, []
    for i, horse in enumerate(people.to_dict("records")):
        t = own.get(horse["horse_id"])
        days.append([] if t is None else [str(d.date()) for d in t.day])
        if t is not None:
            value, context = scaled(t, model["scale"]), closeness(horse, race, day, t)
            for k in out:
                out[k][i] = score(np.asarray(model["weights"][k][CARRY:], float), value, context)
    return out, days
