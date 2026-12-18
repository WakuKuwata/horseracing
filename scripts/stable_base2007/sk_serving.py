"""224: 予測の時点で S+K(87 列)を作る(本番には未結線)。

学習の表(197 の S.parquet・K.parquet)と同じ式にするため、197 の関数と項目表をそのまま使う。
- K:その日の KYI(朝の収集の版)の全頭から、`features_k` の項目と `roster_relatives` で作る。
  `log_odds_over_kijun`(同じレースの JRA オッズ)は作らない。
- S:馬ごとの過去の平地の走り(SED の芝・ダートで、取消・除外でない行。197 の対象の行と同じ)から、
  レースの日の 7 日前までのものだけを使って `features_s.build` で作る。
  SED の材料は、保存済みの原本(〜2026-11-08)と、それより後の確定版の SED(朝の収集が持つもの)を足したもの。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import split_records

from scripts.jrdb_loop_probe197 import common as C
from scripts.jrdb_loop_probe197 import features_k as K
from scripts.jrdb_loop_probe197 import features_s as S


KEYS = C.KEYS
# The K column computed from the same race's JRA odds (`candidates.SAME_RACE_ODDS`); never made at serving.
SAME_RACE_ODDS = ("jrdb197_k_log_odds_over_kijun",)


class SKError(ValueError):
    pass


def require(value, code):
    if not value:
        raise SKError(code)


FLAT_TRACKS = ("1", "2")
NOT_STARTED = ("1", "2")  # 取消・除外(197 の対象の行に入らない)
K_FEATURES = tuple(f for f in K.FEATURES if f not in SAME_RACE_ODDS)


def _records(kind, raw):
    recs, rejected, _ = split_records(raw, C.RECORD[kind])
    require(not rejected, f"SK_{kind}_FRAMING")
    return [data for _line, _record, data in recs]


def k_rows(raw, day):
    """K for every horse declared in one day's KYI (bytes of the file)."""
    rows = []
    for data in _records("KYI", raw):
        rid, hid = C.race_and_horse(data, day)
        if rid is None:
            continue
        row = {"race_id": rid, "horse_id": hid}
        for name, (pos, size) in {**K.NUMERIC, **K.RANKS}.items():
            row[name] = C.number(data, pos, size)
        row["pred_pace"] = K.PACE.get(C.text(data, 379, 1), np.nan)
        rows.append(row)
    kyi = pd.DataFrame(rows)
    require(not kyi.duplicated(KEYS).any(), "SK_KYI_KEYS_AMBIGUOUS")
    rel = K.roster_relatives(kyi)
    out = rel[KEYS].copy()
    for name in K_FEATURES:
        out[name] = rel[name.removeprefix(K.PREFIX)].to_numpy(float)
    return out


def sed_rows(raw, day):
    """The S source fields of one SED file, only the flat started runs (the 197 base rows)."""
    rows = []
    for data in _records("SED", raw):
        rid, hid = C.race_and_horse(data, day)
        if rid is None or C.text(data, 67, 1) not in FLAT_TRACKS or C.text(data, 143, 1) in NOT_STARTED:
            continue
        row = {"race_id": rid, "horse_id": hid, "race_date": day.isoformat()}
        for name, (pos, size) in {**S.NUMERIC, **S.SINGLE}.items():
            row[name] = C.number(data, pos, size)
        row["race_pace"] = S.PACE.get(C.text(data, 222, 1), np.nan)
        row["uma_pace"] = S.PACE.get(C.text(data, 223, 1), np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


ARCHIVE_SED_END = C.WINDOW[1] - dt.timedelta(days=C.LAG_DAYS)  # 2026-11-01: what the S table read (later files came after it)


def archived_sed(start=C.WINDOW[0], end=ARCHIVE_SED_END):
    """S sources from the stored originals (artifacts/jrdb/SED), as far as the S table read them."""
    parts = [sed_rows(path.read_bytes(), day) for day, path in C.raw_days("SED", start=start, end=end)]
    table = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    require(not table.duplicated(KEYS).any(), "SK_SED_KEYS_AMBIGUOUS")
    return table


def s_rows(cards, history):
    """S for the cards (race_id, horse_id, race_date) from past flat runs in `history` (7-day lag)."""
    require(set(cards.race_date) == {cards.race_date.iloc[0]}, "SK_ONE_DAY_ONLY")
    day = dt.date.fromisoformat(cards.race_date.iloc[0])
    last = (day - dt.timedelta(days=C.LAG_DAYS)).isoformat()
    own = history.loc[history.horse_id.isin(set(cards.horse_id)) & history.race_date.le(last)]
    require(not set(zip(own.race_id, own.horse_id)) & set(zip(cards.race_id, cards.horse_id)), "SK_CARD_IN_HISTORY")
    base = pd.concat([own[[*KEYS, "race_date"]], cards[[*KEYS, "race_date"]]], ignore_index=True)
    sed = own.drop(columns=["race_date"])
    out, _audit = S.build(base, sed)
    return out.iloc[len(own):].reset_index(drop=True)


def features(cards, kyi_raw, history, columns=None):
    """S+K for one day's cards, in the cards' order; columns as candidates' S then K (87) unless given."""
    day = dt.date.fromisoformat(cards.race_date.iloc[0])
    # The serving rows may carry other string dtypes than the stored history: compute on the history's dtypes.
    given = cards
    cards = cards[[*KEYS, "race_date"]].astype({n: history[n].dtype for n in (*KEYS, "race_date")})
    require(cards[KEYS].astype(str).equals(given[KEYS].astype(str)), "SK_CARD_KEYS_CAST")
    k = k_rows(kyi_raw, day)
    k = k.astype({n: history[n].dtype for n in KEYS})
    s = s_rows(cards, history)
    out = cards[KEYS].reset_index(drop=True).merge(s, on=KEYS, how="left", validate="one_to_one")
    out = out.merge(k, on=KEYS, how="left", validate="one_to_one")
    require(out[KEYS].equals(cards[KEYS].reset_index(drop=True)), "SK_ROWS_CHANGED")
    if columns is None:
        from . import candidates

        columns = [*candidates._columns("S"), *candidates._columns("K")]
    columns = list(columns)
    require(len(columns) == 87 and set(columns) <= set(out.columns), "SK_COLUMNS")
    return out[[*KEYS, *columns]]


def parity(days, history=None):
    """Check 1: on stored days, S+K made here equal the training tables (S.parquet, K.parquet) bit for bit."""
    from . import candidates

    history = archived_sed() if history is None else history
    base = C.load_base([*KEYS, "race_date"])
    s_table = pd.read_parquet(candidates.JRDB197["S"][0])
    k_table = pd.read_parquet(candidates.JRDB197["K"][0]).drop(columns=list(candidates.SAME_RACE_ODDS))
    want = s_table.merge(k_table, on=KEYS, validate="one_to_one")
    report = {}
    for day in days:
        stamp = day.isoformat()
        cards = base.loc[base.race_date.eq(stamp)].reset_index(drop=True)
        path = next((p for d, p in C.raw_days("KYI", start=day, end=day)), None)
        require(path is not None and not cards.empty, f"SK_PARITY_DAY {stamp}")
        made = features(cards, Path(path).read_bytes(), history)
        expected = cards[KEYS].merge(want, on=KEYS, how="left", validate="one_to_one")[made.columns]
        same = {c: bool(np.array_equal(made[c].to_numpy(), expected[c].to_numpy(), equal_nan=True))
                if c not in KEYS else bool(made[c].equals(expected[c])) for c in made.columns}
        report[stamp] = {"rows": len(cards), "columns_equal": int(sum(same.values())), "columns": len(same),
                         "different": [c for c, ok in same.items() if not ok]}
    return report
