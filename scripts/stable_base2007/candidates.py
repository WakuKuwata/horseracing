"""二段の判定の候補(土台への上乗せ)の一覧。

1 つの候補 = 土台(small-leaves-v1・本番の学習の関数)に、変更を 1 つだけ加えたもの。
- columns:土台の列に足す数値の列(順に末尾へ足す)。
- make(rows):足す列を作る。行の並び・キーは変えない。各行の値は、その行のレースの日に分かっていたことだけで作る。
- first_year:その列が作れる最初の年(評価窓の 2013 年より後なら、第 1 段に出せない)。
- drops:土台から外す列(対照の確認用。ふつうの候補は空)。

開発の段(既読の 2019〜2026 年)では、ここに何度足して試してもよい。第 1 段に出す束は、手順の固定と一緒に固定する。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.jrdb_morning184.common import file_sha

ROOT = Path(__file__).resolve().parents[2]
JOIN = ["race_id", "horse_id"]
# 197 の S(過去走の JRDB 評価値・SED を 7 日遅れで)と K(当日朝の KYI の指数)。2007-01〜2026-11 の保存済みの表。
JRDB197 = {
    "S": (ROOT / "artifacts/jrdb-loop-probe197/features/S.parquet",
          "0de1c6c2ed6d3cd19298731934d08f86329aca00e74ae9c62ed30d17bb36775d"),
    "K": (ROOT / "artifacts/jrdb-loop-probe197/features/K.parquet",
          "de5c86fc58d6f361f5a6cde6a92273053af97bbaffa7c6e1d86cace52ebb2a2d"),
}
# 同じレースの JRA オッズを使う列は、安定予測には入れない(本番の契約)。
SAME_RACE_ODDS = ("jrdb197_k_log_odds_over_kijun",)


@dataclass(frozen=True)
class Candidate:
    name: str
    columns: tuple[str, ...]
    make: Callable[[pd.DataFrame], pd.DataFrame]
    first_year: int
    note: str
    drops: tuple[str, ...] = ()


def _noise(rows):
    """Negative control: a column of pure noise fixed per runner (must not come out IMPROVES)."""
    key = pd.util.hash_pandas_object(rows[["race_id", "horse_number"]], index=False).to_numpy()
    return rows.assign(noise_control=(key % np.uint64(1_000_003)).astype(float) / 1_000_003)


@cache
def _jrdb197(group):
    path, sha = JRDB197[group]
    if file_sha(path) != sha:
        raise ValueError(f"CANDIDATE_SOURCE_CHANGED: {path.name}")
    table = pd.read_parquet(path)
    if table.duplicated(JOIN).any():
        raise ValueError(f"CANDIDATE_SOURCE_KEYS: {group}")
    return table.drop(columns=[c for c in SAME_RACE_ODDS if c in table])


def _columns(group):
    return tuple(c for c in pq.read_schema(JRDB197[group][0]).names
                 if c.startswith("jrdb197_") and c not in SAME_RACE_ODDS)


def _join(*groups):
    def make(rows):
        out = rows
        for group in groups:
            table = _jrdb197(group).astype({k: rows[k].dtype for k in JOIN})
            out = out.merge(table, on=JOIN, how="left", validate="one_to_one")
        if not out[["race_date", *JOIN, "horse_number"]].equals(rows[["race_date", *JOIN, "horse_number"]]):
            raise ValueError("CANDIDATE_JOIN_CHANGED_ROWS")
        return out
    return make


UKC_AGE = ("ukc_actual_age_days", "ukc_same_age_peer_advantage_days")
MATERIALS = ROOT / "artifacts/stable-base2007/develop/materials"


def _ukc_age(rows):
    receipt = __import__("json").loads((MATERIALS / "ukc_age.json").read_text())
    path = MATERIALS / "ukc_age.parquet"
    if file_sha(path) != receipt["sha256"]:
        raise ValueError("CANDIDATE_SOURCE_CHANGED: ukc_age")
    table = pd.read_parquet(path).astype({k: rows[k].dtype for k in JOIN})
    out = rows.merge(table, on=JOIN, how="left", validate="one_to_one")
    if not out[JOIN].equals(rows[JOIN]):
        raise ValueError("CANDIDATE_JOIN_CHANGED_ROWS")
    return out


def _dirt_peer(rows):
    from scripts.jrdb_archive200 import stable_goal_dirt_new_peer_composition as peer

    made = peer.project(rows)
    if not made[peer.KEYS].equals(rows[peer.KEYS]):
        raise ValueError("CANDIDATE_JOIN_CHANGED_ROWS")
    return rows.assign(**{c: made[c].to_numpy(float) for c in DIRT_PEER})


DIRT_PEER = (
    "dirt_age_vs_other_runners", "dirt_rival_young_share", "dirt_rival_younger_share", "dirt_rival_female_share",
    "dirt_rival_gelding_share", "dirt_female_against_other_sex_share", "dirt_male_against_female_share",
)


@cache
def _material_table(material):
    receipt = __import__("json").loads((MATERIALS / f"{material}.json").read_text())
    path = MATERIALS / f"{material}.parquet"
    if file_sha(path) != receipt["sha256"]:
        raise ValueError(f"CANDIDATE_SOURCE_CHANGED: {material}")
    return pd.read_parquet(path), tuple(receipt["columns"])


def _material(material, columns):
    def make(rows):
        table, _ = _material_table(material)
        table = table[["race_id", "horse_id", *columns]].astype({k: rows[k].dtype for k in JOIN})
        out = rows.merge(table, on=JOIN, how="left", validate="one_to_one")
        if not out[JOIN].equals(rows[JOIN]):
            raise ValueError("CANDIDATE_JOIN_CHANGED_ROWS")
        return out
    return make


def _material_columns(material, prefix=""):
    path = MATERIALS / f"{material}.json"
    if not path.exists():
        return ()
    return tuple(c for c in __import__("json").loads(path.read_text())["columns"] if c.startswith(prefix))


def _jrdb179_group(group):
    from .materials import JRDB179

    names = {f"jrdb179_{c}" for c in JRDB179[group]}
    return tuple(c for c in _material_columns("jrdb179") if c in names)


def _sk_plus(material, columns):
    return lambda rows: _material(material, columns)(_join("S", "K")(rows))


_SK = _columns("S") + _columns("K")
_M1, _T1, _T2 = _jrdb179_group("M1"), _jrdb179_group("T1"), _jrdb179_group("T2")
_KYI_REST = _material_columns("kyi_rest")


CANDIDATES = {
    c.name: c
    for c in (
        Candidate("noise_control", ("noise_control",), _noise, 2007,
                  "Negative control for the harness: a random column per runner."),
        Candidate("drop_idm_group_control", (), lambda rows: rows, 2007,
                  "Positive control for the harness: the base without JRDB IDM and its three relative columns "
                  "(must come out HARM). IDM alone is used in at most one split, so dropping it changes nothing.",
                  drops=("idm", "idm_vs_field", "relative_idm_rank", "relative_idm_gap")),
        Candidate("jrdb_s", _columns("S"), _join("S"), 2007,
                  "197 S: 30 JRDB evaluations of past runs (formal SED, 7-day lag)."),
        Candidate("jrdb_k", _columns("K"), _join("K"), 2007,
                  "197 K: 57 morning KYI indices (log_odds_over_kijun removed: it uses the race's own odds). "
                  "Caveat: archived KYI cannot be proven to be the morning version before 2025 (same for the base's IDM)."),
        Candidate("jrdb_sk", _columns("S") + _columns("K"), _join("S", "K"), 2007,
                  "197 S+K: the union of the two (87 columns)."),
        Candidate("ukc_age", UKC_AGE, _ukc_age, 2007,
                  "v21 idea: age in days from the dated UKC birth date, and the gap to same-age rivals."),
        Candidate("dirt_peer", DIRT_PEER, _dirt_peer, 2007,
                  "v24 idea (rounds 005/011): age and sex make-up of the other runners, dirt races only (NaN on turf)."),
        Candidate("jrdb_sk_dirt_peer", _columns("S") + _columns("K") + DIRT_PEER,
                  lambda rows: _dirt_peer(_join("S", "K")(rows)), 2007, "S+K and the dirt peer make-up together."),
        # 12-18 S+K の次(docs/plan/stable-accuracy-candidates-20261218.md)。比べる相手は jrdb_sk(develop_over)。
        Candidate("sk_m1", _SK + _M1, _sk_plus("jrdb179", _M1), 2009,
                  "S+K plus 179 M1 (KYI entry/rest: starts since entry, stable days, rest reason). Filled from 2009."),
        Candidate("sk_t1", _SK + _T1, _sk_plus("jrdb179", _T1), 2009,
                  "S+K plus 179 T1 (CHA final workout conditions, no clocks). CHA from 2008-09."),
        Candidate("sk_t2", _SK + _T2, _sk_plus("jrdb179", _T2), 2007,
                  "S+K plus 179 T2 (CYB interim workouts: indices, course flags, type codes)."),
        Candidate("sk_kyi_rest", _SK + _KYI_REST, _sk_plus("kyi_rest", _KYI_REST), 2007,
                  "S+K plus the KYI fields not in K/M1/E1: hoof, body parts, gait, transport, prize and its in-race "
                  "rank, class, demotion, gekiso type, rest-farm and stable ranks."),
        Candidate("jrdb_k_without_ninki", tuple(c for c in _columns("K") if c != "jrdb197_k_ninki_index"), _join("K"),
                  2007, "Diagnostic: K without the JRDB popularity index (39% of the gain in one 2024 fit)."),
    )
}
