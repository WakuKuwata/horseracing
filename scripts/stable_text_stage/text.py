"""過去走の JRDB 特記(SKB)を点数にする部品。研究のモジュールは読み込まない。

- 読む・数値にする:学習のときの `stable_base2007.skb_text` の写し(同じ値になることは release の check で確かめる)。
- recent:常駐の保存(jrdb-archive200)が取った週次の SKB を、朝の締切までに届いていた版だけ読む。通信はしない。
  成績(SED)はあるのに文章がない開催日は、その日の出走馬を「文章が欠けている馬」として返す。
"""

from __future__ import annotations

import datetime as dt
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key

from scripts.jrdb_archive200 import candidate_sources, morning_dataset
from scripts.jrdb_morning184.common import require

RECORD, SED_RECORD, LAG_DAYS, RUNS = 302, 374, 7, 3  # bytes per line without its end
TEXTS = {"paddock": 114, "leg": 154, "race": 234}
CODES = tuple(27 + 3 * i for i in range(14)) + tuple(274 + 3 * i for i in range(6))  # special 6, gear 8, legs 6
FIELDS = ["day", "race_id", "horse_id", *TEXTS, "codes"]
LABELS = ("win", "top3")
STALE_DAYS = 21  # racing is weekly: no results at all for longer than this means the collector has stopped


def clean(text):
    return unicodedata.normalize("NFKC", text).replace("〇", "○").replace(" ", "").strip()


def _records(raw, size, day, kind):
    records, rejected, _ = split_records(raw, size)
    require(not rejected, f"TEXT_STAGE_{kind}_FRAMING")
    for *_, data in records:
        race = race_id_from_key(data[:8].decode("ascii"), file_year=day.year)
        if race is None:
            continue
        require(data[18:26] == day.strftime("%Y%m%d").encode(), f"TEXT_STAGE_{kind}_DAY")
        yield race, horse_id_from_blood_no(data[10:18].decode("ascii"), race_year=day.year), data


def decode(raw, day):
    """One row per runner of one day's SKB file: the three comments and the codes."""
    out = []
    for race, horse, data in _records(raw, RECORD, day, "SKB"):
        if horse is None:
            continue
        row = {"day": pd.Timestamp(day), "race_id": race, "horse_id": horse}
        for name, at in TEXTS.items():
            row[name] = clean(data[at - 1:at + 39].decode("cp932", errors="ignore"))
        row["codes"] = " ".join(f"c{'sg'[i > 5] if i < 14 else 'l'}{c}" for i, at in enumerate(CODES)
                                if (c := data[at - 1:at + 2].decode("ascii", errors="ignore").strip()) and c != "000")
        out.append(row)
    require(out, "TEXT_STAGE_SKB_EMPTY")
    return out


def vectors(t):
    """Sparse text of every run: 2-3 letter pieces per comment, plus the codes. Hashing: nothing is learned here."""
    from scipy import sparse
    from sklearn.feature_extraction.text import HashingVectorizer

    parts = [HashingVectorizer(analyzer="char", ngram_range=(2, 3), n_features=2**16, binary=True, alternate_sign=False,
                               lowercase=False, norm="l2", dtype=np.float32).transform(t[c]) for c in TEXTS]
    parts.append(HashingVectorizer(analyzer=str.split, n_features=2**13, binary=True, alternate_sign=False, norm="l2",
                                   dtype=np.float32).transform(t.codes))
    return sparse.hstack(parts, format="csr")


def ridge(x, y, p, alpha):
    """One Newton step of a logistic regression from the known probabilities p: weights for the pieces of text."""
    from sklearn.linear_model import Ridge

    w = p * (1 - p)
    return Ridge(alpha=alpha, solver="sparse_cg", tol=1e-4, random_state=0).fit(x, (y - p) / w, sample_weight=w)


def predict(x, weights, intercept):
    return np.asarray(x @ weights, float) + intercept


def past(horses, day, runs, lag=LAG_DAYS):
    """{horse: positions in `runs` of its last three runs at least `lag` days before `day`, newest first}."""
    known = runs.loc[runs.horse_id.isin(horses) & (runs.day <= pd.Timestamp(day) - pd.Timedelta(days=lag))]
    known = known.sort_values(["horse_id", "day", "race_id"], kind="stable")
    out = {str(h): list(g.index[::-1][:RUNS]) for h, g in known.groupby("horse_id", sort=False)}
    return {h: out.get(h, []) for h in horses}


# ---------------------------------------------------------------- the weekly files
def _saved(root, after, until, cutoff):
    """{kind: {day: the newest version that had arrived by `cutoff`}} for the days in (after, until]."""
    def include(record):
        day = record.get("day")
        return (record["kind"] in {"SED", "SKB"} and record["variant"] == "daily" and day is not None
                and after.isoformat() < day <= until.isoformat())

    versions = defaultdict(list)
    for _, members in candidate_sources.archive_members(root, {"SED", "SKB"}, lambda _: False, include=include):
        for m in members:
            versions[m.kind, m.day].append(m)
    out = {"SED": {}, "SKB": {}}
    for (kind, day), group in versions.items():
        newest = morning_dataset.latest_before(group, cutoff)
        if newest is not None:
            out[kind][day] = newest
    return out


def recent(root, after, until, cutoff):
    """Runs of the days in (after, until], the runners of the days whose comments are missing, and the files read."""
    saved = _saved(root, after, until, cutoff)
    rows, missing, files = [], {}, []
    for day in sorted({*saved["SED"], *saved["SKB"]}):
        try:
            found = decode(saved["SKB"][day].raw, day) if day in saved["SKB"] else None
            reason = None if found else "NOT_DELIVERED"
        except (ValueError, RuntimeError, UnicodeError):
            found, reason = None, "UNREADABLE"
        if found:
            rows += found
            files.append({"day": day.isoformat(), "member_sha256": saved["SKB"][day].raw_sha256,
                          "available_at": saved["SKB"][day].available_at})
            continue
        require(day in saved["SED"], "TEXT_STAGE_RUNNERS_UNKNOWN")
        missing[day] = {"reason": reason, "horses": sorted({
            h for _, h, _ in _records(saved["SED"][day].raw, SED_RECORD, day, "SED") if h is not None})}
    days = [*saved["SED"], *saved["SKB"], after]
    require(until - max(days) <= dt.timedelta(days=STALE_DAYS), "TEXT_STAGE_COLLECTOR_STOPPED")
    table = pd.DataFrame(rows, columns=FIELDS)
    require(not table.duplicated(["race_id", "horse_id"]).any(), "TEXT_STAGE_KEYS")
    return table, missing, files
