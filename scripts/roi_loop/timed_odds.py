"""時点別オッズを検証用の表に足す(研究用・DB は読むだけ)。

出力 artifacts/roi_loop/panel/timed_odds.parquet
  race_id, horse_id, odds_t10, place_t10   JRDB SED の 10 時単勝/複勝オッズ(位置 297/303・6 桁 ZZZ9.9)
  post_time_jst, x_t10_min                  発走時刻(JST)と 10:00 からの分(10 時前発走は負)
TYB(直前オッズ・取得時刻つき)は未取得。取得したらここに odds_tyb / x_tyb_min を足す。

実行は live/.venv(horseracing_scrape が入っている venv)で:
  live/.venv/bin/python scripts/roi_loop/timed_odds.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.jrdb_loop_probe197 import common as J  # noqa: E402

OUT = ROOT / "artifacts/roi_loop/panel"
DSN = "postgresql://aiuma:aiuma@localhost:15432/horseracing_jrdb"


def sed_days(start: dt.date, end: dt.date):
    """日ごとの SED。速報版と正式版の 2 本がある日は新しい方(正式版)を読む。"""
    for directory in sorted((J.RAW / "SED").iterdir()):
        try:
            day = dt.datetime.strptime(directory.name, "%Y%m%d").date()
        except ValueError:
            continue
        if start <= day <= end:
            files = sorted(directory.glob("SED*.txt"), key=lambda f: f.stat().st_mtime)
            J.require(files, f"SED_DAY_MISSING:{directory.name}")
            yield day, files[-1]


def read_tyb() -> pd.DataFrame:
    """TYB(直前情報)の単勝/複勝オッズと取得時刻(位置 73/79/85)。`_t` 付きの別名ファイルは読まない。
    同じ日に版が複数あれば新しい方。レコードは 126 バイト+CRLF。"""
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key

    rows = []
    root = J.RAW / "TYB"
    if not root.exists():
        return pd.DataFrame(columns=["race_id", "horse_number", "odds_tyb", "place_tyb", "tyb_taken_min"])
    for directory in sorted(root.iterdir()):
        try:
            day = dt.datetime.strptime(directory.name, "%Y%m%d").date()
        except ValueError:
            continue
        files = sorted((f for f in directory.glob("TYB*.txt") if "_t" not in f.name), key=lambda f: f.stat().st_mtime)
        if not files:
            continue
        recs, rejected, _ = split_records(files[-1].read_bytes(), 126)
        J.require(not rejected, f"TYB_FRAMING_REJECTED:{files[-1].name}")
        for _l, _r, d in recs:
            rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
            if rid is None:
                continue
            hhmm = J.number(d, 85, 4)
            taken = (hhmm // 100) * 60 + hhmm % 100 if hhmm == hhmm else np.nan
            rows.append((rid, int(J.number(d, 9, 2)), J.number(d, 73, 6), J.number(d, 79, 6), taken))
    t = pd.DataFrame(rows, columns=["race_id", "horse_number", "odds_tyb", "place_tyb", "tyb_taken_min"])
    J.require(not t.duplicated(["race_id", "horse_number"]).any(), "TYB_KEYS_AMBIGUOUS")
    for c in ("odds_tyb", "place_tyb"):
        t.loc[~(t[c] > 0), c] = np.nan
    return t


def main() -> None:
    rows = []
    for day, path in sed_days(dt.date(2010, 1, 1), dt.date(2026, 11, 8)):
        for d in J.records("SED", path):
            rid, hid = J.race_and_horse(d, day)
            if rid is None:
                continue
            rows.append((rid, hid, int(J.number(d, 9, 2)), J.number(d, 297, 6), J.number(d, 303, 6), J.number(d, 291, 6)))
    t = pd.DataFrame(rows, columns=["race_id", "horse_id", "horse_number", "odds_t10", "place_t10", "place_final_low"])
    J.require(not t.duplicated(["race_id", "horse_id"]).any(), "SED_KEYS_AMBIGUOUS")
    for c in ("odds_t10", "place_t10", "place_final_low"):  # place_final_low = 確定複勝オッズ下限(SED 291)
        t.loc[~(t[c] > 0), c] = np.nan  # 0 は未発売・取消
    with psycopg.connect(DSN) as con, con.cursor() as cur:
        cur.execute("select race_id, post_time from races where race_date between '2010-01-01' and '2026-11-08'")
        post = pd.DataFrame(cur.fetchall(), columns=["race_id", "post_time"])
    post["post_time_jst"] = pd.to_datetime(post.post_time, utc=True).dt.tz_convert("Asia/Tokyo")
    mins = post.post_time_jst.dt.hour * 60 + post.post_time_jst.dt.minute
    post["x_t10_min"] = (mins - 600).astype("float")
    post["post_min"] = mins.astype("float")
    t = t.merge(post[["race_id", "post_time_jst", "x_t10_min", "post_min"]], on="race_id", how="left")
    tyb = read_tyb()
    t = t.merge(tyb, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    t["x_tyb_min"] = t.post_min - t.tyb_taken_min  # 直前オッズの取得から発走予定までの分
    t["post_time_jst"] = t.post_time_jst.astype(str)
    t.to_parquet(OUT / "timed_odds.parquet", index=False)
    audit = {
        "rows": len(t),
        "odds_t10_coverage": float(t.odds_t10.notna().mean()),
        "post_time_coverage": float(t.x_t10_min.notna().mean()),
        "x_t10_quantiles": t.drop_duplicates("race_id").x_t10_min.quantile([0, .1, .25, .5, .75, .9, 1]).to_dict(),
        "races_before_10": int((t.drop_duplicates("race_id").x_t10_min < 0).sum()),
        "tyb_rows": len(tyb),
        "place_final_low_coverage": float(t.place_final_low.notna().mean()),
        "odds_tyb_coverage_2023_11_09_on": float(t[t.race_id.isin(post[post.post_time_jst >= "2023-11-09"].race_id)].odds_tyb.notna().mean()),
        "x_tyb_quantiles": t.dropna(subset=["x_tyb_min"]).drop_duplicates("race_id").x_tyb_min.quantile([0, .01, .1, .5, .9, .99, 1]).to_dict(),
    }
    (OUT / "timed_odds.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(audit, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
