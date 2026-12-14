"""TYB の直前情報を 2010〜2026 年で 1 つの表にする(2026-12-14・群ごとの寄与の測定用・勝敗は読まない)。

  live/.venv/bin/python scripts/roi_loop/tyb_marks_long.py
    → artifacts/roi_loop/panel/tyb_marks_long.parquet と同名 .json(年別の入力率)

- 2010〜2022 年: JRDB TYB 年度パック(jrdb_archive200 の archive 原本)。
- 2023 年〜: 日次ファイル(artifacts/jrdb/TYB/<日付>/、その日の最終版)。
どちらも candidate_layout.decode_member で同じように読む。1 レースに複数の時点があるときは、発走前で最も遅いものを使う。
TYB の取消フラグがある行は落とす(列は欠測のまま)。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scrape" / "src"))
from scripts.jrdb_archive200 import candidate_layout, candidate_sources  # noqa: E402
from scripts.jrdb_archive200.stable_slot_roi import ROOT as AROOT  # noqa: E402

OUT = ROOT / "artifacts/roi_loop/panel/tyb_marks_long.parquet"
DAILY = ROOT / "artifacts/jrdb/TYB"
KEYS = ["race_id", "number", "horse", "line", *(f.name for f in candidate_layout.FIELDS["TYB"])]
COLS = ["paddock_index", "sogo_index", "odds_index", "weight", "weight_diff", "odds_mark", "paddock_mark", "sogo_mark",
        "batai_code", "kehai_code", "gear_change", "leg_condition"]


def _minutes(t) -> int | None:
    if t is None or t == "":
        return None
    if isinstance(t, str):
        t = dt.time.fromisoformat(t)
    return t.hour * 60 + t.minute


def _rows(day: dt.date, raw: bytes, source: str) -> list[dict]:
    items, rejected, _, _ = candidate_layout.decode_member("TYB", day, raw)
    if rejected:
        return []
    out = []
    for item in items:
        r = dict(zip(KEYS, item, strict=True))
        if r["cancelled"] not in (False, 0, None):
            continue
        out.append({"day": day.isoformat(), "race_id": r["race_id"], "horse_number": int(r["number"]),
                    "taken_min": _minutes(r["odds_taken_at"]), "post_min": _minutes(r["post_time"]), "source": source,
                    **{c: r[c] for c in COLS}})
    return out


def main() -> None:
    rows: list[dict] = []
    seen = set()
    for _receipt, members in candidate_sources.archive_members(
            AROOT, {"TYB"}, lambda _: False,
            include=lambda r: r["kind"] == "TYB" and r["variant"] == "archive" and 2010 <= r["year"] <= 2022):
        for m in members:
            if (m.day, m.raw_sha256) in seen:
                continue
            seen.add((m.day, m.raw_sha256))
            rows += _rows(m.day, m.raw, "pack")
    for d in sorted(DAILY.iterdir()):
        try:
            day = dt.datetime.strptime(d.name, "%Y%m%d").date()
        except ValueError:
            continue
        files = sorted((f for f in d.glob("TYB*.txt") if "_t" not in f.name), key=lambda f: f.stat().st_mtime)
        if files:
            rows += _rows(day, files[-1].read_bytes(), "daily")
    t = pd.DataFrame(rows)
    # 同じ馬に複数の時点: 発走前(taken < post)で最も遅いものを残す
    t["pre"] = t.taken_min.notna() & t.post_min.notna() & (t.taken_min < t.post_min)
    t = t.sort_values(["race_id", "horse_number", "pre", "taken_min"]).drop_duplicates(["race_id", "horse_number"],
                                                                                       keep="last")
    t["lead_min"] = t.post_min - t.taken_min
    t.drop(columns=["pre"]).to_parquet(OUT, index=False)
    t["year"] = t.day.str[:4]
    cov = {y: {"rows": int(len(g)), "lead_median": float(g.lead_min.median()) if g.lead_min.notna().any() else None,
               **{c: round(float(g[c].notna().mean() if c not in ("paddock_mark", "sogo_mark", "batai_code", "kehai_code",
                                                                    "odds_mark")
                              else (g[c].notna() & (g[c] != 0)).mean()), 3) for c in COLS}}
           for y, g in t.groupby("year")}
    rep = {"sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "by_year": cov}
    OUT.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
