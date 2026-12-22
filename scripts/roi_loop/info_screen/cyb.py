"""調教分析 CYB を補正に足す選別(info-screen-cyb-v1・2026-12-19)。手順は info-screen-v1 と同じで、足す組だけが違う。

  live/.venv/bin/python scripts/roi_loop/info_screen/cyb.py raw          # 保存済みの年度パック 2004〜2018 を読む(通信なし)
  live/.venv/bin/python scripts/roi_loop/info_screen/cyb.py features     # 1 頭 1 行の列(研究パネルの馬だけ)
  training/.venv/bin/python scripts/roi_loop/info_screen/cyb.py fit ARM SEED [w]   # ARM = Y | YX
  training/.venv/bin/python scripts/roi_loop/info_screen/cyb.py score

列(JRDB の公開仕様 cyb_doc.txt・研究 179 のレイアウトと同じ位置。コメントは使わない):
  Y  = 事実の項目: 調教タイプ・コース種別・コースごとの本数 7・距離・重点・1 週前のコース
  YI = 指数: 追切指数・仕上指数・1 週前の追切指数・仕上指数の変化(調教量評価は全行空なので除く)
組: Y・YX(= Y + YI)。年度パックの時刻は 2012〜2018 年が 2019 年ごろの作り直しで、公開時刻を確かめられない。
- 公開は原本の残る 2009〜2010 年で前日 16 時半ごろ(前日 23:30 の判断に間に合う)。時刻による除外はしない。
- 作り直しで指数が当時と違う値になっている恐れがある(220 の CHA 指数と同じ)。YX は選別だけで、進む条件を満たしても採点に回さない。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "artifacts/roi_loop/info_screen/cyb_src"
YEARS = range(2004, 2019)
CODES = ("training_type", "course_type", "distance_type", "focus_type", "finish_change_code", "week_before_course")
COUNTS = tuple("course_" + n for n in ("slope", "wood", "dirt", "turf", "pool", "jump", "poly"))
INDEX = ("workout_index", "finish_index", "week_before_index")
FIELDS = {"key": (1, 8), "horse_number": (9, 2), "training_type": (11, 2), "course_type": (13, 1),
          **{c: (14 + i * 2, 2) for i, c in enumerate(COUNTS)},
          "distance_type": (28, 1), "focus_type": (29, 1), "workout_index": (30, 3), "finish_index": (33, 3),
          "quantity_grade": (36, 1), "finish_change_code": (37, 1), "week_before_index": (87, 3), "week_before_course": (90, 2)}


def raw() -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.jrdb_untested220 import raw as R
    R.LAYOUTS["CYB"] = (94, FIELDS)
    frame, packs = R.read_kind("CYB", YEARS)
    (SRC / "raw").mkdir(parents=True, exist_ok=True)
    frame.to_parquet(SRC / "raw/CYB.parquet", index=False)
    print({"rows": len(frame), "packs": [(p["year"], p.get("members"), p.get("missing")) for p in packs]})


def features() -> None:
    import numpy as np
    import pandas as pd
    from horseracing_scrape.jrdb.ids import race_id_from_key
    f = pd.read_parquet(SRC / "raw/CYB.parquet")
    f["race_id"] = [race_id_from_key(k, file_year=d.year) for k, d in zip(f.key, f.file_day, strict=True)]
    f["horse_number"] = f.horse_number.astype(int)
    p = pd.read_parquet(ROOT / "artifacts/roi_loop/winplace/panel.parquet", columns=["race_id", "horse_id", "horse_number", "race_date"])
    p = p[p.race_date.dt.year.between(YEARS[0], YEARS[-1])]
    day = p.drop_duplicates("race_id").set_index("race_id").race_date.dt.date
    f["race_day"] = f.race_id.map(day)
    f = f[f.race_day.notna() & (f.file_day <= f.race_day)]
    f = f.sort_values(["file_day", "member"]).drop_duplicates(["race_id", "horse_number"], keep="last")
    m = p[["race_id", "horse_id", "horse_number"]].merge(f, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    out = m[["race_id", "horse_id"]].copy()

    def num(s: pd.Series, zero: bool) -> pd.Series:
        t = s.str.strip()
        v = pd.to_numeric(t.where(t.ne("")), errors="coerce")
        return v.fillna(0.0).where(s.notna()) if zero else v

    yi = out.copy()
    for c in CODES:
        if c != "finish_change_code":
            out["cyb_" + c] = num(m[c], zero=False)
    for c in COUNTS:
        out["cyb_" + c] = num(m[c], zero=True)
    for c in INDEX + ("finish_change_code",):
        yi["cyb_" + c] = num(m[c], zero=False)
    (SRC / "features").mkdir(parents=True, exist_ok=True)
    out.to_parquet(SRC / "features/Y.parquet", index=False)
    yi.to_parquet(SRC / "features/YI.parquet", index=False)
    cov = out.drop(columns=["race_id", "horse_id"]).notna().any(axis=1).groupby(m.race_id.str[:4].to_numpy()).mean()
    print({"rows": len(out), "coverage": {k: round(float(v), 3) for k, v in cov.items()},
           "index_nonnull": float(np.isfinite(yi.cyb_workout_index).mean())})


def configure():
    sys.path.insert(0, str(HERE))
    import screen as S
    S.SRC, S.OUT = SRC, ROOT / "artifacts/roi_loop/info_screen/cyb"
    S.DOC = ROOT / "docs/roi-loop-20261211/info-screen-cyb.json"
    S.GROUPS, S.ARMS = {"Y": "CYB", "YI": "CYB"}, {"Y": ["Y"], "YX": ["Y", "YI"]}
    S.late_days = lambda kind: set()  # 時刻は作り直しで確かめられない(上の注記)
    return S


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "raw":
        raw()
    elif a[0] == "features":
        features()
    else:
        S = configure()
        if a[0] == "fit":
            S.fit(a[1], int(a[2]), a[3:] == ["w"])
        elif a[0] == "score":
            S.score()
