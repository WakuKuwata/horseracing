"""候補の材料の表を 2007 年から 1 度だけ作る(開発の段の行と同じ並び・キー)。

- ukc_age:UKC の生年月日(その日の取得版で、日付が未来・食い違いのものは除く)からの日齢と、同じ年齢の相手との差。
  作り方は採用済みの v21(stable_goal_turf_ukc_birth_age._attach_archival)をそのまま呼ぶ。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.jrdb_morning184.common import file_sha

from .build import require

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/stable-base2007/develop/materials"


def ukc_age(rows_dir, output=OUT):
    from scripts.jrdb_archive200 import stable_goal_turf_ukc_birth_age as ukc

    rows = pd.read_parquet(Path(rows_dir) / "rows.parquet", columns=["race_date", "race_id", "horse_id", "age"])
    parts, totals, missing = [], {}, []
    for year, part in rows.groupby(rows.race_date.str[:4], sort=True):
        out, receipts, total = ukc._attach_archival(part.reset_index(drop=True), {})
        parts.append(out[["race_id", "horse_id", *ukc.AGE]])
        totals[year] = {**dict(total), "rows": len(part), "filled": float(out[ukc.AGE[0]].notna().mean())}
        missing += [day for day, receipt in receipts.items() if receipt is None]
        print(year, totals[year], flush=True)
    table = pd.concat(parts, ignore_index=True)
    require(len(table) == len(rows) and not table.duplicated(["race_id", "horse_id"]).any(), "MATERIAL_UKC_ROWS")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "ukc_age.parquet"
    table.to_parquet(path, index=False)
    receipt = {"material": "ukc_age", "columns": list(ukc.AGE), "rows": len(table), "sha256": file_sha(path),
               "rows_receipt": json.loads((Path(rows_dir) / "receipt.json").read_text())["receipt_sha"],
               "missing_ukc_days": missing, "by_year": totals}
    (output / "ukc_age.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    return receipt


FEATURES181 = ROOT / "artifacts/jrdb-feature-probe181/dataset/featuresT.parquet"
# 181 の表(CLR で採用した T1 本追切・T2 中間調教・M1 入厩、historical_revised の版)から、数値にできる列だけ。
# 全期間で空の列(本追切のコース・強さ・併せの格・調教タイプ)は入れない。
JRDB179 = {
    "T1": ("workout_days", "reps", "furlongs", "paired_age", "weekday", "work_kind", "rider", "paired_result",
           "paired_kind"),
    "T2": ("workout_index", "finish_index", "week_before_index", "workout_minus_week_before", "course_slope",
           "course_wood", "course_dirt", "course_turf", "course_pool", "course_jump", "course_poly", "course_type",
           "distance_type", "focus_type", "quantity_grade", "finish_change_code"),
    "M1": ("starts_since_entry", "stable_days", "provided_stable_days", "second_in_stable", "stable_days_x_rest56",
           "rest_reason"),
}
_WEEKDAY = {"月": 0, "火": 1, "水": 2, "木": 3, "金": 4, "土": 5, "日": 6}
_GRADE = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}


def _code(values):
    """A JRDB code as a number: digits as they are, A-E and weekdays in order, anything else unknown."""
    def one(v):
        if v is None or (isinstance(v, float) and v != v):
            return float("nan")
        v = str(v).strip()
        if v.isdigit():
            return float(v)
        return float(_WEEKDAY.get(v, _GRADE.get(v, float("nan"))))
    return pd.Series([one(v) for v in values], index=values.index, dtype=float)


def jrdb179(rows_dir, output=OUT):
    rows = pd.read_parquet(Path(rows_dir) / "rows.parquet", columns=["race_date", "race_id", "horse_id"])
    names = [f"jrdb179_{c}" for group in JRDB179.values() for c in group]
    source = pd.read_parquet(FEATURES181, columns=["race_id", "horse_id", *names])
    require(not source.duplicated(["race_id", "horse_id"]).any(), "MATERIAL_179_KEYS")
    for c in names:
        if source[c].dtype.kind != "f":
            source[c] = _code(source[c])
    source = source.astype({"race_id": str, "horse_id": str})
    keys = rows[["race_id", "horse_id"]].astype(str)
    table = keys.merge(source, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    require(table[["race_id", "horse_id"]].equals(keys), "MATERIAL_179_ROWS")
    return _write(rows_dir, output, "jrdb179", table, names, {"source": str(FEATURES181.relative_to(ROOT)),
                                                             "source_sha256": file_sha(FEATURES181)})


# KYI の項目で、197 の K にも 179 の M1/E1 にも入っていないもの(位置は公開仕様 第11版a・1 始まり)。
KYI_REST = {
    "hoof_code": (164, 2), "class_code": (167, 2), "earned_prize_man": (347, 6), "shutoku_prize_man": (353, 5),
    "joken_class": (358, 1), "distance_aptitude_2": (396, 1), "uma_kigo_code": (447, 2), "reference_prev": (528, 2),
    "manken_mark": (538, 1), "demotion_flag": (539, 1), "kyusha_rank": (624, 1),
}
KYI_REST_CODES = {"transport_kubun": (469, 1), "gekiso_type": (540, 2), "hoboku_rank": (623, 1)}
KYI_BODY = tuple(f"taikei_{i:02d}" for i in range(1, 25)) + tuple(f"soho_{i}" for i in range(1, 9))


def _kyi_rest_raw():
    from scripts.jrdb_loop_probe197 import common as C

    out = []
    for day, path in C.raw_days("KYI"):
        for data in C.records("KYI", path):
            rid, hid = C.race_and_horse(data, day)
            if rid is None:
                continue
            row = {"race_id": rid, "horse_id": hid}
            for name, (pos, size) in KYI_REST.items():
                row[name] = C.number(data, pos, size)
            for name, (pos, size) in KYI_REST_CODES.items():
                row[name] = C.text(data, pos, size) or None
            for i in range(24):
                row[f"taikei_{i + 1:02d}"] = C.number(data, 478 + i, 1)
            for i in range(8):
                row[f"soho_{i + 1}"] = C.number(data, 470 + i, 1)
            out.append(row)
    kyi = pd.DataFrame(out)
    require(not kyi.duplicated(["race_id", "horse_id"]).any(), "MATERIAL_KYI_KEYS")
    return kyi


def kyi_rest(rows_dir, output=OUT):
    rows = pd.read_parquet(Path(rows_dir) / "rows.parquet", columns=["race_date", "race_id", "horse_id"])
    kyi = _kyi_rest_raw()
    kyi["transport_kubun"] = _code(kyi.transport_kubun)
    kyi["hoboku_rank"] = _code(kyi.hoboku_rank)
    # 激走タイプは 2 文字の記号:辞書順の番号にする(順序に意味はない・開発の段の粗い扱い)。
    vocab = {v: float(i) for i, v in enumerate(sorted(kyi.gekiso_type.dropna().unique()))}
    kyi["gekiso_type"] = kyi.gekiso_type.map(vocab).astype(float)
    # 同じレースの KYI の名簿(取消を知らない)の中での賞金の位置。
    group = kyi.groupby("race_id", sort=False)
    for name, short in (("shutoku_prize_man", "shutoku"), ("earned_prize_man", "earned")):
        known = group[name].transform("count")
        kyi[f"{short}_rank_frac"] = (group[name].rank(method="average", ascending=False) / known).where(known.ge(2))
        kyi[f"{short}_minus_top"] = (kyi[name] - group[name].transform("max")).where(known.ge(2))
    names = [*KYI_REST, *KYI_REST_CODES, *KYI_BODY, "shutoku_rank_frac", "shutoku_minus_top", "earned_rank_frac",
             "earned_minus_top"]
    kyi = kyi.rename(columns={n: f"kyi_{n}" for n in names}).astype({"race_id": str, "horse_id": str})
    names = [f"kyi_{n}" for n in names]
    keys = rows[["race_id", "horse_id"]].astype(str)
    table = keys.merge(kyi[["race_id", "horse_id", *names]], on=["race_id", "horse_id"], how="left",
                       validate="one_to_one")
    require(table[["race_id", "horse_id"]].equals(keys), "MATERIAL_KYI_ROWS")
    empty = [n for n in names if table[n].notna().mean() < 0.01]
    names = [n for n in names if n not in empty]
    return _write(rows_dir, output, "kyi_rest", table[["race_id", "horse_id", *names]], names,
                  {"gekiso_vocab": vocab, "dropped_empty": empty})


def _write(rows_dir, output, material, table, names, extra):
    rows = pd.read_parquet(Path(rows_dir) / "rows.parquet", columns=["race_date"])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{material}.parquet"
    table.to_parquet(path, index=False)
    by_year = {y: {n: round(float(v), 3) for n, v in part.notna().mean().items()}
               for y, part in table[names].groupby(rows.race_date.str[:4].to_numpy(), sort=True)}
    receipt = {"material": material, "columns": names, "rows": len(table), "sha256": file_sha(path),
               "rows_receipt": json.loads((Path(rows_dir) / "receipt.json").read_text())["receipt_sha"],
               **extra, "filled_by_year": by_year}
    (output / f"{material}.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("material", choices=["ukc_age", "jrdb179", "kyi_rest"])
    parser.add_argument("--rows", required=True)
    args = parser.parse_args()
    if args.material == "ukc_age":
        receipt = ukc_age(args.rows)
        print(json.dumps({k: receipt[k] for k in ("rows", "sha256")} | {"missing_days": len(receipt["missing_ukc_days"])}))
        return
    receipt = {"jrdb179": jrdb179, "kyi_rest": kyi_rest}[args.material](args.rows)
    print(json.dumps({k: receipt[k] for k in ("rows", "sha256")} | {"columns": len(receipt["columns"])}))


if __name__ == "__main__":
    main()
