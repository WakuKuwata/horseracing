"""220: candidate feature groups from CHA / KAB / KKA, one row per base row (race_id, horse_id).

    live/.venv/bin/python -m scripts.jrdb_untested220.features

Groups (fixed before any model is scored; see protocol.json):
  H   CHA final-workout clock: furlong averages (0.1 s) of the opening / middle / closing part
      and closing minus opening. Raw measurements, not re-estimated when JRDB rebuilds the file.
  HX  CHA indices (opening / middle / closing / workout). JRDB states they change when the file
      is rebuilt, so the stored values are not the published ones: screened, never submitted.
  B   KAB going of the race day and course, matched to the race surface (前日 edition only).
  E   KKA place counts of the horse itself (spec notes 1 and 2): per block starts and win /
      top-2 / top-3 rates.
  E3  KKA pair aggregates of jockey / trainer / owner (spec note 3, monthly-ish refresh) and the
      sire / damsire rates.

Missing source rows stay NaN (no year before the first pack, no imputation). Research only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.ids import race_id_from_key

from . import raw as R

BASE_ROWS = R.ROOT / "artifacts/jrdb-clr-probe192/dataset/rows.parquet"
KEYS = ["race_id", "horse_id"]
PREFIX = "jrdb220_"
CLOCK_RANGE = (90.0, 250.0)  # 9.0 to 25.0 seconds a furlong; outside = unusable, NaN

SELF_BLOCKS = (
    "jra", "koryu", "other", "surface", "surface_distance", "track_distance", "rotation", "turn",
    "jockey", "good", "slightly_heavy", "heavy", "pace_s", "pace_m", "pace_h", "season", "frame",
)
PAIR_BLOCKS = (
    "jockey_distance", "jockey_track_distance", "jockey_trainer", "jockey_owner",
    "jockey_blinker", "trainer_owner",
)
SIRE = (
    "sire_turf_rentai", "sire_dirt_rentai", "sire_mean_distance",
    "damsire_turf_rentai", "damsire_dirt_rentai", "damsire_mean_distance",
)
RATES = ("starts", "win_rate", "top2_rate", "top3_rate")
KAB_COLUMNS = (
    "weather", "state", "in", "mid", "out", "baba_sa",
    "straight_innermost", "straight_inner", "straight_mid", "straight_outer", "straight_outermost",
    "consecutive_day", "turf_kind", "grass_cm", "rolled", "antifreeze", "rain_mm",
)

GROUPS = {
    "H": tuple(PREFIX + "cha_" + n for n in ("ten", "middle", "last", "last_minus_ten")),
    "HX": tuple(PREFIX + "cha_" + n for n in ("ten_index", "middle_index", "last_index", "workout_index")),
    "B": tuple(PREFIX + "kab_" + n for n in KAB_COLUMNS),
    "E": tuple(PREFIX + f"kka_{b}_{r}" for b in SELF_BLOCKS for r in RATES),
    "E3": tuple(PREFIX + f"kka_{b}_{r}" for b in PAIR_BLOCKS for r in RATES)
    + tuple(PREFIX + "kka_" + n for n in SIRE),
}
SOURCE = {"H": "CHA", "HX": "CHA", "B": "KAB", "E": "KKA", "E3": "KKA"}


def require(value, code):
    if not value:
        raise ValueError(code)


def number(series: pd.Series, *, blank_is_zero: bool) -> pd.Series:
    """Fixed-width text to float. ``Z`` fields print zero as blanks (spec), so for counts a blank is
    0; for clocks and indices a blank means no measurement (NaN). Unparsable text is NaN."""
    text = series.str.strip()
    out = pd.to_numeric(text.where(text.ne("")), errors="coerce")
    return out.fillna(0.0) if blank_is_zero else out


def base_rows() -> pd.DataFrame:
    base = pd.read_parquet(BASE_ROWS, columns=[*KEYS, "horse_number", "race_date", "track_type"])
    base["race_day"] = pd.to_datetime(base.race_date).dt.date
    base["horse_number"] = base.horse_number.astype(int)
    require(not base.duplicated(KEYS).any(), "BASE_KEYS_DUPLICATED")
    return base


def per_horse(kind: str, base: pd.DataFrame) -> pd.DataFrame:
    """Rows of a race-key / horse-number file, one per base row. A race in two day files
    (postponed days: 2013-09-16/17, 2018-10-01/02) takes the latest file dated on or before the
    race day; a file dated after the race day is never used."""
    frame = pd.read_parquet(R.ART / f"raw/{kind}.parquet")
    frame["race_id"] = [race_id_from_key(k, file_year=d.year) for k, d in zip(frame.key, frame.file_day, strict=True)]
    frame["horse_number"] = frame.horse_number.astype(int)
    race_day = base.drop_duplicates("race_id").set_index("race_id").race_day
    frame["race_day"] = frame.race_id.map(race_day)
    frame = frame[frame.race_day.notna() & (frame.file_day <= frame.race_day)]
    frame = frame.sort_values(["file_day", "member"]).drop_duplicates(["race_id", "horse_number"], keep="last")
    merged = base[[*KEYS, "horse_number"]].merge(
        frame.drop(columns=["race_day"]), on=["race_id", "horse_number"], how="left", validate="one_to_one"
    )
    require(merged[KEYS].equals(base[KEYS]), "JOIN_CHANGED_BASE")
    return merged


def build_cha(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cha = per_horse("CHA", base)
    workout = pd.to_datetime(cha.workout_date, format="%Y%m%d", errors="coerce").dt.date
    known = cha.file_day.notna()
    require(bool((workout[known] < base.race_day[known]).all()), "CHA_WORKOUT_NOT_BEFORE_RACE")
    h = base[KEYS].copy()
    lo, hi = CLOCK_RANGE
    clocks = {}
    for name in ("ten", "middle", "last"):
        value = number(cha[f"{name}_raw"], blank_is_zero=False)
        clocks[name] = value.where(value.between(lo, hi))
        h[PREFIX + "cha_" + name] = clocks[name].to_numpy(float)
    h[PREFIX + "cha_last_minus_ten"] = (clocks["last"] - clocks["ten"]).to_numpy(float)
    hx = base[KEYS].copy()
    for name in ("ten_index", "middle_index", "last_index", "workout_index"):
        hx[PREFIX + "cha_" + name] = number(cha[name], blank_is_zero=False).to_numpy(float)
    audit = {"rows_with_record": int(known.sum()), "workout_lag_days_max": int(
        (pd.to_datetime(base.race_day[known]) - pd.to_datetime(workout[known])).dt.days.max())}
    return h, hx, audit


def build_kab(base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    kab = pd.read_parquet(R.ART / "raw/KAB.parquet")
    kab = kab[kab.data_kubun.eq("4")].copy()
    kab["day"] = pd.to_datetime(kab.date, format="%Y%m%d").dt.date
    require(bool((kab.file_day == kab.day).all()), "KAB_FILE_DAY_NOT_RACE_DAY")
    yy = kab.kaisai_key.str[2:4].astype(int)
    year = kab.day.map(lambda d: d.year)
    require(bool((year % 100 == yy).all()), "KAB_YEAR_MISMATCH")
    kab["prefix"] = (
        year.astype(str) + kab.kaisai_key.str[:2] + kab.kaisai_key.str[4].str.zfill(2)
        + kab.kaisai_key.str[5].map(lambda c: f"{int(c, 16):02d}")
    )
    require(not kab.duplicated(["prefix", "day"]).any(), "KAB_DAY_DUPLICATED")
    rows = base[[*KEYS, "race_day", "track_type"]].copy()
    rows["prefix"] = rows.race_id.str[:10]
    merged = rows.merge(
        kab.rename(columns={"day": "race_day"}), on=["prefix", "race_day"], how="left", validate="many_to_one"
    )
    require(merged[KEYS].equals(base[KEYS]), "JOIN_CHANGED_BASE")
    turf = merged.track_type.eq("芝").to_numpy()
    out = base[KEYS].copy()

    def put(name, values):
        out[PREFIX + "kab_" + name] = np.asarray(values, float)

    def pick(turf_field, dirt_field, *, zero):
        t = number(merged[turf_field], blank_is_zero=zero)
        d = number(merged[dirt_field], blank_is_zero=zero)
        return np.where(turf, t, d)

    def turf_only(field, *, zero):
        return np.where(turf, number(merged[field], blank_is_zero=zero), np.nan)

    put("weather", number(merged.weather, blank_is_zero=False))
    put("state", pick("turf_state", "dirt_state", zero=False))
    for part in ("in", "mid", "out"):
        put(part, pick(f"turf_{part}", f"dirt_{part}", zero=False))
    put("baba_sa", pick("turf_baba_sa", "dirt_baba_sa", zero=False))
    for part in ("innermost", "inner", "mid", "outer", "outermost"):
        put(f"straight_{part}", turf_only(f"straight_{part}", zero=False))
    put("consecutive_day", number(merged.consecutive_day, blank_is_zero=False))
    put("turf_kind", turf_only("turf_kind", zero=False))
    put("grass_cm", turf_only("grass_cm", zero=True))
    put("rolled", number(merged.rolled, blank_is_zero=False))
    put("antifreeze", number(merged.antifreeze, blank_is_zero=False))
    put("rain_mm", number(merged.rain_mm, blank_is_zero=True))
    # a day without a KAB row stays NaN everywhere (blank_is_zero must not invent a zero)
    missing = merged.kaisai_key.isna().to_numpy()
    for column in GROUPS["B"]:
        out.loc[missing, column] = np.nan
    return out, {"rows_with_record": int((~missing).sum())}


def build_kka(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    kka = per_horse("KKA", base)
    known = kka.file_day.notna().to_numpy()
    tables = {"E": base[KEYS].copy(), "E3": base[KEYS].copy()}
    for group, blocks in (("E", SELF_BLOCKS), ("E3", PAIR_BLOCKS)):
        for block in blocks:
            counts = [number(kka[f"{block}_{p}"], blank_is_zero=True).to_numpy(float) for p in ("1", "2", "3", "out")]
            starts = counts[0] + counts[1] + counts[2] + counts[3]
            with np.errstate(divide="ignore", invalid="ignore"):
                rates = {
                    "starts": starts,
                    "win_rate": np.where(starts > 0, counts[0] / starts, np.nan),
                    "top2_rate": np.where(starts > 0, (counts[0] + counts[1]) / starts, np.nan),
                    "top3_rate": np.where(starts > 0, (counts[0] + counts[1] + counts[2]) / starts, np.nan),
                }
            for name, value in rates.items():
                tables[group][PREFIX + f"kka_{block}_{name}"] = np.where(known, value, np.nan)
    for name in SIRE:
        value = number(kka[name], blank_is_zero=True).to_numpy(float)
        tables["E3"][PREFIX + "kka_" + name] = np.where(known, value, np.nan)
    return tables["E"], tables["E3"], {"rows_with_record": int(known.sum())}


def source_timing() -> dict:
    """Amendment v1: per kind, race days whose file was stamped after 09:00 on the day (or has no
    file), and the yearly share stamped before 09:00. Report only."""
    out = {}
    for kind in ("CHA", "KAB", "KKA"):
        frame = pd.read_parquet(R.ART / f"raw/{kind}.parquet", columns=["file_day", "member", "member_time"])
        files = frame.drop_duplicates("member")
        cutoff = pd.to_datetime(files.file_day) + pd.Timedelta(hours=9)
        early = pd.to_datetime(files.member_time) < cutoff
        days = pd.DataFrame({"day": pd.to_datetime(files.file_day).dt.strftime("%Y-%m-%d"), "early": early})
        by_day = days.groupby("day").early.all()
        out[kind] = {
            "late_days": sorted(by_day.index[~by_day]),
            "early_share_by_year": {y: round(float(s.mean()), 4) for y, s in by_day.groupby(by_day.index.str[:4])},
        }
    return out


def main():
    base = base_rows()
    h, hx, cha_audit = build_cha(base)
    b, kab_audit = build_kab(base)
    e, e3, kka_audit = build_kka(base)
    out = R.ART / "features"
    out.mkdir(parents=True, exist_ok=True)
    audit = {"rows": len(base), "CHA": cha_audit, "KAB": kab_audit, "KKA": kka_audit, "coverage": {}}
    year = pd.to_datetime(base.race_date).dt.year
    for name, table in {"H": h, "HX": hx, "B": b, "E": e, "E3": e3}.items():
        require(list(table.columns) == [*KEYS, *GROUPS[name]], f"COLUMNS_DIFFER:{name}")
        require(table[KEYS].equals(base[KEYS]), f"ROWS_DIFFER:{name}")
        table.to_parquet(out / f"{name}.parquet", index=False)
        audit["coverage"][name] = {
            str(y): round(float(table.loc[year.eq(y), list(GROUPS[name])].notna().any(axis=1).mean()), 4)
            for y in sorted(year.unique())
        }
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    (out / "source_timing.json").write_text(json.dumps(source_timing(), ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "coverage"}, ensure_ascii=False))
    print(json.dumps({g: {y: c for y, c in cov.items() if y in ("2008", "2009", "2010", "2019", "2024", "2025", "2026")} for g, cov in audit["coverage"].items()}))


if __name__ == "__main__":
    main()
