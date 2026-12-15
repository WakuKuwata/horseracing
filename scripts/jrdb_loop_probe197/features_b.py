"""197 B: pedigree — sire / damsire / dam progeny results relative to the market (lag 7, self excluded)."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no

from horseracing_training.source_exclusive180.runner import _eligible

from . import common as C

SHRINK = 50.0
PRIOR_WIN = 1.0 / 14.0  # fixed a-priori constant, not estimated from the data
PREFIX = "jrdb197_b_"
FEATURES = tuple(
    PREFIX + n
    for n in (
        "sire_log1p_n",
        "sire_exc_all",
        "sire_wr_all",
        "sire_exc_surface",
        "sire_log1p_n_surface",
        "sire_exc_distband",
        "sire_log1p_n_distband",
        "sire_exc_wet",
        "sire_exc_debut",
        "sire_exc_age",
        "damsire_log1p_n",
        "damsire_exc_all",
        "damsire_exc_surface",
        "damsire_exc_distband",
        "damsire_exc_wet",
        "dam_log1p_n",
        "dam_exc_all",
        "dam_wr_all",
    )
)
CATEGORICAL = ("damsire_line",)  # existing base column, newly used as a categorical input
BASE_COLUMNS = C.KEYS + [
    "race_date", "track_type", "dist_band", "going", "age", "career_starts", "won", "q", "result_status",
    "horse_number", "finish_order", "field_size", "race_ok", "complete_results",
]
WET = ("稍", "重", "不")


def read_ukc():
    """Static pedigree facts (names) per horse; the latest stored record wins."""
    rows = []
    for day, path in C.raw_days("UKC"):
        for data in C.records("UKC", path):
            blood = C.text(data, 1, 8)
            if not re.fullmatch(r"[0-9]{8}", blood):
                continue  # foreign / malformed registration numbers never join a base horse
            rows.append(
                {
                    "horse_id": horse_id_from_blood_no(blood, race_year=day.year),
                    "_file_day": day,
                    "sire": C.text(data, 50, 36) or None,
                    "dam": (C.text(data, 86, 36) + "|" + C.text(data, 170, 4)) if C.text(data, 86, 36) else None,
                    "damsire": C.text(data, 122, 36) or None,
                }
            )
    ukc = pd.DataFrame(rows).sort_values(["horse_id", "_file_day"], kind="stable")
    conflicts = int(ukc.groupby("horse_id").sire.nunique().gt(1).sum())
    return ukc.drop_duplicates("horse_id", keep="last").drop(columns="_file_day"), conflicts


def _stat(source, target, entity, cond_source=None, cond_target=None, mask=None):
    """(n, wins, sum q) of the entity's other progeny before target day - 7, optionally conditioned."""
    values = ["_n", "_w", "_q"]
    out = None
    for column in (entity, "horse_id"):  # entity total, then the horse's own part to subtract
        ks = source[column].astype("string")
        kt = target[column].astype("string")
        if cond_source is not None:
            ks, kt = ks + "\x1f" + cond_source.astype("string"), kt + "\x1f" + cond_target.astype("string")
        # the horse's own history is only subtracted where the entity itself is known
        ks = ks.where(source[entity].notna())
        kt = kt.where(target[entity].notna())
        codes, _ = pd.factorize(pd.concat([ks, kt], ignore_index=True))
        cs, ct = codes[: len(ks)], codes[len(ks) :]
        src = source.assign(_key=cs.astype(float))
        src = src.loc[(src._key >= 0) & (mask if mask is not None else True)]
        tgt = target.assign(_key=np.where(ct >= 0, ct, np.nan))
        sums = C.asof_sums(src, tgt, "_key", values)
        out = sums if out is None else out - sums
    C.require((out > -1e-9).all(), "B_SELF_EXCLUSION_NEGATIVE")
    known = target[entity].notna().to_numpy()
    n, w, q = out[:, 0], out[:, 1], out[:, 2]
    has = known & (n > 0.5)
    exc = np.where(has, (w - q) / (n + SHRINK), np.nan)
    wr = np.where(has, (w + SHRINK * PRIOR_WIN) / (n + SHRINK), np.nan)
    count = np.where(known, np.log1p(np.maximum(n, 0.0)), np.nan)
    return count, exc, wr


def build(base, ukc):
    frame = base[BASE_COLUMNS].merge(ukc, on="horse_id", how="left", validate="many_to_one")
    C.require(frame[C.KEYS].equals(base[C.KEYS].reset_index(drop=True)), "B_JOIN_CHANGED_BASE")
    frame["_day"] = C.days(frame.race_date)
    # sources = the same complete, valid fields the model is trained on (existing _eligible) with a finite q
    valid = set(map(tuple, _eligible(base[BASE_COLUMNS])[C.KEYS].to_numpy()))
    started = pd.Series([k in valid for k in map(tuple, frame[C.KEYS].to_numpy())], index=frame.index)
    started &= np.isfinite(frame.q.to_numpy(float))
    frame["_n"] = 1.0
    frame["_w"] = frame.won.fillna(False).astype(float)
    frame["_q"] = frame.q.astype(float)
    surface = frame.track_type.astype("string")
    distband = surface + "|" + frame.dist_band.astype("string")
    wet = frame.going.isin(WET)  # unknown going is never counted as wet
    age = frame.age.clip(upper=4).astype("Int64").astype("string")
    debut = frame.career_starts.le(1)
    source = frame.loc[started]
    cs = lambda s: s.loc[started]  # noqa: E731
    out = base[C.KEYS].reset_index(drop=True).copy()
    put = lambda name, v: out.__setitem__(PREFIX + name, v)  # noqa: E731
    for entity in ("sire", "damsire", "dam"):
        count, exc, wr = _stat(source, frame, entity)
        put(f"{entity}_log1p_n", count)
        put(f"{entity}_exc_all", exc)
        if entity != "damsire":
            put(f"{entity}_wr_all", wr)
        if entity == "dam":
            continue
        count, exc, _ = _stat(source, frame, entity, cs(surface), surface)
        put(f"{entity}_exc_surface", exc)
        if entity == "sire":
            put("sire_log1p_n_surface", count)
        count, exc, _ = _stat(source, frame, entity, cs(distband), distband)
        put(f"{entity}_exc_distband", exc)
        if entity == "sire":
            put("sire_log1p_n_distband", count)
        _, exc, _ = _stat(source, frame, entity, cs(surface), surface, mask=cs(wet).to_numpy())
        put(f"{entity}_exc_wet", exc)
        if entity == "sire":
            _, exc, _ = _stat(source, frame, entity, mask=cs(debut).to_numpy())
            put("sire_exc_debut", exc)
            _, exc, _ = _stat(source, frame, entity, cs(age), age)
            put("sire_exc_age", exc)
    out = out[C.KEYS + list(FEATURES)]
    return out, {
        "rows": len(out),
        "source_rows": int(started.sum()),
        "pedigree_known": {e: float(frame[e].notna().mean()) for e in ("sire", "damsire", "dam")},
        "coverage": {name: float(out[name].notna().mean()) for name in FEATURES},
    }


def main():
    base = C.load_base(BASE_COLUMNS)
    ukc, conflicts = read_ukc()
    out, audit = build(base, ukc)
    audit["ukc_horses"], audit["ukc_sire_name_conflicts"] = len(ukc), conflicts
    (C.ART / "features").mkdir(parents=True, exist_ok=True)
    ukc.to_parquet(C.ART / "features/ukc_pedigree.parquet", index=False)
    out.to_parquet(C.ART / "features/B.parquet", index=False)
    (C.ART / "features/B.audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "coverage"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
