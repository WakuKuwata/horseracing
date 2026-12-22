"""馬体重の列(前走まで 6 列+当日 6 列)と、その材料の読み方。研究のモジュールは読み込まない。

- 列の作り方は学習のときの `stable_base2007.body_weight` の写し(同じ値になることは release の fit・check で確かめる)。
- history:常駐の保存(jrdb-archive200)の週次の成績(SED)を、朝の締切までに届いていた版だけ読む。通信はしない。
- published:自動予測・手動更新が封印した JRA 公式の受領から、当日の体重を読む。オッズの欄は読まない。
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.jrdb_morning184 import common as c
from scripts.stable_text_stage import text

LIMITS, RECENT, LAG_DAYS = (300, 700), 5, text.LAG_DAYS
FIELDS = ["horse_id", "day", "race_id", "weight", "diff"]
PAST = ["last", "last_diff", "mean5", "first"]
COLUMNS = ["bw_last", "bw_last_diff", "bw_last_dev5", "bw_last_growth", "bw_last_load", "bw_last_field",
           "bw_today", "bw_today_diff", "bw_today_dev5", "bw_today_gap", "bw_today_load", "bw_today_field"]
SLOTS = (60, 45, 30, 15, 10, 5)


def _clean(weight, diff):
    w, d = np.asarray(weight, float), np.asarray(diff, float)
    w = np.where((w >= LIMITS[0]) & (w <= LIMITS[1]), w, np.nan)
    return w, np.where(np.isfinite(w) & (np.abs(d) < 100), d, np.nan)


def _number(raw):
    s = raw.decode("ascii", "replace").replace(" ", "")
    return float(s) if s.lstrip("+-").isdigit() else np.nan


# ---------------------------------------------------------------- past runs
def decode(raw, day):
    """One row per runner of one day's SED file."""
    rows = [{"horse_id": horse, "day": pd.Timestamp(day), "race_id": race, "weight": _number(d[332:335]), "diff": _number(d[335:338])}
            for race, horse, d in text._records(raw, text.SED_RECORD, day, "SED") if horse is not None]
    c.require(rows, "WEIGHT_STAGE_SED_EMPTY")
    t = pd.DataFrame(rows, columns=FIELDS)
    t["weight"], t["diff"] = _clean(t.weight, t["diff"])
    return t


def recent(root, after, until, cutoff):
    """Runs of the days in (after, until] as delivered by `cutoff`, and the files read."""
    saved = text._saved(root, after, until, cutoff)
    c.require(set(saved["SKB"]) <= set(saved["SED"]), "WEIGHT_STAGE_RESULTS_MISSING")
    c.require(until - max([*saved["SED"], after]) <= dt.timedelta(days=text.STALE_DAYS), "WEIGHT_STAGE_COLLECTOR_STOPPED")
    parts = [decode(m.raw, day) for day, m in sorted(saved["SED"].items())]
    files = [{"day": d.isoformat(), "member_sha256": m.raw_sha256, "available_at": m.available_at} for d, m in sorted(saved["SED"].items())]
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FIELDS)), files


def past(horses, runs, day):
    """Per horse, from its known weights at least LAG_DAYS before `day`: last, last_diff, mean of the last five, first."""
    c.require(not runs.duplicated(["race_id", "horse_id"]).any(), "WEIGHT_STAGE_RUNS_TWICE")
    known = runs.loc[runs.horse_id.isin(set(horses)) & runs.weight.notna() & (runs.day <= pd.Timestamp(day) - pd.Timedelta(days=LAG_DAYS))]
    known = known.sort_values(["horse_id", "day", "race_id"], kind="stable").groupby("horse_id")
    out = pd.DataFrame({"last": known.weight.nth(-1).to_numpy(), "last_diff": known["diff"].nth(-1).to_numpy(),
                        "mean5": known.weight.apply(lambda w: w.iloc[-RECENT:].mean()).to_numpy(float), "first": known.weight.nth(0).to_numpy()},
                       index=pd.Index(sorted(known.groups), dtype=object), columns=PAST, dtype=float)
    return out.reindex(list(horses))


def columns(race, carried, before, today):
    """The twelve columns. `race`: race ids of whole races; `before`: PAST columns; `today`: weight, diff; same row order."""
    f = {k: before[k].to_numpy(float) for k in PAST}
    now, diff = _clean(today["weight"], today["diff"])
    load, race = np.asarray(carried, float), np.asarray(race)
    field = lambda v: v - pd.Series(v).groupby(race).transform("mean").to_numpy()  # noqa: E731
    values = [f["last"], f["last_diff"], f["last"] - f["mean5"], f["last"] - f["first"], load / f["last"], field(f["last"]),
              now, diff, now - f["mean5"], now - f["last"], load / now, field(now)]
    return pd.DataFrame(dict(zip(COLUMNS, values, strict=True))).astype("float32")


# ---------------------------------------------------------------- the day's published weights
def _receipt(folder, race_id, day, commit_sha=None):
    """The weights of one sealed computation, or None while it has not been committed."""
    marker = folder / "compute-receipt.committed.json"
    if not marker.exists():
        return None
    mark, path = c.read(marker), folder / "compute-receipt.json"
    c.require(mark["status"] == "COMMITTED" and mark["race_id"] == race_id and c.file_sha(path) == mark["receipt_file_sha"]
              and (commit_sha is None or c.file_sha(marker) == commit_sha), "WEIGHT_STAGE_RECEIPT")
    body = c.sealed(c.read(path), "receipt_sha")
    official = body["official_receipts"]
    c.require(body["race_id"] == race_id and body["race_date"] == day.isoformat() and body["receipt_sha"] == mark["receipt_sha"]
              and [c.digest(r) for r in official] == body["official_receipt_shas"]
              and all(r["source"] == "jra_official" and r["race_id"] == race_id and r["race_date"] == day.isoformat() for r in official),
              "WEIGHT_STAGE_RECEIPT")
    pages = [r for r in official if r["kind"] == "changes" and any("weight" in row["values"] for row in r["rows"])]
    if not pages:
        return None
    page = max(pages, key=lambda r: dt.datetime.fromisoformat(r["observed_at"]))
    rows = [{"horse_id": r["horse_id"], "horse_number": int(r["horse_number"]), "status": r["values"]["entry_status"],
             "weight": r["values"].get("weight"), "diff": r["values"].get("weight_diff")} for r in page["rows"]]
    c.require(len({r["horse_id"] for r in rows}) == len({r["horse_number"] for r in rows}) == len(rows), "WEIGHT_STAGE_RECEIPT_ROWS")
    return {"rows": rows, "observed_at": page["observed_at"], "committed_at": mark["committed_at"], "receipt_sha": body["receipt_sha"],
            "receipt_file_sha": mark["receipt_file_sha"], "path": folder.name}


def _folders(service, race_id, day):
    base = Path(service) / day.isoformat()
    for d in sorted((base / "automatic184").glob(f"prediction-{race_id}-*")):
        if d.name.rsplit("-", 1)[1] in {str(n) for n in SLOTS}:
            yield d, None
    for path in sorted((base / "manual-refresh" / race_id).glob("*.json")):  # the screen's update button
        index = c.read(path)
        c.require(index["race_id"] == race_id and index["day"] == day.isoformat() and re.fullmatch(r"[0-9a-f-]{36}", index["job_id"])
                  and re.fullmatch(r"[0-9a-f]{32}", index["attempt_id"]), "WEIGHT_STAGE_MANUAL")
        yield Path(service).parent / "ops" / index["job_id"] / index["attempt_id"], index["commit_file_sha"]


def published(service, race_id, day, field, seen_by):
    """(the earliest sealed receipt with a usable weight for every horse of `field`, None) or (None, why not yet).

    `field`: {horse_id: horse_number} of the morning forecast; the started horses must be exactly these."""
    found, reasons = [], []
    for folder, commit in _folders(service, race_id, day):
        try:
            value = _receipt(folder, race_id, day, commit)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            reasons.append("RECEIPT_INVALID")  # an unreadable receipt never blocks the next one
            continue
        if value is None or dt.datetime.fromisoformat(value["committed_at"]) > seen_by:
            continue
        started = [r for r in value["rows"] if r["status"] == "started"]
        if {r["horse_id"]: r["horse_number"] for r in started} != field:
            reasons.append("FIELD_DIFFERS")
        elif not np.isfinite(_clean([r["weight"] or 0 for r in started], [0] * len(started))[0]).all():
            reasons.append("WEIGHTS_NOT_PUBLISHED")
        else:
            found.append({**value, "rows": started})
    if found:
        return min(found, key=lambda v: dt.datetime.fromisoformat(v["committed_at"])), None
    return None, reasons[-1] if reasons else "NO_RECEIPT"
