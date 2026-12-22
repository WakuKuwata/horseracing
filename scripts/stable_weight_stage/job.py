"""v37 の当日の仕事(1 分ごとに 1 回呼ばれる)。朝の予測・モデルの登録・本番 DB には何も書かない。

    live/.venv/bin/python -m scripts.stable_weight_stage.job cycle     # 本番の置き場。入れた印(active.json)がなければ何もしない

1. morning:朝の v36 がそろったら 1 日 1 回、朝の生成を使い捨ての写しの中でもう一度走らせ、木に渡った 156 列を受け取る。
   v33 の値と行の指紋(inputs_sha)が朝に書かれた記録と完全に同じレースだけを残す。前走までの体重もここで固定する。
2. race:発走前のレースごとに、封印済みの JRA 公式の受領を見て、朝の予測の全頭に体重があれば 1 回だけ計算して書く。
   体重がそろわない・出走馬が変わった・朝の行が合わないレースには何も書かない(画面は朝の v36 のまま)。

置き場 <root>/<日>/:rows.parquet・morning.json(封印)、<race>.json(封印した予測)。すべて一度だけ書く。
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import x28_release

from . import bundle, weight

ROOT = c.ROOT
HOME = ROOT / "artifacts/source-exclusive180/stable-forecast-weight"
SERVICE = ROOT / "artifacts/source-exclusive180/service"
SETTINGS = ROOT / "config/jrdb-morning184.json"
SCHEMA = "stable-weight-forecast-v1"
ROWS_FILE, TRIES = "rows.parquet", 3


def serving(home, day):
    """The activated half that serves `day` (the screen reads the same two files), or None."""
    for path in sorted((Path(home) / "releases").glob("*/active.json"), reverse=True):
        active = c.sealed(c.read(path), "active_sha")
        if active["effective_date"] <= day.isoformat() < active["valid_until"]:
            stop = path.with_name("stop.json")
            return None if stop.exists() and c.sealed(c.read(stop), "stop_sha")["stop_from"] <= day.isoformat() else path.parent
    return None


def _forecasts(root, day, now):
    """{race: v36's verified forecast} and the v36 record that serves `day` (None unless v36 does)."""
    active = s.release_for(ROOT, day, now=now)
    if active is None or active["model_version"] != bundle.PARENT_MODEL:
        return {}, active
    out = {}
    for path in sorted((s.artifact_root(root) / day.isoformat() / bundle.PARENT_MODEL).glob("*.json")):
        value = s.read_forecast(path, day, path.stem, now=now)
        c.require(value["release_sha"] == active["release_sha"], "WEIGHT_STAGE_PARENT_FORECAST")
        out[path.stem] = value
    return out, active


def _below(day, race_id, forecast, now):
    """v33's horses, the fingerprint of the rows and v36's text record behind one v36 forecast, following its own proofs."""
    base = s.artifact_root(ROOT) / day.isoformat()
    applied = {m: c.sealed(c.read(base / m / "applied" / f"{race_id}.json"), "applied_sha")
               for m in (bundle.PARENT_MODEL, bundle.comments.PARENT_MODEL)}
    note = c.sealed(c.read(base / bundle.PARENT_MODEL / "text" / f"{race_id}.json"), "text_record_sha")
    stage = c.sealed(c.read(base / bundle.STAGE_MODEL / "stage" / f"{race_id}.json"), "stage_record_sha")
    first = s.read_forecast(base / bundle.BASE_MODEL / f"{race_id}.json", day, race_id, now=now)
    v36, v35 = applied[bundle.PARENT_MODEL], applied[bundle.comments.PARENT_MODEL]
    c.require(v36["forecast_sha"] == forecast["forecast_sha"] and v36["text_record_sha"] == note["text_record_sha"]
              and v36["parent_forecast_sha"] == v35["forecast_sha"] and v35["stage_record_sha"] == stage["stage_record_sha"]
              and v35["base_forecast_sha"] == first["forecast_sha"]
              and [(h["horse_id"], h["horse_number"]) for h in first["horses"]] == [(h["horse_id"], h["horse_number"]) for h in forecast["horses"]],
              "WEIGHT_STAGE_CHAIN")
    return first, stage["inputs_sha"], note


# ---------------------------------------------------------------- once a morning
def regenerate(day, as_of):
    """The morning generator once more in a disposable copy of the forecast folder: the captured rows and v33's horses."""
    from scripts.jrdb_archive200 import stable_forecast as generator

    settings = c.sealed(c.read(SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection, real, seen = Path(state["collection_path"]), s.artifact_root(ROOT), []
    c.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"], "WEIGHT_STAGE_COLLECTION")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp).resolve() / "stable-forecast"
        shutil.copytree(real, copy, ignore=lambda path, names: [
            n for n in names if n.endswith(".lock") or (Path(path) == real and n.startswith("20"))])
        no_shadow = patch.object(generator, "import_module", side_effect=RuntimeError("WEIGHT_STAGE_NO_SHADOW"))
        with patch.object(s, "artifact_root", lambda _: copy), no_shadow, bundle.place.capture(seen):
            generator.publish(day, collection.parent, clock=lambda: as_of, runs=Path(settings["artifact_root"]))
        first = {p.stem: json.loads(p.read_text())["horses"] for p in (copy / day.isoformat() / bundle.BASE_MODEL).glob("*.json")}
    c.require(seen, "WEIGHT_STAGE_NO_ROWS")
    return pd.concat(seen, ignore_index=True), first


def morning(day, record, folder, home, now, *, rows_of=regenerate):
    """Write the day's rows once. A race whose rows or v33 values are not exactly the morning's is left out, with the reason."""
    forecasts, _ = _forecasts(ROOT, day, now)
    stamps = {f["input_as_of"] for f in forecasts.values()}
    late = [p for p in (s.artifact_root(ROOT) / day.isoformat() / bundle.BASE_MODEL).glob("*.json") if p.stem not in forecasts
            and now < dt.datetime.fromisoformat(s.read_forecast(p, day, p.stem, now=now)["post_at"])]
    c.require(len(stamps) == 1 and not late, "WEIGHT_STAGE_MORNING_NOT_READY")  # the morning run is still writing
    tries = Path(home) / day.isoformat() / "tries"
    count = len(list(tries.glob("*.json")))
    c.require(count < TRIES, "WEIGHT_STAGE_MORNING_GAVE_UP")  # a heavy step: never repeated every minute all day
    ArtifactStore(tries).write_json(f"{count + 1}.json", {"started_at": now.isoformat()})
    as_of = dt.datetime.fromisoformat(stamps.pop())
    rows, first = rows_of(day, as_of)
    names = record["columns"][:-len(weight.COLUMNS)]
    rows = rows[["race_id", "horse_id", *names]].astype({"race_id": "string", "horse_id": "string"})
    kept, left_out = {}, {}
    for race_id, forecast in forecasts.items():
        try:
            below, inputs_sha, _ = _below(day, race_id, forecast, now)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            left_out[race_id] = c.safe_reason(error)
            continue
        mine = rows.loc[rows.race_id.eq(race_id)]
        if first.get(race_id) != below["horses"]:
            left_out[race_id] = "BASE_VALUES_DIFFER"
        elif x28_release._race_inputs_sha(mine, names) != inputs_sha or sorted(mine.horse_id) != sorted(h["horse_id"] for h in below["horses"]):
            left_out[race_id] = "ROWS_DIFFER"
        else:
            kept[race_id] = inputs_sha
    c.require(kept, "WEIGHT_STAGE_NO_RACE_REPRODUCED")
    rows = rows.loc[rows.race_id.isin(set(kept))].reset_index(drop=True)
    old = pd.read_parquet(folder / bundle.RUNS_FILE)
    c.require(old.day.max() == pd.Timestamp(record["runs_through"]), "WEIGHT_STAGE_RUNS")
    new, files = weight.recent(ROOT, dt.date.fromisoformat(record["runs_through"]), day - dt.timedelta(days=weight.LAG_DAYS), as_of)
    runs = pd.concat([old, new], ignore_index=True) if len(new) else old
    before = weight.past(rows.horse_id.astype(str), runs, day)
    rows = pd.concat([rows, before.add_prefix("past_").set_axis(rows.index).astype(float)], axis=1)
    buffer = io.BytesIO()
    rows.to_parquet(buffer, index=False)
    store = ArtifactStore(Path(home) / day.isoformat())
    store.write_bytes(ROWS_FILE, buffer.getvalue())
    value = c.seal({"schema": SCHEMA, "race_date": day.isoformat(), "input_as_of": as_of.isoformat(), "release_sha": record["release_sha"],
                    "parent_release_sha": record["parent_release_sha"], "rows_file_sha": c.file_sha(store.path(ROWS_FILE)), "races": kept,
                    "left_out": left_out, "weekly_files": files, "written_at": now.isoformat()}, "morning_sha")
    store.write_json("morning.json", value)
    return value


# ---------------------------------------------------------------- once per race
def race(day, race_id, forecast, record, models, rows, morning_sha, receipt, now):
    """The sealed forecast of one race whose weights are out."""
    below, inputs_sha, note = _below(day, race_id, forecast, now)
    names = record["columns"][:-len(weight.COLUMNS)]
    mine = rows.loc[rows.race_id.eq(race_id)].reset_index(drop=True)
    c.require(x28_release._race_inputs_sha(mine, names) == inputs_sha, "WEIGHT_STAGE_ROWS_CHANGED")
    today = pd.DataFrame(receipt["rows"]).set_index("horse_id")[["weight", "diff"]].astype(float).reindex(mine.horse_id.astype(str))
    extra = weight.columns(mine.race_id, mine.carried_weight, mine[[f"past_{n}" for n in weight.PAST]].rename(columns=lambda n: n[5:]),
                           today.reset_index(drop=True))
    c.require(extra.bw_today.notna().all(), "WEIGHT_STAGE_TODAY")
    points = pd.DataFrame(bundle.scores(record, models, pd.concat([mine, extra], axis=1)))
    score = {str(h): {k: float(points.at[i, k]) for k in bundle.MODELS} for i, h in enumerate(mine.horse_id)}
    horses, kept = bundle.displayed(record, below["horses"], score, note)
    value = c.seal({
        "schema": SCHEMA, "model_version": bundle.MODEL, "race_id": race_id, "race_date": day.isoformat(), "post_at": forecast["post_at"],
        "input_as_of": forecast["input_as_of"], "weights_observed_at": receipt["observed_at"], "computed_at": now.isoformat(),
        "release_sha": record["release_sha"], "parent_model": bundle.PARENT_MODEL, "parent_release_sha": record["parent_release_sha"],
        "parent_forecast_sha": forecast["forecast_sha"], "text_record_sha": note["text_record_sha"], "inputs_sha": inputs_sha,
        "morning_sha": morning_sha, "receipt": {k: receipt[k] for k in ("path", "receipt_sha", "receipt_file_sha", "committed_at")},
        "weights": [{"horse_id": r["horse_id"], "weight": r["weight"], "diff": r["diff"]} for r in receipt["rows"]],
        "scores": score, "kept": kept, "target_market_prices_used": False, "horses": horses,
    }, "forecast_sha")
    s.validate_forecast(c.seal({**{k: v for k, v in forecast.items() if k != "forecast_sha"}, "horses": horses}, "forecast_sha"),
                        day, race_id, now=now)  # the same rules on the values as every morning forecast
    return value


def waiting(day, home, value, forecasts, now):
    """The races still worth a look: rows are there, nothing written, not started. Cheap: no model is loaded for this."""
    return [r for r in value["races"] if r in forecasts and not (Path(home) / day.isoformat() / f"{r}.json").exists()
            and now < dt.datetime.fromisoformat(forecasts[r]["post_at"]) <= now + dt.timedelta(minutes=95)]


def cycle(day, folder, *, home=HOME, service=SERVICE, clock=lambda: dt.datetime.now(dt.UTC), rows_of=regenerate):
    """One call. Returns {"status", "written": [...], "waiting": {race: why}}."""
    now = clock()
    forecasts, active = _forecasts(ROOT, day, now)
    if not forecasts:
        return {"status": "NO_V36_FORECAST"}
    record, folder = bundle.load(folder, day, active["release_sha"])
    path = Path(home) / day.isoformat() / "morning.json"
    if path.exists():
        value = c.sealed(c.read(path), "morning_sha")
    elif all(now >= dt.datetime.fromisoformat(f["post_at"]) for f in forecasts.values()):
        return {"status": "DAY_OVER"}
    else:
        value = morning(day, record, folder, home, now, rows_of=rows_of)
    c.require(value["release_sha"] == record["release_sha"] and value["parent_release_sha"] == active["release_sha"], "WEIGHT_STAGE_MORNING_RELEASE")
    now, ready, why = clock(), {}, {}
    for race_id in waiting(day, home, value, forecasts, now):
        field = {h["horse_id"]: h["horse_number"] for h in forecasts[race_id]["horses"]}
        receipt, reason = weight.published(service, race_id, day, field, now)
        if receipt is None:
            why[race_id] = reason
        else:
            ready[race_id] = receipt
    out = {"status": "READY", "written": [], "waiting": why, "left_out": value["left_out"]}
    if not ready:
        return out
    c.require(c.file_sha(path.with_name(ROWS_FILE)) == value["rows_file_sha"], "WEIGHT_STAGE_ROWS_FILE")
    rows, models, store = pd.read_parquet(path.with_name(ROWS_FILE)), bundle.boosters(folder), ArtifactStore(path.parent)
    for race_id, receipt in ready.items():
        try:
            made = race(day, race_id, forecasts[race_id], record, models, rows, value["morning_sha"], receipt, now)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:  # one race never stops the others
            why[race_id] = c.safe_reason(error)
            continue
        if clock() < dt.datetime.fromisoformat(made["post_at"]):
            store.write_json(f"{race_id}.json", made)
            out["written"].append(race_id)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("cycle",))
    p.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    day = now.astimezone(s.JST).date()
    folder = serving(HOME, day)
    if folder is None or not (s.artifact_root(ROOT) / day.isoformat() / bundle.PARENT_MODEL).is_dir():
        return
    try:
        with c.lock(HOME / "cycle.lock"):
            out = cycle(day, folder)
    except c.AutomationNotReady as error:
        out = {"status": "NOT_READY", "reason": str(error)}
    if out.get("written") or out["status"] not in ("READY", "DAY_OVER"):
        print(json.dumps({"at": now.isoformat(), **out}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
