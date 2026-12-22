"""平地 v34(`jrdb-stable-pl-flat-outcome-stage-v34`):v33 の値に、着順で学ぶ補正の段を足した版(2026-12-22・本番には未結線)。

今の本番 v33 の上でも段が効くことは測ってある(2024-01〜2026-11-01・REMAINS・期間は既読・spec 228 / 台帳
`second-stage-on-registered-v33-2024-2026`)。前に作った X28 は S+K の土台(X27)の上に載る形なので、v33 に載せ替える。

作り:
- 段のモデル:X28 の一式の `stage.txt` をそのまま使う(式・列 156 本・重み 1.0/0.8/0.8 も同じ)。
- 入力:v33 の計算は変えずに走らせ、その途中で v24(2027 年は X26)の木に渡る行を横から受け取り、S+K を足す。
  S+K の作り方は X27 と同じ `x27_release.serving_sk`(朝の KYI・7 日前までの確定版 SED)。
- 足し方:書かれた v33 の予測に `second_stage.apply`。段が失敗しても v33 以下の予測は残る。
- 登録は v29〜v33 と同じ半期ごとの置き場(2026-07-01 と 2027-01-01)。親の v33 の版を名指しする。

当日のオッズは使わない(JRDB が前日に出す基準オッズだけが列にある。当日のオッズとの差の列は作らない)。
"""

from __future__ import annotations

import contextlib
import datetime as dt
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import x27_release, x28_release

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-outcome-stage-v34"
PARENT_MODEL = s.DIRT_EXACT_MODEL
SCHEMA = "stable-rollover2027-outcome-stage-v1"
KEYS, HEADS = x28_release.KEYS, x28_release.HEADS
WEIGHTS = x28_release.WEIGHTS
STAGE_FILE, SED_FILE, EVIDENCE_FILE = "stage.txt", x27_release.SED_BASE_FILE, "registered-report.json"
EVIDENCE_SOURCE = ROOT / "artifacts/stable-base2007/second-stage/registered-2024-2026-v1/report.json"
EVIDENCE_SHA = "0b2fb6ea550d2e0b0761374a1614238372d4567f87825c16ae2b9022816660ba"
FILES = {STAGE_FILE, SED_FILE, EVIDENCE_FILE}
BIND = ("anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "release_sha")
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "files",
          "columns", "sk_columns", "weights", "stage_from", "trained_through", "evidence_sha",
          "target_market_prices_used", "code_sha", "release_sha"}
CODE = ("scripts/stable_rollover2027/stage_release.py", "scripts/stable_base2007/second_stage.py",
        "scripts/stable_base2007/x28_release.py", *x27_release.CODE)


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["verdict"] == "REMAINS", "STAGE_EVIDENCE")
    return EVIDENCE_SHA


def prepare(output, *, x28, x27, parent, anchor, valid_until):
    """One half-year's bundle, standing on `parent` (the v33 record of that half)."""
    output, x28, x27 = Path(output).resolve(), Path(x28).resolve(), Path(x27).resolve()
    c.require(not output.exists() and parent["model"] == PARENT_MODEL and parent["anchor"] == anchor
              and parent["valid_until"] == valid_until, "STAGE_PREPARE")
    stage, _ = x28_release.load(x28)
    sk = c.sealed(c.read(x27 / "manifest.json"), "release_sha")
    c.require(sk["model"] == x27_release.MODEL and sk["release_sha"] == stage["parent_release_sha"]
              and c.file_sha(x27 / SED_FILE) == sk["files"][SED_FILE], "STAGE_SK_SOURCE")
    store = ArtifactStore(output)
    for name, source in ((STAGE_FILE, x28 / STAGE_FILE), (SED_FILE, x27 / SED_FILE), (EVIDENCE_FILE, EVIDENCE_SOURCE)):
        store.write_bytes(name, source.read_bytes())
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "anchor": anchor, "valid_until": valid_until, "parent_model": PARENT_MODEL,
        "parent_release_sha": parent["release_sha"], "base_release_sha": parent["base_release_sha"],
        "files": {name: c.file_sha(output / name) for name in sorted(FILES)}, "columns": stage["columns"],
        "sk_columns": sk["sk_columns"], "weights": WEIGHTS, "stage_from": stage["release_sha"],
        "trained_through": stage["material"]["last"], "evidence_sha": _evidence(output / EVIDENCE_FILE),
        "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    store.write_json("manifest.json", record)
    load(output, record, dt.date.fromisoformat(valid_until) - dt.timedelta(days=1))
    return record


def load(folder, active, day):
    """Verify one half's bundle against its activation (or its own record); return (record, model)."""
    folder = Path(folder)
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    c.require(
        set(record) == FIELDS and record["schema"] == SCHEMA and record["model"] == MODEL
        and all(record[k] == active[k] for k in BIND) and record["parent_model"] == PARENT_MODEL
        and record["anchor"] <= day.isoformat() < record["valid_until"]
        and dt.date.fromisoformat(record["trained_through"]) <= day - dt.timedelta(days=8)
        and set(record["files"]) == FILES
        and all(c.file_sha(folder / name) == sha for name, sha in record["files"].items())
        and len(record["columns"]) == len(set(record["columns"])) == 156 and set(record["sk_columns"]) <= set(record["columns"])
        and not set(record["columns"]) & set(x27_release.sk_serving.SAME_RACE_ODDS)
        and record["weights"] == WEIGHTS and record["evidence_sha"] == _evidence(folder / EVIDENCE_FILE)
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "STAGE_RELEASE_BINDING",
    )
    return record, lgb.Booster(model_file=str(folder / STAGE_FILE))


# ---------------------------------------------------------------- serving
@contextlib.contextmanager
def capture(seen):
    """Inside: the rows the v24 foundation gives its trees (turf card, dirt rows) are kept in `seen`; nothing changes."""
    from scripts.jrdb_archive200 import stable_flat_exposure_specialist_release as v24
    from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as turf_runtime
    from scripts.stable_rollover221 import turf_extension

    direction, original = x27_release.direction, v24.predict

    def kept(function, part, frames):
        def call(frame, *args, **kwargs):
            frames.append((part, frame.copy()))
            return function(frame, *args, **kwargs)
        return call

    def predict(root, release, day, cutoff, rows, form, incumbent, **kwargs):
        frames = []
        with (patch.object(turf_runtime, "_forecasts", kept(turf_runtime._forecasts, "turf", frames)),
              patch.object(turf_extension, "_forecasts", kept(turf_extension._forecasts, "turf", frames)),
              patch.object(direction, "_mix", kept(direction._mix, "dirt", frames))):
            out = original(root, release, day, cutoff, rows, form, incumbent, **kwargs)
        tracks = set(rows.track_code.astype(int))
        c.require(sorted(p for p, _ in frames) == sorted(n for t, n in ((1, "turf"), (2, "dirt")) if t in tracks),
                  "STAGE_CAPTURE_CALLS")
        seen.append({"rows": rows, "form": form, "receipts": kwargs["history_receipts"], "frames": [f for _, f in frames]})
        return out

    with patch.object(v24, "predict", predict):
        yield


def scores(folder, record, model, seen, day, cutoff, kyi_member):
    """The stage's score per runner of the captured rows: (table, rows with the 156 columns, proof)."""
    from scripts.jrdb_archive200 import stable_forecast as forecast

    c.require(forecast.HISTORY_END == x27_release.SED_BASE_END, "STAGE_HISTORY_END_CHANGED")
    c.require(len(seen) == 1, "STAGE_CAPTURE_RUNS")
    source = seen[0]
    members = [m for m in forecast._recent(day - dt.timedelta(days=forecast.ability.LAG), cutoff)
               if m.day > forecast.HISTORY_END]
    receipts = {r["member_sha256"] for r in source["receipts"]
                if r.get("kind") == "SED" and not r.get("history_role") and r["data_date"] > forecast.HISTORY_END.isoformat()}
    c.require({x27_release.morning.reference(m)["member_sha256"] for m in members} == receipts, "STAGE_SED_NOT_THE_FORM_SOURCES")
    sk, sk_proof = x27_release.serving_sk(folder, record, day, cutoff, source["rows"], source["form"], kyi_member, members)
    joined = [x27_release.join_sk(frame, sk) for frame in source["frames"]]
    table, proof = x28_release.stage_scores(record, model, joined)
    rows = pd.concat([f[[*KEYS, *record["columns"]]] for f in joined], ignore_index=True)
    c.require(set(rows.race_id.astype(str)) == set(source["rows"].race_id.astype(str)) and len(rows) == len(source["rows"]),
              "STAGE_ROWS_DIFFER_FROM_CARD")
    return table, rows, {**proof, "sk": sk_proof}


def publish(root, active, parent, day, cutoff, seen, *, clock, kyi_member):
    """Write v34 for every race that has a v33 forecast and no v34 one (create-once; v33's files are only read).

    The scores are recorded per race first, so a run that stopped in between is completed by the next run."""
    folder = s.outcome_stage_path(root, day, "manifest").parent
    record, model = load(folder, active, day)
    c.require(parent["model_version"] == PARENT_MODEL == record["parent_model"]
              and parent["release_sha"] == record["parent_release_sha"], "STAGE_PARENT")
    base = s.artifact_root(root) / day.isoformat()
    store = ArtifactStore(base / MODEL)
    if seen:
        table, rows, proof = scores(folder, record, model, seen, day, cutoff, kyi_member)
        run = c.seal({**proof, "release_sha": record["release_sha"], "input_as_of": cutoff.isoformat()}, "run_sha")
        store.write_json(f"stage-runs/{run['run_sha']}.json", run)
        for race_id, mine in table.groupby("race_id", sort=False):
            path = store.path(f"stage/{race_id}.json")
            value = c.seal({
                "race_id": race_id, "race_date": day.isoformat(), "input_as_of": cutoff.isoformat(),
                "release_sha": record["release_sha"],
                "inputs_sha": x28_release._race_inputs_sha(rows.loc[mine.index], record["columns"]),
                "horses": [{"horse_id": h, "stage_score": float(v)}
                           for h, v in zip(mine.horse_id, mine.stage_score, strict=True)],
            }, "stage_record_sha")
            if (base / PARENT_MODEL / f"{race_id}.json").exists() and not path.exists():
                store.write_json(f"stage/{race_id}.json", value)
    written, missing, proofs = 0, [], {}
    for source in sorted((base / PARENT_MODEL).glob("*.json")):
        race_id, computed = source.stem, clock()
        if s.forecast_path(root, day, race_id, model=MODEL).exists():
            continue
        value = s.read_forecast(source, day, race_id, now=computed)
        if computed >= dt.datetime.fromisoformat(value["post_at"]):
            continue
        c.require(value["model_version"] == PARENT_MODEL and value["release_sha"] == record["parent_release_sha"],
                  "STAGE_PARENT_FORECAST")
        path = base / MODEL / "stage" / f"{race_id}.json"
        if not path.exists():
            missing.append(race_id)
            continue
        stage = c.sealed(c.read(path), "stage_record_sha")
        c.require(stage["race_id"] == race_id and stage["release_sha"] == record["release_sha"]
                  and stage["input_as_of"] == value["input_as_of"]
                  and sorted(h["horse_id"] for h in stage["horses"]) == sorted(h["horse_id"] for h in value["horses"]),
                  "STAGE_RECORD_DIFFERS_FROM_PARENT")
        out, stats = x28_release.displayed(record, pd.DataFrame(value["horses"]).assign(race_id=race_id),
                                           pd.DataFrame(stage["horses"]).assign(race_id=race_id))
        if value["input_sha"] not in proofs:
            raw = c.sealed(c.read(source.parent / "inputs" / f"{value['input_sha']}.json"), "input_sha")
            inputs = c.seal({
                **{k: v for k, v in raw.items() if k != "input_sha"}, "release_sha": record["release_sha"],
                "parent_model": PARENT_MODEL, "parent_release_sha": record["parent_release_sha"],
                "parent_input_sha": raw["input_sha"],
                "outcome_stage": {"stage_sha256": record["files"][STAGE_FILE], "weights": record["weights"],
                                  "scores": "stage/<race_id>.json"},
                "target_market_prices_used": False,
            }, "input_sha")
            store.write_json(f"inputs/{inputs['input_sha']}.json", inputs)
            proofs[value["input_sha"]] = inputs["input_sha"]
        new = c.seal({
            **{k: v for k, v in value.items() if k != "forecast_sha"}, "model_version": MODEL,
            "release_sha": record["release_sha"], "input_sha": proofs[value["input_sha"]], "computed_at": computed.isoformat(),
            "horses": [{**row, **{h: float(out.loc[i, h]) for h in HEADS}} for i, row in enumerate(value["horses"])],
        }, "forecast_sha")
        s.validate_forecast(new, day, race_id, now=computed)
        store.write_json(f"applied/{race_id}.json", c.seal({
            "race_id": race_id, "release_sha": record["release_sha"], "parent_forecast_sha": value["forecast_sha"],
            "stage_record_sha": stage["stage_record_sha"], "forecast_sha": new["forecast_sha"],
            "kept_as_parent": bool(stats["races_kept_as_parent"]),
        }, "applied_sha"))
        store.write_json(f"{race_id}.json", new)
        written += 1
    c.require(not missing, "STAGE_RECORD_MISSING")
    return written


def publish_through(publish_parent, root, active, parent, day, cutoff, *, clock, kyi_member):
    """The generator's entry: v33's own publication first (unchanged), then v34 on top of what it wrote."""
    seen = []
    with capture(seen):
        result = publish_parent()
    try:
        written = publish(root, active, parent, day, cutoff, seen, clock=clock, kyi_member=kyi_member)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise
    except Exception as error:  # e.g. a LightGBM error: the scheduler only expects the kinds above
        raise RuntimeError(f"STAGE_PUBLISH_FAILED: {type(error).__name__}") from error
    return {**result, "status": "STABLE_FORECAST_READY" if written else result["status"],
            "races_written": written, "parent_races_written": result["races_written"]}
