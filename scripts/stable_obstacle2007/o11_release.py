"""229: 2027 年前半の障害の版 O11(`jrdb-stable-pl-obstacle-k-stage-2027h1-v11`)の一式と予測(本番には触らない)。

O11 = O10 の土台(K 入り)の出力 → 補正の段(`o11_stage`・3 本)→ v8 の v2〜v7 の補正(`v8._chain`・書き換えない)。
第 2 段(`stable_base1999.obstacle_stage_display`)で画面の値の段まで確かめたのと同じ順。

- 一式:段の木 3 本(win.txt・top2.txt・top3.txt)と manifest。親は O10(installed の O10 の release_sha と結ぶ)。
  段は O10 の土台と同じ 132 列を読む(O10 の model-inputs と一致することを検査する)。
- 学習の材料(prepare のときだけ読む研究の成果物):O10 と同じ作りの土台(K 入り・2007 年からの表・学習も 2007 年から)の
  「起点より前だけで学習した予測」と着順。各半期の土台の学習の終わりが、その半期の始まりより前であることを確かめる。
- 土台の計算:`o10_release._foundation` は木に渡す 132 列を外に返さないので、同じ手順をここに写す(`_foundation`)。
  O10 の土台の値とビット一致することは J9 の再生(照合 3)で確かめる。

    live/.venv/bin/python -m scripts.stable_obstacle2007.o11_release prepare --parent <O10 の一式> --output <空>
    live/.venv/bin/python -m scripts.stable_obstacle2007.o11_release stage --parent <2026-07 起点の O10> --output <空>
    live/.venv/bin/python -m scripts.stable_obstacle2007.o11_release check1
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import o10_release, o11_stage

v8, common, serving, src = o10_release.v8, o10_release.common, o10_release.serving, o10_release.src
v1, v3, inputs, Stage = o10_release.v1, o10_release.v3, o10_release.inputs, o10_release.Stage
ROOT, KEYS = o10_release.ROOT, o10_release.KEYS
MODEL = "jrdb-stable-pl-obstacle-k-stage-2027h1-v11"
PARENT_MODEL = o10_release.MODEL
FILES = ("win.txt", "top2.txt", "top3.txt")
HEAD_FILES = dict(zip(o11_stage.HEADS, FILES, strict=True))
EVIDENCE = {
    "stage1": {"report": ROOT / "artifacts/stable-obstacle1999/stage/confirm-2011-2017-v1/report.json",
               "ledger": "confirm-stable-obstacle-2011-2017-obstacle-stage-small-place",
               "protocol_sha": "822c545f945966b4f546f30f713b7e51760452349949e12102929fd87123405d"},
    "stage2": {"report": ROOT / "artifacts/stable-obstacle2007/stage-display/stage2-v1/report.json",
               "ledger": "stage2-obstacle-stage-small-place-2019-2020",
               "protocol_sha": "e5bb3229df3faf323258fe8282a155ce2359c292a40bb40b6177eb5023f3bc57"},
}
MATERIAL_FOLDERS = (ROOT / "artifacts/stable-obstacle2007/stage-display/material-v1",
                    ROOT / "artifacts/stable-obstacle2007/develop/runs/k-v1")
CODE = ("scripts/stable_obstacle2007/o11_release.py", "scripts/stable_obstacle2007/o11_stage.py",
        "scripts/stable_base2007/second_stage.py")
MATERIAL_UNTIL = "2027-01"  # halves before this one (all saved halves: 2009-01 .. 2026-07)


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    return {p: common.file_sha(ROOT / p) for p in CODE}


def _sealed(path, field):
    return v8._read(Path(path), field)


def _evidence():
    out = {}
    for name, item in EVIDENCE.items():
        report = _sealed(item["report"], "report_sha")
        verdict = report["verdict"] if name == "stage2" else report["result"]["verdict_development_only"]
        common.require(report["protocol_sha"] == item["protocol_sha"]
                       and verdict == ("NO_HARM" if name == "stage2" else "IMPROVES"), f"O11_{name.upper()}_EVIDENCE")
        out[name] = {"report_sha": report["report_sha"], "ledger": item["ledger"], "protocol_sha": item["protocol_sha"]}
    return out


def material(until=MATERIAL_UNTIL):
    """The stage's training rows (prepare and check1 only): the foundation's predictions with labels and inputs."""
    from scripts.stable_base1999 import obstacle_stage_display as display  # research data; never at serving time

    data, columns = display.frame()
    fits = {**json.loads((MATERIAL_FOLDERS[0] / "receipt.json").read_text())["fits"],
            **json.loads((MATERIAL_FOLDERS[1] / "report.json").read_text())["fits"]}
    halves = sorted(data.half.unique())
    common.require(sorted(k[:7] for k in fits) == halves
                   and all(fits[f"{h}-01"]["trained"][1] < f"{h}-01" for h in halves), "O11_MATERIAL_LEAK")
    data = data.loc[data.half.lt(until)].reset_index(drop=True)
    return data, columns


def _digest(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()


def prepare(output, *, parent_dir, until=MATERIAL_UNTIL):
    parent_dir = Path(parent_dir).resolve()
    parent = _sealed(parent_dir / "manifest.json", "release_sha")
    common.require(parent["model"] == PARENT_MODEL, "O11_PARENT_MODEL")
    spec = common.read(parent_dir / "model-inputs.json")
    data, columns = material(until)
    common.require(columns == spec["numeric"], "O11_STAGE_INPUTS_DIFFER_FROM_O10")
    common.require(data.race_date.max() < parent["period"]["anchor"], "O11_MATERIAL_AFTER_ANCHOR")
    models = o11_stage.fit(data, columns)
    store = ArtifactStore(Path(output).resolve())
    for head, name in HEAD_FILES.items():
        store.write_bytes(name, models[head].model_to_string().encode())
    folder = Path(output).resolve()
    manifest = common.seal({
        "model": MODEL, "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"],
        "base_release_sha": parent["base_release_sha"], "source": "jrdb", "track_code": 3,
        "model_year": parent["model_year"], "period": parent["period"], "training_cutoff": parent["training_cutoff"],
        "columns": columns, "weights": o11_stage.WEIGHTS, "rounds": o11_stage.ROUNDS, "params": o11_stage.PARAMS,
        "material": {"halves": sorted(data.half.unique()), "rows": len(data), "races": int(data.race_id.nunique()),
                     "through": data.race_date.max(), "digest": _digest(data[["race_id", "horse_id", *o11_stage.HEADS,
                                                                               *o11_stage.LABELS]])},
        "evidence": _evidence(), "order": "foundation -> stage -> v2-v7 (the stage-2 form)",
        "target_market_prices_used": False, "code_sha": _code_pins(),
        "files": {name: common.file_sha(folder / name) for name in FILES},
    }, "release_sha")
    path = store.write_json("manifest.json", manifest)
    verify(ROOT, manifest, directory=folder, parent_directory=parent_dir)
    return path


def verify(root, release, *, directory=None, parent_directory=None):
    """O11 and its parent O10 (installed folders unless given). Returns (O10's loaded release, O10 record, models)."""
    root = Path(root).resolve()
    folder = release_path(root).parent if directory is None else Path(directory).resolve()
    parent_folder = (o10_release.release_path(root).parent if parent_directory is None
                     else Path(parent_directory).resolve())
    common.require(
        _sealed(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL and release["parent_model"] == PARENT_MODEL
        and release["track_code"] == 3 and release["target_market_prices_used"] is False
        and release["weights"] == o11_stage.WEIGHTS and release["rounds"] == o11_stage.ROUNDS
        and release["params"] == json.loads(json.dumps(o11_stage.PARAMS))
        and release["code_sha"] == _code_pins()
        and set(release["files"]) == set(FILES)
        and all(common.file_sha(folder / n) == release["files"][n] for n in FILES),
        "O11_RELEASE_CONTRACT",
    )
    parent = _sealed(parent_folder / "manifest.json", "release_sha")
    loaded = o10_release.verify_release(root, parent, directory=parent_folder)
    common.require(
        parent["release_sha"] == release["parent_release_sha"] and parent["base_release_sha"] == release["base_release_sha"]
        and parent["period"] == release["period"] and loaded.specification["numeric"] == release["columns"],
        "O11_PARENT_RELEASE",
    )
    models = {head: lgb.Booster(model_file=str(folder / name)) for head, name in HEAD_FILES.items()}
    common.require(all(m.feature_name() == release["columns"] for m in models.values()), "O11_STAGE_FEATURES")
    return loaded, parent, models


def _foundation(root, loaded, rows, day, cutoff, kyi_member):
    """o10_release._foundation (with K), also returning the inputs the foundation tree read."""
    folder = v1._verified_release(root, loaded.base)
    archive = v1._manifest_file(folder, loaded.base, "history.parquet")
    history, formal = src.production_history(
        root, day, cutoff, pd.read_parquet(archive, columns=src.HISTORY),
        archive_ready_at=dt.datetime.fromisoformat(loaded.base["archive_ready_at"]),
    )
    clocks = v8._clock_history(root, day, cutoff, loaded.clock_archive, formal)
    card = rows.assign(carried_weight=pd.to_numeric(rows.carried_weight, errors="raise"))
    features = src.project(card, history)
    common.require(features[KEYS].equals(card[KEYS].reset_index(drop=True)), "OBSTACLE_HALFYEAR_PROJECTED_ROSTER")
    enriched = inputs.original.RouteHistory(history).project(features)
    enriched = inputs._kyi(enriched, card)
    clock_values = v3.clock.project(enriched, clocks)[:, v3.RECIPE["clock_version"]]
    enriched = enriched.assign(**dict(zip(inputs.CLOCK, clock_values.T, strict=True)))
    enriched = pd.concat([enriched, inputs._collateral(enriched, history)], axis=1)
    proof = {
        "previous_runs_sha": loaded.base["files"][archive.name],
        "recent_formal_sed": formal,
        "projector_sha": loaded.base["code_sha"][str(Path(src.__file__).relative_to(ROOT))],
    }
    k, reference = o10_release._k(enriched, day, cutoff, kyi_member)
    enriched = pd.concat([enriched.reset_index(drop=True), k], axis=1)
    proof["kyi"] = reference
    proof["k_rows_found"] = int(k.notna().any(axis=1).sum())
    common.require(
        enriched[KEYS].equals(features[KEYS]) and all(name in enriched for name in loaded.specification["numeric"]),
        "OBSTACLE_HALFYEAR_FEATURE_CONTRACT",
    )
    probability = v1._probabilities(loaded.model, enriched, loaded.specification)
    return features, Stage(probability, proof), enriched


def staged_values(release, models, first, enriched, rows, weights=None):
    score = o11_stage.scores(models, enriched.assign(race_id=rows.race_id.to_numpy()), release["columns"])
    values, counts = o11_stage.apply(first.probabilities, rows.race_id.to_numpy(), score, weights)
    digest = hashlib.sha256(np.stack([score[h] for h in o11_stage.HEADS], axis=1).tobytes()).hexdigest()
    return values, {"stage_release_sha": release["release_sha"], "stage_weights": weights or o11_stage.WEIGHTS,
                    "stage_scores_sha": digest, **{f"stage_{k}": v for k, v in counts.items()}}


@threadpool_limits.wrap(limits=1)
def predict(root, release, rows, day, cutoff, *, kyi_member, directory=None, parent_directory=None, weights=None,
            capture=None):
    """O11 = the K foundation -> the stage -> v8's v2-v7 chain (unchanged)."""
    root = Path(root).resolve()
    loaded, parent, models = verify(root, release, directory=directory, parent_directory=parent_directory)
    v8._scope(parent, rows, day, cutoff)
    features, first, enriched = _foundation(root, loaded, rows, day, cutoff, kyi_member)
    values, stage_proof = staged_values(release, models, first, enriched, rows, weights)
    if capture is not None:
        capture.update(foundation=first.probabilities, staged=values)
    corrected = v8._chain(root, loaded, rows, day, cutoff, features, Stage(values, {**first.proof, **stage_proof}))[-1]
    return corrected.probabilities, {
        **corrected.proof,
        "correction_reference_release_sha": loaded.parent["release_sha"],
        "foundation_release_sha": parent["release_sha"],
        "foundation_training_sha": parent["foundation_training_sha"],
        "foundation_model_sha": parent["files"]["model.txt"],
        "foundation_input_spec_sha": parent["files"]["model-inputs.json"],
        "foundation_anchor": parent["period"]["anchor"],
        "k_columns": len(o10_release.K_COLUMNS),
    }


# --- checks and the rehearsal parts (nothing written to production) ---

REHEARSAL_UNTIL = "2026-07"


@contextlib.contextmanager
def rehearsal_anchor():
    with o10_release.rehearsal_anchor():
        yield


def stage(output, *, parent_dir):
    """O11 for the 2026-07 rehearsal (on the 2026-07 O10 parts; material before 2026-07 only)."""
    with rehearsal_anchor():
        return prepare(output, parent_dir=parent_dir, until=REHEARSAL_UNTIL)


def check1():
    """The production functions give the stage-2 values (2019-2020, fitted half by half on the earlier material)."""
    from scripts.stable_base1999 import obstacle_stage_display as display

    data, columns = material()
    out = {}
    for half in ("2019-01", "2019-07", "2020-01", "2020-07"):
        models = o11_stage.fit(data.loc[data.half.lt(half)], columns)
        part = data.loc[data.half.eq(half)].reset_index(drop=True)
        score = o11_stage.scores(models, part, columns)
        values, counts = o11_stage.apply(part[list(o11_stage.HEADS)].to_numpy(float), part.race_id.to_numpy(), score)
        frozen = pd.read_parquet(display.FOUNDATION / f"predictions/{half}-01.parquet")
        common.require(frozen[["race_id", "horse_id"]].equals(part[["race_id", "horse_id"]]), "O11_CHECK1_ROWS")
        gap = np.abs(values - frozen[list(o11_stage.HEADS)].to_numpy(float)).max(axis=0)
        sums = pd.DataFrame(values, columns=list(o11_stage.HEADS)).groupby(part.race_id.to_numpy()).sum()
        out[half] = {"rows": len(part), "max_gap": [float(g) for g in gap], **counts,
                     "sum_error": [float(np.abs(sums[h] - (i + 1)).max()) for i, h in enumerate(o11_stage.HEADS)]}
    ok = all(max(v["max_gap"]) == 0.0 for v in out.values())
    return {"accepted": ok, "by_half": out}


def _bits(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


ZERO = dict.fromkeys(o11_stage.HEADS, 0.0)


def rehearse(staged, parent_staged, day, output):
    """On a saved morning (照合 2・3 の値の側): the publish runs as saved (v8 written and compared with what was saved);
    beside each v8 call, O10 and O11 are computed from the same rows and the day's KYI:
    the O11 foundation equals O10's bit for bit, O11 with weight 0 equals O10 bit for bit (final values and proof),
    O11 is finite, ordered, the same under moved JRA odds, and differs from O10."""
    from scripts.jrdb_archive200 import stable_forecast as forecast
    from scripts.jrdb_morning184 import common as c
    from scripts.stable_rollover221 import rehearsal as r221

    staged, parent_staged, output = (Path(p).resolve() for p in (staged, parent_staged, output))
    common.require(not output.exists(), "O11_REHEARSAL_OUTPUT_EXISTS")
    store = ArtifactStore(output)
    tmp_root = store.path("root")
    settings = c.sealed(c.read(r221.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    common.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
                   "O11_REHEARSAL_COLLECTION_NOT_PROVEN")
    saved_v8 = r221._saved(day, serving.OBSTACLE_HALFYEAR_MODEL)
    as_of = {item["input_as_of"] for item in saved_v8.values()}
    common.require(len(as_of) == 1, "O11_REHEARSAL_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    record = c.sealed(c.read(staged / "manifest.json"), "release_sha")
    parent = c.sealed(c.read(parent_staged / "manifest.json"), "release_sha")
    captured, checks, seconds = {}, [], []
    original_publish, original_v8 = forecast._publish_obstacle, v8.predict
    original_forecast_path = serving.forecast_path
    where = {"directory": staged, "parent_directory": parent_staged}

    def forecast_path(root, day_, race_id, *, model=serving.MODEL):
        return original_forecast_path(tmp_root, day_, race_id, model=model)

    def publish_obstacle(day_, rows, posts, declared, members, cutoff, now_, clock, *, selected=None):
        captured["members"] = members
        return original_publish(day_, rows, posts, declared, members, cutoff, now_, clock, selected=selected)

    def obstacle(root, release, rows, day_, cutoff, *, directory=None):
        expected, proof = original_v8(root, release, rows, day_, cutoff, directory=directory)
        kyi = captured["members"].get("KYI")
        o10, o10_proof = o10_release.predict(root, parent, rows, day_, cutoff, kyi_member=kyi, directory=parent_staged)
        loaded = o10_release.verify_release(root, parent, directory=parent_staged)
        _, o10_first = o10_release._foundation(root, loaded, rows, day_, cutoff, kyi)
        seen = {}
        started = dt.datetime.now(dt.UTC)
        got, ours = predict(root, record, rows, day_, cutoff, kyi_member=kyi, capture=seen, **where)
        seconds.append((dt.datetime.now(dt.UTC) - started).total_seconds())
        zero, zero_proof = predict(root, record, rows, day_, cutoff, kyi_member=kyi, weights=ZERO, **where)
        moved, _ = predict(root, record, rows.assign(**o10_release.v7.PRICE_MUTATION), day_, cutoff,
                           kyi_member=kyi, **where)
        same_keys = {k for k in o10_proof if k in zero_proof and k != "foundation_release_sha"}
        checks.append({
            "rows": len(rows), "races": int(rows.race_id.nunique()),
            "foundation_equals_o10": _bits(seen["foundation"], o10_first.probabilities),
            "weight0_equals_o10": _bits(zero, o10),
            "weight0_proof_equal_on_o10_keys": all(zero_proof[k] == o10_proof[k] for k in same_keys)
            and set(o10_proof) - set(zero_proof) == set(),
            "o11_finite_and_ordered": bool(np.isfinite(got).all() and (got[:, 0] <= got[:, 1] + 1e-12).all()
                                           and (got[:, 1] <= got[:, 2] + 1e-12).all()),
            "o11_odds_invariant": _bits(got, moved),
            "stage_moved_foundation": not _bits(seen["staged"], seen["foundation"]),
            "o11_minus_o10_mean_abs": [float(x) for x in np.abs(got - o10).mean(axis=0)],
            "stage_proof": {k: v for k, v in ours.items() if k.startswith("stage_")},
            "k_rows_found": ours.get("k_rows_found"),
        })
        return expected, proof

    with (
        rehearsal_anchor(),
        patch.object(serving, "forecast_path", forecast_path),
        patch.object(forecast, "import_module", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no shadow"))),
        patch.object(forecast, "_publish_obstacle", publish_obstacle),
        patch.object(v8, "predict", obstacle),
    ):
        result = forecast.publish(day, collection.parent, clock=lambda: now, runs=Path(settings["artifact_root"]))
    written = serving.artifact_root(tmp_root) / day.isoformat() / serving.OBSTACLE_HALFYEAR_MODEL
    same = {p.stem: json.loads(p.read_text())["horses"] == saved_v8.get(p.stem, {}).get("horses")
            for p in sorted(written.glob("*.json"))} if written.exists() else {}
    failures = []
    keys = ("foundation_equals_o10", "weight0_equals_o10", "weight0_proof_equal_on_o10_keys",
            "o11_finite_and_ordered", "o11_odds_invariant", "stage_moved_foundation")
    if not checks or not all(all(x[k] for k in keys) and x["k_rows_found"] == x["rows"] for x in checks):
        failures.append({"checks": checks})
    if not same or not all(same.values()) or set(same) != set(saved_v8):
        failures.append({"v8_written_vs_saved": same})
    report = common.seal({
        "schema": "stable-obstacle2007-o11-rehearsal-v1", "accepted": not failures, "failures": failures,
        "day": day.isoformat(), "now": now.isoformat(), "staged_manifest_sha": common.file_sha(staged / "manifest.json"),
        "parent_manifest_sha": common.file_sha(parent_staged / "manifest.json"),
        "checks": checks, "o11_seconds": seconds, "v8_written_vs_saved": same, "publish_status": str(result)[:2000],
        "substitutions": [f"O10 ANCHOR -> {o10_release.REHEARSAL_ANCHOR}", "forecast output redirected under --output",
                          "shadow components not run"],
    }, "report_sha")
    path = store.write_json("report.json", report)
    common.require(not failures, f"O11_REHEARSAL_NOT_ACCEPTED: {path}")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("prepare", "stage"):
        a = sub.add_parser(name)
        a.add_argument("--parent", type=Path, required=True)
        a.add_argument("--output", type=Path, required=True)
    sub.add_parser("check1")
    r = sub.add_parser("rehearse")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--parent", type=Path, required=True)
    r.add_argument("--day", type=date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "prepare":
        print(prepare(a.output, parent_dir=a.parent))
    elif a.action == "stage":
        print(stage(a.output, parent_dir=a.parent))
    elif a.action == "rehearse":
        print(rehearse(a.staged, a.parent, a.day, a.output))
    else:
        print(json.dumps(check1(), indent=1))


if __name__ == "__main__":
    main()
