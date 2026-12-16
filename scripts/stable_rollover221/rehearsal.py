"""221 J1d: H25・O9 の配布物を、2026-07 起点の部品で組んで、保存済みの朝の入力で今の版(v17・v8)と照合する。

本番には触らない。書き込みは `--output` の下だけ。

- stage:2026-07 起点の部品で H25・O9 の一式を写しの置き場に作る。
  - 平地:芝は延長の一式(`turf_extension`)、ダートは束から学習した 2026-07 起点のダート(`dirt_fit` の出力)。
  - 障害:束から学習した 2026-07 起点の学習の出力(`packet parity` の出力)。
- replay:保存済みの朝の収集と、その日の予測と同じ時刻で、本番の `stable_forecast.publish` をそのまま走らせる。
  - v17 の土台(`stable_flat_annual_release.predict`)と v8(`stable_obstacle_halfyear_release.predict`)の呼び出しで、
    本番の計算と H25・O9 の計算を両方行い、確率のビット一致と証明の一致を確かめてから、H25・O9 の値を先へ流す。
  - 書かれた予測(v17・v16 以下、v8・v7 以下)を、保存済みの予測と比べる(3 つの確率・入力の sha・release_sha)。

検査の口を替えるところ(照合のときだけ。本番の検査は弱めない。日付の付け替えはしない):
- H25・O9 の起点 `ANCHOR` を 2027-01-01 から 2026-07-01 に替える(部品が 2026-07 起点だから)。
- 芝の延長の使える期間を、延長の記録の 2027-01-01〜07-01 から、学習の期間 2026-07-01〜2027-01-01 に替える
  (延長の記録の検査そのものは、本物の記録で全部通したあとに替える)。
- 平地の振り分けを v17 に固定する(12 月は v24 が選ばれ、v17 はその途中で作られる)。影の部品は呼ばない。
- 予測の書き込み先を `--output` の下に替える(既存の置き場だと、作り済みとして計算が飛ばされる)。

    live/.venv/bin/python -m scripts.stable_rollover221.rehearsal stage --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_rollover221.rehearsal replay --staged <stage の出力> --day 2026-12-13 --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_flat_annual_release as v17
from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8
from scripts.jrdb_morning184 import common as c

from . import h25_release, o9_release, turf_extension

ROOT = forecast.ROOT
SCRATCH = Path("/private/tmp/claude-501/s/218190678288/scratchpad/r221")
EXTENSION = SCRATCH / "h25-staging-v2/turf"
DIRT_2026_07 = SCRATCH / "dirt-fit-202607-v3"
DIRT_CHECK_2026_07 = SCRATCH / "dirt-fit-202607-v3-check/check.json"
OBSTACLE_2026_07 = SCRATCH / "parity-202607-v5"
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"
REHEARSAL_ANCHOR = "2026-07-01"
EXTENSION_FIELDS = ("extension_sha", "trained_period", "valid_window")
# Proof keys allowed to differ between O9 and v8 (the new training report; the model bytes are compared).
OBSTACLE_PROOF_DIFFERENCES = {"foundation_training_sha"}
FLAT_VERSIONS = {
    serving.FLAT_ANNUAL_MODEL, serving.TURF_CLOCK_PROFILE_MODEL, serving.TURF_CONNECTION_MODEL,
    serving.TURF_MATCHUP_AMPLIFIED_MODEL, serving.FLAT_RECENT_TEACHER_MODEL, serving.DIRT_OPPONENT_WEIGHT_MODEL,
    serving.DIRT_OPPONENT_MODEL, serving.TURF_CLOCK_MODEL, serving.DIRT_PACE_MODEL, serving.DIRT_DRAW_MODEL,
    serving.TURF_IDENTITY_MODEL, serving.SEASON_MODEL, serving.DISTANCE_MODEL, serving.SURFACE_MODEL,
    serving.TURF_MODEL, serving.REFINED_MODEL,
}


def _rehearsal_extension(original):
    def verify(directory):
        manifest, paths, record = original(directory)  # the real extension record, fully checked
        trained = record["trained_period"]
        return manifest, paths, {**record, "valid_from": trained["anchor"], "valid_until": trained["next_anchor"]}

    return verify


@contextlib.contextmanager
def rehearsal_anchor():
    """The two rehearsal-only check substitutions (anchor and the turf extension's window)."""
    with (
        patch.object(h25_release, "ANCHOR", REHEARSAL_ANCHOR),
        patch.object(o9_release, "ANCHOR", REHEARSAL_ANCHOR),
        patch.object(turf_extension, "verify_extension", _rehearsal_extension(turf_extension.verify_extension)),
    ):
        yield


def _now(day):
    return dt.datetime.combine(day, dt.time(7, 0), serving.JST)


def stage(output, *, extension=EXTENSION, dirt_dir=DIRT_2026_07, dirt_check=DIRT_CHECK_2026_07,
          obstacle=OBSTACLE_2026_07):
    output = Path(output).resolve()
    parent = serving.turf_clock_profile_activation(ROOT, now=_now(dt.date(2026, 12, 13)))
    c.require(parent is not None, "REHEARSAL_PARENT_V16")
    with rehearsal_anchor():
        flat = h25_release.prepare(
            ROOT, output / "h25", parent, extension_dir=extension, dirt_dir=dirt_dir, dirt_check=dirt_check,
        )
        obstacle_path = o9_release.prepare(output / "o9", training_dir=obstacle)
    return {"h25": str(flat), "o9": str(obstacle_path)}


def _saved(day, model):
    folder = serving.forecast_path(ROOT, day, "202601010101", model=model).parent
    return {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}


def _bits(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def replay(staged, day, output):
    staged, output = Path(staged).resolve(), Path(output).resolve()
    c.require(not output.exists(), "REHEARSAL_OUTPUT_EXISTS")  # an existing forecast would skip its computation
    store = ArtifactStore(output)
    tmp_root = store.path("root")
    settings = c.sealed(c.read(SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(
        collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
        "REHEARSAL_COLLECTION_NOT_PROVEN",
    )
    saved_v17 = _saved(day, serving.FLAT_ANNUAL_MODEL)
    as_of = {item["input_as_of"] for item in saved_v17.values()}
    c.require(len(as_of) == 1, "REHEARSAL_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    checks = {"flat": [], "obstacle": []}
    original_forecast_path = serving.forecast_path
    original_flat, original_obstacle = v17.predict, v8.predict

    def forecast_path(root, day_, race_id, *, model=serving.MODEL):
        return original_forecast_path(tmp_root, day_, race_id, model=model)

    def flat_release_for(root, day_, *, now):
        return serving.flat_annual_activation(root, now=now)

    def no_shadow(name, package=None):
        raise RuntimeError("shadow components are not run in the rehearsal")

    def flat(root, release, day_, cutoff, rows, form, incumbent, *, history_receipts):
        expected, proof = original_flat(
            root, release, day_, cutoff, rows, form, incumbent, history_receipts=history_receipts,
        )
        stock = serving.turf_clock_profile_activation(ROOT, now=now)
        selected = c.sealed(c.read(staged / "h25/manifest.json"), "release_sha")
        record, folder = h25_release.load(root, selected, stock, folder=staged / "h25")
        got, ours = h25_release.predict(
            root, record, day_, cutoff, rows, form, incumbent, history_receipts=history_receipts, folder=folder,
        )
        turf_ours = {k: v for k, v in ours["turf"].items() if k not in (*EXTENSION_FIELDS, "projection_sha", "proof_sha")}
        turf_theirs = {k: v for k, v in proof["turf"].items() if k not in ("projection_sha", "proof_sha")}
        keep = ("model", "date", "cutoff", "formal_history_lag_days", "dirt_race_predictions", "same_day_odds_used")
        checks["flat"].append({
            "rows": len(rows),
            "races": int(rows.race_id.nunique()),
            "turf_rows": int(rows.track_code.eq(1).sum()),
            "dirt_rows": int(rows.track_code.eq(2).sum()),
            "probabilities_bitwise": _bits(got, expected),
            "turf_proof_equal_without_extension_fields": turf_ours == turf_theirs,
            "turf_extension_fields": {k: ours["turf"].get(k) for k in EXTENSION_FIELDS},
            "dirt_receipt_equal_except_binding": {k: ours["dirt"][k] for k in keep} == {k: proof["dirt"][k] for k in keep},
        })
        return got, proof

    def obstacle(root, release, rows, day_, cutoff, *, directory=None):
        expected, proof = original_obstacle(root, release, rows, day_, cutoff, directory=directory)
        record = c.sealed(c.read(staged / "o9/manifest.json"), "release_sha")
        got, ours = o9_release.predict(root, record, rows, day_, cutoff, directory=staged / "o9")
        differ = sorted(k for k in set(ours) | set(proof) if ours.get(k) != proof.get(k))
        # Every stage of the chain (foundation v1 slot, then the v2-v7 overlays), not only the last.
        stages = {}
        for name, loaded in (
            ("v8", v8.verify_release(root, release, directory=directory)),
            ("o9", o9_release.verify_release(root, record, directory=staged / "o9")),
        ):
            features, first = v8._foundation(root, loaded, rows, day_, cutoff)
            stages[name] = v8._chain(root, loaded, rows, day_, cutoff, features, first)
        by_stage = [
            {
                "stage": i,
                "probabilities_bitwise": _bits(a.probabilities, b.probabilities),
                "proof_keys_differing": sorted(
                    k for k in set(a.proof) | set(b.proof) if a.proof.get(k) != b.proof.get(k)
                ),
            }
            for i, (a, b) in enumerate(zip(stages["o9"], stages["v8"], strict=True), 1)
        ]
        checks["obstacle"].append({
            "rows": len(rows),
            "races": int(rows.race_id.nunique()),
            "probabilities_bitwise": _bits(got, expected),
            "proof_keys_differing": differ,
            "stages": by_stage,
        })
        return got, proof

    with (
        rehearsal_anchor(),
        patch.object(serving, "forecast_path", forecast_path),
        patch.object(serving, "release_for", flat_release_for),
        patch.object(forecast, "import_module", no_shadow),
        patch.object(v17, "predict", flat),
        patch.object(v8, "predict", obstacle),
    ):
        result = forecast.publish(
            day, collection.parent, clock=lambda: now, runs=Path(settings["artifact_root"]),
        )
    compared = {}
    written_root = serving.artifact_root(tmp_root) / day.isoformat()
    for folder in sorted(p for p in written_root.iterdir() if p.is_dir()):
        saved = _saved(day, folder.name)
        rows = {"races": 0, "horses_equal": 0, "input_sha_equal": 0, "release_sha_equal": 0, "missing_saved": 0}
        for path in sorted(folder.glob("*.json")):
            ours = json.loads(path.read_text())
            theirs = saved.get(path.stem)
            rows["races"] += 1
            if theirs is None:
                rows["missing_saved"] += 1
                continue
            rows["horses_equal"] += ours["horses"] == theirs["horses"]
            rows["input_sha_equal"] += ours["input_sha"] == theirs["input_sha"]
            rows["release_sha_equal"] += ours["release_sha"] == theirs["release_sha"]
        rows["saved_races"] = len(saved)
        compared[folder.name] = rows
    saved_root = serving.artifact_root(ROOT) / day.isoformat()
    expected_models = {
        p.name for p in saved_root.iterdir()
        if p.is_dir() and (p.name in FLAT_VERSIONS or p.name in serving.OBSTACLE_MODELS)
    }
    failures = []
    if set(compared) != expected_models:
        failures.append({"models": sorted(set(compared) ^ expected_models)})
    for name, item in compared.items():
        if not (item["races"] == item["saved_races"] == item["horses_equal"] == item["input_sha_equal"]
                == item["release_sha_equal"] and item["missing_saved"] == 0 and item["races"] > 0):
            failures.append({"model": name, **item})
    if len(checks["flat"]) != 1 or not all(
        x["probabilities_bitwise"] and x["turf_proof_equal_without_extension_fields"]
        and x["dirt_receipt_equal_except_binding"] for x in checks["flat"]
    ):
        failures.append({"flat_foundation": checks["flat"]})
    if (bool(checks["obstacle"]) != (serving.OBSTACLE_HALFYEAR_MODEL in expected_models)) or not all(
        x["probabilities_bitwise"] and set(x["proof_keys_differing"]) <= OBSTACLE_PROOF_DIFFERENCES
        and len(x["stages"]) == 7
        and all(s["probabilities_bitwise"] and not s["proof_keys_differing"] for s in x["stages"])
        for x in checks["obstacle"]
    ):
        failures.append({"obstacle_foundation": checks["obstacle"]})
    report = c.seal(
        {
            "schema": "stable-rollover221-rehearsal-v1",
            "accepted": not failures,
            "failures": failures,
            "day": day.isoformat(),
            "now": now.isoformat(),
            "staged": {k: c.file_sha(staged / k / "manifest.json") for k in ("h25", "o9")},
            "publish": result,
            "foundation_checks": checks,
            "written_vs_saved": compared,
            "substitutions": [
                f"H25/O9 ANCHOR -> {REHEARSAL_ANCHOR}",
                "turf extension window -> its trained period (after the real record is verified)",
                "flat route fixed to v17; shadow components not run",
                "forecast output redirected under --output",
            ],
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    c.require(not failures, f"REHEARSAL_NOT_ACCEPTED: {path}")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("replay")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--day", type=dt.date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == "stage":
        print(stage(args.output))
    else:
        print(replay(args.staged, args.day, args.output))


if __name__ == "__main__":
    main()
