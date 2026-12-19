"""225: 2027 年前半の障害の版 O10(`jrdb-stable-pl-obstacle-k-2027h1-v10`)の配布物と予測(本番には触らない)。

O9(`stable_rollover221/o9_release.py`)と同じ形で、障害の土台の木を K 入り(75 列 + K 57 列)に替える。
v2〜v7 の補正は v8 の `_chain` をそのまま呼ぶ(書き換えない)。

O9 との違い:
- 名前・起点の定数・コードの固定。
- 学習の検査:O10 の学習(`o10_training.train`)と、その土台にした O9 型の学習の両方を封印つきで持ち、結びつきを確かめる
  (T1 = K を足さない学習が土台の model とバイト一致したこと)。
- 過去の証拠:第 1 段(2011〜14 年・IMPROVES)と第 2 段(2019〜20 年・補正の後で NO_HARM)の報告を写して持つ。
- 土台の計算:v8 の `_foundation` は model を中で呼ぶので K をはさめない。同じ手順の写し(`_foundation`)で、
  `_probabilities` の直前にその日の朝の KYI から `sk_serving.k_rows` で作った K をつなぐ。
  K を入れない呼び方(`with_k=False`)は v8 の `_foundation` と同じ計算で、照合(`rehearse`)で 7 段ともビット一致を確かめる。
- 名前に odds を含む列は、K の JRDB の基準オッズ 2 列(前日の JRDB の予想・JRA の市場のオッズではない)だけを許す。
  JRA のオッズを書き換えても予測が変わらないことは照合で確かめる。

    live/.venv/bin/python -m scripts.stable_obstacle2007.o10_release prepare --training <o10_training の出力> --base <O9 型の学習の出力> --output <空>
    live/.venv/bin/python -m scripts.stable_obstacle2007.o10_release rehearse --staged <2026-07 起点で prepare した出力> --day 2026-12-13 --output <空>
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import morning_dataset as morning
from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.stable_base2007 import sk_serving

from . import o10_training

ROOT, common, serving, src = v8.ROOT, v8.common, v8.serving, v8.src
v7, v3, v2, v1, inputs = v8.v7, v8.v3, v8.v2, v8.v1, v8.inputs
KEYS, OBJECTIVE, Stage, VerifiedRelease = v8.KEYS, v8.OBJECTIVE, v8.Stage, v8.VerifiedRelease
MODEL = "jrdb-stable-pl-obstacle-k-2027h1-v10"
ANCHOR = "2027-01-01"
K_COLUMNS = o10_training.K_COLUMNS
K_JOIN = ["race_id", "horse_id"]
JRDB_FORECAST_ODDS = ("jrdb197_k_kijun_odds", "jrdb197_k_kijun_place_odds")  # JRDB's day-before forecast, not JRA prices
DOCUMENTS = {  # file name: seal field
    "training-report.json": "report_sha", "training-registration.json": "registration_sha",
    "base-training-report.json": "report_sha", "base-training-registration.json": "registration_sha",
    "stage1-report.json": "report_sha", "stage2-report.json": "report_sha",
}
FILES = ("model.txt", "model-inputs.json", *DOCUMENTS)


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def period():
    rules = stp.period(date.fromisoformat(ANCHOR), stp.policy())
    common.require(rules["anchor"] == ANCHOR, "O10_ANCHOR_NOT_A_POLICY_ANCHOR")
    return rules


def _code_pins():
    pins = v8._code_pins()
    for path in (Path(__file__), Path(o10_training.__file__), Path(sk_serving.__file__),
                 ROOT / "scripts/jrdb_loop_probe197/features_k.py", ROOT / "scripts/jrdb_loop_probe197/common.py"):
        pins[str(path.resolve().relative_to(ROOT))] = common.file_sha(path)
    return dict(sorted(pins.items()))


def _documents(folder):
    return {name: v8._read(Path(folder) / name, field) for name, field in DOCUMENTS.items()}


def _base_numeric(root):
    """The 75 production inputs (the installed v8 foundation's specification)."""
    folder = v8.release_path(root).parent
    return common.read(folder / "model-inputs.json")["numeric"]


def _training_evidence(root, docs, model_files):
    train, registered = docs["training-report.json"], docs["training-registration.json"]
    base_report, base = docs["base-training-report.json"], docs["base-training-registration.json"]
    rules, source = registered["period"], train["model"]
    contract = registered["base_contract"]
    common.require(
        train["registration_sha"] == registered["registration_sha"]
        and train["status"] == "candidate_trained"
        and train["t1_base_model_reproduced_without_k"] is True
        and registered["schema"] == "stable-obstacle2007-o10-training-registration-v1"
        and registered["same_day_jra_odds_in_predictors"] is False
        and registered["rehearsal_calendar"] is (ANCHOR != o10_training_anchor())
        and registered["policy"] == stp.policy() == base["policy"]
        and rules == period() == base["period"]
        and registered["base_training"]["registration_sha"] == base["registration_sha"]
        and registered["base_training"]["report_sha"] == base_report["report_sha"]
        and base_report["registration_sha"] == base["registration_sha"]
        and base_report["status"] == "candidate_trained"
        and base_report["models"]["obstacle"]["files"]["obstacle/model.txt"] == registered["base_training"]["model_sha256"]
        and base["same_day_jra_odds_in_predictors"] is False
        and base["covered_through"]["obstacle"] >= rules["results_through"]
        and base["contracts"]["obstacle"] == contract
        and contract["numeric"] == _base_numeric(root)
        and not contract["categorical"]
        and registered["k_columns"] == K_COLUMNS
        and registered["numeric"] == [*contract["numeric"], *K_COLUMNS]
        and source["trained_from"][:4] == registered["policy"]["history_from"]["obstacle"][:4]
        and source["trained_through"] < rules["calibration_from"] <= source["calibrated_from"]
        <= source["calibrated_through"] <= rules["results_through"] < rules["anchor"]
        and all(source["files"][f"obstacle/{n}"] == model_files[n] for n in ("model.txt", "model-inputs.json")),
        "O10_TRAINING_BINDING",
    )


def o10_training_anchor():
    """The real anchor (a staged rehearsal changes ANCHOR to an old one; its training then used the row calendar)."""
    return "2027-01-01"


def _stage_evidence(docs):
    one, two = docs["stage1-report.json"], docs["stage2-report.json"]
    bound = docs["training-registration.json"]["evidence"]
    common.require(
        one["protocol_sha"] == o10_training.STAGE1["protocol_sha"] and one["candidate"] == "k"
        and one["result"]["verdict"] == "IMPROVES" and bound["stage1"]["report_sha"] == one["report_sha"]
        and two["protocol_sha"] == o10_training.STAGE2["protocol_sha"] and two["candidate"] == "k"
        and two["verdict"] == "NO_HARM" and bound["stage2"]["report_sha"] == two["report_sha"],
        "O10_STAGE_EVIDENCE",
    )


def verify_release(root, release, *, directory=None):
    """Verify a staged or installed O10, using the intact v7 chain as parent."""
    root = Path(root).resolve()
    folder = release_path(root).parent if directory is None else Path(directory).resolve()
    common.require(
        v8._read(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and type(release["track_code"]) is int
        and release["track_code"] == 3
        and release["target_market_prices_used"] is False
        and release["history_lag_days"] == src.LAG_DAYS
        and set(release["files"]) == set(FILES)
        and release["code_sha"] == _code_pins(),
        "O10_RELEASE_CONTRACT",
    )
    for name in FILES:
        v1._manifest_file(folder, release, name)
    docs = _documents(folder)
    _training_evidence(root, docs, release["files"])
    _stage_evidence(docs)
    registered = docs["training-registration.json"]
    common.require(
        docs["training-report.json"]["report_sha"] == release["foundation_training_sha"]
        and registered["registration_sha"] == release["foundation_registration_sha"]
        and release["period"] == registered["period"]
        and release["model_year"] == date.fromisoformat(ANCHOR).year
        and release["training_cutoff"] == registered["period"]["results_through"],
        "O10_RELEASE_EVIDENCE",
    )
    parent = v8._read(v7.release_path(root), "release_sha")
    shift, shift_inputs, collateral_beta = v7.verify_release(root, parent)
    support, support_inputs, shift_beta = shift_inputs
    form, form_inputs, support_beta = support_inputs
    clock, form_beta, clock_inputs = form_inputs
    idm, clock_beta, clock_archive = clock_inputs
    base, experience_beta, idm_beta = v2.verify_release(root, idm)
    common.require(
        parent["release_sha"] == release["parent_release_sha"]
        and base["release_sha"] == parent["base_release_sha"] == release["base_release_sha"],
        "O10_PARENT_RELEASE",
    )
    model = lgb.Booster(model_file=str(folder / "model.txt"))
    spec = common.read(folder / "model-inputs.json")
    common.require(
        spec["objective"] == OBJECTIVE
        and spec["numeric"] == model.feature_name() == registered["numeric"]
        and len(spec["numeric"]) == len(set(spec["numeric"]))
        and not any(
            ("odds" in name and name not in JRDB_FORECAST_ODDS) or name in (*KEYS, *inputs.LABELS, "finish_order")
            for name in spec["numeric"]
        )
        and len(spec["temperatures"]) == 3
        and all(np.isfinite(item) and item > 0 for item in spec["temperatures"]),
        "O10_PREDICTOR_CONTRACT",
    )
    return VerifiedRelease(
        parent, shift, support, form, clock, idm, base, clock_archive,
        (experience_beta, idm_beta, clock_beta, form_beta, support_beta, shift_beta, collateral_beta),
        model, spec,
    )


def prepare(output, *, training_dir, base_dir, root=ROOT):
    """Seal a staged O10 from its training output and the O9-type training it was built on."""
    root = Path(root).resolve()
    training_dir, base_dir = Path(training_dir).resolve(), Path(base_dir).resolve()
    origins = {
        "model.txt": training_dir / "obstacle/model.txt",
        "model-inputs.json": training_dir / "obstacle/model-inputs.json",
        "training-report.json": training_dir / "report.json",
        "training-registration.json": training_dir / "registration.json",
        "base-training-report.json": base_dir / "report.json",
        "base-training-registration.json": base_dir / "registration.json",
        "stage1-report.json": o10_training.STAGE1["report"],
        "stage2-report.json": o10_training.STAGE2["report"],
    }
    hashes = {name: common.file_sha(path) for name, path in origins.items()}
    docs = {name: v8._read(origins[name], field) for name, field in DOCUMENTS.items()}
    _training_evidence(root, docs, hashes)
    _stage_evidence(docs)
    parent = v8._read(v7.release_path(root), "release_sha")
    v7.verify_release(root, parent)
    store = ArtifactStore(Path(output).resolve())
    for name, path in origins.items():
        store.write_bytes(name, path.read_bytes())
    registered = docs["training-registration.json"]
    manifest = common.seal(
        {
            "model": MODEL,
            "source": "jrdb",
            "track_code": 3,
            "model_year": date.fromisoformat(ANCHOR).year,
            "training_cutoff": registered["period"]["results_through"],
            "period": registered["period"],
            "history_lag_days": src.LAG_DAYS,
            "parent_release_sha": parent["release_sha"],
            "base_release_sha": parent["base_release_sha"],
            "foundation_training_sha": docs["training-report.json"]["report_sha"],
            "foundation_registration_sha": registered["registration_sha"],
            "k_columns": K_COLUMNS,
            "target_market_prices_used": False,
            "code_sha": _code_pins(),
            "files": hashes,
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", manifest)
    verify_release(root, manifest, directory=path.parent)
    return path


def _k(rows_like, day, cutoff, kyi_member):
    common.require(
        kyi_member is not None and kyi_member.kind == "KYI" and kyi_member.day == day
        and morning.available(kyi_member) <= cutoff,
        "O10_KYI_ORIGINAL_REQUIRED_BY_CUTOFF",
    )
    k = sk_serving.k_rows(kyi_member.raw, day)
    k = k.astype({n: rows_like[n].dtype for n in K_JOIN})
    joined = rows_like[K_JOIN].reset_index(drop=True).merge(k, on=K_JOIN, how="left", validate="one_to_one")
    common.require(joined[K_JOIN].equals(rows_like[K_JOIN].reset_index(drop=True)), "O10_K_ROWS")
    return joined[K_COLUMNS], morning.reference(kyi_member)


def _foundation(root, loaded, rows, day, cutoff, kyi_member=None, *, with_k=True):
    """v8's `_foundation` step by step; with K, the day's KYI indices join right before the model."""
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
    if with_k:
        k, reference = _k(enriched, day, cutoff, kyi_member)
        enriched = pd.concat([enriched.reset_index(drop=True), k], axis=1)
        proof["kyi"] = reference
        proof["k_rows_found"] = int(k.notna().any(axis=1).sum())
    common.require(
        enriched[KEYS].equals(features[KEYS])
        and all(name in enriched for name in loaded.specification["numeric"]),
        "OBSTACLE_HALFYEAR_FEATURE_CONTRACT",
    )
    probability = v1._probabilities(loaded.model, enriched, loaded.specification)
    return features, Stage(probability, proof)


@threadpool_limits.wrap(limits=1)
def predict(root, release, rows, day, cutoff, *, kyi_member, directory=None):
    """O10 = K foundation + v8's v2–v7 chain (unchanged), with O10's verification."""
    root = Path(root).resolve()
    loaded = verify_release(root, release, directory=directory)
    v8._scope(release, rows, day, cutoff)
    features, first = _foundation(root, loaded, rows, day, cutoff, kyi_member)
    corrected = v8._chain(root, loaded, rows, day, cutoff, features, first)[-1]
    return corrected.probabilities, {
        **corrected.proof,
        "correction_reference_release_sha": loaded.parent["release_sha"],
        "foundation_training_sha": release["foundation_training_sha"],
        "foundation_model_sha": release["files"]["model.txt"],
        "foundation_input_spec_sha": release["files"]["model-inputs.json"],
        "foundation_anchor": release["period"]["anchor"],
        "k_columns": len(K_COLUMNS),
    }


# --- rehearsal on saved mornings (2026-07 parts; nothing written to production) ---

REHEARSAL_ANCHOR = "2026-07-01"


@contextlib.contextmanager
def rehearsal_anchor():
    with patch(f"{__name__}.ANCHOR", REHEARSAL_ANCHOR):
        yield


def stage(output, *, training_dir, base_dir):
    with rehearsal_anchor():
        return prepare(output, training_dir=training_dir, base_dir=base_dir)


def _bits(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def rehearse(staged, day, output):
    """On a saved morning: R0 (the copied foundation without K = v8, all 7 stages), O10 computed from the day's KYI,
    the JRA-odds invariance of O10, and the whole publish writing what was saved (O10 is computed beside it)."""
    from scripts.jrdb_archive200 import stable_forecast as forecast
    from scripts.jrdb_morning184 import common as c
    from scripts.stable_rollover221 import rehearsal as r221

    staged, output = Path(staged).resolve(), Path(output).resolve()
    common.require(not output.exists(), "O10_REHEARSAL_OUTPUT_EXISTS")
    store = ArtifactStore(output)
    tmp_root = store.path("root")
    settings = c.sealed(c.read(r221.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    common.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"],
                   "O10_REHEARSAL_COLLECTION_NOT_PROVEN")
    saved_v8 = r221._saved(day, serving.OBSTACLE_HALFYEAR_MODEL)
    as_of = {item["input_as_of"] for item in saved_v8.values()}
    common.require(len(as_of) == 1, "O10_REHEARSAL_SEVERAL_RUNS")
    now = dt.datetime.fromisoformat(as_of.pop())
    record = c.sealed(c.read(staged / "manifest.json"), "release_sha")
    captured, checks = {}, []
    original_publish, original_v8 = forecast._publish_obstacle, v8.predict
    original_forecast_path = serving.forecast_path

    def forecast_path(root, day_, race_id, *, model=serving.MODEL):
        return original_forecast_path(tmp_root, day_, race_id, model=model)

    def publish_obstacle(day_, rows, posts, declared, members, cutoff, now_, clock, *, selected=None):
        captured["members"] = members
        return original_publish(day_, rows, posts, declared, members, cutoff, now_, clock, selected=selected)

    def obstacle(root, release, rows, day_, cutoff, *, directory=None):
        expected, proof = original_v8(root, release, rows, day_, cutoff, directory=directory)
        kyi = captured["members"].get("KYI")
        loaded8 = v8.verify_release(root, release, directory=directory)
        stock = v8._chain(root, loaded8, rows, day_, cutoff, *v8._foundation(root, loaded8, rows, day_, cutoff))
        copied = v8._chain(root, loaded8, rows, day_, cutoff,
                           *_foundation(root, loaded8, rows, day_, cutoff, with_k=False))
        got, ours = predict(root, record, rows, day_, cutoff, kyi_member=kyi, directory=staged)
        moved, _ = predict(root, record, rows.assign(**v7.PRICE_MUTATION), day_, cutoff, kyi_member=kyi,
                           directory=staged)
        k, _ = _k(rows, day_, cutoff, kyi)
        checks.append({
            "rows": len(rows), "races": int(rows.race_id.nunique()),
            "r0_stages_bitwise": [_bits(a.probabilities, b.probabilities) for a, b in zip(copied, stock, strict=True)],
            "r0_proofs_equal": [a.proof == b.proof for a, b in zip(copied, stock, strict=True)],
            "v8_final_equals_saved_path": _bits(stock[-1].probabilities, expected),
            "o10_finite_and_ordered": bool(np.isfinite(got).all() and (got[:, 0] <= got[:, 1] + 1e-12).all()
                                           and (got[:, 1] <= got[:, 2] + 1e-12).all()),
            "o10_odds_invariant": _bits(got, moved),
            "o10_kyi": ours.get("kyi"), "k_rows_found": int(k.notna().any(axis=1).sum()),
            "o10_minus_v8_win_mean_abs": float(np.abs(got[:, 0] - expected[:, 0]).mean()),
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
    if not checks or not all(all(x["r0_stages_bitwise"]) and len(x["r0_stages_bitwise"]) == 7
                             and all(x["r0_proofs_equal"]) and x["v8_final_equals_saved_path"]
                             and x["o10_finite_and_ordered"] and x["o10_odds_invariant"]
                             and x["k_rows_found"] == x["rows"] for x in checks):
        failures.append({"checks": checks})
    if not same or not all(same.values()) or set(same) != set(saved_v8):
        failures.append({"v8_written_vs_saved": same})
    report = common.seal({
        "schema": "stable-obstacle2007-o10-rehearsal-v1", "accepted": not failures, "failures": failures,
        "day": day.isoformat(), "now": now.isoformat(), "staged_manifest_sha": common.file_sha(staged / "manifest.json"),
        "checks": checks, "v8_written_vs_saved": same, "publish_status": str(result)[:2000],
        "substitutions": [f"O10 ANCHOR -> {REHEARSAL_ANCHOR}", "forecast output redirected under --output",
                          "shadow components not run"],
    }, "report_sha")
    path = store.write_json("report.json", report)
    common.require(not failures, f"O10_REHEARSAL_NOT_ACCEPTED: {path}")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--training", type=Path, required=True)
    a.add_argument("--base", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("stage", help="prepare with the 2026-07 rehearsal anchor (2026-07 parts)")
    s.add_argument("--training", type=Path, required=True)
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("rehearse")
    r.add_argument("--staged", type=Path, required=True)
    r.add_argument("--day", type=date.fromisoformat, required=True)
    r.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == "prepare":
        print(prepare(args.output, training_dir=args.training, base_dir=args.base))
    elif args.action == "stage":
        print(stage(args.output, training_dir=args.training, base_dir=args.base))
    else:
        print(rehearse(args.staged, args.day, args.output))


if __name__ == "__main__":
    main()
