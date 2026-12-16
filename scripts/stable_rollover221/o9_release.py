"""221 J1: 2027 年前半の障害の版 O9(`jrdb-stable-pl-obstacle-halfyear-2027h1-v9`)の配布物(本番には触らない)。

v8(`stable_obstacle_halfyear_release`)と同じ形で、障害の土台(1 本の LightGBM)を起点 ANCHOR で学習したものに替え、
v2〜v7 の補正はそのまま通す。v8 の関数(土台の特徴・補正の連鎖・過去の証拠の検査)は書き換えずに呼ぶ。

v8 との違い:
- 起点は定数 `ANCHOR`(2027-01-01)。学習の期間は、学習方針から導いた期間と全部一致すること
  (v8 は起点と次の起点だけを見ていた。spec 221 §5.1 #4)。
- 学習の成果物は `stable_production_training.train(day, output, packet)` の出力(束で学習したもの)。
  学習方針の全体が今の方針と同じこと、学習は歴史の始まりの年から、行は結果の締め以降まで届いていること、
  束がちょうど 1 つ記録されていること(作るときは束のファイルの sha と中身も確かめる)。
- `verify_release` は v8 の写しで、違いは名前・起点・学習の検査・コードの固定の 4 か所だけ(テストで確かめる)。

    live/.venv/bin/python -m scripts.stable_rollover221.o9_release prepare --training <train の出力> --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8
from scripts.jrdb_archive200 import stable_production_training as training

ROOT, common, serving, src = v8.ROOT, v8.common, v8.serving, v8.src
v7, v2, v1, inputs = v8.v7, v8.v2, v8.v1, v8.inputs
KEYS, FILES, REPORTS, OBJECTIVE = v8.KEYS, v8.FILES, v8.REPORTS, v8.OBJECTIVE
VerifiedRelease, _read, _documents, _historical_evidence = (
    v8.VerifiedRelease, v8._read, v8._documents, v8._historical_evidence,
)
MODEL = "jrdb-stable-pl-obstacle-halfyear-2027h1-v9"
ANCHOR = "2027-01-01"


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def period():
    rules = training.period(date.fromisoformat(ANCHOR), training.policy())
    common.require(rules["anchor"] == ANCHOR, "O9_ANCHOR_NOT_A_POLICY_ANCHOR")
    return rules


def _code_pins():
    pins = v8._code_pins()
    pins[str(Path(__file__).resolve().relative_to(ROOT))] = common.file_sha(Path(__file__))
    return dict(sorted(pins.items()))


def _packets(registration):
    return [path for path in registration["inputs"] if Path(path).name == "inputs.json"]


def _training_evidence(report, registration, compared, model_files):
    source = report["models"]["obstacle"]
    period_, contract = registration["period"], registration["contracts"]["obstacle"]
    common.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["status"] == "candidate_trained"
        and registration["same_day_jra_odds_in_predictors"] is False
        and registration["policy"] == training.policy()
        and registration["policy"]["history_from"]["obstacle"] == "2007-01-01"
        and period_ == period()
        # trained from the first year of the history, on rows covered at least through results_through
        and source["trained_from"][:4] == registration["policy"]["history_from"]["obstacle"][:4]
        and registration["covered_through"]["obstacle"] >= period_["results_through"]
        # trained from a training-inputs packet (`stable_production_training.train(day, output, packet)`)
        and len(_packets(registration)) == 1
        and source["trained_through"]
        < source["calibrated_from"]
        <= source["calibrated_through"]
        <= period_["results_through"]
        < ANCHOR
        and source["trained_through"] < period_["calibration_from"] <= source["calibrated_from"]
        and contract["recipe"] == compared["common_recipe"]
        and contract["numeric"] == compared["features_by_arm_family"]["full_canonical"]
        and not contract["categorical"]
        and all(
            source["files"][f"obstacle/{name}"] == model_files[name]
            for name in FILES[:2]
        ),
        "O9_TRAINING_BINDING",
    )


def verify_release(root, release, *, directory=None):
    """Verify a staged or installed release, using the intact v7 chain as parent."""
    root = Path(root).resolve()
    folder = (
        release_path(root).parent if directory is None else Path(directory).resolve()
    )
    common.require(
        _read(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and type(release["track_code"]) is int
        and release["track_code"] == 3
        and release["target_market_prices_used"] is False
        and release["history_lag_days"] == src.LAG_DAYS
        and set(release["files"]) == set(FILES)
        and release["code_sha"] == _code_pins(),
        "OBSTACLE_HALFYEAR_RELEASE_CONTRACT",
    )
    for name in FILES:
        v1._manifest_file(folder, release, name)
    train, training_, retrospective, experiment, compared = _documents(folder)
    _historical_evidence(retrospective, experiment)
    _training_evidence(train, training_, compared, release["files"])
    common.require(
        train["report_sha"] == release["foundation_training_sha"]
        and training_["registration_sha"] == release["foundation_registration_sha"]
        and retrospective["report_sha"] == release["historical_evidence_sha"]
        and compared["registration_sha"] == release["root_comparison_registration_sha"]
        and release["period"] == training_["period"]
        and release["model_year"] == date.fromisoformat(ANCHOR).year
        and release["training_cutoff"] == training_["period"]["results_through"],
        "OBSTACLE_HALFYEAR_RELEASE_EVIDENCE",
    )
    parent = _read(v7.release_path(root), "release_sha")
    shift, shift_inputs, collateral_beta = v7.verify_release(root, parent)
    support, support_inputs, shift_beta = shift_inputs
    form, form_inputs, support_beta = support_inputs
    clock, form_beta, clock_inputs = form_inputs
    idm, clock_beta, clock_archive = clock_inputs
    base, experience_beta, idm_beta = v2.verify_release(root, idm)
    common.require(
        parent["release_sha"] == release["parent_release_sha"]
        and base["release_sha"]
        == parent["base_release_sha"]
        == release["base_release_sha"],
        "OBSTACLE_HALFYEAR_PARENT_RELEASE",
    )
    model = lgb.Booster(model_file=str(folder / "model.txt"))
    spec = common.read(folder / "model-inputs.json")
    common.require(
        spec["objective"] == OBJECTIVE
        and spec["numeric"]
        == model.feature_name()
        == training_["contracts"]["obstacle"]["numeric"]
        and len(spec["numeric"]) == len(set(spec["numeric"]))
        and not any(
            "odds" in name or name in (*KEYS, *inputs.LABELS, "finish_order")
            for name in spec["numeric"]
        )
        and len(spec["temperatures"]) == 3
        and all(np.isfinite(item) and item > 0 for item in spec["temperatures"]),
        "OBSTACLE_HALFYEAR_PREDICTOR_CONTRACT",
    )
    return VerifiedRelease(
        parent,
        shift,
        support,
        form,
        clock,
        idm,
        base,
        clock_archive,
        (
            experience_beta,
            idm_beta,
            clock_beta,
            form_beta,
            support_beta,
            shift_beta,
            collateral_beta,
        ),
        model,
        spec,
    )


def prepare(output, *, training_dir, root=ROOT):
    """Seal a staged O9 from a packet-trained output; the active markers stay untouched."""
    root = Path(root).resolve()
    training_dir = Path(training_dir).resolve()
    archive = root / "artifacts/jrdb-morning-dataset"
    origins = (
        training_dir / "obstacle/model.txt",
        training_dir / "obstacle/model-inputs.json",
        training_dir / "report.json",
        training_dir / "registration.json",
        archive / v8.HISTORICAL / "report.json",
        archive / v8.HISTORICAL / "registration.json",
        archive / v8.ROOT_COMPARISON / "registration.json",
    )
    hashes = {name: common.file_sha(path) for name, path in zip(FILES, origins, strict=True)}
    fields = ("report_sha", "registration_sha", "report_sha", "registration_sha", "registration_sha")
    train, registered, historical, protocol, compared = (
        _read(path, field) for path, field in zip(origins[2:], fields, strict=True)
    )
    _historical_evidence(historical, protocol)
    _training_evidence(train, registered, compared, hashes)
    (packet,) = _packets(registered)
    document = _read(Path(packet), "projection_sha")
    common.require(
        common.file_sha(Path(packet)) == registered["inputs"][packet]
        and document["schema"] == "stable-production-training-inputs-v1"
        and document["same_day_jra_odds_in_predictors"] is False
        and document["families"]["obstacle"]["covered_through"] == registered["covered_through"]["obstacle"],
        "O9_TRAINING_PACKET",
    )
    parent = _read(v7.release_path(root), "release_sha")
    v7.verify_release(root, parent)
    store = ArtifactStore(Path(output).resolve())
    for name, path in zip(FILES, origins, strict=True):
        store.write_bytes(name, path.read_bytes())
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
            "foundation_training_sha": train["report_sha"],
            "foundation_registration_sha": registered["registration_sha"],
            "historical_evidence_sha": historical["report_sha"],
            "root_comparison_registration_sha": compared["registration_sha"],
            "target_market_prices_used": False,
            "code_sha": _code_pins(),
            "files": hashes,
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", manifest)
    verify_release(root, manifest, directory=path.parent)
    return path


@threadpool_limits.wrap(limits=1)
def predict(root, release, rows, day, cutoff, *, directory=None):
    """v8's `predict` with O9's verification; the foundation features and v2–v7 overlays are v8's."""
    root = Path(root).resolve()
    loaded = verify_release(root, release, directory=directory)
    v8._scope(release, rows, day, cutoff)
    stock_features, first = v8._foundation(root, loaded, rows, day, cutoff)
    corrected = v8._chain(root, loaded, rows, day, cutoff, stock_features, first)[-1]
    return corrected.probabilities, {
        **corrected.proof,
        "correction_reference_release_sha": loaded.parent["release_sha"],
        "foundation_training_sha": release["foundation_training_sha"],
        "foundation_model_sha": release["files"]["model.txt"],
        "foundation_input_spec_sha": release["files"]["model-inputs.json"],
        "foundation_anchor": release["period"]["anchor"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--training", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(prepare(args.output, training_dir=args.training))


if __name__ == "__main__":
    main()
