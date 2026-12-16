"""221 J1: 2027 年前半の平地の版 H25(`jrdb-stable-pl-flat-halfyear-2027h1-v25`)の配布物(本番には触らない)。

v17(`stable_flat_annual_release`)と同じ位置に差し込む部品で、v16 の補正の前に、生の確率の土台を面ごとに置き換える。
- 芝:2026-07 版の芝の土台を延長した一式(`turf_extension`。学び直しなし・利用者決定 (i))。
- ダート:2027-01-01 起点で学習したダートの土台(`dirt_fit` の出力。control と着差重みの半々)。
  `dirt_fit` の確認記録(check.json)も一式に入れ、起点・期間・学習の報告とモデルの sha・教師の照合の合格・
  学習の行が校正の始まりより前で終わることを確かめて、その sha を固定する。
  実行時は本番の `stable_dirt_annual_adopted_runtime` を、この一式のフォルダを明示して呼ぶ。

v17 との違い(spec 221 §11.3・§12.3 の受け入れ条件):
- 期間は v17 の「芝とダートの学習期間が同じ」ではなく、H25 の期間(ANCHOR〜次の起点。学習方針から導く)に対して、
  ダートの学習期間が一致し、芝の延長の使える期間が覆い、芝の学習期間は元の 2026-07 版のままであることを確かめる。
- 芝の元の release_sha と延長の extension_sha の両方を固定する。
- 検査したフォルダを予測まで渡し、v17 のフォルダは読まない。

    live/.venv/bin/python -m scripts.stable_rollover221.h25_release prepare --extension <延長のフォルダ> --dirt <dirt_fit の出力> --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_dirt_annual_adopted_runtime as dirt
from scripts.jrdb_archive200 import stable_flat_annual_release as v17
from scripts.jrdb_archive200 import stable_production_training as training
from scripts.jrdb_morning184 import common as c

from . import dirt_fit, turf_extension

MODEL = "jrdb-stable-pl-flat-halfyear-2027h1-v25"
ANCHOR = "2027-01-01"
SCHEMA = "stable-rollover221-flat-h25-v1"
DIRT_FILES = ("report.json", "registration.json")
DIRT_CHECK = "fit-check.json"
COMPONENT_POSITION = "before the existing flat correction graph"


def release_path(root):
    return routes.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def period():
    """H25's period, derived from the training policy (results lag 8 days, calibration 12 months)."""
    rules = training.period(date.fromisoformat(ANCHOR), training.policy())
    c.require(rules["anchor"] == ANCHOR, "H25_ANCHOR_NOT_A_POLICY_ANCHOR")
    return rules


def _code_sha():
    return {
        str(Path(p).resolve().relative_to(c.ROOT)): c.file_sha(Path(p))
        for p in (__file__, turf_extension.__file__, v17.__file__)
    }


def _dirt_fit_check(folder, rules):
    """The packaged `dirt_fit` check: the fit came through `dirt_fit` at H25's anchor, its teacher checks passed,
    and its learn rows end before calibration starts. Returns the check's seal."""
    check = c.sealed(c.read(folder / DIRT_CHECK), "check_sha")
    plan = c.sealed(c.read(folder / "registration.json"), "registration_sha")
    report = c.sealed(c.read(folder / "report.json"), "report_sha")
    teacher = check["teacher"]["check"]
    c.require(
        check["schema"] == dirt_fit.SCHEMA
        and check["anchor"] == teacher["anchor"] == rules["anchor"]
        and check["period"] == plan["period"] == rules
        and check["dirt_report_sha256"] == c.file_sha(folder / "report.json")
        and check["trained"] == {
            arm: {name: report["files"][f"{arm}/{name}"] for name in ("model.txt", "model-inputs.json")}
            for arm in dirt.adopted.COMPONENTS
        }
        and teacher["keys_identical"] is True
        and teacher["values_and_nulls_identical"] is True
        and teacher["learn_through"] == plan["training_through"] < rules["calibration_from"]
        and check["teacher"]["last_learn_day"] <= check["teacher"]["teacher_covered_through"]
        and plan["calibration_through"] <= rules["results_through"],
        "H25_DIRT_FIT_CHECK",
    )
    return check["check_sha"]


def _components(folder, rules):
    """Verify both components of a folder against H25's period; return their identities."""
    manifest, _, extension = turf_extension.verify_extension(folder / "turf")
    binding = dirt.binding(c.ROOT, bundle_dir=folder / "dirt")  # also pins the fitted files and the recipe evidence
    fit_check = _dirt_fit_check(folder / "dirt", rules)
    start, end = (turf_extension._canonical_day(extension[k]) for k in ("valid_from", "valid_until"))
    c.require(
        # Dirt: refitted at H25's anchor; its learn/calibration bounds are the policy's.
        binding["period"] == rules
        # Turf: the original vintage, unchanged, extended over the whole of H25's period.
        and extension["refitted"] is False
        and extension["trained_period"] == manifest["period"]
        # (the extension's window starts at the turf vintage's next anchor, so covering H25 also
        # means the turf vintage ends before H25 begins)
        and start <= date.fromisoformat(rules["anchor"])
        and date.fromisoformat(rules["next_anchor"]) <= end,
        "H25_COMPONENT_PERIODS",
    )
    return manifest, extension, binding, fit_check


def prepare(root, output, parent, *, extension_dir, dirt_dir, dirt_check):
    """Copy the verified turf extension and dirt fit into one folder and seal an inactive manifest."""
    root = Path(root).resolve()
    rules = period()
    extension_dir, dirt_dir = Path(extension_dir).resolve(), Path(dirt_dir).resolve()
    manifest, sources, extension = turf_extension.verify_extension(extension_dir)
    report = c.sealed(c.read(dirt_dir / "report.json"), "report_sha")
    store = ArtifactStore(Path(output).resolve())
    for relative, source in sources.items():
        store.write_bytes(f"turf/{relative}", source.read_bytes())
    for name in ("manifest.json", "extension.json", turf_extension.EVIDENCE_FILE):
        store.write_bytes(f"turf/{name}", (extension_dir / name).read_bytes())
    for name in (*DIRT_FILES, *report["files"]):
        store.write_bytes(f"dirt/{name}", (dirt_dir / name).read_bytes())
    store.write_bytes(f"dirt/{dirt.PACKAGED_ARCHIVE_REPORT}", (root / dirt.ARCHIVE_REPORT).read_bytes())
    store.write_bytes(f"dirt/{DIRT_CHECK}", Path(dirt_check).read_bytes())
    document = store.write_bytes("dirt/expanded-archive-report.json", (root / v17.DIRT_REPORT).read_bytes())
    turf_manifest, turf_record, binding, fit_check = _components(store.root, rules)
    c.require(turf_manifest == manifest and turf_record == extension, "H25_COPIED_TURF")
    record = c.seal(
        {
            "schema": SCHEMA,
            "model": MODEL,
            "parent_model": routes.TURF_CLOCK_PROFILE_MODEL,
            "parent_release_sha": parent["release_sha"],
            "base_release_sha": parent["base_release_sha"],
            "period": rules,
            "turf_foundation_sha": manifest["release_sha"],
            "turf_extension_sha": extension["extension_sha"],
            "dirt_foundation": binding,
            "dirt_fit_check_sha": fit_check,
            "dirt_evidence": v17._dirt_evidence(document),
            "component_position": COMPONENT_POSITION,
            "target_market_prices_used": False,
            "code_sha": _code_sha(),
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", record)
    load(root, record, parent, folder=path.parent)
    return path


def load(root, selected, parent, *, folder=None):
    """Verify a staged or installed H25 folder; return the record and the folder to predict with."""
    folder = release_path(root).parent if folder is None else Path(folder).resolve()
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    rules = period()
    manifest, extension, binding, fit_check = _components(folder, rules)
    c.require(
        set(record) == {
            "schema", "model", "parent_model", "parent_release_sha", "base_release_sha", "period",
            "turf_foundation_sha", "turf_extension_sha", "dirt_foundation", "dirt_fit_check_sha", "dirt_evidence",
            "component_position", "target_market_prices_used", "code_sha", "release_sha",
        }
        and record["schema"] == SCHEMA
        and selected["release_sha"] == record["release_sha"]
        and record["model"] == MODEL
        and record["period"] == rules
        and parent["model_version"] == record["parent_model"] == routes.TURF_CLOCK_PROFILE_MODEL
        and parent["release_sha"] == record["parent_release_sha"] == manifest["legacy_v16_release_sha"]
        and parent["base_release_sha"] == record["base_release_sha"] == manifest["base_release_sha"]
        and record["turf_foundation_sha"] == manifest["release_sha"] == extension["base_release_sha"]
        and record["turf_extension_sha"] == extension["extension_sha"]
        and record["dirt_foundation"] == binding
        and record["dirt_fit_check_sha"] == fit_check
        and record["dirt_evidence"] == v17._dirt_evidence(folder / "dirt/expanded-archive-report.json")
        and record["component_position"] == COMPONENT_POSITION
        and record["target_market_prices_used"] is False
        and record["code_sha"] == _code_sha(),
        "H25_RELEASE_BINDING",
    )
    return record, folder


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts, folder):
    """v17's `predict` with H25's verified folder: turf through the extension, dirt through the new fit."""
    folder = Path(folder).resolve()
    c.require(
        c.sealed(c.read(folder / "manifest.json"), "release_sha") == release
        and release["period"]["anchor"] <= day.isoformat() < release["period"]["next_anchor"],
        "H25_PREDICT_RELEASE_OR_PERIOD",
    )
    turf_values, turf_proof = turf_extension.predict(
        root, day, cutoff, rows, form, incumbent,
        release_dir=folder / "turf", history_receipts=history_receipts,
    )
    values, dirt_proof = dirt.predict(
        root, day, cutoff, rows, form, turf_values,
        expected_binding=release["dirt_foundation"], bundle_dir=folder / "dirt",
    )
    turf_rows = rows.track_code.eq(1).to_numpy()
    c.require(
        np.array_equal(turf_values[~turf_rows], incumbent[~turf_rows])
        and np.array_equal(values[turf_rows], turf_values[turf_rows]),
        "H25_FOUNDATION_SURFACE_SCOPE",
    )
    return values, c.seal(
        {"turf": turf_proof, "dirt": dirt_proof, "release_sha": release["release_sha"],
         "target_market_prices_used": False},
        "foundation_sha",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    for name in ("extension", "dirt", "dirt-check", "output"):
        a.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args(argv)
    now = __import__("datetime").datetime.now(routes.JST)
    parent = routes.turf_clock_profile_activation(c.ROOT, now=now)
    c.require(parent is not None, "H25_PARENT_V16_NOT_ACTIVE")
    print(prepare(c.ROOT, args.output, parent, extension_dir=args.extension, dirt_dir=args.dirt,
                  dirt_check=args.dirt_check))


if __name__ == "__main__":
    main()
