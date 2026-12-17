"""221 J4: 2027 年前半のダートの 3 つの道を、過去の半年(2026 年前半・後半)で比べる(本番には触らない)。

- A「H25 型」:着差の重みの混合(v17 のダートの作り方)を、その半年の起点で学び直したもの。
  着差の研究の記録 `stable-dirt-finish-margin-study-20261203-v2` の `decisive_result_weight_half`(control 0.5 + 着差 0.5)。
  2026-07 起点の着差のモデルは本番のダートの土台と同じファイル。
- B「7 月版の延長」:1 つ前の起点で学習した v24 のダートの一式(根 v21・方向の専門家・出走経験の専門家)を、
  学び直さずに次の半年にも使ったもの。保存済みのモデルで予測するだけ(学習はしない)。
  起点の自分の半年では、記録の v24 の予測とビット一致することを確かめる。
- C「1 月に学び直し」:その半年の起点で学習した v24(記録 `stable-goal-annual-dirt-v23-documented-exposure-20261205-v1` の
  v24 の列そのもの)。

3 つとも、同じ年ごとの補正(前年の結果だけで決めた 2026 年の係数)を通す。特徴はどれもレースの日の時点のもの
(7 日遅れの台帳)で、本番が期間の後半で行う計算と同じ。

- tape:3 つの腕の補正前・補正後の確率を作る(点数は出さない)。
- score:`j4_extension_protocol.json`(点数を出す前に固定・sha をここに書く)どおりに比べて判定する。

    live/.venv/bin/python -m scripts.stable_rollover221.j4_extension tape --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_rollover221.j4_extension score --tape <tape の出力>/tape.parquet --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_dirt_production_training as margin50
from scripts.jrdb_archive200 import stable_goal_annual_dirt_v23_documented_exposure_fit as wf
from scripts.jrdb_morning184.common import file_sha

from . import turf_analogue as ta

gate, comparator, exact, reference = wf.gate, wf.comparator, wf.exact, wf.reference
c, flat, peer = wf.c, wf.flat, wf.peer
KEYS, LABELS, HEADS = wf.KEYS, wf.LABELS, wf.HEADS
CURRENT, V24 = wf.ARMS
ARMS = ("A", "B", "C")
OUTCOMES = ("win", "top2", "top3")
HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "j4_extension_protocol.json"
PROTOCOL_SHA = "74b397506ec4a567eff61871c1106335ffd6735bc320662c4adb7fd5fa5745c7"  # frozen 2026-12-16 before any score (tape-v1 checks passed, no score computed)

ARCHIVE = gate.OUT
ARCHIVE_REPORT_SHA = "0d80f6fe38d0f996ce9efbebac95eb0e13bf24c0d73cdf01234515b8f1cb2960"
MARGIN = c.ROOT / "artifacts/jrdb-morning-dataset/stable-dirt-finish-margin-study-20261203-v2"
MARGIN_REPORT_SHA = "65c79dc1380407edc8fbf3cefdcdf14e16049edacaac34b497e30d0e205530b2"
MARGIN_FILE = "predictions/decisive_result_weight_half-archive.parquet"
PRODUCTION_DIRT = margin50.train.OUTPUT / "2026-07-01" / "dirt-finish-margin-blend-v1"
PRODUCTION_DIRT_SHAS = {  # 本番のダートの土台(H25 の土台の 7 月版)
    "control/model.txt": "5032d8dde2548131ec7bb4cd662a1f1097be47b7ccd4eb910fbdbced9d69d491",
    "control/model-inputs.json": "f3e1111bd32196a43c5f116673e2e22a4b8474e63cc091d2ca27aa084dc68f38",
    "decisive_result_weight/model.txt": "d06c9981a862abea59b915e36ee28697e28973a816b702df12f574e560ca2552",
    "decisive_result_weight/model-inputs.json": "0529a668944e1c5389abe1f7579dec28988a51ac986196d2c42fd6537d8a1011",
}
ANCHORS = ("2025-07-01", "2026-01-01", "2026-07-01")
EXTENDED = {"2025-07-01": "2026-01-01", "2026-01-01": "2026-07-01"}  # 起点 → 延長で使う半年
SCORED = ("2026-01-01", "2026-07-01")


def _cols(prefix):
    return [f"{prefix}_{h}" for h in HEADS]


def _half(dates):
    return np.where(dates.str[5:7] < "07", dates.str[:4] + "-01-01", dates.str[:4] + "-07-01")


def _context():
    """The frozen walk-forward context, read through the archive's own registration (nothing written to the archive)."""
    with TemporaryDirectory(prefix="j4-extension-register-") as scratch:
        shutil.copy2(ARCHIVE / "registration.json", Path(scratch) / "registration.json")
        _, context, frozen, protocol = wf._register(ArtifactStore(Path(scratch).resolve()))
    plan, eligible, schedule, contract, _, comparisons, pins = context
    report = flat.production._doc(ARCHIVE / "report.json", "report_sha", pins)
    c.require(report["report_sha"] == ARCHIVE_REPORT_SHA, "J4_ARCHIVE_REPORT")
    archived = {name: flat.production._table(ARCHIVE / name, report["files"][name], pins)
                for name in ("raw.parquet", "corrected.parquet")}
    windows = {w["anchor"]: w for w in plan["windows"]}
    c.require(tuple(sorted(windows)) == ANCHORS, "J4_ARCHIVE_WINDOWS")
    return plan, eligible, schedule, contract, comparisons, pins, frozen, protocol, report, archived, windows


def _exposure_models(stamp, report, pins):
    """The saved exposure expert of one anchor (stage-1.txt + model-inputs.json, sha from its fit receipt)."""
    receipt = flat.production._doc(ARCHIVE / stamp / "fit-receipt.json", "fit_sha", pins)
    c.require(receipt["fit_sha"] == report["fit_receipts"][stamp], "J4_EXPOSURE_RECEIPT")
    roles = {}
    for role in peer.parent.adopted.COMPONENTS:
        root = f"fits/{stamp}/{V24}/{role}"
        model, inputs = (flat._checked_file(ARCHIVE / f"{root}/{name}", receipt["model_files"][f"{root}/{name}"], pins)
                         for name in ("stage-1.txt", "model-inputs.json"))
        roles[role] = (lgb.Booster(model_file=str(model)), c.read(inputs))
    return roles


def _chain(rows, stamp, window, plan, base, learning, through, schedule, comparisons, protocol, report, pins):
    """v24 of one anchor's saved models on any rows (the code of the walk-forward, without its refit)."""
    fit, components = comparisons[stamp]
    root = reference._models(components)
    direction, _ = comparator._existing_specialist(window, plan, base, learning, through, schedule, fit, protocol, pins)
    directional = reference.frozen._gate(rows)
    specialist = peer._predict(rows.loc[directional].reset_index(drop=True), {reference.CANDIDATE: direction})
    v21 = peer._predict(rows, {CURRENT: root})
    current = v21[[*KEYS, *LABELS]].assign(**comparator._combined(rows, v21, specialist, CURRENT))
    selected = gate.applies(rows)
    c.require(selected.any() and not (selected & directional).any(), "J4_EXPOSURE_DISJOINT")
    expert = peer._predict(rows.loc[selected].reset_index(drop=True), {V24: _exposure_models(stamp, report, pins)})
    pd.testing.assert_frame_equal(current.loc[selected, KEYS].reset_index(drop=True), expert[KEYS],
                                  check_exact=True, check_dtype=False)
    matrix = current[_cols(CURRENT)].to_numpy(float)
    blend = matrix.copy()
    blend[selected] = (1 - gate.MIX) * matrix[selected] + gate.MIX * expert[_cols(V24)].to_numpy(float)
    return current.assign(**{f"{V24}_{h}": v for h, v in zip(HEADS, blend.T, strict=True)}), int(selected.sum())


def _margin(pins, target):
    """Arm A: the margin blend refitted at each 2026 anchor; the July half is recomputed from the production dirt base."""
    report = flat.production._doc(MARGIN / "report.json", "report_sha", pins)
    c.require(report["report_sha"] == MARGIN_REPORT_SHA, "J4_MARGIN_REPORT")
    rows = flat.production._table(MARGIN / MARGIN_FILE, report["prediction_sha"][MARGIN_FILE], pins)
    rows = flat._order(rows.rename(columns={h: f"A_{h}" for h in HEADS}))
    models = {}
    for role in margin50.WEIGHTS:
        model, inputs = (flat._checked_file(PRODUCTION_DIRT / role / name, PRODUCTION_DIRT_SHAS[f"{role}/{name}"], pins)
                         for name in ("model.txt", "model-inputs.json"))
        models[role] = (lgb.Booster(model_file=str(model)), c.read(inputs))
    july = flat._order(target.loc[target.race_date.ge("2026-07-01")].reset_index(drop=True))
    produced = margin50._predict_blend(july, models, 2)
    archived = rows.loc[rows.race_date.ge("2026-07-01")].reset_index(drop=True)
    pd.testing.assert_frame_equal(produced[KEYS].reset_index(drop=True), archived[KEYS], check_exact=True, check_dtype=False)
    gap = float(np.abs(produced[list(HEADS)].to_numpy(float) - archived[_cols("A")].to_numpy(float)).max())
    c.require(gap <= 1e-12, "J4_MARGIN_PRODUCTION_PARITY")
    return rows, {"report_sha": report["report_sha"], "file_sha": report["prediction_sha"][MARGIN_FILE],
                  "production_dirt_models": PRODUCTION_DIRT_SHAS,
                  "july_half_recomputed_max_abs_gap": gap}


@threadpool_limits.wrap(limits=1)
def tape(output):
    """Build the three arms before and after the shared correction. No score is computed here."""
    plan, eligible, schedule, contract, comparisons, pins, frozen, protocol, report, archived, windows = _context()
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    pins[str(Path(ta.__file__).resolve())] = c.file_sha(ta.__file__)
    base, through, learning, target, _ = reference._inputs(plan, eligible, schedule, contract, pins)
    raw = archived["raw.parquet"]
    checks, extension = {}, []
    for stamp, later in EXTENDED.items():
        window = windows[stamp]
        wide = {**window, "next_anchor": windows[later]["next_anchor"]}
        rows = wf.exact.fitting._rows_for_fold(target, wide)
        values, activated = _chain(rows, stamp, window, plan, base, learning, through, schedule, comparisons,
                                   protocol, report, pins)
        own = values.race_date.lt(window["next_anchor"]).to_numpy()
        expected = wf.exact.fitting._rows_for_fold(raw, window).reset_index(drop=True)
        mine = values.loc[own].reset_index(drop=True)
        columns = [*KEYS, *LABELS, *_cols(CURRENT), *_cols(V24)]
        pd.testing.assert_frame_equal(mine[columns], expected[columns], check_exact=True, check_dtype=False)
        later_rows = values.loc[~own].reset_index(drop=True)
        c.require(set(_half(later_rows.race_date)) == {later}, "J4_EXTENSION_HALF")
        checks[stamp] = {"own_half_bitwise_equal_to_archive": True, "own_half_runners": int(own.sum()),
                         "extended_into": later, "extended_runners": len(later_rows),
                         "exposure_activated_runners_over_both_halves": activated}
        extension.append(later_rows[[*KEYS, *_cols(V24)]].rename(columns={f"{V24}_{h}": f"B_{h}" for h in HEADS}))
    margin, margin_detail = _margin(pins, target)
    frame = raw[[*KEYS, *LABELS]].assign(**{f"C_{h}": raw[f"{V24}_{h}"] for h in HEADS})
    frame = frame.merge(pd.concat(extension, ignore_index=True), on=KEYS, how="left", validate="one_to_one")
    frame = frame.merge(margin[[*KEYS, *_cols("A")]], on=KEYS, how="left", validate="one_to_one")
    later = frame.race_date.ge(SCORED[0])
    c.require(frame.loc[later, [*_cols("A"), *_cols("B")]].notna().all().all()
              and frame.loc[~later, [*_cols("A"), *_cols("B")]].isna().all().all(), "J4_ARM_COVERAGE")
    for arm in ("A", "B"):  # 2025 の行は採点しない。補正は年ごとなので 2026 の行に影響しない
        for h in HEADS:
            frame.loc[~later, f"{arm}_{h}"] = frame.loc[~later, f"C_{h}"]
    with patch.object(exact, "ARMS", ARMS), patch.object(exact, "CONTROL", "C"):
        corrected = exact._correct(frame, pins)
    pd.testing.assert_frame_equal(corrected[KEYS], frame[KEYS], check_exact=True, check_dtype=False)
    archive_corrected = archived["corrected.parquet"]
    gap = float(np.abs(corrected[_cols("C")].to_numpy(float) - archive_corrected[_cols(V24)].to_numpy(float)).max())
    c.require(gap <= 1e-12, "J4_CORRECTED_C_PARITY")
    rows = frame[[*KEYS, *OUTCOMES]].assign(half=_half(frame.race_date))
    for arm in ARMS:
        rows[_cols(f"{arm}_raw")] = frame[_cols(arm)].to_numpy(float)
        rows[_cols(f"{arm}_corrected")] = corrected[_cols(arm)].to_numpy(float)
    rows = flat._order(rows.loc[rows.half.isin(SCORED)].reset_index(drop=True))
    _validate(rows)
    store = ArtifactStore(Path(output).resolve())
    path = store.write_parquet("tape.parquet", rows)
    return store.write_json("tape-report.json", c.seal({
        "schema": "stable-rollover221-j4-extension-tape-v1",
        "tape_sha256": file_sha(path),
        "archive_report_sha": ARCHIVE_REPORT_SHA,
        "extension_checks": checks,
        "margin": margin_detail,
        "corrected_C_max_abs_gap_to_archive": gap,
        "by_half": _by_half(rows),
        "code": _code_pins(),
        "source_pins": pins,
        "scores_computed": False,
    }, "tape_sha"))


def _by_half(rows):
    return {h: {"races": int(g.race_id.nunique()), "runners": len(g), "first": g.race_date.min(), "last": g.race_date.max()}
            for h, g in rows.groupby("half")}


def _code_pins():
    return {"j4_extension": c.file_sha(__file__), "turf_analogue": c.file_sha(ta.__file__),
            "stable_goal_annual_dirt_v23_documented_exposure_fit": c.file_sha(wf.__file__)}


def _validate(rows):
    columns = [col for arm in ARMS for stage in ("raw", "corrected") for col in _cols(f"{arm}_{stage}")]
    values = rows[columns].to_numpy(float)
    c.require(np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
              and set(rows.half) == set(SCORED) and not rows.duplicated(KEYS).any(), "J4_TAPE_VALUES")


def _compare(rows, a, b, halves, stage):
    rows = flat._order(rows.loc[rows.half.isin(halves)].reset_index(drop=True))
    losses = ta.Losses(rows)
    halves_by_day = pd.Series(rows.half.to_numpy()[losses.starts]).groupby(losses.race_day).first()
    strata = halves_by_day.sort_index().to_numpy()
    days = np.arange(len(losses.days))
    a_values, b_values = (rows[_cols(f"{arm}_{stage}")].to_numpy(float) for arm in (a, b))
    return ta.difference(losses, a_values, b_values, days, strata)


def _verified_tape(tape_path, protocol):
    tape_path = Path(tape_path).resolve()
    receipt = c.sealed(c.read(tape_path.with_name("tape-report.json")), "tape_sha")
    rows = pd.read_parquet(tape_path)
    c.require(
        receipt["schema"] == "stable-rollover221-j4-extension-tape-v1"
        and receipt["scores_computed"] is False
        and receipt["tape_sha256"] == file_sha(tape_path)
        and receipt["code"] == _code_pins()
        and all(file_sha(c.ROOT / path) == sha for path, sha in protocol["scoring_code"].items())
        and _by_half(rows) == receipt["by_half"],
        "J4_TAPE_PROVENANCE",
    )
    _validate(rows)
    return rows, receipt


def score(tape_path, output):
    protocol_sha = file_sha(PROTOCOL)
    c.require(PROTOCOL_SHA is not None and protocol_sha == PROTOCOL_SHA, "J4_PROTOCOL_NOT_FROZEN")
    rows, receipt = _verified_tape(tape_path, c.read(PROTOCOL))
    both = SCORED
    primary = {
        "B_minus_A": _compare(rows, "A", "B", both, "corrected"),
        "C_minus_B": _compare(rows, "B", "C", both, "corrected"),
        "C_minus_A": _compare(rows, "A", "C", both, "corrected"),
    }
    verdicts = {name: ta.verdict(metrics) for name, metrics in primary.items()}
    if verdicts["B_minus_A"] == "IMPROVES":
        route = "B_from_january" + ("_then_C" if verdicts["C_minus_B"] == "IMPROVES" else "_through_june")
    else:
        route = "A_from_january" + ("_then_C" if verdicts["C_minus_A"] == "IMPROVES" else "_through_june")
    supporting = {
        **{f"{name}_{half}": _compare(rows, *pair, (half,), "corrected")
           for name, pair in (("B_minus_A", ("A", "B")), ("C_minus_B", ("B", "C")), ("C_minus_A", ("A", "C")))
           for half in both},
        **{f"{name}_raw": _compare(rows, *pair, both, "raw")
           for name, pair in (("B_minus_A", ("A", "B")), ("C_minus_B", ("B", "C")), ("C_minus_A", ("A", "C")))},
    }
    store = ArtifactStore(Path(output).resolve())
    return store.write_json("report.json", c.seal({
        "schema": "stable-rollover221-j4-extension-v1",
        "protocol_sha": protocol_sha,
        "tape": str(Path(tape_path).resolve()),
        "tape_sha256": file_sha(Path(tape_path)),
        "tape_receipt_sha": receipt["tape_sha"],
        "by_half": receipt["by_half"],
        "primary": {name: {"metrics": metrics, "verdict": verdicts[name]} for name, metrics in primary.items()},
        "route": route,
        "supporting": supporting,
        "serving_changed": False,
    }, "report_sha"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("tape")
    t.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--tape", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(tape(args.output) if args.action == "tape" else score(args.tape, args.output))


if __name__ == "__main__":
    main()
