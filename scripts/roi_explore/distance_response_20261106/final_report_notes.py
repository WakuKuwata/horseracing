"""Append provenance notes after auditing; no model, metric, or selection changes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/distance-response-20261106"
QA = ROOT / "artifacts/distance-response-independent-20261106"
REPORT = ROOT / "docs/research/distance-response-20261106.md"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert read(QA / "full/result.json")["status"] == "PASS"
    assert read(QA / "replay-annual-review/result.json")["status"] == "PASS"
    assert "## 数値と監査の補足" not in REPORT.read_text()
    original_sha = sha(REPORT)
    preflight = read(QA / "preflight/result.json")
    frozen = read(OUT / "protocol.json")
    rows = preflight["cohorts"]
    error = max(d["maximum_float64_absolute_difference"] for c in rows.values() for d in c["differences"].values())
    cast = {c: v["differences"]["dr_target_leverage"] for c, v in rows.items()}
    notes = ["", "## 数値と監査の補足", "",
        f'主24本前に{len(frozen["input_and_source_sha256"])} bindingsを固定。protocol SHA={sha(OUT / "protocol.json")}。準備は初回42.96秒、neutral AA初回32.86秒、smoke/AA/主学習/採点のモデル・数値処理は各初回。局所ridge descriptor計算は3集合合計704049行（oracleは独立に再計算）、global target-trained parameter fit0。', "",
        f'独立全新特徴のfloat64最大絶対差={error:.17g}。slope/delta/neffのfloat32 cast差0。leverageだけlong {cast["long"]["different_cast_values"]}行、judged {cast["judged389"]["different_cast_values"]}行、nearpost {cast["nearpost21"]["different_cast_values"]}行でcast差があり、最大絶対差={max(v["maximum_cast_absolute_difference"] for v in cast.values()):.17g}、最大ULP={max(v["maximum_ulp_distance"] for v in cast.values())}。xbarの微小丸め差がdx²へ入るゼロ付近の差で、固定abs1e-10契約は満たすがcast bit一致や木のゼロ付近分岐まで不変とは主張しない。後付けsnap/再fitは行わず、native72本の監査は作者の凍結入力から行った。', "",
        "独立syntheticは初回unknown surfaceがpandas mapでNaNへ変換されるcaseのoracle guard不足で失敗。root診断後の限定retry1でguard1行を修正し21case PASS、作者featureは初めからisna guardがあり変更0。commonのNUMEXPR1追加とannual補助source追加は式不変として来歴を保存し、syntheticの再試行2回目はしていない。", "",
        "作者27feature/prepare testsと38runner testsは初回PASS、再実行0。root report草案のwith文同一行E701だけRuffで失敗し、独立診断後AST同一の改行で限定Ruff retry1 PASS。初回result/manifestをattempt01名で保全したため、原manifestは当時layoutの記録で現在のglobal path mappingとして検証済みとは呼ばない。transitionとactive evidenceが移動後の原失敗bytes、before/after report source、初回tests/ruff・retryruffログを固定する。これは学習・数値結果の変更ではない。", "",
        "全2026 replayのaccuracy_by_yearと独立aggregate、policy年別armsも追加のfit/score/bootstrap0で一致を確認した。本文生成後の本補足追加だけをfinal-report-notes-receipt.jsonで記録し、最終本文を二者レビューしてからcompletionを作る。", ""]
    with REPORT.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(notes))
    evidence = [Path(__file__), OUT / "protocol.json", QA / "preflight/result.json", QA / "full/result.json", QA / "replay-annual-review/result.json", ROOT / "artifacts/distance-response-feature-unit-20261106/transition.json", ROOT / "artifacts/distance-response-feature-unit-20261106/evidence-sha256.json", QA / "synthetic-source-amendment.json"]
    result = {"status": "PASS", "original_generated_report_sha256": original_sha, "final_report_sha256": sha(REPORT), "changes": "append provenance and numerical limitations only", "new_fits": 0, "new_scores": 0, "source_and_input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in evidence}}
    with (OUT / "final-report-notes-receipt.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
