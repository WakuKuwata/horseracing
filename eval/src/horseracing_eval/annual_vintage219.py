"""219 第 2 段 b: どの日にどの年の版のモデルを使うかを、有効化文書の 1 つの記録で決める。

- 記録が無ければ今のまま: 2026-12-31 までは登録の版、延長の記録が覆う日は延長(どちらも 2026 年版)。
- 記録があれば、`effective_from` 以後の日は 2027 年版だけ。それより前の日は 2026 年版だけ。混ぜない。
- 記録は年次版の一覧(annual-2027.json)の sha と、切り替え元の 2026 年版のモデル一式(延長の記録と同じ model_set_sha)に結び付く。
  別のモデル一式・別の一覧には効かない。改ざん・項目の欠け・範囲外は、2026 年の日でも止める(延長の記録と同じ流儀)。
- 2027 年版は 2026 年の品質ファイルの判定を引き継ぐ(利用者の判断 D9-a・2026-12-17)。2027 年の採点は主張しない。
- 切り替えの初日は、延長が覆う最後の日の翌日以前(空白の日を作らない)。一覧は G3 まで済んだもの(COMPLETE)だけ。

標準ライブラリだけ: API はモデルのライブラリなしでこれを読む。ファイルの中身の確認(一覧の各ファイルの sha)は読み込みの側(annual219.serving)が行う。
"""

from __future__ import annotations

import datetime as dt
import re

from . import vintage_extension219 as X
from .source_exclusive180 import digest, file_sha, require

KEY = "annual_vintage"
KIND = "NATIVE_ANNUAL_VINTAGE_V1"
BASIS = "USER_APPROVED_ANNUAL_RETRAIN_WITH_ADOPTED_PROCEDURE"
QUALITY_BASIS = "INHERITED_2026_QUALITY_FILE_D9A"
SERVING_YEAR = 2027
MODEL_VINTAGE = 2027
DATA_THROUGH = "2026-11-08"
FIRST_DAY = dt.date(2027, 1, 1)
SERVING_THROUGH = dt.date(2027, 12, 31)
MANIFEST_SCHEMA = "annual219-manifest-v1"
REGISTERED = "registered2026"
EXTENDED = "extension2026"
ANNUAL = "annual2027"
_SHA = re.compile(r"[0-9a-f]{64}")
_FIELDS = frozenset(
    {
        "kind",
        "basis",
        "authorized_by",
        "authorized_on",
        "serving_year",
        "model_vintage",
        "data_through",
        "effective_from",
        "serving_through",
        "manifest",
        "replaces_model_set_sha",
        "quality_basis",
        "quality_file_sha",
        "quality_claimed_for_serving_year",
        "forward_results_used",
        "evidence",
        "vintage_sha",
    }
)


def _day(value):
    try:
        return dt.date.fromisoformat(value) if type(value) is str else None
    except ValueError:
        return None


def _ref(value, keys):
    return (
        isinstance(value, dict)
        and set(value) == keys
        and type(value["path"]) is str
        and _SHA.fullmatch(str(value["file_sha"])) is not None
    )


def validate(activation, *, check_evidence=False):
    """有効化文書の記録を返す。無ければ None。不正なら止める。

    ``check_evidence`` は一覧と証拠のファイルの sha も確かめる(適用の時・読み込みの時。予測ごとではない)。
    """
    require(isinstance(activation, dict), "ANNUAL_VINTAGE_INPUT_INVALID")
    value = activation.get(KEY)
    if value is None:
        return None
    require(isinstance(value, dict) and set(value) == _FIELDS, "ANNUAL_VINTAGE_INVALID")
    authorized, first, through = (
        _day(value[k]) for k in ("authorized_on", "effective_from", "serving_through")
    )
    manifest = value["manifest"]
    require(
        value["vintage_sha"] == digest({k: v for k, v in value.items() if k != "vintage_sha"})
        and value["kind"] == KIND
        and value["basis"] == BASIS
        and value["authorized_by"] == "user"
        and value["serving_year"] == SERVING_YEAR
        and value["model_vintage"] == MODEL_VINTAGE
        and value["data_through"] == DATA_THROUGH
        and value["quality_basis"] == QUALITY_BASIS
        and value["quality_claimed_for_serving_year"] is False
        and value["forward_results_used"] is False
        and None not in (authorized, first, through)
        and through == SERVING_THROUGH
        and FIRST_DAY <= first <= through
        and authorized < first
        and _ref(manifest, {"path", "file_sha", "annual_sha", "status"})
        and _SHA.fullmatch(str(manifest["annual_sha"])) is not None
        and manifest["status"] == "COMPLETE"
        and _ref(value["evidence"], {"path", "file_sha"}),
        "ANNUAL_VINTAGE_INVALID",
    )
    # 切り替え元: 今の 2026 年版のモデル一式と品質ファイル。延長の記録も(あれば)正しいこと。
    extension_last = X.last_day(activation)
    require(
        activation.get("model_year") == X.MODEL_VINTAGE
        and value["replaces_model_set_sha"] == X.model_set_sha(activation)
        and value["quality_file_sha"] == activation.get("quality_file_sha"),
        "ANNUAL_VINTAGE_TARGET_DIFFERS",
    )
    require(first <= extension_last + dt.timedelta(days=1), "ANNUAL_VINTAGE_LEAVES_A_GAP")
    if check_evidence:
        for ref in (manifest, value["evidence"]):
            try:
                same = file_sha(ref["path"]) == ref["file_sha"]
            except OSError:
                same = False
            require(same, "ANNUAL_VINTAGE_EVIDENCE_CHANGED")
    return value


def vintage_for_day(activation, day):
    """その日に使う版。どの版も覆わない日は止める。"""
    require(type(day) is dt.date, "ANNUAL_VINTAGE_INPUT_INVALID")
    value = validate(activation)  # 記録が不正なら 2026 年の日でも止める
    if value is not None and day >= _day(value["effective_from"]):
        require(day <= SERVING_THROUGH, "SOURCE_MODEL_YEAR_UNSUPPORTED")
        return ANNUAL
    if day <= X.REGISTERED_THROUGH:
        return REGISTERED
    require(X.covers(activation, day), "SOURCE_MODEL_YEAR_UNSUPPORTED")
    return EXTENDED


def require_vintage(activation, day, used):
    """読み込んだ束・保存済みの受領の版が、その日の版と同じであること。違えば混在として止める。"""
    require(used in (REGISTERED, EXTENDED, ANNUAL), "ANNUAL_VINTAGE_INPUT_INVALID")
    expected = vintage_for_day(activation, day)
    same_family = {expected, used} <= {REGISTERED, EXTENDED}
    require(used == expected or same_family, "ANNUAL_VINTAGE_MIXED")
    return expected


def last_day(activation):
    """有効化文書が提供できる最後の日。"""
    value = validate(activation)
    return SERVING_THROUGH if value is not None else X.last_day(activation)


def audit(activation, day):
    """2027 年版で出した予測が記録するもの。2026 年版の日は None(延長の監査は延長の側)。"""
    if vintage_for_day(activation, day) != ANNUAL:
        return None
    value = validate(activation)
    return {
        "vintage_sha": value["vintage_sha"],
        "model_vintage": MODEL_VINTAGE,
        "data_through": DATA_THROUGH,
        "annual_sha": value["manifest"]["annual_sha"],
        "effective_from": value["effective_from"],
        "quality_basis": QUALITY_BASIS,
        "quality_claimed_for_serving_year": False,
    }


def build(activation, *, authorized_on, effective_from, manifest_path, manifest_doc, evidence_path):
    """``activation[KEY]`` に入れる封印した記録。呼び出し側が有効化文書を封印し直す。"""
    require(
        manifest_doc.get("schema_version") == MANIFEST_SCHEMA
        and manifest_doc.get("serving_year") == SERVING_YEAR
        and manifest_doc.get("data_through") == DATA_THROUGH
        and manifest_doc.get("reused_from_activation", {}).get("quality_file_sha")
        == activation.get("quality_file_sha"),
        "ANNUAL_VINTAGE_MANIFEST_DIFFERS",
    )
    value = {
        "kind": KIND,
        "basis": BASIS,
        "authorized_by": "user",
        "authorized_on": authorized_on.isoformat(),
        "serving_year": SERVING_YEAR,
        "model_vintage": MODEL_VINTAGE,
        "data_through": DATA_THROUGH,
        "effective_from": effective_from.isoformat(),
        "serving_through": SERVING_THROUGH.isoformat(),
        "manifest": {
            "path": str(manifest_path),
            "file_sha": file_sha(manifest_path),
            "annual_sha": manifest_doc["annual_sha"],
            "status": manifest_doc.get("status"),
        },
        "replaces_model_set_sha": X.model_set_sha(activation),
        "quality_basis": QUALITY_BASIS,
        "quality_file_sha": activation.get("quality_file_sha"),
        "quality_claimed_for_serving_year": False,
        "forward_results_used": False,
        "evidence": {"path": str(evidence_path), "file_sha": file_sha(evidence_path)},
    }
    value["vintage_sha"] = digest(value)
    validate({**activation, KEY: value}, check_evidence=True)
    return value
