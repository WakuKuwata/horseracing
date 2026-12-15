"""219 第 1 段: 2026 年版モデルの期限つきの延長を、コード・記録・暦・設定・取得方針の一体で入れる。

利用者の判断(2026-12-15・specs/219-rollover-2027-place-heads/spec.md §3 D1-a): 2027 年の予測に
2026 年版のモデルを期限つきで使う。登録・品質・採用文書・保存済みの予測は 1 バイトも変えない。

206 の封印つき release(scripts/native_refresh206/release.py の _patch_release・rollback)を使う
(210 と同じ)。2 つのロックの下で次を行い、どこかで失敗したら全部戻す。

  1. 適用前に、直近の開催日の入力を今のコードで読み直して控える(新しいプロセス)
  2. パッチ(extension.patch)→ sha 照合
  3. 暦: 今の受領(2026-11-01〜12-31)に取得済みの 2027 年の公式の暦をつないだ受領を別の場所に書く
     (元の暦のファイルは残す。191 の採用文書がそれを固定している)
  4. 有効化文書: 延長の記録と新しい暦を入れて封印し直す
  5. 取得方針: 延長の期限までの 2027 年の開催日を足す
  6. 固定の張り替え、朝の設定の期限と暦のハッシュ
  7. 新しいプロセスで検証: 206 の検査、延長の検査、2027 年最初の開催日の各段の日付の検査、
     そして 1 と同じ読み直しが 1 と同じ結果になること

過去走(P)を作る past.py は変えない: 過去走の土台・保存済みの日次入力・CLR の研究登録がそのバイト列を
固定している。past.py は「成績の年 == 予測日の年」を要求するので、2027 年の日は過去走の入力が検証されず、
予測は登録どおり 112 列のモデル(win112)に縮退する。検証はこの事実を記録する。

    live/.venv/bin/python -m scripts.rollover219.release status
    live/.venv/bin/python -m scripts.rollover219.release plan --expires 2027-02-28
    live/.venv/bin/python -m scripts.rollover219.release rehearse --out artifacts/rollover219/<id> \
        --evidence artifacts/rollover219/evidence/evidence.json --authorized-on 2026-12-15 --expires 2027-02-28
    live/.venv/bin/python -m scripts.rollover219.release apply    (rehearse と同じ引数)
    live/.venv/bin/python -m scripts.rollover219.release rollback --out artifacts/rollover219/<id>
    live/.venv/bin/python -m scripts.rollover219.release revoke --out artifacts/rollover219/<id>-revoke

rehearse は apply と同じ手順を検証の最後まで進め、そこで意図して中止する: 206 の「失敗したら全部戻す」が
同じロックの中で 3 つの設定ファイルとパッチ対象を戻す(ロックを手放して適用状態が残る瞬間が無い)。
戻ったあと、バイト列・ツリー・読み直しが元どおりであることを確かめる。今年の開催が残っていても使える。
apply は今年の最終開催の後だけ: 取得方針を書き換えると 10 時の買い目(2026 年の release)が持つ
取得方針の固定が外れるため。rollback は apply が書いた 3 ファイルがそのまま残っている間だけ
(その後の出馬表登録を上書きしない)。revoke は止め方: 有効化文書から延長の記録だけを外して封印し直す。
コードは残るが、記録が無ければ 2026-12-31 が最終日に戻る(2027 年の出馬表が登録された後でも使える。
開催日は --allow-meeting-day を付けたときだけ)。

apply・rehearse は開催日(つないだ後の暦で判定)と、定時ジョブの時間帯を拒否する: 10:45〜18:30 JST だけ
(10 時の買い目 09:57・朝の取得 07:20〜・前日予測 19:00〜・日付の変わり目・06:00 の常駐の入れ替えを外す)。
常駐プロセスは自分の読んだコードが変わると次の区切りで終了し、launchd が新しいコードで起こし直す。
適用後は API を再起動する。
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts.jrdb_morning184 import common as C
from scripts.native_refresh206 import release as R

KIND = "ROLLOVER219_EXTENSION_V1"
REVOKE_KIND = "ROLLOVER219_EXTENSION_REVOKE_V1"
REHEARSAL_KIND = "ROLLOVER219_EXTENSION_REHEARSAL_V1"
HERE = Path(__file__).resolve().parent
PATCH = HERE / "extension.patch"
BASE_SHAS = HERE / "extension.base-sha256.txt"
AFTER_SHAS = HERE / "extension.after-sha256.txt"
CONTRACT = "eval/src/horseracing_eval/vintage_extension219.py"
#: Created by the patch; a file already there is not this release's to overwrite.
NEW_FILES = (
    CONTRACT,
    "eval/tests/unit/test_vintage_extension219.py",
    "scripts/tests/test_vintage_extension219_chain.py",
)
#: The official 2027 calendar another task fetched and verified on 2026-11-27 (no new request here).
FORECAST = R.ROOT / "artifacts/sk-10am-purchase-live/winner-releases/annual/2027/forecast-calendar-2027.json"
CALENDAR_OUT = R.ROOT / "artifacts/source-exclusive180/calendar/extended-219/calendar-receipt.json"
EVIDENCE_ROOT = R.ROOT / "artifacts/rollover219"
JST = dt.timezone(dt.timedelta(hours=9))
#: apply/rehearse rewrite pinned code and the activation: only between the scheduled jobs.
WORK_HOURS = (dt.time(10, 45), dt.time(18, 30))
SERVICE_ROOT = R.ROOT / "artifacts/source-exclusive180/service"
YEAR_UNSUPPORTED = "SOURCE_MODEL_YEAR_UNSUPPORTED"
#: A day whose results are not in the history yet is refused with this reason and no other.
WAITING_FOR_RESULTS = "SOURCE_SCHEDULED_HISTORY_MISSING"
_orig_patch_set = R._patch_set


class _Rehearsed(Exception):
    """Raised on purpose once a rehearsal has verified everything: 206 then restores every byte."""


def _now():
    return dt.datetime.now(JST)


def _patch_set(kind):
    if kind == KIND:
        return PATCH, BASE_SHAS, AFTER_SHAS
    return _orig_patch_set(kind)


R._patch_set = _patch_set


def _contract():
    """Imported late: the module exists only once the patch is applied."""
    from horseracing_eval import vintage_extension219

    return vintage_extension219


def _tree():
    present = [name for name in NEW_FILES if (R.ROOT / name).exists()]
    if R._matches(AFTER_SHAS):
        return "patched"
    return "base" if R._matches(BASE_SHAS) and not present else "other"


# --- the calendar ---------------------------------------------------------------------------------


def merged_calendar(model):
    """Today's verified receipt with the verified 2027 receipt appended; the 2026 cells are untouched."""
    from horseracing_eval import source_exclusive180 as contract
    from horseracing_eval.source_calendar180 import validate_official_calendar_receipt

    active = model["official_calendar"]
    C.require(
        C.file_sha(model["official_calendar_path"]) == model["official_calendar_file_sha"]
        and C.read(model["official_calendar_path"]) == active,
        "ROLLOVER219_ACTIVE_CALENDAR_CHANGED",
    )
    validate_official_calendar_receipt(active)
    forecast = C.sealed(C.read(FORECAST), "receipt_sha")
    validate_official_calendar_receipt(forecast)
    C.require(
        active["coverage_through"] == "2026-12-31"
        and forecast["coverage_from"] == "2027-01-01"
        and forecast.get("source_year") == 2027
        and forecast["source_contract_sha"] == active["source_contract_sha"]
        and not set(active["venues_by_day"]) & set(forecast["venues_by_day"]),
        "ROLLOVER219_CALENDARS_DO_NOT_JOIN",
    )
    merged = {k: v for k, v in active.items() if k != "receipt_sha"}
    merged["coverage_through"] = forecast["coverage_through"]
    merged["venues_by_day"] = {**active["venues_by_day"], **forecast["venues_by_day"]}
    merged["raw_files"] = [*active["raw_files"], *forecast["raw_files"]]
    merged["calendar_day_proof"] = {
        **active["calendar_day_proof"],
        "days": [*active["calendar_day_proof"]["days"], *forecast["calendar_day_proof"]["days"]],
    }
    merged["receipt_sha"] = contract.digest(merged)
    validate_official_calendar_receipt(merged)
    _same_2026(active, merged)
    return merged


def _same_2026(old, new):
    """Every day the old receipt covers says the same thing in the new one."""
    cells = lambda c: [d for d in c["calendar_day_proof"]["days"] if d["day"] <= old["coverage_through"]]  # noqa: E731
    C.require(
        new["coverage_from"] == old["coverage_from"]
        and {k: v for k, v in new["venues_by_day"].items() if k <= old["coverage_through"]} == old["venues_by_day"]
        and cells(new) == cells(old),
        "ROLLOVER219_CALENDAR_2026_PART_DIFFERS",
    )


def _extension_days(calendar, expires):
    """Scheduled days the extension can serve: after the registered window, up to its expiry."""
    return sorted(d for d in calendar["venues_by_day"] if "2026-12-31" < d <= expires.isoformat())


def _policy_bytes(raw, days):
    """The policy file with ``days`` approved for capture; byte-identical when nothing is added."""
    policy = json.loads(raw)
    text = lambda value: (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()  # noqa: E731
    C.require(text(policy) == raw, "ROLLOVER219_POLICY_TEXT_UNEXPECTED")
    dates = policy["capture_only_dates"]
    C.require(dates == sorted(dates) and max(dates) <= "2026-12-31", "ROLLOVER219_POLICY_DATES_UNEXPECTED")
    policy["capture_only_dates"] = [*dates, *days]
    return text(policy)


# --- fresh-process probes -------------------------------------------------------------------------


def _frame_sha(frame):
    import pandas as pd

    ordered = frame.reindex(sorted(frame.columns), axis=1)
    hashed = pd.util.hash_pandas_object(ordered, index=True).to_numpy().tobytes()
    shape = repr([(c, str(t)) for c, t in ordered.dtypes.items()]) + str(ordered.index.dtype)
    return hashlib.sha256(shape.encode() + hashed).hexdigest()


def _reason(call):
    try:
        return {"ok": call()}
    except Exception as error:  # the reason is the result
        return {"refused": f"{type(error).__name__}: {error}"}


def _gates(model, quality, day):
    """Which adopted stages and displays apply on ``day``. Runs on the base tree and the patched one."""
    from horseracing_eval import head_display210 as D
    from horseracing_eval import jrdb_production183 as S183
    from horseracing_eval import jrdb_production187 as S187
    from horseracing_eval import jrdb_production191 as S191
    from horseracing_eval import jrdb_production201 as S201
    from horseracing_eval import jrdb_production203 as S203
    from horseracing_eval import jrdb_production204 as S204

    try:
        sk = _contract().sk_adoption
    except ImportError:  # the base tree
        sk = lambda a, d: S201.validate_adoption(a, day=d)  # noqa: E731
    return {
        "win112": _reason(lambda: S183.validate_adoption(model, quality, day=day) is not None),
        "winB50": _reason(lambda: S187.validate_adoption(model, S191.fallback_quality(quality), day=day) is not None),
        "winCLR": _reason(lambda: S191.validate_adoption(model, quality, day=day) is not None),
        "winSK": _reason(lambda: sk(model, day) is not None),
        "early_10am": _reason(lambda: S203.enabled_for(model, day)),
        "early_head": _reason(lambda: S204.active_early_head(model, day)),
        "market_sk": _reason(lambda: S204.validate_adoption(model, day=day) is not None),
        "annual": _reason(lambda: S204.annual_winner_applies(model, day)),
        "calibration": _reason(lambda: S204.active_calibration(model, day) is not None),
        "top2_shown": _reason(lambda: D.head_state(model, quality, "top2", day=day)[0]),
        "top3_shown": _reason(lambda: D.head_state(model, quality, "top3", day=day)[0]),
    }


def _replay_day(model):
    days = [d for d in map(dt.date.fromisoformat, model.get("past_inputs", {})) if d.year == 2026]
    C.require(days, "ROLLOVER219_NO_SERVED_DAY")
    return max(days)


def _served_receipts(day):
    """The last committed prediction of ``day`` (by its completion time) for each head served."""
    found = {}
    for path in sorted((SERVICE_ROOT / day.isoformat()).glob("*/prediction-*/compute-receipt.json")):
        if path.with_name("compute-receipt.committed.json").is_file():
            receipt = C.read(path)
            audit = receipt["prediction_audit"]
            at = (dt.datetime.fromisoformat(audit["completed_at"]), str(path))
            if audit["head"] not in found or at > found[audit["head"]][0]:
                found[audit["head"]] = (at, path, receipt)
    return [found[head][1:] for head in sorted(found)]


def _predict_again(runtime, policy, day, path, receipt):
    """One served race predicted again from its own sealed receipts with the code on disk."""
    from horseracing_live.source_exclusive180 import build_native_live_projection
    from horseracing_training.source_exclusive180.production import predict_native

    audit = receipt["projection_audit"]
    # predict_native reads the clock twice: at its start, and at its end to pick the head and the
    # blend weights. The receipt holds both readings.
    readings = [dt.datetime.fromisoformat(receipt["prediction_audit"][k]) for k in ("started_at", "completed_at")]
    clock = lambda: readings.pop(0) if len(readings) > 1 else readings[0]  # noqa: E731
    projection = build_native_live_projection(
        runtime["history"],
        entry_receipt=runtime["entry"],
        expected_entry_receipt_sha=runtime["entry_sha"],
        official_receipts=receipt["official_receipts"],
        expected_official_receipt_shas=receipt["official_receipt_shas"],
        expected_history_sha=runtime["config"]["history_raw_rows_sha"],
        day=day,
        cutoff=dt.datetime.fromisoformat(audit["cutoff"]),
        policy=policy,
        race_ids=[receipt["race_id"]],
        expected_history_fast_sha=runtime["history"].audit.get("fast_frame_sha"),
    )
    prediction = predict_native(runtime["production"], projection, clock=clock, additions=runtime.get("additions"))
    frame = prediction.frame.sort_values("horse_number")
    served = {r["horse_number"]: r for r in receipt["predictions"]}
    same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and float(a) == float(b))  # noqa: E731
    clean = lambda v: None if v is None or v != v else float(v)  # noqa: E731
    return {
        "receipt": str(path.relative_to(SERVICE_ROOT)),
        "race_id": receipt["race_id"],
        "served_head": receipt["prediction_audit"]["head"],
        "served_completed_at": receipt["prediction_audit"]["completed_at"],
        "head": prediction.audit["head"],
        "hidden_heads": prediction.audit.get("hidden_heads"),
        "projection_sha": prediction.audit["projection_sha"],
        "same_projection_as_served": prediction.audit["projection_sha"] == audit["projection_sha"],
        "prediction_rows_sha": prediction.audit["prediction_rows_sha"],
        "values": {
            int(row.horse_number): [repr(clean(getattr(row, c))) for c in ("p_raw", "p_top2_raw", "p_top3_raw")]
            for row in frame.itertuples()
        },
        # Bit-for-bit what production stored that day (informative: the history may have grown since).
        "identical_to_served": all(
            row.horse_number in served
            and all(same(clean(getattr(row, c)), served[row.horse_number][c]) for c in ("p_raw", "p_top2_raw", "p_top3_raw"))
            for row in frame.itertuples()
        )
        and len(frame) == len(served),
    }


def probe(day=None):
    """A served 2026 day read and predicted again with the code on disk: no database, no HTTP,
    nothing written.

    The same call before and after the release must give the same answer: the inputs every stage
    reads (and their bytes), which stages apply, what is shown, and the probabilities of one served
    race per head, predicted again from that race's own sealed receipts.
    """
    from horseracing_eval import source_exclusive180 as contract
    from scripts.source_exclusive180 import service

    model = C.sealed(C.read(R.MODEL), "activation_sha")
    quality = C.read(model["quality_path"])
    day = day or _replay_day(model)
    noon = dt.datetime.combine(day, dt.time(12), JST)
    policy = contract.load_policy(R.POLICY)
    runtime = service.load_runtime(R.MODEL, day=day, policy=policy, clock=lambda: noon)
    additions = runtime["additions"] or {}
    receipts = _served_receipts(day)
    C.require(receipts, "ROLLOVER219_NO_SERVED_PREDICTION")
    return {
        "day": day.isoformat(),
        "statuses": {k: v for k, v in sorted(runtime.items()) if k.endswith(("_status", "_reason"))},
        "inputs": {
            name: _frame_sha(additions[name]["frame"])
            for name in ("workout", "past", "relative")
            if isinstance(additions.get(name), dict) and "frame" in additions[name]
        },
        "sk_rows": {
            name: _frame_sha(additions["sk"][name]) for name in ("kyi_rows", "sed_rows") if "sk" in additions
        },
        "gates": _gates(model, quality, day),
        "predictions": [_predict_again(runtime, policy, day, path, receipt) for path, receipt in receipts],
    }


def verify(day):
    """Fresh process, patched tree: the record, the calendar, the settings and a 2027 day agree."""
    from horseracing_eval import source_exclusive180 as contract
    from horseracing_eval.source_calendar180 import validate_official_calendar_receipt
    from scripts.jrdb_production187 import past

    V = _contract()
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings, _, policy = C.load_settings(R.SETTINGS)
    quality = C.read(model["quality_path"])
    value = V.validate(model, check_evidence=True)
    C.require(value is not None, "ROLLOVER219_NOT_EXTENDED")
    pinned = str(Path(V.__file__).resolve())
    C.require(pinned in model["code_hashes"] and pinned in settings["code_hashes"], "ROLLOVER219_CONTRACT_NOT_PINNED")
    expires = dt.date.fromisoformat(value["expires"])
    calendar = C.read(model["official_calendar_path"])
    validate_official_calendar_receipt(calendar)
    days = _extension_days(calendar, expires)
    C.require(
        calendar == model["official_calendar"]
        and Path(model["official_calendar_path"]) == CALENDAR_OUT
        and C.file_sha(CALENDAR_OUT) == model["official_calendar_file_sha"] == settings["calendar_file_sha"]
        and days,
        "ROLLOVER219_CALENDAR_NOT_INSTALLED",
    )
    C.require(settings["expires"] == value["expires"], "ROLLOVER219_SETTINGS_EXPIRY_DIFFERS")
    C.require(set(days) <= set(policy["capture_only_dates"]), "ROLLOVER219_CAPTURE_DAYS_MISSING")

    first, last = dt.date.fromisoformat(days[0]), dt.date.fromisoformat(days[-1])
    after = min(d for d in map(dt.date.fromisoformat, calendar["venues_by_day"]) if d > expires)
    on = {k: {"ok": True} for k in ("win112", "winB50", "winCLR", "winSK", "market_sk", "annual", "calibration")}
    for target in (first, last):
        gates = _gates(model, quality, target)
        C.require(
            {k: gates[k] for k in on} == on
            and gates["early_head"] == {"ok": "winSK204"}
            and gates["top2_shown"] == {"ok": False},  # the 2026 authorization does not carry over
            "ROLLOVER219_EXTENSION_DAY_GATES_UNEXPECTED",
        )
    C.require(
        not V.covers(model, after)
        and "ok" not in _gates(model, quality, after)["winB50"]
        and _gates(model, quality, after)["winSK"] == {"ok": False},
        "ROLLOVER219_EXPIRY_NOT_ENFORCED",
    )

    def serve(target):
        return _reason(
            lambda: contract.validate_activation(
                model, policy=policy, quality=quality, quality_file_sha=model["quality_file_sha"], day=target
            )
            is model
        )

    served = serve(first)
    C.require(
        served == {"ok": True} or served == {"refused": f"SourceNotReady: {WAITING_FOR_RESULTS}"},
        "ROLLOVER219_FIRST_DAY_REFUSED",
    )
    C.require(serve(after) == {"refused": f"SourceNotReady: {YEAR_UNSUPPORTED}"}, "ROLLOVER219_EXPIRY_NOT_ENFORCED")
    # past.py stays as registered (the frozen base, the sealed day inputs and the CLR research
    # registration pin its bytes), and its formal-result check asks for the target's own year. So
    # a 2027 day is expected to have no verified past inputs: prediction then keeps its registered
    # fallback to the 112-column head. Recorded, not required (read-only; no request).
    preflight = _reason(lambda: past.preflight(settings, first))
    return {
        "status": "VERIFIED",
        "extension_sha": value["extension_sha"],
        "expires": value["expires"],
        "extension_days": days,
        "first_day": {"day": first.isoformat(), "serving": served},
        "first_refused_day": after.isoformat(),
        "past_inputs_on_first_day": preflight
        if "refused" in preflight
        else {k: preflight["ok"][k] for k in ("status", "available_formal_days", "missing_formal_days")},
        "replay": probe(day),
    }


def verify_revoked(day=None):
    """Fresh process after a revoke: everything still loads, the last 2026 day is served as before,
    and every 2027 day is refused for the year and for nothing else."""
    from horseracing_eval import source_exclusive180 as contract

    V = _contract()
    policy = contract.load_policy(R.POLICY)
    R._validate_serving(policy)
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    quality = C.read(model["quality_path"])
    C.require(V.KEY not in model and V.last_day(model) == V.REGISTERED_THROUGH, "ROLLOVER219_REVOKE_INCOMPLETE")
    R._load_production(model)
    C.load_settings(R.SETTINGS)

    def serve(target):
        return _reason(
            lambda: contract.validate_activation(
                model, policy=policy, quality=quality, quality_file_sha=model["quality_file_sha"], day=target
            )
            is model
        )

    served = [d for d in map(dt.date.fromisoformat, model.get("entry_receipts", {})) if d <= V.REGISTERED_THROUGH]
    C.require(served, "ROLLOVER219_NO_SERVED_DAY")
    last = serve(max(served))
    C.require(
        last == {"ok": True} or last == {"refused": f"SourceNotReady: {WAITING_FOR_RESULTS}"},
        "ROLLOVER219_REVOKE_BROKE_2026",
    )
    later = sorted(d for d in model["official_calendar"]["venues_by_day"] if d > V.REGISTERED_THROUGH.isoformat())
    for target in filter(None, [later[0] if later else None, later[-1] if later else None]):
        C.require(
            serve(dt.date.fromisoformat(target)) == {"refused": f"SourceNotReady: {YEAR_UNSUPPORTED}"}
            and not V.covers(model, dt.date.fromisoformat(target)),
            "ROLLOVER219_REVOKE_INCOMPLETE",
        )
    return {"status": "REVOKED_AND_VERIFIED", "last_2026_day": {"day": max(served).isoformat(), "serving": last}}


def _fresh(action, *extra):
    done = subprocess.run(
        [sys.executable, "-m", "scripts.rollover219.release", action, *extra],
        cwd=R.ROOT, capture_output=True, text=True,
    )
    C.require(done.returncode == 0, f"ROLLOVER219_FRESH_{action.upper()}_FAILED: {done.stderr.strip()[-400:]}")
    return json.loads(done.stdout)


# --- status and plan ------------------------------------------------------------------------------


def status():
    """Read-only: do the tree, the activation, the settings and the pins form one release state?"""
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
    tree = _tree()
    stale = sorted(R._stale(model["code_hashes"]) | R._stale(settings["code_hashes"]))
    extended = "vintage_extension" in model
    return {
        "tree": tree,
        "extended": extended,
        "expires": model.get("vintage_extension", {}).get("expires"),
        "settings_expires": settings["expires"],
        "calendar_through": model["official_calendar"]["coverage_through"],
        "stale_pins": stale,
        "pins_bound": settings["inference_code_hashes"] == model["code_hashes"],
        "consistent": (
            not stale
            and settings["inference_code_hashes"] == model["code_hashes"]
            and (tree == "patched" or not extended)
            and (not extended or _fresh("verify")["status"] == "VERIFIED")
        ),
        "ten_am_policy_pin": R._ten_am_pin(),
        "model_activation_sha": model["activation_sha"],
        "settings_sha": settings["settings_sha"],
    }


def plan(*, expires, today=None):
    """Read-only: what apply would change, for the person who decides."""
    today = R._today(today)
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
    calendar = merged_calendar(model)
    days = _extension_days(calendar, expires)
    last_2026 = max(d for d in model["official_calendar"]["venues_by_day"])
    return {
        "today": today.isoformat(),
        "tree": _tree(),
        "already_extended": "vintage_extension" in model,
        "code_files": sorted(str(p.relative_to(R.ROOT)) for p in R._shas(AFTER_SHAS)),
        "expires": expires.isoformat(),
        "capture_days_added": days,
        "calendar": {
            "from": calendar["coverage_from"],
            "through": calendar["coverage_through"],
            "scheduled_days": len(calendar["venues_by_day"]),
            "written_to": str(CALENDAR_OUT),
            "old_file_kept": model["official_calendar_path"],
        },
        "settings_expires": {"before": settings["expires"], "after": expires.isoformat()},
        "apply_allowed_from": (dt.date.fromisoformat(last_2026) + dt.timedelta(days=1)).isoformat(),
        "ten_am_policy_pin_now": R._ten_am_pin(),
    }


# --- apply ----------------------------------------------------------------------------------------


def _evidence(evidence):
    evidence = Path(evidence).absolute()
    C.require(
        evidence.is_file()
        and evidence.is_relative_to(EVIDENCE_ROOT)
        and not any(p.is_symlink() for p in (evidence, *evidence.parents)),
        "ROLLOVER219_EVIDENCE_REQUIRED",
    )
    return evidence


@contextmanager
def _extending(*, out, evidence, authorized_on, expires, today, before_probe, record, rehearsal):
    """Inside R._patch_release: the record, the calendar and the policy before the re-pin; the
    settings after it; then the fresh checks. A rehearsal stops there on purpose."""
    repin, fresh = R._repin, R._verify_fresh

    def extend_then_repin(model_extra=(), settings_extra=()):
        V = _contract()
        model = C.sealed(C.read(R.MODEL), "activation_sha")
        C.require(V.KEY not in model, "ROLLOVER219_ALREADY_EXTENDED")
        old_calendar = model["official_calendar"]
        calendar = merged_calendar(model)
        days = _extension_days(calendar, expires)
        C.require(days, "ROLLOVER219_NO_EXTENSION_DAY")
        if CALENDAR_OUT.exists():  # a rehearsal or an interrupted run wrote the same receipt
            C.require(C.read(CALENDAR_OUT) == calendar, "ROLLOVER219_CALENDAR_FILE_DIFFERS")
        else:
            C.write(CALENDAR_OUT, calendar, immutable=True)
        model.update(
            official_calendar=calendar,
            official_calendar_path=str(CALENDAR_OUT),
            official_calendar_file_sha=C.file_sha(CALENDAR_OUT),
        )
        model[V.KEY] = V.build(model, authorized_on=authorized_on, expires=expires, evidence_path=evidence)
        C.write(R.MODEL, C.seal(model, "activation_sha"))
        R._write_bytes(R.POLICY, _policy_bytes(R.POLICY.read_bytes(), days))
        pinned = Path(V.__file__).resolve()
        repin(model_extra=[*model_extra, pinned], settings_extra=[*settings_extra, pinned])
        settings = C.read(R.SETTINGS)
        settings.update(expires=expires.isoformat(), calendar_file_sha=model["official_calendar_file_sha"])
        settings = C.seal(settings, "settings_sha")
        C.write(R.SETTINGS, settings)
        record.update(
            extension_sha=model[V.KEY]["extension_sha"],
            capture_days_added=days,
            # No separate approval: these are the days the extension itself was decided for.
            capture_days_basis={"evidence_file_sha": C.file_sha(evidence), "extension_sha": model[V.KEY]["extension_sha"]},
            calendar={
                "path": str(CALENDAR_OUT),
                "file_sha": model["official_calendar_file_sha"],
                "old_receipt_sha": old_calendar["receipt_sha"],
                "forecast_file_sha": C.file_sha(FORECAST),
                "old_coverage_identical": True,
            },
        )
        return settings

    def verify_all(day):
        fresh(day)
        after = _fresh("verify")
        C.require(after["status"] == "VERIFIED", "ROLLOVER219_FRESH_VERIFY_FAILED")
        # The served 2026 day reads exactly as it did before the patch.
        C.require(after["replay"] == before_probe, "ROLLOVER219_2026_REPLAY_DIFFERS")
        record["verification"] = after
        stale = R._stale(C.read(R.MODEL)["code_hashes"]) | R._stale(C.read(R.SETTINGS)["code_hashes"])
        C.require(not stale, "RELEASE206_PINS_STILL_STALE")
        if rehearsal:
            record["applied_file_shas"] = {name: C.file_sha(path) for name, path in R.files().items()}
            raise _Rehearsed
        # Still under the locks and inside the all-or-nothing block.
        C.write(out / "extension.json", C.seal({**record, "kind": KIND}, "record_sha"), immutable=True)

    R._repin, R._verify_fresh = extend_then_repin, verify_all
    try:
        yield
    finally:
        R._repin, R._verify_fresh = repin, fresh


def _apply(out, *, evidence, authorized_on, expires, today, rehearsal, record):
    today = R._today(today)
    out = Path(out).absolute()
    # Nothing in an existing directory is this run's: refuse before the cleanup below can touch it.
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    evidence = _evidence(evidence)
    C.require(WORK_HOURS[0] <= _now().time() < WORK_HOURS[1], "ROLLOVER219_OUTSIDE_WORK_HOURS")
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    C.require("vintage_extension" not in model, "ROLLOVER219_ALREADY_EXTENDED")
    C.require(_tree() == "base", "ROLLOVER219_TREE_NOT_AT_BASE")
    C.require(
        type(authorized_on) is dt.date and type(expires) is dt.date and authorized_on <= today < expires,
        "ROLLOVER219_DATES_INVALID",
    )
    last_2026 = dt.date.fromisoformat(max(model["official_calendar"]["venues_by_day"]))
    # The 10 o'clock release of 2026 pins the policy bytes this release rewrites.
    C.require(rehearsal or today > last_2026, "ROLLOVER219_2026_MEETINGS_REMAIN")
    # 206 judges the meeting day with the calendar on disk, which does not know 2027 yet.
    C.require(today.isoformat() not in merged_calendar(model)["venues_by_day"], "ROLLOVER219_MEETING_DAY")
    before_probe = _fresh("probe")
    record["before_replay"] = before_probe
    try:
        with _extending(
            out=out, evidence=evidence, authorized_on=authorized_on, expires=expires, today=today,
            before_probe=before_probe, record=record, rehearsal=rehearsal,
        ):
            result = R._patch_release(out, today=today, kind=KIND, allow_meeting_day=False)
    except BaseException:
        (out / "extension.json").unlink(missing_ok=True)
        raise
    return {**result, "extension_sha": record["extension_sha"], "capture_days_added": record["capture_days_added"]}


def _state(before):
    """After a failure: is the working tree what it was? Said outright, never assumed."""
    try:
        same = {name: C.file_sha(path) for name, path in R.files().items()} == before and _tree() == "base"
    except Exception as error:  # the state itself could not be read
        return f"UNKNOWN ({type(error).__name__})"
    return "RESTORED" if same else "NOT_RESTORED"


def apply(out, *, evidence, authorized_on, expires, today=None):
    before = {name: C.file_sha(path) for name, path in R.files().items()}
    try:
        return _apply(
            out, evidence=evidence, authorized_on=authorized_on, expires=expires, today=today,
            rehearsal=False, record={},
        )
    except BaseException as error:
        error.add_note(f"ROLLOVER219_STATE_AFTER_FAILURE: {_state(before)}")
        raise


def rehearse(out, *, evidence, authorized_on, expires, today=None):
    """Everything apply does, up to and including the fresh verification, then a deliberate stop:
    206 restores every byte under the same locks. Then prove the bytes, the tree and the replay."""
    out = Path(out).absolute()
    before = {name: C.file_sha(path) for name, path in R.files().items()}
    started, record = dt.datetime.now(dt.UTC), {}
    try:
        try:
            _apply(
                out, evidence=evidence, authorized_on=authorized_on, expires=expires, today=today,
                rehearsal=True, record=record,
            )
            C.require(False, "ROLLOVER219_REHEARSAL_DID_NOT_STOP")
        except _Rehearsed:
            pass
        after = {name: C.file_sha(path) for name, path in R.files().items()}
        C.require(
            after == before and _tree() == "base" and after != record["applied_file_shas"]
            and not (out / "release.json").exists() and not (out / "extension.json").exists(),
            "ROLLOVER219_REHEARSAL_DID_NOT_RESTORE",
        )
        C.require(_fresh("probe") == record["before_replay"], "ROLLOVER219_REHEARSAL_REPLAY_DIFFERS")
        result = {
            "kind": REHEARSAL_KIND,
            "status": "REHEARSED_AND_RESTORED",
            "extension_sha": record["extension_sha"],
            "capture_days_added": record["capture_days_added"],
            "applied_file_shas": record["applied_file_shas"],
            "restored_file_shas": after,
            "verification": record["verification"],
            "seconds": round((dt.datetime.now(dt.UTC) - started).total_seconds(), 1),
            "calendar_file_left_in_place": str(CALENDAR_OUT),
            "not_exercised": ["R.rollback", "day-state move", "release.json"],
        }
        C.write(out / "rehearsal.json", C.seal(result, "rehearsal_sha"), immutable=True)
    except BaseException as error:
        error.add_note(f"ROLLOVER219_STATE_AFTER_FAILURE: {_state(before)}")
        raise
    return result


def revoke(out, *, today=None, allow_meeting_day=False):
    """Drop the record and reseal. The code, the calendar and the capture days stay: without the
    record the last serving day is 2026-12-31 again. Works after 2027 entries were registered:
    the check is that 2027 is refused, not that the last registered day is served.

    This stops serving (predictions, the API, the morning scheduler: EXPIRED). It does not stop
    collection: the calendar and the approved capture days stay, so the eve job still fetches and
    registers 2027 entries. To stop that too, pause collection in the source policy."""
    out = Path(out).absolute()
    C.require(not out.exists(), "ROLLOVER219_OUTPUT_EXISTS")
    today = R._today(today)
    V = _contract()
    with ExitStack() as stack:
        R._locks(stack)
        if not allow_meeting_day:
            R._no_meeting(today, C.read(R.POLICY), C.read(R.MODEL))
        before = R.MODEL.read_bytes()
        model = C.sealed(C.read(R.MODEL), "activation_sha")
        C.require(V.KEY in model, "ROLLOVER219_NOT_EXTENDED")
        revoked = model.pop(V.KEY)
        R._write_bytes(out / "model.before.json", before, immutable=True)
        try:
            C.write(R.MODEL, C.seal(model, "activation_sha"))
            verification = _fresh("verify-revoked")
            C.require(verification["status"] == "REVOKED_AND_VERIFIED", "ROLLOVER219_REVOKE_INCOMPLETE")
            after = C.sealed(C.read(R.MODEL), "activation_sha")
            C.require(
                V.KEY not in after and V.last_day(after) == V.REGISTERED_THROUGH and not V.covers(after, V.FIRST_DAY),
                "ROLLOVER219_REVOKE_INCOMPLETE",
            )
            result = {
                "kind": REVOKE_KIND,
                "today": today.isoformat(),
                "revoked_extension_sha": revoked.get("extension_sha"),
                "model_activation_sha": json.loads(before)["activation_sha"],
                "model_activation_sha_after": after["activation_sha"],
                "verification": verification,
                "left_in_place": ["code", "calendar", "capture days", "settings expiry"],
                "applied_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        except BaseException:
            R._write_bytes(R.MODEL, before)
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "action",
        choices=("status", "plan", "probe", "verify", "verify-revoked", "rehearse", "apply", "rollback", "revoke"),
    )
    parser.add_argument("--allow-meeting-day", action="store_true", help="revoke only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--authorized-on", type=dt.date.fromisoformat)
    parser.add_argument("--expires", type=dt.date.fromisoformat)
    parser.add_argument("--day", type=dt.date.fromisoformat)
    args = parser.parse_args(argv)
    if args.action == "status":
        result = status()
    elif args.action == "probe":
        result = probe(args.day)
    elif args.action == "verify":
        result = verify(args.day)
    elif args.action == "verify-revoked":
        result = verify_revoked(args.day)
    elif args.action == "plan":
        C.require(args.expires is not None, "ROLLOVER219_EXPIRES_REQUIRED")
        result = plan(expires=args.expires)
    else:
        C.require(args.out is not None, "ROLLOVER219_OUT_REQUIRED")
        if args.action in ("apply", "rehearse"):
            C.require(
                None not in (args.evidence, args.authorized_on, args.expires), "ROLLOVER219_ARGUMENTS_REQUIRED"
            )
            run = apply if args.action == "apply" else rehearse
            result = run(args.out, evidence=args.evidence, authorized_on=args.authorized_on, expires=args.expires)
        elif args.action == "rollback":
            result = R.rollback(args.out)
        else:
            result = revoke(args.out, allow_meeting_day=args.allow_meeting_day)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
