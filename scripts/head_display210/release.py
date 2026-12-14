"""2 着以内の表示承認(A′): コードのパッチ・承認の封入・固定の張り替えを一体で行う。

品質判定(quality.json の top2=FAIL)と閾値には触れない。利用者が「不合格のまま表示する」と決めた
記録を、対象のモデル 1 つに束縛して activation に封入する。1 着の値と保存済みの予測は変わらない。

206 の封印つき release(scripts/native_refresh206/release.py の _patch_release・rollback)をそのまま使う
(207 と同じ)。2 つのロックの下で「パッチ → sha 照合 → 承認の封入 → 張り替え → 新しいプロセスで検証」を
行い、どこかで失敗したら全部戻す。パッチは同じフォルダの top2-display.patch。

    live/.venv/bin/python -m scripts.head_display210.release status
    live/.venv/bin/python -m scripts.head_display210.release apply --out artifacts/head-display210/<id> \
        --evidence artifacts/head-display210/<id>-evidence/evidence.json --effective-from 2026-12-14
    live/.venv/bin/python -m scripts.head_display210.release rollback --out artifacts/head-display210/<id>
    live/.venv/bin/python -m scripts.head_display210.release revoke --out artifacts/head-display210/<id>-revoke

rollback は apply が書いた 3 ファイルがそのまま残っている間だけ(その後の出馬表登録を上書きしない)。
revoke はいつでも使える止め方: activation から承認だけを外して封印し直す。コードは残るが、承認が
無ければ従来とバイト同一の出力に戻る(2 着以内は再び保留)。どちらも開催日は拒否する
(発走がすべて終わった後だけ --allow-meeting-day)。適用後は API を再起動する(常駐 2 本は自分で入れ替わる)。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts.jrdb_morning184 import common as C
from scripts.native_refresh206 import release as R

KIND = "HEAD_DISPLAY210_TOP2_V1"
REVOKE_KIND = "HEAD_DISPLAY210_TOP2_REVOKE_V1"
HERE = Path(__file__).resolve().parent
PATCH = HERE / "top2-display.patch"
BASE_SHAS = HERE / "top2-display.base-sha256.txt"
AFTER_SHAS = HERE / "top2-display.after-sha256.txt"
CONTRACT = "eval/src/horseracing_eval/head_display210.py"
_orig_patch_set = R._patch_set


def _patch_set(kind):
    if kind == KIND:
        return PATCH, BASE_SHAS, AFTER_SHAS
    return _orig_patch_set(kind)


R._patch_set = _patch_set


def _contract():
    """Imported late: the module exists only once the patch is applied."""
    from horseracing_eval import head_display210

    return head_display210


def _quality(model):
    C.require(C.file_sha(model["quality_path"]) == model["quality_file_sha"], "RELEASE210_QUALITY_FILE_CHANGED")
    return C.read(model["quality_path"])


def verify(day):
    """Fresh process: the authorization on disk is valid, bound, pinned, and unhides top2 only."""
    D = _contract()
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    quality = _quality(model)
    value = D.validate(model, quality, check_evidence=True)
    C.require(value is not None, "RELEASE210_NOT_AUTHORIZED")
    C.require(str(Path(D.__file__).resolve()) in model["code_hashes"], "RELEASE210_CONTRACT_NOT_PINNED")
    start = dt.date.fromisoformat(value["effective_from"])
    record = {"basis": D.BASIS, "authorization_sha": value["authorization_sha"]}
    C.require(
        quality["heads"]["top2"] == "FAIL"
        and D.head_state(model, quality, "top2", day=max(start, day)) == (True, record)
        and D.head_state(model, quality, "top2", day=start - dt.timedelta(days=1)) == (False, None)
        and D.head_state(model, quality, "top3", day=max(start, day))
        == (quality["heads"]["top3"] == "PASS", None),
        "RELEASE210_HEAD_STATE_UNEXPECTED",
    )
    return {"status": "VERIFIED", "authorization_sha": value["authorization_sha"]}


def status():
    """Read-only: do the tree, the activation and the pins form one release state?"""
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    settings = C.sealed(C.read(R.SETTINGS), "settings_sha")
    contract = (R.ROOT / CONTRACT).exists()
    tree = (
        "patched" if R._matches(AFTER_SHAS)
        else "base" if R._matches(BASE_SHAS) and not contract
        else "other"
    )
    stale = sorted(R._stale(model["code_hashes"]) | R._stale(settings["code_hashes"]))
    authorized = "top2_display_authorization" in model
    return {
        "tree": tree,
        "authorized": authorized,
        "stale_pins": stale,
        "pins_bound": settings["inference_code_hashes"] == model["code_hashes"],
        "consistent": (
            not stale
            and settings["inference_code_hashes"] == model["code_hashes"]
            and (tree == "patched" or not authorized)
            and (not authorized or verify(R._today(None))["status"] == "VERIFIED")
        ),
        "model_activation_sha": model["activation_sha"],
        "settings_sha": settings["settings_sha"],
    }


def _verify_fresh(day):
    done = subprocess.run(
        [sys.executable, "-m", "scripts.head_display210.release", "verify", "--day", day.isoformat()],
        cwd=R.ROOT, capture_output=True, text=True,
    )
    C.require(done.returncode == 0, "RELEASE210_FRESH_VERIFY_FAILED")


@contextmanager
def _authorizing(evidence, effective_from, today, quality_sha):
    """Inside R._patch_release: seal the authorization before the re-pin, verify it after."""
    repin, fresh = R._repin, R._verify_fresh

    def authorize_then_repin(model_extra=(), settings_extra=()):
        D = _contract()
        model = C.sealed(C.read(R.MODEL), "activation_sha")
        C.require(D.KEY not in model, "RELEASE210_ALREADY_AUTHORIZED")
        C.require(model["quality_file_sha"] == quality_sha, "RELEASE210_QUALITY_FILE_CHANGED")
        model[D.KEY] = D.build(
            model, _quality(model), authorized_on=today, effective_from=effective_from, evidence_path=evidence
        )
        C.write(R.MODEL, C.seal(model, "activation_sha"))
        # The exact path serving requires in the pins (production._code_pins).
        return repin(model_extra=[*model_extra, Path(D.__file__).resolve()], settings_extra=settings_extra)

    def verify_both(day):
        fresh(day)
        _verify_fresh(day)
        # The verdict and its file are not this release's to change.
        C.require(C.file_sha(C.read(R.MODEL)["quality_path"]) == quality_sha, "RELEASE210_QUALITY_FILE_CHANGED")

    R._repin, R._verify_fresh = authorize_then_repin, verify_both
    try:
        yield
    finally:
        R._repin, R._verify_fresh = repin, fresh


def apply(out, *, evidence, effective_from, today=None, allow_meeting_day=False):
    today = R._today(today)
    evidence = Path(evidence).absolute()
    C.require(
        evidence.is_file()
        and evidence.is_relative_to(R.ROOT / "artifacts")
        and not any(p.is_symlink() for p in (evidence, *evidence.parents)),
        "RELEASE210_EVIDENCE_REQUIRED",
    )
    C.require(type(effective_from) is dt.date and effective_from >= today, "RELEASE210_EFFECTIVE_DAY_IN_THE_PAST")
    model = C.sealed(C.read(R.MODEL), "activation_sha")
    C.require("top2_display_authorization" not in model, "RELEASE210_ALREADY_AUTHORIZED")
    C.require(not (R.ROOT / CONTRACT).exists(), "RELEASE210_CONTRACT_ALREADY_PRESENT")
    with _authorizing(evidence, effective_from, today, model["quality_file_sha"]):
        return R._patch_release(out, today=today, kind=KIND, allow_meeting_day=allow_meeting_day)


def revoke(out, *, today=None, allow_meeting_day=False):
    """Drop the authorization and reseal. The code stays: without the key its output is the old one."""
    out = Path(out).absolute()
    C.require(not out.exists(), "RELEASE210_OUTPUT_EXISTS")
    today = R._today(today)
    D = _contract()
    with ExitStack() as stack:
        R._locks(stack)
        if not allow_meeting_day:
            R._no_meeting(today, C.read(R.POLICY), C.read(R.MODEL))
        before = R.MODEL.read_bytes()
        model = C.sealed(C.read(R.MODEL), "activation_sha")
        C.require(D.KEY in model, "RELEASE210_NOT_AUTHORIZED")
        revoked = model.pop(D.KEY)
        R._write_bytes(out / "model.before.json", before, immutable=True)
        try:
            C.write(R.MODEL, C.seal(model, "activation_sha"))
            R._verify_fresh(today)
            after = C.sealed(C.read(R.MODEL), "activation_sha")
            quality = _quality(after)
            C.require(
                D.KEY not in after and D.head_state(after, quality, "top2", day=today) == (False, None),
                "RELEASE210_REVOKE_INCOMPLETE",
            )
            result = {
                "kind": REVOKE_KIND,
                "today": today.isoformat(),
                "revoked_authorization_sha": revoked.get("authorization_sha"),
                "model_activation_sha": json.loads(before)["activation_sha"],
                "model_activation_sha_after": after["activation_sha"],
                "applied_at": dt.datetime.now(dt.UTC).isoformat(),
            }
            C.write(out / "release.json", C.seal(result, "release_sha"), immutable=True)
        except BaseException:
            R._write_bytes(R.MODEL, before)
            (out / "release.json").unlink(missing_ok=True)
            raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "apply", "rollback", "revoke", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--effective-from", type=dt.date.fromisoformat)
    parser.add_argument("--day", type=dt.date.fromisoformat)
    parser.add_argument("--allow-meeting-day", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "verify":
        result = verify(args.day or R._today(None))
    elif args.action == "status":
        result = status()
    else:
        C.require(args.out is not None, "RELEASE210_OUT_REQUIRED")
        if args.action == "apply":
            C.require(args.evidence is not None and args.effective_from is not None, "RELEASE210_EVIDENCE_REQUIRED")
            result = apply(
                args.out, evidence=args.evidence, effective_from=args.effective_from,
                allow_meeting_day=args.allow_meeting_day,
            )
        elif args.action == "rollback":
            result = R.rollback(args.out, allow_meeting_day=args.allow_meeting_day)
        else:
            result = revoke(args.out, allow_meeting_day=args.allow_meeting_day)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
