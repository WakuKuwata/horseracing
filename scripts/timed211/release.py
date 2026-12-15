"""211: api/app.py に timed(前日の参考の買い)の読み取りルートを結線し、朝の取得ジョブの固定(model180・morning184)を張り替える。

206 の封印つき release(scripts/native_refresh206/release.py の _patch_release・rollback)をそのまま使う。
パッチは specs/211-timed-reference-display/api.patch。前後の sha は api.base-sha256.txt / api.after-sha256.txt。
2 つのロックの下で「パッチ → sha 照合 → 張り替え → verify」を一体で行い、どこかで失敗したら全部戻す。

    live/.venv/bin/python -m scripts.timed211.release apply --out artifacts/timed211/<id> [--allow-meeting-day]
    live/.venv/bin/python -m scripts.timed211.release rollback --out artifacts/timed211/<id> [--allow-meeting-day]

開催日に行うのは、その日の発走がすべて終わった後だけ(12/05 の Phase 1 と同じ扱い)。
"""
from __future__ import annotations

import argparse
import json

from scripts.native_refresh206 import release as R

KIND = "TIMED211_API_V1"
SPEC = R.ROOT / "specs/211-timed-reference-display"
_orig = R._patch_set


def _patch_set(kind):
    if kind == KIND:
        return SPEC / "api.patch", SPEC / "api.base-sha256.txt", SPEC / "api.after-sha256.txt"
    return _orig(kind)


R._patch_set = _patch_set


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("apply", "rollback"))
    p.add_argument("--out", required=True)
    p.add_argument("--allow-meeting-day", action="store_true")
    a = p.parse_args(argv)
    if a.action == "apply":
        res = R._patch_release(a.out, today=None, kind=KIND, allow_meeting_day=a.allow_meeting_day)
    else:
        res = R.rollback(a.out, allow_meeting_day=a.allow_meeting_day)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
