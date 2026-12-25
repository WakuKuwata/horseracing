"""朝の 1 回目の計算が v33 を書いた直後に STABLE_TIME_INVALID で止まる不具合の修正(本番の 1 ファイル・1 行)。

原因:上の段がまだ書けていないレースを調べるとき、実行を始めた時刻で v33 を読み、同じ実行で書いたばかりの v33 を「未来の計算」として拒んでいた。
      過去の開催日の再生は時計を止めて流すので出なかった。ここの再現(rehearse)は、実際の開始時刻から時計を進めながら流す。

  python -m scripts.stable_first_run.release patch                       # 今のファイルからパッチを作る
  python -m scripts.stable_first_run.release rehearse 2026-12-26 before  # 写しの置き場で朝の 1 回目:止まることを見る
  python -m scripts.stable_first_run.release rehearse 2026-12-26 after   # 同じ朝を直した形で:全部書け、本番の値と同じことを見る
  python -m scripts.stable_first_run.release apply <出力>  /  rollback <出力>   # 利用者の承認の後だけ
"""

import argparse
import contextlib
import datetime as dt
import difflib
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from horseracing_eval import stable_forecast as s

from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.native_refresh206 import release as r206
from scripts.stable_race_net import bundle as race_net
from scripts.stable_rollover221 import j3_release as j3

ROOT, HERE = c.ROOT, Path(__file__).resolve().parent
PATCH, BASE, AFTER = HERE / "fix.patch", HERE / "before.txt", HERE / "after.txt"
KIND = "STABLE_FIRST_RUN_CLOCK_V1"
OLD, NEW = "race_net.waiting(ROOT, day, now).keys()", "race_net.waiting(ROOT, day, clock()).keys()"


def build():
    old = (ROOT / j3.FORECAST_FILE).read_text()
    c.require(old.count(OLD) == 1, "FIRST_RUN_LINE_NOT_FOUND")
    new, sha = old.replace(OLD, NEW), lambda t: hashlib.sha256(t.encode()).hexdigest()
    PATCH.write_text("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{j3.FORECAST_FILE}", f"b/{j3.FORECAST_FILE}", n=3)))
    serving = f"{c.file_sha(ROOT / j3.SERVING_FILE)}  {j3.SERVING_FILE}\n"  # not changed
    BASE.write_text(serving + f"{sha(old)}  {j3.FORECAST_FILE}\n")
    AFTER.write_text(serving + f"{sha(new)}  {j3.FORECAST_FILE}\n")
    return {"patch_sha": c.file_sha(PATCH)}


@contextlib.contextmanager
def fixed():
    """The fixed source inside this process only."""
    with patch.object(j3, "BASE_SHAS", BASE), j3.live_patch(PATCH, AFTER):
        yield


def _files(folder):
    return {str(p.relative_to(folder)): c.file_sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def rehearse(day, which):
    """The morning's first run again, in a copy without any forecast of the day, with a clock that starts when it started and keeps moving."""
    c.require(which in ("before", "after"), "FIRST_RUN_MODE")
    live, name = s.artifact_root(ROOT), day.isoformat()
    settings = c.sealed(c.read(r206.SETTINGS), "settings_sha")
    real = {m: {p.stem: c.read(p) for p in (live / name / m).glob("*.json")} for m in (race_net.BASE_MODEL, *race_net.ABOVE)}
    start = min(dt.datetime.fromisoformat(v["input_as_of"]) for v in real[race_net.BASE_MODEL].values())
    kept, tick = _files(live / name), time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, fixed() if which == "after" else contextlib.nullcontext():
        root = Path(tmp).resolve() / "stable-forecast"
        shutil.copytree(live, root, ignore=lambda path, names: [n for n in names if Path(path) == live and n.startswith("20")])
        with patch.object(s, "artifact_root", lambda _: root):
            out = forecast.from_pipeline(settings, day, clock=lambda: start + dt.timedelta(seconds=time.monotonic() - tick))
        made = {m: {p.stem: c.read(p) for p in (root / name / m).glob("*.json")} for m in real}
    c.require(_files(live / name) == kept, "FIRST_RUN_TOUCHED_PRODUCTION")
    count = {m: len(v) for m, v in made.items()}
    if which == "before":
        c.require(out.get("reason") == "STABLE_TIME_INVALID" and count[race_net.BASE_MODEL] and not any(count[m] for m in race_net.ABOVE), "FIRST_RUN_NOT_REPRODUCED")
    else:
        c.require(all(made[m].keys() == real[m].keys() for m in real), "FIRST_RUN_INCOMPLETE")
        c.require(all(made[m][r]["horses"] == real[m][r]["horses"] for m in real for r in real[m]), "FIRST_RUN_VALUES_DIFFER")
    return {"which": which, "result": out, "races": count, "same_values_as_production": which == "after", "seconds": round(time.monotonic() - tick)}


def _patch_set():
    original = r206._patch_set
    return patch.object(r206, "_patch_set", lambda kind: (PATCH, BASE, AFTER) if kind == KIND else original(kind))


def apply(folder, *, today=None):
    """Allowed on a meeting day: tomorrow is one too. Only after the day's last event (see the plan)."""
    with _patch_set():
        return r206._patch_release(Path(folder), today=today, kind=KIND, allow_meeting_day=True)


def rollback(folder, *, today=None):
    with _patch_set():
        return r206.rollback(Path(folder), today=today, allow_meeting_day=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("patch")
    q = sub.add_parser("rehearse")
    q.add_argument("day", type=dt.date.fromisoformat)
    q.add_argument("which")
    for name in ("apply", "rollback"):
        sub.add_parser(name).add_argument("folder", type=Path)
    a = parser.parse_args()
    out = build() if a.command == "patch" else rehearse(a.day, a.which) if a.command == "rehearse" else {"apply": apply, "rollback": rollback}[a.command](a.folder)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
