"""251: 直前の補正に足すニューラルネットの点数を、朝に 1 回だけ作る。お金は動かさない。本番 DB も安定予測の置き場も書き換えない。

  live/.venv/bin/python scripts/roi_loop/limited/net_job.py cycle              # launchd から 1 分ごと(登録は承認後)

- 安定予測の v56 が全部書かれた後に動く。安定予測の置き場の**使い捨ての写し**の中で同じ朝の計算をもう一度通し、v56 の番が来たところで、
  v56 が読むのと同じ行(156 列)と同じ過去走を受け取る。受け取ったら写しは捨てる。新しい取得は無い。
- 受け取った行が v34 の記録(inputs_sha)と同じで、v56 自身の点数もそのまま再現できたレースだけに、こちらのネット(調教分析の列を抜いたもの)の点数を付ける。
- 書くのは artifacts/roi_loop/limited/<日>/net.json だけ(一度だけ)。失敗したら書かない = 期待値は今の形のまま出る。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import racenet as RN  # noqa: E402
from horseracing_eval import stable_forecast as s  # noqa: E402

from scripts.jrdb_archive200 import stable_forecast as forecast  # noqa: E402
from scripts.jrdb_morning184 import common as c  # noqa: E402
from scripts.stable_race_net import bundle as B  # noqa: E402

ROOT, JST = RN.ROOT, dt.timezone(dt.timedelta(hours=9))
OUT = ROOT / "artifacts/roi_loop/limited"
LOG = ROOT / "artifacts/roi_loop/limited-net"
SETTINGS = ROOT / "config/jrdb-morning184.json"
WINDOW = (dt.time(7, 45), dt.time(12, 0))  # この間だけ試す
TRIES = 3


class Taken(BaseException):
    """使い捨ての計算を、必要な行を受け取ったところで終わらせる(中の except Exception に拾われないように BaseException)。"""

    def __init__(self, races):
        super().__init__("TAKEN")
        self.races = races


def bundle(year: int, home: Path = RN.HOME):
    form = RN.form(year, home)
    spec, nets = B.nets_of(home / str(year))
    c.require(form is not None and form["year"] == year and form["columns_sha256"] == c.file_sha(home / str(year) / B.SPEC_FILE), "RACENET_BUNDLE")
    return spec, nets


def scorer(real: Path, own):
    """v56 の `publish` の代わり。入力の照合は v56 と同じで、点数だけを返して計算を終わらせる。"""
    mine, nets = own

    def publish(root, active, parent, day, rows, seen, *, clock):
        record, spec, nets56 = B.load(s.race_net_path(root, day, "manifest").parent, active, day)
        under = s.run_years_parent_for(root, day, now=clock())
        c.require(under["model_version"] == B.deep.MODEL, "RACENET_RUNS")
        tables, past = B.deep.load(s.run_reading_path(root, day, "manifest").parent, under, day)
        cards, fresh = rows[B.CARDS].astype({k: str for k in B.CARDS[:3]}), B.by_race(seen, spec)
        base, found, out = s.artifact_root(root) / day.isoformat(), {}, {}
        for path in sorted((base / B.PARENT_MODEL).glob("20*.json")):
            race_id = path.stem
            if race_id not in fresh:
                continue
            seal = lambda model, kind, key, at=race_id, top=base: c.sealed(c.read(top / model / kind / f"{at}.json"), key)  # noqa: E731
            stage, read = seal(B.STAGE_MODEL, "stage", "stage_record_sha"), seal(B.FORM_MODEL, "past", "past_record_sha")
            v56 = seal(B.MODEL, "net", "net_record_sha", top=real / day.isoformat())
            as_of = stage["input_as_of"]
            c.require(fresh[race_id][1] == stage["inputs_sha"] == v56["inputs_sha"] and as_of == read["input_as_of"] == v56["input_as_of"]
                      and v56["release_sha"] == record["release_sha"] and v56["past_record_sha"] == read["past_record_sha"], f"RACENET_INPUTS {race_id}")
            if as_of not in found:
                found[as_of] = B.deep.sources(tables, past, set(cards.horse_id), day, dt.datetime.fromisoformat(as_of))
            ids = [h["horse_id"] for h in v56["horses"]]
            people = cards.loc[cards.race_id.eq(race_id)].set_index("horse_id", drop=False)
            c.require(sorted(people.index) == sorted(ids) == sorted(fresh[race_id][0].horse_id), f"RACENET_CARDS {race_id}")
            field = people.loc[ids].reset_index(drop=True)
            again, new = (B.race_note(found[as_of], field, fresh[race_id][0], k, n, past["model"]["scale"], day) for k, n in ((spec, nets56), (mine, nets)))
            c.require(again["reason"] == v56["reason"] and [h["runs"] for h in again["horses"]] == [h["runs"] for h in v56["horses"]]
                      and max(abs(a["net"] - b["net"]) for a, b in zip(again["horses"], v56["horses"], strict=True)) < 1e-9, f"RACENET_V56_DIFFERS {race_id}")
            out[race_id] = {"reason": new["reason"], "input_as_of": as_of, "inputs_sha": stage["inputs_sha"], "v56_record_sha": v56["net_record_sha"],
                            "net": {h["horse_id"]: h["net"] for h in new["horses"]}}
        raise Taken(out)

    return publish


@contextlib.contextmanager
def scratch(real: Path, day: dt.date):
    """安定予測の置き場の写し(APFS の clone なので容量は増えない)。その日の v56 と、その上の版だけは写さない。"""
    with tempfile.TemporaryDirectory(prefix="limited-net-") as tmp:
        root = Path(tmp).resolve() / "stable-forecast"
        root.mkdir()
        clone = lambda a, b: subprocess.run(["/bin/cp", "-cR", str(a), str(b)], check=True)  # noqa: E731
        for p in sorted(real.iterdir()):
            if not p.name.startswith("20") and not p.name.endswith(".lock"):
                clone(p, root / p.name)
        (root / day.isoformat()).mkdir()
        below = {*B.ABOVE} - {B.MODEL}
        known = [p for p in (real / day.isoformat()).iterdir() if p.is_dir()]
        for p in known:
            if p.name in below or p.name not in (B.MODEL, *_newer(real, day)):
                clone(p, root / day.isoformat() / p.name)
        with patch.object(s, "artifact_root", lambda _: root):
            yield root


def _newer(real: Path, day: dt.date) -> set[str]:
    """v56 の上に後から足された版(v58 など)。v56 の親の並び(ABOVE)に無く、v56 を親に持つもの。"""
    out = set()
    for p in (real / day.isoformat()).iterdir():
        one = next(iter(sorted(p.glob("inputs/*.json"))), None) if p.is_dir() and p.name not in B.ABOVE else None
        if one is not None and json.loads(one.read_text()).get("parent_model") in (B.MODEL, *out):
            out.add(p.name)
    return out


def races(day: dt.date, own, publish) -> dict:
    """publish: 同じ朝の安定予測の計算を 1 回通す関数(置き場は使い捨ての写しに差し替わっている)。"""
    real = s.artifact_root(ROOT)
    # 比較用の記録(shadow)は写しの外に書くので、ここでは動かさない
    with scratch(real, day), patch.object(B, "publish", scorer(real, own)), patch.object(forecast, "import_module", side_effect=RuntimeError("no shadow here")):
        try:
            told = publish()
        except Taken as t:
            return t.races
    raise RuntimeError(f"RACENET_NOT_REACHED {told.get('status')} {told.get('reason')}")


def source(day: dt.date) -> tuple[Path, Path]:
    settings = c.sealed(c.read(SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    collection = Path(state["collection_path"])
    c.require(collection.parent.parent == directory and c.file_sha(collection) == state["collection_file_sha"], "RACENET_COLLECTION")
    return collection.parent, Path(settings["artifact_root"])


def morning(day: dt.date, now: dt.datetime):
    collection, runs = source(day)
    return lambda: forecast.publish(day, collection, clock=lambda: now, runs=runs)


def ready(day: dt.date) -> bool:
    """v56 が、v54 の書いた全部のレースに書かれたか。"""
    base = s.artifact_root(ROOT) / day.isoformat()
    a, b = ({p.name for p in (base / m).glob("20*.json")} for m in (B.PARENT_MODEL, B.MODEL))
    return bool(a) and a == b


def document(day: dt.date, now: dt.datetime, made: dict, began: float) -> dict:
    body = {"version": RN.VERSION, "date": day.isoformat(), "form_sha256": RN.FORMS[day.year], "made_at": now.astimezone(JST).isoformat(timespec="seconds"),
            "seconds": round(time.monotonic() - began), "code": {n: c.file_sha(HERE / n) for n in ("net_job.py", "racenet.py")}, "races": made}
    return {**body, "sha256": RN.digest(body)}


def write_once(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True))
    try:
        os.link(tmp, path)  # すでにあれば失敗する(書き換えない)
    finally:
        tmp.unlink()


def cycle(now: dt.datetime | None = None) -> dict | None:
    now = now or dt.datetime.now(dt.UTC)
    local = now.astimezone(JST)
    day, log = local.date(), LOG / "run.jsonl"
    path = OUT / day.isoformat() / RN.FILE
    if day.year not in RN.FORMS or RN.STOP.exists() or not WINDOW[0] <= local.time() <= WINDOW[1] or path.exists() or not ready(day):
        return None
    tried = sum(1 for l in (log.read_text().splitlines() if log.exists() else ()) if json.loads(l)["date"] == day.isoformat())
    if tried >= TRIES:
        return None
    began, row = time.monotonic(), {"at": local.isoformat(timespec="seconds"), "date": day.isoformat()}
    try:
        made = races(day, bundle(day.year), morning(day, now))
        write_once(path, document(day, now, made, began))
        row |= {"races": len(made), "without_score": sum(bool(r["reason"]) for r in made.values())}
    except Exception:  # noqa: BLE001  期待値は今の形で出る
        row["error"] = traceback.format_exc()[-2000:]
    row["seconds"] = round(time.monotonic() - began)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("cycle",))
    p.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    try:
        with c.lock(LOG / "cycle.lock"):
            out = cycle()
    except c.AutomationNotReady:  # 前の回がまだ動いている
        return
    if out:
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
