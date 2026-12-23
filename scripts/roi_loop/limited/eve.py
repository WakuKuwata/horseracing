"""第 20 回で合格した「馬体重なしの補正」を、前日の夜から出す(specs/242-eve-correction)。お金は動かさない。本番 DB には触れない。

  training/.venv/bin/python scripts/roi_loop/limited/eve.py train SEED 2027 [--root 置き場]   # 5 本の木(馬体重の列だけが無い)
  live/.venv/bin/python scripts/roi_loop/limited/eve.py formula 2027 [--root 置き場]          # 文章と過去走の点数の式(研究の値だけで決まる)
  training/.venv/bin/python scripts/roi_loop/limited/eve.py manifest 2027 [--root 置き場]
  training/.venv/bin/python scripts/roi_loop/limited/eve.py lock 2027                          # 使う年の登録(承認の後だけ)
  training/.venv/bin/python scripts/roi_loop/limited/eve.py cycle [--now ISO]                  # launchd から 5 分ごと

- 補正 = 5 本の木の平均 + 文章の分 + 過去走の点数の分。作り方は直前の補正の 2027 年版(specs/240 まで)と同じで、
  当日の馬体重 4 列だけが無い。表も同じもの(limited の table-<年−1>)を読み、式と木だけが別。
- 夜: 211(timed-v1)が 23:30 に固めた入力(出走表・番組・血統・過去走の成績)を使う。それに無い 3 つ(当日の調教分析・7 日前の
  成績と流れの書庫・7 日前の文章)は、手元に無ければ eve_get.py が 19:00〜23:25 に取る(eve-config.json の fetch が true のときだけ)。
  1 つでも欠ければ夜は作らない。
- 朝: 夜に作れなかった日は、直前の補正の朝の作業(morning.json)が通った後に、同じ朝の入力で作る。新しい取得は無い。
- 1 日 1 回だけ作り、馬ごとの補正を <日>/eve.json に置く。期待値は画面の API がその時のオッズで計算する。
- 211 と直前の補正のコード・記録には書かない。eve.json が無い日は、画面は今までどおり 211 の値を使う。
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entry as EN  # noqa: E402
import flow as FL  # noqa: E402
import more as MR  # noqa: E402
import reading as RD  # noqa: E402
import years as Y  # noqa: E402

import live as L  # noqa: E402

D, J, ROOT = L.D, L.J, L.ROOT
VERSION = "limited-eve-v1"
OUT = ROOT / "artifacts/roi_loop/limited-eve/live"
TIMED = ROOT / "artifacts/roi_loop/timed-v1/live"
LIMITED = ROOT / "artifacts/roi_loop/limited"
LOCK, CONFIG = HERE / "eve-lock.json", HERE / "eve-config.json"
JST = dt.timezone(dt.timedelta(hours=9))
KEYS, LAG = ["race_id", "horse_id"], 7
FETCH = (dt.time(19, 5), dt.time(23, 25))  # 前日の夜だけ(JRDB の開催日 08:00〜19:00 の制限の外)
EVERY = dt.timedelta(minutes=30)


@dataclass(frozen=True)
class Bundle(Y.Bundle):
    """直前の束と同じ表を読み、木・式・manifest だけを別に持つ。"""

    @property
    def out(self) -> Path:
        return self.root / f"artifacts/roi_loop/limited-eve/v1-{self.year}"

    @property
    def manifest(self) -> Path:
        return self.root / f"docs/roi-loop-20261211/limited-eve-v1-{self.year}.json"

    def runtime_files(self) -> list[Path]:
        e, r, t = EN.paths(self), RD.paths(self), MR.text_dir(self)
        return [self.manifest, *[self.models / f"limited_{s}.txt" for s in range(1, 6)], self.out / "golden_raw_scores.parquet", self.out / "golden_x.parquet",
                self.table / "base_1999.parquet", self.pedigree, FL.path(self), e["kyi"], e["runs"], r["runs"], r["tree"], t / "weights.npy", t / "runs.parquet"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------- 年ごとの束 ----------
def _freeze():
    """limited の freeze.py を、馬体重の列を外して使う。"""
    import freeze as F
    F.R.W = []
    F.VERSION = VERSION
    return F


def train(seed: int, b: Bundle) -> None:
    F = _freeze()
    F.train(seed, b)
    feats = json.loads((b.models / f"limited_{seed}.json").read_text())["feats"]
    J.require(not set(L.W) & set(feats), "BODY_WEIGHT_USED")


def formula(b: Bundle) -> None:
    """文章の式は馬体重なしの木の上で、過去走の式はその上で決める(研究の r20.py と同じ順)。live の venv で動かす。"""
    sys.path.insert(0, str(HERE.parent / "info_screen"))
    import r20_score as S
    T = S.r20
    done = T.final()  # 木と文章までの補正。ここから先の点数は第 20 回の置き場所を読む
    import r19
    MR.fit_text(b, done[[*KEYS, "both"]].rename(columns={"both": "f_old"}), T.OUT / "text/score_2026.parquet", "r20")
    if not (T.OUT / "scale.json").exists():
        (T.OUT / "scale.json").symlink_to(r19.D.OUT / "scale.json")  # 過去走の材料は第 19 回と同じもの
    r19.final = lambda: done
    RD.fit(b)


def manifest(b: Bundle) -> None:
    _freeze().manifest(b)
    m = json.loads(b.manifest.read_text())
    J.require(not set(L.W) & set(m["features"]["columns"]) and all(k in m for k in ("flow", "more", "entry", "reading")), "EVE_COLUMNS")
    write(b.manifest, {**m, "decided_by_user": "2026-12-23「準備を始める」(第 20 回の合格の形・適用は別に承認)", "evidence": "docs/roi-loop-20261211/r20.json(REPLACE・前日と 10 時)",
                       "spec": "specs/242-eve-correction/spec.md"})


# ---------- 当日の入力 ----------
def fetched(kind: str, day: dt.date, out: Path = OUT) -> Path | None:
    p = out / "fetch" / kind / (f"{day:%Y%m%d}/SED{day:%y%m%d}.txt" if kind == "SED" else f"{kind}{day:%y%m%d}.zip")
    return p if p.is_file() else None


def raced(day: dt.date) -> bool:
    return bool(EN.meeting_days(day, day))


def needs(day: dt.date, out: Path = OUT) -> list[tuple[str, dt.date]]:
    """夜に作るために足りないファイル。"""
    past, got = day - dt.timedelta(days=LAG), []
    if MR.cyb_file(day) is None and fetched("CYB", day, out) is None:
        got.append(("CYB", day))
    if past > D.HISTORY_END and raced(past):
        native = [p for d, p in D.formal_sed_after_history(past) if d == past]
        if not any((p.parent / "archive.zip").is_file() for p in native) and fetched("SED", past, out) is None:
            got.append(("SED", past))
        if MR._archive("SKB", past) is None and fetched("SKB", past, out) is None:
            got.append(("SKB", past))
    return got


def timed_inputs(day: dt.date, timed: Path = TIMED) -> dict | None:
    """211 が締切に固めた入力。過去走の検査まで通って公開した日だけ使う。"""
    p = timed / day.isoformat() / "day.json"
    if not p.is_file():
        return None
    r = json.loads(p.read_text())
    return r["bundle"] if r.get("status") == "PUBLISHED" and r.get("version") == "timed-v1" and r.get("date") == day.isoformat() else None


@contextlib.contextmanager
def night(day: dt.date, inputs: dict, out: Path = OUT, timed: Path = TIMED):
    """読み口だけを、このプロセスの中で夜の入力に差し替える(daily.py などは書き換えない)。"""
    files = {k: timed / day.isoformat() / v["file"] for k, v in inputs["files"].items()}
    for k, p in files.items():
        J.require(sha(p) == inputs["files"][k]["sha256"], f"EVE_INPUT_CHANGED:{k}")
    sed = []
    for x in inputs["history"]["sed"]:
        d, p = dt.date.fromisoformat(x["date"]), ROOT / x["path"]
        J.require(sha(p) == x["sha256"], f"EVE_INPUT_CHANGED:{x['path']}")
        if not (p.parent / "archive.zip").is_file():  # 211 が自分で取った分には流れが無い。同じ成績の入った書庫に替える
            own = fetched("SED", d, out)
            native = [q for e, q in D.formal_sed_after_history(d) if e == d and (q.parent / "archive.zip").is_file()]
            J.require(own is not None or bool(native), f"FLOW_FILE_MISSING:{d}")
            p = native[-1] if native else own
            J.require(sha(p) == x["sha256"], f"EVE_SED_DIFFERS:{d}")
        sed.append((d, p))
    ukc = [(dt.date.fromisoformat(x["date"]), ROOT / x["path"]) for x in inputs["history"]["ukc"]]
    for (_d, p), x in zip(ukc, inputs["history"]["ukc"], strict=True):
        J.require(sha(p) == x["sha256"], f"EVE_INPUT_CHANGED:{x['path']}")
    ukc = sorted([*ukc, (day, files["UKC"])])
    keep = D.day_file, D.ukc_files_after_history, D.formal_sed_after_history, MR.cyb_file, MR._archive
    D.day_file = lambda kind, d: files.get(kind) if d == day else keep[0](kind, d)
    D.ukc_files_after_history = lambda _d: list(ukc)
    D.formal_sed_after_history = lambda until: [(d, p) for d, p in sed if d <= until]
    MR.cyb_file = lambda d: (fetched("CYB", d, out) if d == day else None) or keep[3](d)
    MR._archive = lambda kind, d: keep[4](kind, d) or (fetched(kind, d, out) if kind == "SKB" else None)
    try:
        yield
    finally:
        D.day_file, D.ukc_files_after_history, D.formal_sed_after_history, MR.cyb_file, MR._archive = keep


# ---------- 補正 ----------
def features(day: dt.date, b: Bundle, man: dict, cut: dt.date | None = None) -> tuple[pd.DataFrame, dict]:
    """直前の補正の朝の作業(run.morning)と同じ順で作る。"""
    x, info = L.main_features(day, cut_history=cut, b=b), {}
    x, info["flow"] = FL.attach(x, day, b, man["flow"], cut)
    x, info["more"] = MR.attach(x, day, b, man["more"])
    x, info["entry"] = EN.attach(x, day, b, man["entry"], cut)
    x, info["reading"] = RD.attach(x, day, b, man["reading"], cut)
    return x, info


def correction(x: pd.DataFrame, b: Bundle, man: dict) -> np.ndarray:
    f = L.raw_scores(L.matrix(x, x[KEYS], man), man, b).mean(axis=1).to_numpy() + MR.add(x, man) + RD.add(x, man)
    J.require(np.isfinite(f).all(), "EVE_F_NOT_FINITE")
    return f


def golden(b: Bundle, man: dict) -> None:
    gx, gold = (pd.read_parquet(b.out / n) for n in ("golden_x.parquet", "golden_raw_scores.parquet"))
    J.require(sha(b.out / "golden_x.parquet") == man["golden_x_sha256"] and sha(b.out / "golden_raw_scores.parquet") == man["golden_sha256"], "GOLDEN_FILES_CHANGED")
    r = L.raw_scores(gx.set_index(KEYS), man, b)
    J.require(np.array_equal(r.to_numpy(), gold[[f"raw_{s}" for s in range(1, 6)]].to_numpy()), "GOLDEN_MISMATCH")


def races(day: dt.date, x: pd.DataFrame, f: np.ndarray, bac: pd.DataFrame) -> list[dict]:
    post, rows = bac.set_index("race_id").post_min, []
    for rid, g in x.assign(_f=f).groupby("race_id"):
        g, m, why = g.sort_values("horse_number"), post.get(rid, np.nan), []
        n, odds = g.horse_number.astype(int).tolist(), g.k_kijun_odds.astype(float)
        if n != list(range(1, len(n) + 1)):
            why.append("KYI_INCOMPLETE")
        if g.track_type.isna().any():
            why.append("OBSTACLE")  # 補正は平地だけで学び、採点した
        if g.sex.isna().any():
            why.append("UKC_MISSING")
        if not (np.isfinite(odds) & (odds >= 1)).all():
            why.append("ODDS_MISSING")
        if not np.isfinite(m):
            why.append("POST_UNKNOWN")
        if len(g) < 5:
            why.append("FIELD_UNDER_5")
        row = {"race_id": rid, "status": "UNAVAILABLE" if why else "OK"}
        if why:
            rows.append({**row, "reasons": why})
        else:
            at = dt.datetime.combine(day, dt.time(), JST) + dt.timedelta(minutes=float(m))
            rows.append({**row, "post_at": at.isoformat(timespec="minutes"), "horses": n, "odds": odds.tolist(), "f": g._f.astype(float).tolist()})
    return rows


def make(day: dt.date, b: Bundle, now: dt.datetime, out: Path = OUT, timed: Path = TIMED, source: str = "night", clock=None) -> dict:
    """1 日分を作って公開する。作った日は作り直さない。"""
    path, man = out / day.isoformat() / "eve.json", L.manifest(b)
    J.require(not path.exists(), "EVE_ALREADY_MADE")
    J.require(day.year == b.year == man["predict_year"] and man["version"] == VERSION, "EVE_MANIFEST_YEAR")
    golden(b, man)
    inputs = timed_inputs(day, timed) if source == "night" else None
    J.require(source == "morning" or inputs is not None, "EVE_NO_NIGHT_INPUTS")
    with night(day, inputs, out, timed) if source == "night" else contextlib.nullcontext():
        x, info = features(day, b, man)
        rows = races(day, x, correction(x, b, man), D.read_bac(D.day_file("BAC", day), day))
        used = {k: sha(D.day_file(k, day)) for k in ("KYI", "BAC", "UKC")}
    row = {"version": VERSION, "date": day.isoformat(), "predict_year": b.year, "source": source, "started_at": now.isoformat(timespec="seconds"), "manifest_sha256": sha(b.manifest),
           "inputs": used, "info": info, "races": rows, "made_at": (clock or (lambda: dt.datetime.now(JST)))().isoformat(timespec="seconds")}
    write(path, row)
    return row


# ---------- 登録と整合 ----------
def loaded() -> list[str]:
    out = {"scripts/roi_loop/limited/eve.py", "scripts/roi_loop/limited/eve_get.py"}
    for m in list(sys.modules.values()):
        p = Path(getattr(m, "__file__", None) or "/").resolve()
        if p.is_relative_to(ROOT) and ".venv" not in p.parts and p.suffix == ".py":
            out.add(str(p.relative_to(ROOT)))
    return sorted(out)


def lock(years: list[int], path: Path = LOCK, root: Path = Y.ROOT) -> dict:
    """使う年と、読むコード・成果物の sha。一度通して、途中で読むコードも一覧に入れる。"""
    for y in years:
        b = Bundle(y, root)
        man = L.manifest(b)
        golden(b, man)
        features(D.HISTORY_END, b, man, dt.date(D.HISTORY_END.year, 1, 1))
    files = [str(p.relative_to(ROOT)) for y in years for p in Bundle(y, root).runtime_files()]
    doc = {"version": VERSION, "years": years, "files": {f: sha(ROOT / f) for f in sorted({*loaded(), *files})}, "written_at": dt.datetime.now(JST).isoformat(timespec="seconds")}
    write(path, doc)
    return doc


def integrity(path: Path = LOCK, code_only: bool = True) -> tuple[list[str], list[int]]:
    """5 分ごとは軽いもの(コードと json)だけ。作る直前は表と木も全部。"""
    try:
        doc = json.loads(path.read_text())
        years, files = [int(y) for y in doc["years"]], doc["files"]
    except FileNotFoundError:
        return ["LOCK_MISSING"], []
    except (ValueError, KeyError, TypeError):
        return ["LOCK_INVALID"], []
    want = {f: s for f, s in files.items() if not code_only or f.endswith((".py", ".json"))}
    return [f"SHA:{f}" for f, s in want.items() if not (ROOT / f).is_file() or sha(ROOT / f) != s], years


# ---------- 5 分ごと ----------
def fetch(day: dt.date, now: dt.datetime, out: Path = OUT, config: Path = CONFIG) -> int:
    """足りないファイルを取りにいく(承認した設定のときだけ)。取りにいった数を返す。"""
    try:
        on = json.loads(config.read_text()).get("fetch") is True
    except (OSError, ValueError):
        on = False
    log = out / day.isoformat() / "fetch.jsonl"
    old = [json.loads(s) for s in log.read_text().splitlines()] if log.is_file() else []
    if not on or not FETCH[0] <= now.time() < FETCH[1] or any(r.get("blocked") for r in old):
        return 0
    recent = {(r["kind"], r["data_date"]) for r in old if now - dt.datetime.fromisoformat(r["at"]) < EVERY}
    due = [(k, d) for k, d in needs(day, out) if (k, d.isoformat()) not in recent]
    if due:
        subprocess.run([str(ROOT / "live/.venv/bin/python"), str(HERE / "eve_get.py"), day.isoformat(), ",".join(f"{k}:{d}" for k, d in due), str(out)],
                       check=True, timeout=240, capture_output=True)
    return len(due)


def plan(now: dt.datetime, out: Path = OUT, timed: Path = TIMED, limited: Path = LIMITED) -> tuple[str, dt.date] | None:
    """今する仕事。夜 19 時からは翌日の分、日付が変わったら当日の分。"""
    day = now.date() + dt.timedelta(days=1) if now.hour >= 19 else now.date()
    if (out / day.isoformat() / "eve.json").exists() or now.hour in range(16, 19):
        return None
    if now.hour >= 19 or now.hour < 7:
        if timed_inputs(day, timed) is not None:
            return ("make_night", day) if not needs(day, out) else ("fetch", day)
        expected = raced(day) or any((timed / day.isoformat() / "fetch").glob("KYI*.txt"))  # 211 が 19 時に翌日の出走表を取れた日
        return ("fetch", day) if now.hour >= 19 and expected else None
    return ("make_morning", day) if (limited / day.isoformat() / "morning.json").is_file() else None


def cycle(now: dt.datetime | None = None, out: Path = OUT) -> dict:
    now = now or dt.datetime.now(JST)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"action": "skip_locked"}
        bad, years = integrity()
        did, error = {}, None
        try:
            job = None if bad else plan(now, out)
            if job and job[1].year not in years:
                job = None
            if job and job[0] == "fetch":
                did["fetch"] = fetch(job[1], now, out)
            elif job:
                bad = integrity(code_only=False)[0]
                if not bad:
                    r = make(job[1], Bundle(job[1].year), now, out, source=job[0].removeprefix("make_"))
                    did[job[0]] = {"races": len(r["races"]), "ok": sum(x["status"] == "OK" for x in r["races"])}
        except (Exception, SystemExit) as e:  # noqa: BLE001  作れない日は 211 の値のまま。理由だけ残す
            error = f"{type(e).__name__}:{str(e)[:200]}"
            did["trace"] = traceback.format_exc()[-1500:]
        st = {"version": VERSION, "heartbeat": now.isoformat(timespec="seconds"), "integrity": bad, "display": not bad, "error": error}
        write(out / "state.json", st)
        if did or bad:
            with (out / "run.jsonl").open("a") as g:
                g.write(json.dumps({**st, "did": did}, ensure_ascii=False) + "\n")
        return {"did": {k: v for k, v in did.items() if k != "trace"}, "integrity": bad, "error": error}


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    where = Path(a[a.index("--root") + 1]).resolve() if "--root" in a else Y.ROOT
    if cmd == "cycle":
        print(json.dumps(cycle(dt.datetime.fromisoformat(a[1]).astimezone(JST) if a[:1] == ["--now"] else None), ensure_ascii=False))
    elif cmd == "train":
        train(int(a[0]), Bundle(int(a[1]), where))
    elif cmd == "lock":
        print(json.dumps({"files": len(lock([int(y) for y in a[0].split(",")])["files"])}))
    else:
        {"formula": formula, "manifest": manifest}[cmd](Bundle(int(a[0]), where))
