"""211 timed-v1(前日の参考の買い)の実行。お金は動かさない。本番 DB は読むだけ。spec: specs/211-timed-reference-display/spec.md

  training/.venv/bin/python scripts/roi_loop/timed_v1/run.py cycle [--now ISO]   # launchd から 5 分ごと(一日中)
  training/.venv/bin/python scripts/roi_loop/timed_v1/run.py decide 2026-12-19     # 手で締切の判断(締切から 30 分の間だけ)
  training/.venv/bin/python scripts/roi_loop/timed_v1/run.py settle 2026-12-19
  training/.venv/bin/python scripts/roi_loop/timed_v1/run.py golden   # 凍結の golden の入力(26 行)を作る(2026 年・1 回だけ)
  training/.venv/bin/python scripts/roi_loop/timed_v1/run.py golden-day 2027   # 年の束の原入力からの golden(凍結のとき 1 回だけ)
  training/.venv/bin/python scripts/roi_loop/timed_v1/run.py lock 2026,2027    # lock.json(登録する年・期待 sha)を書き直す(承認の後だけ)
                                                                               # 登録済みの年を外すときだけ --drop

- 年の登録は lock.json の years(年 → manifest の sha と規則)。登録の無い年は判断しない(前の年のモデルで代わりに出さない)。
  部品は年ごとに models/<年>/ から読み、特徴は b = staged(開催日の年)。規則は manifest の rule(36 候補のどれか・null は買わない年)。

- 前日 19:00〜23:25: 翌日の KYI・BAC・UKC を集める(自前の取得は config.json の fetch が true のときだけ)。
- 前日 23:30〜24:00: 締切までに受け取った版で入力の束を固め、全レースを一度だけ判断して公開する。後から計算し直さない。
  この 30 分に 1 回も動けなかった日は、遅れて判断せず「判断の時間を逃した」と記録する。
- 毎回: lock の期待 sha と現物(読み込んだモジュールの一覧を含む)を照合して state.json(heartbeat)を書く。違反があれば判断を書かない。
- 開催日 21 時台: 公式単勝払戻で精算する。仮想記録は監視用(採否・継続・停止は過去データだけで決める)。
特徴は判断時点の再生(replay.py・事前登録で全日ビット一致)と同じ経路: limited の live.main_features(cut_history = 年の 1/1)。
daily.py は編集しない。読むファイルだけを、このプロセスの中で入力の束と締切までに受け取った版に差し替える(専用のアダプター)。
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("timed_v1_replay", HERE / "replay.py")
RP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RP)  # 再生と同じ部品(parts・predict_f・decide)をそのまま使う
L, Y, r6 = RP.L, RP.Y, RP.r6
D, J = L.D, L.J
sys.path.insert(0, str(HERE.parent / "forward"))
import settle as ST  # noqa: E402  forward の DB 読み取り(results・DSN)だけを使う

ROOT = RP.ROOT
OUT = ROOT / "artifacts/roi_loop/timed-v1/live"
LOCK = HERE / "lock.json"
CONFIG = HERE / "config.json"
VERSION, TP = "timed-v1", "prev"
JST = dt.timezone(dt.timedelta(hours=9))
EVE_START, CUTOFF = dt.time(19, 0), dt.time(23, 30)
DECIDE_WINDOW = dt.timedelta(minutes=30)
FETCH_EVERY = dt.timedelta(minutes=20)
KINDS = ("KYI", "BAC", "UKC")
STAKE = 100
RECORD_FROM = dt.date(2026, 12, 19)  # 仮想記録の開始日(最初の前日判断は 12/18 の夜)
MODELS_ROOT = RP.FZ.OUT  # models/<年>/(2026 年は freeze.py・2027 年からは rollover.py が作る)
GOLDEN_X = RP.MODELS / "golden_x.parquet"
GOLDEN_DAY = dt.date(2026, 11, 8)  # 原入力からの golden: この日の特徴と f を、凍結の保存とビット照合する(どの年の束も同じ日)
GOLDEN_DAY_FILE = RP.DAYS / f"{GOLDEN_DAY}.parquet"  # 2026 年の束は再生の保存。2027 年からは models/<年>/golden_day.parquet
# 規則の候補(第 6 回の 36 通り)。manifest の rule はこのどれかと型・値まで一致するか null(買わない年)
RULES = [{"thr": t, "cap": c, "payout_adjust": a, "per_race": u} for t, c, a, u in r6.CANDS]
NO_RULE_FOR_GOLDEN = RULES[0]  # 規則 null の年の golden で p・r̂ だけを求めるときの仮の規則(選択は使わない)
SEX_CODES = {"セ": 0, "牝": 1, "牡": 2}  # past_r3.load の cat.codes(表全体)。golden と lock で照合する
SAVED = ("artifacts/source-exclusive180/ops/*/*/entry-source/members/{name}",
         "artifacts/source-exclusive180/morning8/*/jrdb-0800/members/{name}",
         "artifacts/jrdb-morning184/runs/*/*/collector/members/{name}")
DOCS = ["docs/roi-loop-20261211/past-cycle-r6.json", "docs/roi-loop-20261211/timed-v1-replay-2026.json"]


def now_jst() -> dt.datetime:
    return dt.datetime.now(JST)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _rows(path: Path) -> list[dict]:
    """JSONL を読む。追記の途中で落ちた最後の 1 行だけは捨てる(それ以外の壊れは例外)。"""
    if not path.exists():
        return []
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    out = []
    for i, x in enumerate(lines):
        try:
            out.append(json.loads(x))
        except ValueError:
            if i != len(lines) - 1:
                raise
    return out


def _write_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True, default=str))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_lines_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class _Lock:
    def __init__(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.f = (out / "run.lock").open("w")

    def __enter__(self):
        fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def cutoff_of(day: dt.date) -> dt.datetime:
    """開催日 day の前日判断の締切(前日 23:30・日本時間)。"""
    return dt.datetime.combine(day - dt.timedelta(days=1), CUTOFF, JST)


# ---------- 整合 ----------
def loaded_code() -> list[str]:
    """このプロセスが読み込んだリポジトリ内のモジュール(.venv を除く)。lock はこの一覧ごと固定する。"""
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.is_relative_to(ROOT) and ".venv" not in p.parts and p.suffix == ".py":
            out.add(str(p.relative_to(ROOT)))
    # ファイルのパスで読み込んだもの(sys.modules に載らない)と、別の環境で起動する取得
    for f in ("run.py", "replay.py", "freeze.py", "jrdb_get.py"):
        out.add(str((HERE / f).relative_to(ROOT)))
    return sorted(out)


def staged(year: int):
    """その年の推論の束(limited の表・血統)。表は前の年の 12/31 まで。"""
    return Y.staged(year)


def models_dir(year: int) -> Path:
    return MODELS_ROOT / str(year)


def golden_x_file(year: int) -> Path:
    return models_dir(year) / "golden_x.parquet"


def golden_day_file(year: int) -> Path:
    return GOLDEN_DAY_FILE if year == RP.YEAR else models_dir(year) / "golden_day.parquet"


def rule_ok(rule) -> bool:
    """規則が 36 候補のどれかと型・値まで一致するか、null(買わない年)。"""
    if rule is None:
        return True
    if not isinstance(rule, dict) or set(rule) != {"thr", "cap", "payout_adjust", "per_race"}:
        return False
    if type(rule["thr"]) is not float or type(rule["payout_adjust"]) is not bool or type(rule["per_race"]) is not str:
        return False
    if not (rule["cap"] is None or type(rule["cap"]) is int):
        return False
    return rule in RULES


def canon(rule) -> str:
    """規則を型まで含めて比べる(20 と 20.0・True と 1 を区別する)。"""
    return json.dumps(rule, sort_keys=True)


def manifest_rule(man: dict, year: int):
    """manifest の年・時点・規則を確かめて規則を返す。rule の欄は manifest と coef の両方に必須
    (欄の欠けを「買わない年」の null と取り違えない)。"""
    J.require(type(man.get("predict_year")) is int and man["predict_year"] == year and man.get("time_point") == TP,
              f"MANIFEST_YEAR:{year}")
    J.require("rule" in man and isinstance(man.get("coef"), dict) and "rule" in man["coef"], f"RULE_MISSING:{year}")
    rule = man["rule"]
    J.require(rule_ok(rule) and canon(rule) == canon(man["coef"]["rule"]), f"RULE_INVALID:{year}")
    return rule


def parts(year: int, ent: dict | None = None) -> dict:
    """その年の凍結した部品(replay.parts と同じ中身を年ごとに読む・replay.py は 2026 年に固定なので編集しない)。
    ent(lock の years の欄)があれば、manifest の sha と規則が登録と一致することも確かめる。"""
    md = models_dir(year)
    mp = md / "manifest.json"
    msha = sha(mp)
    man = json.loads(mp.read_text())
    rule = manifest_rule(man, year)
    if ent is not None:
        J.require(ent.get("manifest_sha256") == msha, f"MANIFEST_NOT_REGISTERED:{year}")
        J.require("rule" in ent and canon(ent["rule"]) == canon(rule), f"RULE_NOT_REGISTERED:{year}")
    models = {}
    for s, m in man["f"]["models"].items():
        p = md / m["path"]
        J.require(sha(p) == m["sha256"], f"F_MODEL_SHA:{year}:{s}")
        models[int(s)] = (RP.lgb.Booster(model_file=str(p)), int(m["best_iteration"]))
    coef = man["coef"]
    for k in ("rhat", "rhat0"):
        J.require(sha(md / f"{k}.txt") == coef[f"{k}_sha256"], f"{k.upper()}_SHA:{year}")
    return {"year": year, "man": man, "feats": man["f"]["feats"], "models": models, "a": coef["a"], "b": coef["b"],
            "rhat": RP.lgb.Booster(model_file=str(md / "rhat.txt")), "rule": rule, "manifest_sha256": msha}


def locked_files(years: list[int]) -> list[str]:
    data = []
    for year in years:
        md = models_dir(year)
        man = json.loads((md / "manifest.json").read_text())
        models = [md / m["path"] for m in man["f"]["models"].values()]
        b = staged(year)
        data += [md / "manifest.json", *models, md / "rhat.txt", md / "rhat0.txt", md / "coef.json", golden_x_file(year),
                 golden_day_file(year), b.table / "base_1999.parquet", b.pedigree]
    rel = [str(p.relative_to(ROOT)) for p in data]
    return list(dict.fromkeys(loaded_code() + DOCS + rel))


def _warm(years: list[int]) -> None:
    """判断の途中で初めて読まれるモジュールも lock に入れるため、判断と同じ経路を一度通す(golden の日の特徴・年ごと)。"""
    import psycopg  # noqa: F401
    from horseracing_scrape.jrdb.decode import split_records  # noqa: F401
    from horseracing_scrape.jrdb.ids import race_id_from_key  # noqa: F401
    from horseracing_scrape.jrdb.files import sed_edition  # noqa: F401
    from horseracing_scrape.jrdb.layout import sed  # noqa: F401
    from scripts.jrdb_morning184.common import sealed  # noqa: F401
    for year in years:
        P = parts(year)
        RP.predict_f(matrix(L.main_features(GOLDEN_DAY, cut_history=dt.date(GOLDEN_DAY.year, 1, 1), b=staged(year)), P), P)


def write_lock(years: list[int], lock_path: Path | None = None, drop: bool = False) -> dict:
    """登録する年(years)の束と、判断の経路で読むモジュールの期待 sha を書く。years の欄が年の登録そのもの。
    今の lock に登録済みの年を外すのは drop=True のときだけ(年の追加で前の年の登録が消えないように)。"""
    years = sorted(set(years))
    J.require(bool(years) and all(y >= RP.YEAR for y in years), f"LOCK_YEARS:{years}")
    dropped = sorted(set(lock_years(read_lock()[0])) - set(years))  # 本番の lock の登録と比べる(候補の置き場ではなく)
    J.require(drop or not dropped, f"LOCK_WOULD_DROP_YEARS:{dropped}")
    _warm(years)
    reg = {}
    for y in years:
        P = parts(y)
        J.require(golden_x_file(y).is_file() and golden_day_file(y).is_file(), f"GOLDEN_FILES_MISSING:{y}")
        reg[str(y)] = {"manifest_sha256": P["manifest_sha256"], "rule": P["rule"]}
    lock = {"version": VERSION, "years": reg, "sex_codes": SEX_CODES, "modules": loaded_code(),
            "files": {rel: sha(ROOT / rel) for rel in locked_files(years)}}
    _write_atomic(lock_path or LOCK, lock)
    return lock


def read_lock(lock_path: Path | None = None) -> tuple[dict | None, str | None]:
    """lock の中身と、そのバイト列の sha(世代)。無い・壊れていれば (None, sha または None)。"""
    p = lock_path or LOCK
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        return None, None
    try:
        doc = json.loads(raw)
    except ValueError:
        doc = None
    return (doc if isinstance(doc, dict) else None), hashlib.sha256(raw).hexdigest()


def lock_years(lock: dict | None) -> dict[int, dict]:
    """lock の years の欄(年 → {manifest_sha256・rule})。形が違えば空。"""
    try:
        ys = lock["years"]
        out = {}
        for k, v in ys.items():
            y = int(k)
            J.require(str(y) == k and isinstance(v, dict) and isinstance(v["manifest_sha256"], str)
                      and len(v["manifest_sha256"]) == 64 and "rule" in v and rule_ok(v["rule"]), "LOCK_YEARS")
            out[y] = v
        return out
    except (KeyError, TypeError, ValueError, AttributeError, SystemExit):
        return {}


def integrity_of(lock_path: Path | None = None) -> tuple[list[str], str | None]:
    """整合の違反の一覧と、照合した lock の sha。"""
    lock, lsha = read_lock(lock_path)
    if lsha is None:
        return ["LOCK_MISSING"], None
    try:
        files = dict(lock["files"])
        modules = set(lock["modules"])
    except (KeyError, TypeError):
        return ["LOCK_INVALID"], lsha
    years = lock_years(lock)
    if not years:
        return ["LOCK_YEARS_INVALID"], lsha
    bad = [f"SHA:{rel}" for rel, want in files.items() if not (ROOT / rel).exists() or sha(ROOT / rel) != want]
    for y, v in sorted(years.items()):
        mp = models_dir(y) / "manifest.json"
        rel = str(mp.relative_to(ROOT))
        if files.get(rel) != v["manifest_sha256"]:
            bad.append(f"LOCK_YEAR_MANIFEST:{y}")
            continue
        try:  # 登録の規則が manifest の規則と型まで同じ(規則だけを書き換えた lock を通さない)
            ok = mp.exists() and sha(mp) == v["manifest_sha256"] and canon(manifest_rule(json.loads(mp.read_text()), y)) == canon(v["rule"])
        except (ValueError, OSError, KeyError, TypeError):
            ok = False
        if not ok:
            bad.append(f"LOCK_YEAR_RULE:{y}")
    extra = sorted(set(loaded_code()) - modules)
    if extra:
        bad.append(f"LOCK_MODULES_CHANGED:{','.join(extra[:3])}")
    if lock.get("sex_codes") != SEX_CODES:
        bad.append("LOCK_SEX_CODES")
    return bad, lsha


def integrity(lock_path: Path | None = None) -> list[str]:
    return integrity_of(lock_path)[0]


def model_year(day: dt.date, lock_path: Path | None = None) -> list[str]:
    """その開催日の年が lock に登録されているか。前の年のモデルで代わりに出さない。"""
    return [] if day.year in lock_years(read_lock(lock_path)[0]) else [f"NO_MODEL_FOR_YEAR:{day.year}"]


# ---------- 自前の取得(承認の後だけ) ----------
def config() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except (FileNotFoundError, ValueError):
        return {"fetch": False}


def sed_day(day: dt.date) -> dt.date:
    """過去走に入る最後の日(開催日の 7 日前)。確定版 SED は開催日の朝に届くので、前日の締切には自前で取る。"""
    return day - dt.timedelta(days=D.J.LAG_DAYS)


def fetch_due(day: dt.date, now: dt.datetime, out: Path = OUT, sed_needed: bool = False) -> list[str]:
    """自前の取得が要る種類。前日 19:00〜締切の 5 分前だけ。拒否(401・403・429・503)があった日はもう送らない。
    SED(7 日前の分)は、確定版がまだ無く、その日に開催があったときだけ(sed_needed)。"""
    if not (cutoff_of(day).replace(hour=EVE_START.hour, minute=0) <= now < cutoff_of(day) - dt.timedelta(minutes=5)):
        return []
    log = _rows(out / day.isoformat() / "fetch.jsonl")
    if any(r.get("blocked") for r in log):
        return []
    due = []
    for k in KINDS + (("SED",) if sed_needed else ()):
        tries = [r for r in log if r.get("kind") == k]
        if any(r.get("ok") for r in tries):
            continue
        last = max((dt.datetime.fromisoformat(r["at"]) for r in tries), default=None)
        if last is None or now - last >= FETCH_EVERY:
            due.append(k)
    return due


def race_day_expected(day: dt.date, out: Path = OUT) -> bool:
    """開催がありそうな日だけ取りにいく(開催の無い日の夜に 404 を送り続けない)。
    土日・他のジョブがその日の分を保存済み・DB にその日のレースがある(前日の出馬表の取り込み)のどれか。"""
    if day.weekday() >= 5 or any(candidates(day, out).values()):
        return True
    try:
        import psycopg
        with psycopg.connect(ST.DSN) as con, con.cursor() as cur:
            cur.execute("select count(*) from races where race_date = %s", (day,))
            return cur.fetchone()[0] > 0
    except Exception:  # noqa: BLE001
        return False  # 平日で手がかりが無ければ送らない


def sed_needed(day: dt.date, now: dt.datetime) -> bool:
    """7 日前の確定版 SED をまだ受け取っていない(証跡が無い・壊れている)ときに取りにいく。
    その日が土日・保存済みの BAC がある・DB に開催がある・DB が読めない、のどれかなら開催ありとみなす。"""
    sd = sed_day(day)
    try:
        if formal_receipt(sd, now) is not None:
            return False
    except (ValueError, KeyError, OSError, zipfile.BadZipFile):
        pass
    if sd.weekday() >= 5 or saved_bac_days(sd, sd):
        return True
    try:
        import psycopg
        with psycopg.connect(ST.DSN) as con, con.cursor() as cur:
            cur.execute("select count(*) from races where race_date = %s", (sd,))
            return cur.fetchone()[0] > 0
    except Exception:  # noqa: BLE001
        return True


FETCH_PY = ROOT / "live/.venv/bin/python"  # 取得部品(httpx)は live の環境にだけある


def fetch(day: dt.date, kinds: list[str], now: dt.datetime, out: Path = OUT) -> None:
    """JRDB の日別ファイルを取る(利用者の承認の後に config.json で有効化)。中身の取得と記録は jrdb_get.py。
    KYI・BAC・UKC は開催日の分、SED は 7 日前の分。"""
    import subprocess
    items = ",".join(f"{k}:{(sed_day(day) if k == 'SED' else day).isoformat()}" for k in kinds)
    subprocess.run([str(FETCH_PY), str(HERE / "jrdb_get.py"), day.isoformat(), items, str(out),
                    now.isoformat(timespec="seconds")], check=True, timeout=200, capture_output=True)


# ---------- 入力の束 ----------
def saved_receipt(member: Path, kind: str) -> tuple[dt.datetime, str] | None:
    """他のジョブの保存物の受領時刻と中身の sha。同じ取得回の entry-manifest.json の observed_at を使い、
    zip の sha が manifest と一致し、zip の中身がこのファイルと同じときだけ認める(mtime は使わない)。"""
    try:
        m = json.loads((member.parent.parent / "entry-manifest.json").read_text())
        a = m["archives"][kind]
        z = Path(a["path"])
        if z.parent != member.parent.parent / "archives" or not z.is_file() or sha(z) != a["sha256"]:
            return None
        body = member.read_bytes()
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if Path(n).name.upper() == member.name.upper()]
            if len(names) != 1 or zf.read(names[0]) != body:
                return None
        at = dt.datetime.fromisoformat(a["observed_at"])
        return (at.astimezone(JST), hashlib.sha256(body).hexdigest()) if at.tzinfo else None
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None


def candidates(day: dt.date, out: Path = OUT) -> dict[str, list[dict]]:
    """各種類の版の候補・受領時刻・中身の sha。他のジョブの保存は manifest の observed_at、自前の取得は受け取った時刻。"""
    got = {k: [] for k in KINDS}
    for k in KINDS:
        name = f"{k}{day:%y%m%d}.txt"
        for pat in SAVED:
            for p in ROOT.glob(pat.format(name=name)):
                rc = saved_receipt(p, k)
                if rc is not None:
                    got[k].append({"path": p, "received_at": rc[0], "sha256": rc[1], "source": "saved"})
        for r in _rows(out / day.isoformat() / "fetch.jsonl"):
            p = out / day.isoformat() / "fetch" / name
            if r.get("kind") == k and r.get("ok") and p.is_file() and sha(p) == r["sha256"]:
                got[k].append({"path": p, "received_at": dt.datetime.fromisoformat(r["received_at"]), "sha256": r["sha256"],
                               "source": "fetch"})
    return got


def bac_heads(path: Path, day: dt.date) -> dict[str, int]:
    """BAC の頭数(位置 95〜96)。12/13 の 36 レースで KYI の頭数と全一致を確かめた。"""
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key
    recs, rejected, _ = split_records(path.read_bytes(), D.RECORD_BAC)
    J.require(not rejected, f"BAC_FRAMING_REJECTED:{path.name}")
    out = {}
    for _l, _r, d in recs:
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        h = d[94:96].strip()
        if rid is not None:
            out[rid] = int(h) if h.isdigit() else -1
    return out


def incomplete_races(kyi: pd.DataFrame, heads: dict[str, int]) -> dict[str, str]:
    """KYI が BAC の頭数どおり 1..n の馬番でそろわないレース → 理由。BAC に無いレースも含む。"""
    out = {}
    for rid in sorted(set(kyi.race_id) | set(heads)):
        g = kyi[kyi.race_id == rid]
        nums = sorted(g.horse_number.dropna().astype(int))
        if rid not in heads:
            out[rid] = "BAC_MISSING_RACE"
        elif g.empty:
            out[rid] = "KYI_MISSING_RACE"
        elif heads[rid] != len(g) or nums != list(range(1, len(g) + 1)):
            out[rid] = "KYI_INCOMPLETE"
    return out


def make_bundle(day: dt.date, out: Path = OUT) -> dict:
    """締切までに受け取った版で束を固める。BAC は最新、KYI は BAC に対して完全な最新(無ければ最新)、
    UKC は KYI の全馬を含む最新(無ければ最新)。コピーした中身が照合済みの sha と同じことを確かめる。"""
    cut = cutoff_of(day)
    root = out / day.isoformat() / "bundle"
    root.mkdir(parents=True, exist_ok=True)
    cs = {k: sorted((c for c in v if c["received_at"] <= cut), key=lambda c: (c["received_at"], str(c["path"])), reverse=True)
          for k, v in candidates(day, out).items()}
    files: dict[str, dict | None] = {}

    def take(k: str, c: dict, extra: dict) -> Path | None:
        dst = root / c["path"].name
        tmp = root / f".{c['path'].name}.tmp"
        tmp.write_bytes(c["path"].read_bytes())
        if sha(tmp) != c["sha256"]:  # 照合の後に差し替えられた
            tmp.unlink()
            return None
        os.replace(tmp, dst)
        files[k] = {"file": f"bundle/{dst.name}", "sha256": c["sha256"], "source": str(c["path"].relative_to(ROOT)),
                    "received_at": c["received_at"].isoformat(timespec="seconds"), "via": c["source"],
                    "versions_seen": len(cs[k]), **extra}
        return dst

    bac = next((p for c in cs["BAC"] if (p := take("BAC", c, {}))), None)
    files.setdefault("BAC", None)
    heads = bac_heads(bac, day) if bac else {}
    kyi_df = None
    for i, c in enumerate(cs["KYI"]):
        k = D.read_kyi_day(c["path"], day)
        if sha(c["path"]) != c["sha256"]:
            continue
        bad = incomplete_races(k, heads) if heads else {"*": "BAC_MISSING"}
        if not bad or i == len(cs["KYI"]) - 1:
            if take("KYI", c, {"complete": not bad, "incomplete_races": bad}):
                kyi_df = k
                break
    files.setdefault("KYI", None)
    horses = set(kyi_df.horse_id.dropna()) if kyi_df is not None else set()
    for i, c in enumerate(cs["UKC"]):
        if sha(c["path"]) != c["sha256"]:
            continue
        missing = len(horses - set(D.read_ukc_rows(c["path"], day).horse_id.dropna()))
        if missing == 0 or i == len(cs["UKC"]) - 1:
            if take("UKC", c, {"missing_horses": missing}):
                break
    files.setdefault("UKC", None)
    history = history_inputs(day, out, cut, root)
    return {"date": day.isoformat(), "cutoff": cut.isoformat(timespec="minutes"), "files": files, "history": history}


def _received_by(p: Path, cut: dt.datetime) -> bool:
    """前の日の UKC の受領: 他のジョブの保存物は manifest の observed_at、それ以外(保存庫)は mtime。"""
    rc = saved_receipt(p, "UKC")
    at = rc[0] if rc else dt.datetime.fromtimestamp(p.stat().st_mtime, JST)
    return at <= cut


def _aware(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s)
    J.require(t.tzinfo is not None, "NAIVE_TIME")
    return t


def formal_details(raw: bytes) -> bool:
    """確定版にだけある項目(前半 3F・後半 3F)が入っているか。取得に成功しても速報のままのことがある(既存の検査と同じ)。"""
    from horseracing_scrape.jrdb.decode import decode_field, split_records
    from horseracing_scrape.jrdb.layout import sed as SL
    fields = [f for f in SL.LAYOUT.fields if f.name in ("first_3f", "last_3f")]
    recs, bad, _ = split_records(raw, SL.LAYOUT.record_length - 2)
    return not bad and bool(recs) and len(fields) == 2 and all(
        any((decode_field(r, f, line) or 0) > 0 for line, _, r in recs) for f in fields)


def formal_receipt(date: dt.date, cut: dt.datetime) -> dict | None:
    """確定版 SED の受領証跡(formal-sources/<日>/source.json)を検査する。cut までに処理済みなら入力の記録を返し、
    無い・cut の後なら None。証跡・中身が壊れていれば ValueError。mtime は使わない。"""
    from horseracing_scrape.jrdb.files import sed_edition
    from scripts.jrdb_morning184.common import sealed
    d = D.FORMAL / date.isoformat()
    src = d / "source.json"
    if not src.is_file():
        return None
    doc = sealed(json.loads(src.read_text()), "receipt_sha")
    req, fet, ready = (_aware(doc[k]) for k in ("requested_at", "fetched_at", "processed_at"))
    if ready > cut:
        return None
    J.require(doc.get("status") == "CAPTURED_FORMAL_NATIVE_SED" and doc.get("source") == "jrdb" and doc.get("kind") == "SED"
              and doc.get("data_date") == date.isoformat() and req <= fet <= ready and sed_edition(date, fet) == "formal",
              f"FORMAL_RECEIPT_INVALID:{date}")
    arc, mem = Path(doc["archive_path"]).resolve(), Path(doc["member_path"]).resolve()
    J.require(arc.is_relative_to(d.resolve()) and mem.is_relative_to(d.resolve()) and sha(arc) == doc["archive_sha"],
              f"FORMAL_BYTES_CHANGED:{date}")
    body = mem.read_bytes()
    J.require(hashlib.sha256(body).hexdigest() == doc["member_sha"], f"FORMAL_BYTES_CHANGED:{date}")
    with zipfile.ZipFile(arc) as z:
        names = [n for n in z.namelist() if n.upper() == f"SED{date:%y%m%d}.TXT"]
        J.require(len(names) == 1 and z.read(names[0]) == body, f"FORMAL_MEMBER_CHANGED:{date}")
    J.require(formal_details(body), f"FORMAL_DETAILS_MISSING:{date}")
    return {"date": date.isoformat(), "path": str(mem.relative_to(ROOT.resolve())), "sha256": doc["member_sha"], "via": "formal",
            "receipt_sha": doc["receipt_sha"], "received_at": ready.astimezone(JST).isoformat(timespec="seconds")}


def fetched_sed(day: dt.date, out: Path, cut: dt.datetime, broot: Path) -> dict | None:
    """自前で取った 7 日前の SED(締切までに受領・sha 一致・確定版の時刻と項目)を束にコピーして返す。"""
    from horseracing_scrape.jrdb.files import sed_edition
    sd = sed_day(day)
    name = f"SED{sd:%y%m%d}.txt"
    p = out / day.isoformat() / "fetch" / name
    rows = [r for r in _rows(out / day.isoformat() / "fetch.jsonl") if r.get("kind") == "SED" and r.get("ok")
            and r.get("data_date") == sd.isoformat() and _aware(r["received_at"]) <= cut]
    for r in sorted(rows, key=lambda r: _aware(r["received_at"]), reverse=True):
        if not p.is_file():
            return None
        body = p.read_bytes()
        if hashlib.sha256(body).hexdigest() != r["sha256"]:
            continue
        if sed_edition(sd, _aware(r["fetched_at"])) != "formal" or not formal_details(body):
            continue
        tmp = broot / f".{name}.tmp"
        tmp.write_bytes(body)
        if sha(tmp) != r["sha256"]:
            tmp.unlink()
            continue
        os.replace(tmp, broot / name)
        return {"date": sd.isoformat(), "path": str((broot / name).relative_to(ROOT)), "sha256": r["sha256"], "via": "fetch",
                "received_at": r["received_at"], "fetched_at": r["fetched_at"]}
    return None


def formal_days() -> set[dt.date]:
    out = set()
    if D.FORMAL.is_dir():
        for d in D.FORMAL.iterdir():
            try:
                out.add(dt.date.fromisoformat(d.name))
            except ValueError:
                continue
    return out


def saved_bac_days(first: dt.date, last: dt.date) -> dict[dt.date, Path]:
    """他のジョブが保存した BAC(番組)の日。DB とは別の「開催があった」情報源。"""
    out = {}
    for pat in SAVED:
        for p in ROOT.glob(pat.format(name="BAC*.txt")):
            try:
                d = dt.datetime.strptime(p.stem[3:], "%y%m%d").date()
            except ValueError:
                continue
            if first <= d <= last:
                out.setdefault(d, p)
    return out


def history_inputs(day: dt.date, out: Path, cut: dt.datetime, broot: Path) -> dict:
    """過去走の SED と血統の UKC の一覧を、締切の時点で一度だけ決めて sha とともに束に固定する。"""
    last = sed_day(day)
    sed, problems = [], []
    for d in sorted(x for x in formal_days() | {last} if D.HISTORY_END < x <= last):
        try:
            r = formal_receipt(d, cut)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
            problems.append(str(e).split("\n")[0][:120] if isinstance(e, ValueError) else f"FORMAL_RECEIPT_INVALID:{d}")
            r = None
        if r is None and d == last:
            r = fetched_sed(day, out, cut, broot)
        if r is not None:
            sed.append(r)
    ukc = []
    for d, p in D.ukc_files_after_history(day):
        if d < day and _received_by(p, cut):
            rel = str(p.resolve().relative_to(ROOT.resolve()))
            ukc.append({"date": d.isoformat(), "path": rel, "sha256": sha(p)})
    return {"sed": sed, "ukc": ukc, "problems": problems}


@contextlib.contextmanager
def adapter(day: dt.date, bundle: dict, root: Path):
    """daily の入力の読み口を、このプロセスの中だけ差し替える(daily.py は編集しない)。読み口は束に固定した一覧だけを返す。
    - day_file: この日の KYI・BAC・UKC は束のファイル。
    - ukc_files_after_history(開催日): 締切までに受け取った前の日の UKC + 束の UKC(当日朝の保存は使わない)。
    - formal_sed_after_history(7 日前): 締切までに処理済みの確定版の受領証跡 + 7 日前の確定版が無ければ自前の SED。"""
    paths = {k: root / v["file"] for k, v in bundle["files"].items() if v}
    for k, p in paths.items():
        J.require(sha(p) == bundle["files"][k]["sha256"], f"BUNDLE_CHANGED:{k}")
    hist = bundle["history"]
    for x in hist["sed"] + hist["ukc"]:
        J.require(sha(ROOT / x["path"]) == x["sha256"], f"BUNDLE_CHANGED:{x['path']}")
    sed_list = [(dt.date.fromisoformat(x["date"]), ROOT / x["path"]) for x in hist["sed"]]
    ukc_list = sorted([(dt.date.fromisoformat(x["date"]), ROOT / x["path"]) for x in hist["ukc"]]
                      + ([(day, paths["UKC"])] if "UKC" in paths else []))
    orig = (D.day_file, D.ukc_files_after_history, D.formal_sed_after_history)

    def day_file(kind: str, d: dt.date):
        J.require(d == day, f"UNEXPECTED_DAY_FILE:{kind}:{d}")
        return paths.get(kind)

    def ukc_after(d: dt.date):
        J.require(d == day, f"UNEXPECTED_UKC_RANGE:{d}")
        return list(ukc_list)

    def sed_after(until: dt.date):
        J.require(until == sed_day(day), f"UNEXPECTED_SED_RANGE:{until}")
        return list(sed_list)

    D.day_file, D.ukc_files_after_history, D.formal_sed_after_history = day_file, ukc_after, sed_after
    try:
        yield
    finally:
        D.day_file, D.ukc_files_after_history, D.formal_sed_after_history = orig


def db_history(first: dt.date, last: dt.date) -> pd.DataFrame:
    import psycopg
    with psycopg.connect(ST.DSN) as con, con.cursor() as cur:
        cur.execute("""select r.race_date, rh.race_id, rh.horse_number, rh.entry_status from race_horses rh
                       join races r using (race_id) where r.race_date >= %s and r.race_date <= %s""", (first, last))
        return pd.DataFrame(cur.fetchall(), columns=["race_date", "race_id", "horse_number", "entry_status"])


def history_check(day: dt.date, hist: dict, db=None) -> tuple[list[str], dict]:
    """過去走の SED(研究の保存庫の後〜7 日前)が欠けていないか。開催日は DB・確定版の証跡・保存済みの BAC・束の SED を合わせて集め、
    DB の出走馬(レース × 馬番)がすべて SED にあること、保存済みの BAC のレースがすべて SED にあることを確かめる。
    DB に行が無い開催日は確かめられないので出さない。DB が読めなければ出さない。"""
    first, last = D.HISTORY_END + dt.timedelta(days=1), sed_day(day)
    if last < first:
        return [], {}
    reasons = list(hist["problems"])
    try:
        db = db_history(first, last) if db is None else db
    except Exception as e:  # noqa: BLE001
        return reasons + [f"HISTORY_CHECK_FAILED:{type(e).__name__}"], {}
    db = db.assign(race_date=pd.to_datetime(db.race_date).dt.date, horse_number=db.horse_number.astype(int))
    seds = {dt.date.fromisoformat(x["date"]): D.read_sed_facts([(dt.date.fromisoformat(x["date"]), ROOT / x["path"])])
            for x in hist["sed"]}
    bacs = saved_bac_days(first, last)
    days = set(db.race_date) | set(seds) | {d for d in formal_days() if first <= d <= last} | set(bacs)
    summary = {}
    for d in sorted(days):
        g, s = db[db.race_date == d], seds.get(d)
        info = {"db_rows": len(g), "sed_rows": 0 if s is None else len(s), "bac": d in bacs}
        if s is None:
            reasons.append(f"HISTORY_SED_MISSING:{d}")
        elif g.empty:
            reasons.append(f"HISTORY_DB_MISSING:{d}")
        else:
            st = g[g.entry_status == "started"]
            want = set(zip(st.race_id, st.horse_number))
            have = set(zip(s.race_id, s.horse_number.astype(int)))
            miss = (want - have) | {(r, -1) for r in set(g.race_id) - set(s.race_id)}
            if miss:
                reasons.append(f"HISTORY_SED_INCOMPLETE:{d}:{len(miss)}/{len(want)}")
            if d in bacs and set(bac_heads(bacs[d], d)) - set(s.race_id):
                reasons.append(f"HISTORY_SED_INCOMPLETE:{d}:BAC")
        summary[d.isoformat()] = info
    db_sha = hashlib.sha256(db.sort_values(["race_id", "horse_number"]).to_csv(index=False).encode()).hexdigest()
    return reasons, {"days": summary, "db_sha256": db_sha}


# ---------- 判断 ----------
def score(d: pd.DataFrame, P: dict) -> pd.DataFrame:
    """p・r̂ と(規則がある年は)選択。規則 null の年は仮の規則で p・r̂ だけを求め、選択は捨てる。"""
    if P["rule"] is None:
        e, _ = RP.decide(d, {**P, "rule": NO_RULE_FOR_GOLDEN})
        return e.assign(buy=False)
    e, _ = RP.decide(d, P)
    return e


def ev_used(p, O, r, rule: dict | None):
    """選ぶのに使う期待値(補正ありは p·O·r̂、補正なしは p·O)。r6.bet_mask と同じ順の掛け算。"""
    return p * O * r if (rule is None or rule["payout_adjust"]) else p * O


def golden_day_frame(P: dict) -> pd.DataFrame:
    """GOLDEN_DAY の特徴(103 列)と各 seed の f を、判断と同じ経路(b = staged(束の年))で作る。"""
    feats = L.main_features(GOLDEN_DAY, cut_history=dt.date(GOLDEN_DAY.year, 1, 1), b=staged(P["year"]))
    x = matrix(feats, P)
    fx = RP.predict_f(x, P).reset_index()
    return x.reset_index().merge(fx, on=["race_id", "horse_id"])


def golden(P: dict, lock: dict | None = None) -> None:
    """(1) 凍結時の入力で f・p・r̂・期待値が manifest の golden とビット一致すること。
    (2) 原入力から: GOLDEN_DAY の特徴と各 seed の f を同じ経路で作り直し、凍結の保存とビット一致すること。"""
    files = (lock if lock is not None else read_lock()[0])["files"]
    year = P["year"]
    gxp, gdp = golden_x_file(year), golden_day_file(year)
    for p in (gxp, gdp):
        J.require(sha(p) == files[str(p.relative_to(ROOT))], f"GOLDEN_SHA:{p.name}")
    gx = pd.read_parquet(gxp)
    f = RP.predict_f(gx.set_index(["race_id", "horse_id"]), P)
    d = gx[["race_id", "horse_number", "k_kijun_odds"]].rename(columns={"k_kijun_odds": "O"}).assign(f=f.mean(axis=1).to_numpy())
    e = score(d, P)
    want = pd.DataFrame(P["man"]["golden"])
    e = e.merge(gx[["race_id", "horse_number"]].assign(**{f"f{s}": f[f"f{s}"].to_numpy() for s in RP.FZ.SEEDS}),
                on=["race_id", "horse_number"])
    J.require(len(e) == len(want), "GOLDEN_ROWS")
    for (_, a), (_, b) in zip(e.sort_values(["race_id", "horse_number"]).iterrows(), want.sort_values(["race_id", "horse_number"]).iterrows()):
        ok = (a.race_id == b.race_id and int(a.horse_number) == b.horse_number and float(a.O) == b.O
              and [repr(float(a[f"f{s}"])) for s in RP.FZ.SEEDS] == b.f_seeds and repr(float(a.f)) == b.f
              and repr(float(a.p)) == b.p and repr(float(a.r)) == b.r
              and repr(float(ev_used(a.p, a.O, a.r, P["rule"]))) == b.ev)
        J.require(ok, f"GOLDEN_MISMATCH:{a.race_id}:{a.horse_number}")
    ref = pd.read_parquet(gdp)
    got = golden_day_frame(P)
    j = ref.merge(got, on=["race_id", "horse_id"], how="outer", suffixes=("_r", ""), indicator=True)
    J.require((j._merge == "both").all() and len(j) == len(ref), "GOLDEN_DAY_ROWS")
    for c in P["feats"] + [f"f{s}" for s in RP.FZ.SEEDS]:
        a, b = j[c + "_r"].to_numpy(float), j[c].to_numpy(float)
        J.require(bool(((a == b) | (np.isnan(a) & np.isnan(b))).all()), f"GOLDEN_DAY_MISMATCH:{c}")


def make_golden_day(year: int) -> dict:
    """2027 年からの束: GOLDEN_DAY を原入力から作り、models/<年>/golden_day.parquet に一度だけ保存する(凍結の一部)。"""
    J.require(year > RP.YEAR, "GOLDEN_DAY_2026_IS_REPLAY")
    p = golden_day_file(year)
    J.require(not p.exists(), "GOLDEN_DAY_EXISTS")
    P = parts(year)
    got = golden_day_frame(P)
    again = golden_day_frame(P)  # 同じ経路を 2 回通して同じであること(保存の前に)
    for c in P["feats"] + [f"f{s}" for s in RP.FZ.SEEDS]:
        a, b = got[c].to_numpy(float), again[c].to_numpy(float)
        J.require(bool(((a == b) | (np.isnan(a) & np.isnan(b))).all()), f"GOLDEN_DAY_UNSTABLE:{c}")
    got.to_parquet(p, index=False)
    return {"golden_day": str(p.relative_to(ROOT)), "rows": len(got), "sha256": sha(p), "day": GOLDEN_DAY.isoformat()}


def matrix(feats: pd.DataFrame, P: dict) -> pd.DataFrame:
    x = feats.copy()
    bad = x.sex.notna() & ~x.sex.isin(list(SEX_CODES))
    J.require(not bad.any(), "CATEGORY_UNKNOWN:sex")
    x["sex"] = x.sex.map(SEX_CODES).fillna(-1).astype("int8")
    missing = [c for c in P["feats"] if c not in x.columns]
    J.require(not missing, f"FEATURES_MISSING:{missing}")
    x = x.set_index(["race_id", "horse_id"])
    return x[P["feats"]].astype({c: float for c in P["feats"] if c != "sex"})


def race_reasons(feats: pd.DataFrame, x: pd.DataFrame, f: pd.DataFrame, bac: pd.DataFrame) -> dict[str, list[str]]:
    """レースごとの「出せない」理由(空ならそのレースは判断する)。特徴の NaN は学習と同じ扱いなので許す。Inf は拒否。"""
    out = {}
    num = x.drop(columns=["sex"]).to_numpy(float)
    inf_rows = pd.Series(np.isinf(num).any(axis=1), index=x.index)
    for rid, g in feats.groupby("race_id"):
        why = []
        o = g.k_kijun_odds.astype(float)
        if not ((o > 0) & np.isfinite(o)).all():
            why.append("O_MISSING")
        if g.sex.isna().any():
            why.append("UKC_MISSING")  # 性別の出どころ(UKC)の欠け。研究は確定の表から性別を持つ
        idx = list(zip(g.race_id, g.horse_id))
        if inf_rows.loc[idx].any():
            why.append("FEATURE_INF")
        if not np.isfinite(f.loc[idx].to_numpy()).all():
            why.append("F_NONFINITE")
        if len(g) < 5:
            why.append("FIELD_UNDER_5")
        if g.horse_number.duplicated().any() or g.horse_id.duplicated().any():
            why.append("KEYS_DUPLICATED")
        if rid not in set(bac.race_id) or not np.isfinite(bac.set_index("race_id").post_min.get(rid, np.nan)):
            why.append("POST_UNKNOWN")
        out[rid] = why
    return out


def _publish(root: Path, rows: list[dict], valid_until: str | None, clock) -> str:
    """公開の印(published.jsonl)を一括で書く。時刻は判断の行を書き終えた後の時計。"""
    published_at = clock()
    pubs = [{"race_id": r["race_id"], "date": r["date"], "version": VERSION, "time_point": TP, "decision_id": r["decision_id"],
             "status": "PUBLISHED", "published_at": published_at.isoformat(timespec="seconds"), "valid_until": valid_until,
             "published_before_post": bool(r.get("post_at") is None or published_at < dt.datetime.fromisoformat(r["post_at"]))}
            for r in rows]
    _write_lines_atomic(root / "published.jsonl", pubs)
    return published_at.isoformat(timespec="seconds")


def _finish(root: Path, day_row: dict, rows: list[dict], clock) -> dict:
    valid = [dt.datetime.fromisoformat(r["post_at"]) for r in rows if r.get("post_at")]
    valid_until = max(valid).isoformat(timespec="minutes") if valid else None
    published_at = (_rows(root / "published.jsonl")[0]["published_at"] if (root / "published.jsonl").exists()
                    else _publish(root, rows, valid_until, clock))
    day_row.update(status="PUBLISHED", races=len(rows), races_ok=sum(r["status"] == "OK" for r in rows),
                   picks=sum(len(row_picks(r)) for r in rows), published_at=published_at, valid_until=valid_until,
                   decisions_sha256=sha(root / "decisions.jsonl"), published_sha256=sha(root / "published.jsonl"))
    _write_atomic(root / "day.json", day_row)
    return day_row


def recover(day: dt.date, now: dt.datetime, out: Path = OUT, clock=None) -> dict:
    """判断の行は書けたが day.json の前に落ちた日: 計算し直さず、公開の印と day.json だけを書き足す。"""
    root = out / day.isoformat()
    rows = _rows(root / "decisions.jsonl")
    J.require(rows and all(r.get("date") == day.isoformat() and r.get("version") == VERSION for r in rows), "RECOVER_ROWS")
    meta = json.loads((root / "pending.json").read_text())
    meta["recovered_at"] = now.isoformat(timespec="seconds")
    return _finish(root, meta, rows, clock or now_jst)


def decide_day(day: dt.date, now: dt.datetime, out: Path = OUT, clock=None) -> dict:
    """締切(前日 23:30)から 30 分の間に 1 回だけ。束を固め、全レースを判断して公開する。判断済みの日は何もしない。"""
    clock = clock or now_jst
    root = out / day.isoformat()
    J.require(not (root / "day.json").exists(), "ALREADY_DECIDED")
    J.require(not (root / "decisions.jsonl").exists(), "DECISIONS_EXIST_USE_RECOVER")
    J.require(cutoff_of(day) <= now < cutoff_of(day) + DECIDE_WINDOW, "OUTSIDE_DECIDE_WINDOW")
    bad, lsha = integrity_of()
    J.require(not bad, f"INTEGRITY:{bad[:3]}")
    lock, lsha2 = read_lock()
    J.require(lock is not None and lsha2 == lsha, "LOCK_CHANGED")  # 照合と読み込みの間に差し替えられた
    ent = lock_years(lock).get(day.year)
    J.require(ent is not None, f"NO_MODEL_FOR_YEAR:{day.year}")
    P = parts(day.year, ent)
    golden(P, lock)
    meta = {"date": day.isoformat(), "version": VERSION, "time_point": TP, "predict_year": P["year"], "rule": P["rule"],
            "manifest_sha256": P["manifest_sha256"], "lock_sha256": lsha}
    if P["rule"] is None:  # 規則を選ぶ条件を満たす買い方が無かった年: 買いを出さない(判断の行は書かない)
        day_row = {**meta, "cutoff": cutoff_of(day).isoformat(timespec="minutes"), "decided_at": now.isoformat(timespec="seconds"),
                   "status": "NO_BET_YEAR", "reasons": [f"NO_BET_YEAR:{day.year}"], "races": 0}
        _write_atomic(root / "day.json", day_row)
        return day_row
    bundle = make_bundle(day, out)
    day_row = {**meta, "cutoff": bundle["cutoff"], "decided_at": now.isoformat(timespec="seconds"), "bundle": bundle}
    missing = [k for k in KINDS if not bundle["files"][k]]
    if missing:
        day_row.update(status="UNAVAILABLE", reasons=[f"INPUT_MISSING:{k}" for k in missing], races=0)
        _write_atomic(root / "day.json", day_row)
        return day_row
    gap, summary = history_check(day, bundle["history"])
    day_row["history_check"] = summary
    if gap:
        day_row.update(status="UNAVAILABLE", reasons=gap, races=0)
        _write_atomic(root / "day.json", day_row)
        return day_row
    with adapter(day, bundle, root):
        bac = D.read_bac(root / bundle["files"]["BAC"]["file"], day)
        kyi = D.read_kyi_day(root / bundle["files"]["KYI"]["file"], day)
        feats = L.main_features(day, cut_history=dt.date(day.year, 1, 1), b=staged(P["year"]))
    J.require(len(feats) == len(kyi) and not feats.duplicated(["race_id", "horse_id"]).any(), "DAY_ROWS_CHANGED")
    x = matrix(feats, P)
    f = RP.predict_f(x, P)
    why = race_reasons(feats, x, f, bac)
    for rid, w in bundle["files"]["KYI"].get("incomplete_races", {}).items():
        why.setdefault(rid, []).append(w)
    ok_races = [r for r, w in why.items() if not w]
    d = feats[feats.race_id.isin(ok_races)][["race_id", "horse_id", "horse_number", "k_kijun_odds"]].rename(columns={"k_kijun_odds": "O"})
    d["f"] = f.mean(axis=1).loc[list(zip(d.race_id, d.horse_id))].to_numpy()
    d["horse_number"] = d.horse_number.astype(int)
    e = score(d[["race_id", "horse_number", "O", "f"]], P)
    J.require(set(e.race_id) == set(ok_races), "DECIDE_RACES_CHANGED")
    top1 = P["rule"]["per_race"] == "top1"
    J.require(np.isfinite(e[["p", "r"]].to_numpy()).all(), "P_R_NONFINITE")
    post = bac.set_index("race_id").post_min
    bsha = hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).hexdigest()
    rows = []
    for rid in sorted(set(kyi.race_id) | set(bac.race_id)):
        did = hashlib.sha256(f"{VERSION}|{TP}|{day}|{rid}|{bsha}|{P['manifest_sha256']}".encode()).hexdigest()[:16]
        row = {"race_id": rid, "date": day.isoformat(), "version": VERSION, "time_point": TP, "decision_id": did,
               "decided_at": now.isoformat(timespec="seconds"), "bundle_sha256": bsha, "predict_year": P["year"],
               "rule": P["rule"], "manifest_sha256": P["manifest_sha256"]}
        w = why.get(rid) or ([] if rid in ok_races else ["KYI_MISSING_RACE"])
        if w:
            row.update(status="UNAVAILABLE", reasons=sorted(set(w)))
        else:
            g = e[e.race_id == rid].sort_values("horse_number")
            ev = ev_used(g.p, g.O, g.r, P["rule"]).to_numpy()  # 選ぶのに使った値(r6.bet_mask と同じ式)
            picks = g[g.buy].horse_number.astype(int).tolist()
            J.require(not top1 or len(picks) <= 1, "TOP1_NOT_UNIQUE")
            post_at = dt.datetime.combine(day, dt.time(0), JST) + dt.timedelta(minutes=float(post[rid]))
            row.update(status="OK", post_at=post_at.isoformat(timespec="minutes"), horses=g.horse_number.astype(int).tolist(),
                       O=g.O.astype(float).tolist(), p=g.p.astype(float).tolist(), r=g.r.astype(float).tolist(),
                       ev=[float(v) for v in ev], picks=picks, pick=(picks[0] if picks else None) if top1 else None)
        rows.append(row)
    _write_atomic(root / "pending.json", day_row)
    _write_lines_atomic(root / "decisions.jsonl", rows)  # 判断の行(一括・fsync)
    return _finish(root, day_row, rows, clock)


def decisions(root: Path) -> list[dict]:
    """判断の行に公開の印をつけて返す(印の無い判断は公開していない)。"""
    pub = {r["decision_id"]: r for r in _rows(root / "published.jsonl")}
    return [{**r, "published_at": pub.get(r["decision_id"], {}).get("published_at"),
             "published_before_post": bool(pub.get(r["decision_id"], {}).get("published_before_post"))}
            for r in _rows(root / "decisions.jsonl")]


# ---------- 精算と記録 ----------
def _horse_no(n) -> bool:
    return type(n) is int and n >= 1


def row_picks(r: dict) -> list[int]:
    """判断の行で選んだ馬番の並び。picks の無い行(パッチ前の 2026 年の行)は pick の 1 頭。
    馬番は 1 以上の整数で重複なし。違えば ValueError(精算と記録を止める・二重に数えない)。"""
    ns = list(r["picks"]) if "picks" in r else ([] if r.get("pick") is None else [r["pick"]])
    J.require(all(_horse_no(n) for n in ns) and len(set(ns)) == len(ns) and ns == sorted(ns), f"PICKS_INVALID:{r.get('decision_id')}")
    return ns


def settled_map(rows: list[dict]) -> dict[tuple[str, int], dict]:
    """精算の行(判断 ID × 馬番)。同じキーが 2 行・型の違う値があれば ValueError(後勝ちで黙って選ばない)。"""
    out = {}
    for s in rows:
        k = (s.get("decision_id"), s.get("horse"))
        J.require(isinstance(k[0], str) and _horse_no(k[1]) and k not in out, f"SETTLE_DUPLICATE_OR_INVALID:{k}")
        ret = s.get("return")
        J.require(type(s.get("refund")) is bool and isinstance(ret, (int, float)) and not isinstance(ret, bool)
                  and np.isfinite(ret) and ret >= 0 and (ret == 0 or not s["refund"]), f"SETTLE_VALUE_INVALID:{k}")
        out[k] = s
    return out


def settle(day: dt.date, out: Path = OUT) -> list[dict]:
    """精算の単位は「判断 ID × 馬番」(複数頭の規則では馬ごとに払戻・返還・未精算が分かれる)。"""
    root = out / day.isoformat()
    old = _rows(root / "settle.jsonl")
    done = set(settled_map(old))
    todo = [(r, n) for r in decisions(root) if r.get("status") == "OK" and r["published_at"]
            for n in row_picks(r) if (r["decision_id"], n) not in done]
    if not todo:
        return []
    horses, pay = ST.results(day)
    new = []
    for r, n in todo:
        if r["race_id"] not in set(pay.race_id):
            continue  # 払戻がまだ DB に無い
        hr = horses[horses.race_id == r["race_id"]]
        if hr.horse_number.duplicated().any():
            continue
        hs = hr.set_index("horse_number").entry_status
        if n not in hs.index or hs[n] not in ("started", "cancelled", "excluded"):
            continue  # 選んだ馬の行が無い・状態が不明なら未精算のまま
        refund = hs[n] in ("cancelled", "excluded")
        pr = pay[pay.race_id == r["race_id"]].set_index("horse_number").payout_yen
        new.append({"race_id": r["race_id"], "date": day.isoformat(), "decision_id": r["decision_id"], "horse": n,
                    "refund": bool(refund), "return": 0.0 if refund else float(pr.get(n, 0.0)) * STAKE / 100,
                    "counted": bool(r["published_before_post"]), "at": now_jst().isoformat(timespec="seconds")})
    if new:
        _write_lines_atomic(root / "settle.jsonl", old + new)
    return new


def record(out: Path = OUT, since: dt.date = RECORD_FROM) -> dict:
    """仮想記録の累積(監視用)。採否・継続・停止には使わない。前日の締切で公開した判断だけ数える。"""
    stake = ret = 0.0
    n = hits = pending = refunds = 0
    for d in sorted(p for p in out.iterdir() if p.is_dir() and p.name[:2] == "20") if out.is_dir() else []:
        if dt.date.fromisoformat(d.name) < since:
            continue
        settled = settled_map(_rows(d / "settle.jsonl"))
        for r in decisions(d):
            if r.get("status") != "OK" or not r["published_before_post"]:
                continue
            for h in row_picks(r):
                s = settled.get((r["decision_id"], h))
                if s is None:
                    pending += 1
                elif s["refund"]:
                    refunds += 1
                else:
                    n += 1
                    stake += STAKE
                    ret += s["return"]
                    hits += int(s["return"] > 0)
    return {"since": since.isoformat(), "bets": n, "hits": hits, "stake": stake, "return": ret, "pnl": ret - stake,
            "pending": pending, "refunds": refunds, "roi": (ret / stake) if stake else None}


def sed_audit(day: dt.date, now: dt.datetime, out: Path = OUT) -> dict | None:
    """自前で取った 7 日前の SED で判断した日: 翌朝に確定版の証跡が届いたら、中身の差を一度だけ記録する(監視用)。
    判断は計算し直さない。差の率は採否にも、研究との同等性の証明にも使わない。"""
    root = out / day.isoformat()
    if (root / "sed_audit.json").exists() or not (root / "day.json").exists():
        return None
    meta = json.loads((root / "day.json").read_text())
    mine = [x for x in meta.get("bundle", {}).get("history", {}).get("sed", []) if x.get("via") == "fetch"]
    if not mine:
        return None
    f = mine[0]
    d = dt.date.fromisoformat(f["date"])
    try:
        r = formal_receipt(d, now)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
        r = {"error": str(e)[:200]}
    if r is None:
        return None
    row = {"date": day.isoformat(), "sed_date": d.isoformat(), "fetched": f, "formal": r, "at": now.isoformat(timespec="seconds")}
    if "error" not in r:
        a = D.read_sed_facts([(d, ROOT / f["path"])]).set_index(J.KEYS)
        b = D.read_sed_facts([(d, ROOT / r["path"])]).set_index(J.KEYS)
        both = a.index.intersection(b.index)
        cols = sorted(set(a.columns) & set(b.columns))
        diff = {}
        for c in cols:
            x, y = a.loc[both, c], b.loc[both, c]
            n = int((~((x == y) | (x.isna() & y.isna()))).sum())
            if n:
                diff[c] = n
        row.update(same_bytes=f["sha256"] == r["sha256"], rows_only_fetched=int(len(a.index.difference(b.index))),
                   rows_only_formal=int(len(b.index.difference(a.index))), columns_differ=diff)
    _write_atomic(root / "sed_audit.json", row)
    return row


# ---------- 状態 ----------
def state(out: Path, reasons: list[str], rec: dict | None, now: dt.datetime, lock_sha: str | None = None) -> dict:
    """表示の可否は整合だけで決める。仮想記録は監視用で、可否に使わない。
    lock_sha256 は照合した lock の世代。API は今の lock と一致するときだけ表示する(古い世代の正常を持ち越さない)。"""
    if rec is None:
        reasons = reasons + ["RECORD_UNAVAILABLE"]
        rec = {"since": RECORD_FROM.isoformat(), "bets": 0, "hits": 0, "stake": 0.0, "return": 0.0, "pnl": 0.0,
               "pending": 0, "refunds": 0, "roi": None}
    if lock_sha is None and not reasons:
        reasons = ["LOCK_MISSING"]
    st = {"version": VERSION, "time_point": TP, "heartbeat": now.isoformat(timespec="seconds"), "integrity": reasons,
          "display": not reasons, "record": rec, "lock_sha256": lock_sha}
    _write_atomic(out / "state.json", st)
    return st


def _fail_closed(out: Path, now: dt.datetime, why: str) -> None:
    try:
        state(out, [why], None, now)
    except Exception:  # noqa: BLE001
        (out / "state.json").unlink(missing_ok=True)


def cycle(now: dt.datetime | None = None, out: Path = OUT) -> dict:
    now = now or now_jst()
    try:
        with _Lock(out):
            return _cycle(now, out)
    except BlockingIOError:
        return {"action": "skip_locked"}
    except Exception as e:  # noqa: BLE001
        _fail_closed(out, now, f"ERROR:{type(e).__name__}")
        _append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "error": traceback.format_exc()[-2000:]})
        return {"error": type(e).__name__}


def _day_step(day: dt.date, now: dt.datetime, out: Path, did: dict) -> None:
    """開催日 day の前日判断の段取り(集める → 締切の 30 分で判断 → 逃したら記録)。"""
    root = out / day.isoformat()
    if (root / "day.json").exists() or model_year(day):
        return
    if lock_years(read_lock()[0]).get(day.year, {}).get("rule", "x") is None:
        return  # 買わない年: 取得も判断もしない(API が登録から「買わない年」と出す)
    if (root / "decisions.jsonl").exists():
        did[f"recovered:{day}"] = recover(day, now, out)["status"]
        return
    cut = cutoff_of(day)
    if config().get("fetch") is True and now < cut and race_day_expected(day, out):
        due = fetch_due(day, now, out, sed_needed(day, now))
        if due:
            fetch(day, due, now, out)
            did[f"fetched:{day}"] = due
    if now < cut or not any(candidates(day, out).values()):
        return  # 締切の前・何も無い日(開催日でない)
    if now < cut + DECIDE_WINDOW:
        did[f"decided:{day}"] = decide_day(day, now, out)["status"]
    else:  # 締切から 30 分の間に 1 回も動けなかった: 遅れて判断しない
        _write_atomic(root / "day.json", {"date": day.isoformat(), "version": VERSION, "time_point": TP,
                                          "cutoff": cut.isoformat(timespec="minutes"), "status": "UNAVAILABLE",
                                          "reasons": ["MISSED_DECIDE_WINDOW"], "noted_at": now.isoformat(timespec="seconds")})
        did[f"missed:{day}"] = True


def _cycle(now: dt.datetime, out: Path) -> dict:
    did = {}
    reasons, lsha = integrity_of()
    st = state(out, reasons, record(out), now, lsha)
    try:
        if st["display"]:
            for day in (now.date(), now.date() + dt.timedelta(days=1)):
                if now >= dt.datetime.combine(day - dt.timedelta(days=1), EVE_START, JST):
                    _day_step(day, now, out, did)
        for k in range(8):
            d = now.date() - dt.timedelta(days=k)
            if sed_audit(d, now, out) is not None:
                did[f"sed_audit:{d}"] = True
        if 21 <= now.hour < 22:
            for k in range(14):
                d = now.date() - dt.timedelta(days=k)
                if (out / d.isoformat() / "decisions.jsonl").exists():
                    did["settled"] = did.get("settled", 0) + len(settle(d, out))
    except Exception as e:  # noqa: BLE001
        reasons = reasons + [f"ERROR:{type(e).__name__}:{str(e)[:200]}"]
        _append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "error": traceback.format_exc()[-2000:]})
    if read_lock()[1] != lsha:  # 回の途中で lock が差し替えられた(登録の最中など): この回の正常は書かない
        reasons = reasons + ["LOCK_CHANGED_DURING_CYCLE"]
    st = state(out, reasons, record(out), now, lsha)
    if did or reasons:
        _append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "did": did, "integrity": reasons, "display": st["display"]})
    return {"did": did, "display": st["display"], "integrity": reasons}


def make_golden() -> None:
    """golden の 26 行の 103 列(研究の表から・符号済み)を保存する。manifest の golden と同じ行。"""
    R = RP.research()
    man = json.loads((RP.MODELS / "manifest.json").read_text())
    g = pd.DataFrame(man["golden"])[["race_id", "horse_number"]]
    h = R["h"].assign(horse_number=R["h"].horse_number.astype(int))
    x = g.merge(h[["race_id", "horse_id", "horse_number"] + man["f"]["feats"]], on=["race_id", "horse_number"], how="left",
                validate="one_to_one")
    J.require(x.horse_id.notna().all(), "GOLDEN_ROWS_MISSING")
    x = x.astype({c: float for c in man["f"]["feats"] if c != "sex"})
    x["sex"] = x.sex.astype("int8")
    x.to_parquet(GOLDEN_X, index=False)
    print(json.dumps({"golden_x": str(GOLDEN_X.relative_to(ROOT)), "rows": len(x), "sha256": sha(GOLDEN_X),
                      "sex_codes_research": R["sexmap"]}, ensure_ascii=False))
    J.require(R["sexmap"] == SEX_CODES, f"SEX_CODES_DIFFER:{R['sexmap']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    t = dt.datetime.fromisoformat(a[a.index("--now") + 1]).astimezone(JST) if "--now" in a else None
    if a[0] == "cycle":
        print(json.dumps(cycle(t), ensure_ascii=False, default=str))
    elif a[0] == "golden":
        make_golden()
    elif a[0] == "golden-day":
        print(json.dumps(make_golden_day(int(a[1])), ensure_ascii=False))
    elif a[0] == "lock":
        J.require(len(a) >= 2 and a[1][:1].isdigit(), "LOCK_YEARS_REQUIRED")  # 例: lock 2026,2027
        with _Lock(OUT):
            print(json.dumps(write_lock([int(y) for y in a[1].split(",")], drop="--drop" in a), ensure_ascii=False, indent=1))
    elif a[0] == "lock-to":  # 候補の lock を別の置き場に書く(本番の lock には書かない・合同の登録の事前の検査)
        dst = Path(a[1]).resolve()
        J.require(dst != LOCK.resolve() and dst.parent.is_dir(), "LOCK_TO_PATH")
        doc = write_lock([int(y) for y in a[2].split(",")], lock_path=dst, drop="--drop" in a)
        print(json.dumps({"lock": str(dst), "sha256": sha(dst), "years": sorted(doc["years"])}))
    elif a[0] == "history-check":  # 年の登録の条件(設計 §4): history-check <判断日> <作業の置き場>(自前の SED の写しだけそこへ書く)
        day, broot = dt.date.fromisoformat(a[1]), Path(a[2]).resolve()
        J.require(broot.is_relative_to(ROOT) and broot != OUT.resolve() and not broot.is_relative_to(OUT.resolve()), "HISTORY_CHECK_ROOT")
        broot.mkdir(parents=True, exist_ok=True)
        now = dt.datetime.now(JST)
        hist = history_inputs(day, OUT, now, broot)
        reasons, summary = history_check(day, hist)
        print(json.dumps({"ok": not reasons, "day": day.isoformat(), "sed_day": sed_day(day).isoformat(), "reasons": reasons,
                          "sed_days": [x["date"] for x in hist["sed"]], "db_sha256": summary.get("db_sha256")}, ensure_ascii=False))
        sys.exit(0 if not reasons else 1)
    elif a[0] == "check":  # 整合と golden(読むだけ): check [lock の場所] [--golden 2026,2027]
        lp = Path(a[1]) if len(a) > 1 and not a[1].startswith("--") else LOCK
        bad, lsha = integrity_of(lp)
        doc = read_lock(lp)[0]
        ys = lock_years(doc)
        gold = {}
        if not bad and "--golden" in a:
            for y in [int(v) for v in a[a.index("--golden") + 1].split(",")]:
                try:
                    J.require(y in ys, f"NOT_IN_LOCK:{y}")
                    golden(parts(y, ys[y]), doc)
                    gold[str(y)] = "ok"
                except (ValueError, KeyError, OSError) as e:
                    gold[str(y)] = str(e).split("\n")[0][:200]
        ok = not bad and all(v == "ok" for v in gold.values())
        print(json.dumps({"ok": ok, "integrity": bad, "lock_sha256": lsha, "years": sorted(ys), "golden": gold}, ensure_ascii=False))
        sys.exit(0 if ok else 1)
    else:
        with _Lock(OUT):
            if a[0] == "decide":
                r = decide_day(dt.date.fromisoformat(a[1]), t or now_jst())
                print(json.dumps({k: v for k, v in r.items() if k != "bundle"}, ensure_ascii=False, default=str))
            elif a[0] == "settle":
                print(len(settle(dt.date.fromisoformat(a[1]))))
