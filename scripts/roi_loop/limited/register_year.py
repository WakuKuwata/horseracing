"""limited-v1 の予測年を本番に登録する(years.ACTIVE に足す)。年末の手順書の最後の段(2026-12-14 追加)。

  training/.venv/bin/python scripts/roi_loop/limited/register_year.py check 2027      # 登録の条件を確かめるだけ
  training/.venv/bin/python scripts/roi_loop/limited/register_year.py apply 2027      # 条件 → run.lock の下で登録・lock・台帳

条件(すべて満たさなければ登録しない):
- 束の成果物(manifest・5 モデル・golden・表・血統表)がそろい、manifest の予測年とモデルの sha が一致する。
- 流れの 18 列を使う年(flow.FROM 以降)は、manifest の封入と 1 走 1 行の表の sha が一致し、18 列が入力の列に全部ある。
- 調教分析の 16 列と文章の点数を使う年(more.FROM 以降)も同じ(manifest の more)。
- 出走条件と実績の 45 列を使う年(entry.FROM 以降)も同じ(manifest の entry)。文章の式は、45 列を足した補正の上で決めたもの。
- golden の入力から raw score がビット一致で再現する。
- 学習表の作り方の記録: 合成保存庫の manifest に欠けが無い・表の終わりが前年末まで届いている・前年の表との照合(parity_prev)が不一致 0。
- 再生の照合(replay-<年>.json): 1 日以上・すべての日で列の不一致 0・raw の差 0。
登録: run.lock を握ったまま years.py の ACTIVE を書き換え → テスト → freeze.py lock → 旧新 lock の差分が「years.py と
新しい年の成果物」だけ → 整合の合格 → 台帳(limited_v1_register_year)。どこかで失敗したら years.py と lock.json を戻す。
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import years as Y  # noqa: E402

ROOT = Y.ROOT
PY = str(ROOT / "training/.venv/bin/python")
OUT = ROOT / "artifacts/roi_loop/limited"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(year: int, union: Path, root: Path = ROOT, replay: Path | None = None) -> list[str]:
    """root・replay は空回し用(既定は本番の場所)。"""
    import flow as FL
    import entry as EN
    import reading as RD
    import more as MR
    import live as L
    import numpy as np
    import pandas as pd
    b = Y.staged(year, root)
    bad = [f"MISSING:{p.relative_to(root)}" for p in b.runtime_files() if not p.exists()]
    if bad:
        return bad
    man = L.manifest(b)
    if man.get("predict_year") != year:
        bad.append(f"MANIFEST_YEAR:{man.get('predict_year')}")
    for name, want in man["models"].items():
        if sha(b.models / name) != want:
            bad.append(f"MODEL_SHA:{name}")
    if sha(b.out / "golden_raw_scores.parquet") != man["golden_sha256"] or sha(b.out / "golden_x.parquet") != man["golden_x_sha256"]:
        bad.append("GOLDEN_SHA")
    if not bad:
        gx = pd.read_parquet(b.out / "golden_x.parquet").set_index(["race_id", "horse_id"])
        gold = pd.read_parquet(b.out / "golden_raw_scores.parquet")
        r = L.raw_scores(gx, man, b)
        if not np.array_equal(r.to_numpy(), gold[[f"raw_{s}" for s in range(1, 6)]].to_numpy()):
            bad.append("GOLDEN_MISMATCH")
    if FL.on(b) != ("flow" in man) or (FL.on(b) and not (FL.path(b).exists() and man["flow"] == FL.seal(b)
                                                          and set(FL.COLS) <= set(man["features"]["columns"]))):
        bad.append("FLOW_SEAL")
    if MR.on(b) != ("more" in man) or (MR.on(b) and not (MR.cyb_path(b).exists() and man["more"] == MR.seal(b)
                                                          and set(MR.CYB) <= set(man["features"]["columns"]))):
        bad.append("MORE_SEAL")
    if EN.on(b) != ("entry" in man) or (EN.on(b) and not (all(p.exists() for p in EN.paths(b).values()) and man["entry"] == EN.seal(b)
                                                          and man["features"]["columns"][-len(EN.COLS):] == EN.COLS and man["more"]["text"]["tree"] == "r18")):
        bad.append("ENTRY_SEAL")
    if RD.on(b) != ("reading" in man) or (RD.on(b) and not (all(p.exists() for p in RD.paths(b).values()) and man["reading"] == RD.seal(b)
                                                            and man["reading"]["fit_years"].endswith(f"〜{year - 1}"))):
        bad.append("READING_SEAL")
    um = union / "manifest.json"
    if not um.exists():
        bad.append(f"UNION_MANIFEST_MISSING:{union}")
    else:
        u = json.loads(um.read_text())
        if u["missing"]:
            bad.append(f"UNION_MISSING:{u['missing']}")
        if u["end"] < str(b.table_end):
            bad.append(f"UNION_END:{u['end']}")
    h = pd.read_parquet(b.table / "horses.parquet", columns=["race_date"])
    last = pd.to_datetime(h.race_date).max().date()
    if last < b.table_end - dt.timedelta(days=7):
        bad.append(f"TABLE_ENDS_EARLY:{last}")  # 年内最後の開催日まで入っていること(年末の空き日は数日)
    pp = b.table / "parity_prev.json"
    if not pp.exists():
        bad.append("PARITY_PREV_MISSING")
    else:
        p = json.loads(pp.read_text())
        bad += [f"PARITY_PREV:{k}" for k, v in p.items() if isinstance(v, dict) and (v["mismatch"] or v["only_new"])]
    rp = replay or OUT / f"replay-{year}.json"
    if not rp.exists():
        bad.append("REPLAY_MISSING")
    else:
        rr = json.loads(rp.read_text())
        if not rr:
            bad.append("REPLAY_EMPTY")
        bad += [f"REPLAY:{d}" for d, v in rr.items()
                if v.get("col_mismatch") or v.get("raw_max_abs_diff") != 0.0 or v.get("horses_live") != v.get("horses_table")]
    return bad


def apply(year: int, union: Path) -> None:
    bad = check(year, union)
    if bad:
        raise SystemExit(f"NOT_REGISTERED:{bad}")
    yp, lp = HERE / "years.py", HERE / "lock.json"
    f = (OUT / "run.lock").open("w")
    fcntl.flock(f, fcntl.LOCK_EX)  # 実行中のサイクルが終わるまで待つ
    y0, l0 = yp.read_bytes(), lp.read_bytes()
    old = json.loads(l0)

    def restore(why: str) -> None:
        yp.write_bytes(y0)
        lp.write_bytes(l0)
        raise SystemExit(f"RESTORED:{why}")
    try:
        src = y0.decode()
        m = re.search(r"^ACTIVE = \(([0-9, ]*)\)", src, flags=re.M)
        years = sorted({int(x) for x in m.group(1).replace(" ", "").split(",") if x} | {year})
        yp.write_text(src[:m.start()] + f"ACTIVE = ({', '.join(map(str, years))},)" + src[m.end():])
        t = subprocess.run([PY, "-m", "pytest", str(HERE / "test_limited.py"), "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                           capture_output=True, text=True)
        if t.returncode:
            restore("tests:" + t.stdout[-500:])
        r = subprocess.run([PY, str(HERE / "freeze.py"), "lock"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            restore("lock:" + r.stderr[-500:])
        new = json.loads(lp.read_text())
        changed = sorted(k for k in set(old["files"]) | set(new["files"]) if old["files"].get(k) != new["files"].get(k))
        want = sorted({"scripts/roi_loop/limited/years.py",
                       *[str(p.relative_to(ROOT)) for p in Y.staged(year).runtime_files()]})
        if changed != want:
            restore(f"lock_diff:{changed}")
        ck = subprocess.run([PY, "-c", "import sys; sys.path.insert(0,'scripts/roi_loop/limited'); import run; print(run.integrity())"],
                            cwd=ROOT, capture_output=True, text=True)
        if ck.stdout.strip() != "[]":
            restore("integrity:" + ck.stdout[-300:])
        line = {"at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds"),
                "kind": "limited_v1_register_year", "year": year, "active_years": years,
                "lock_sha256": sha(lp), "previous_lock_sha256": hashlib.sha256(l0).hexdigest(),
                "manifest_sha256": sha(Y.staged(year).manifest), "union_manifest_sha256": sha(union / "manifest.json"),
                "stop_rule": "integrity_only"}
        lg = subprocess.run([PY, "scripts/roi_loop/forward/ledger.py", "append", "ledger.jsonl", json.dumps(line, ensure_ascii=False),
                             "--push"], cwd=ROOT, capture_output=True, text=True)
        if lg.returncode:
            restore("ledger:" + lg.stderr[-300:])
        print(json.dumps({"registered": year, "active": years, "lock": line["lock_sha256"][:12]}))
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        restore(f"{type(e).__name__}:{e}")
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


if __name__ == "__main__":
    cmd, year = sys.argv[1], int(sys.argv[2])
    union = ROOT / f"artifacts/roi_loop/limited/raw-{year - 1}"
    if cmd == "check":
        bad = check(year, union)
        print(json.dumps({"year": year, "ok": not bad, "problems": bad}, ensure_ascii=False))
    elif cmd == "apply":
        apply(year, union)
