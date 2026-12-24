"""specs/246: 第 19 回で合格した直前の補正(233・234・239・240)を、2026 年の束から使う。

  training/.venv/bin/python scripts/roi_loop/limited/apply_early.py check    # 当てられるかを見るだけ
  training/.venv/bin/python scripts/roi_loop/limited/apply_early.py apply    # 承認された日(2026-12-25)の 11:00〜18:00 に 1 回
  training/.venv/bin/python scripts/roi_loop/limited/apply_early.py undo     # 当てる前のバイトに全部戻す(2027 年を登録する前まで・いつでも)

原本を全部控える → 年初の不具合の直し → 233 → 234 → 239 → 240(それぞれの道具をそのまま使う)→ 使い始める年を 2026 に変える
→ 2026 年の束(木 5 本・文章と過去走の式・封入)を置き換える → 封入と 12-20 の再計算を確かめる → 台帳。
途中のどこで失敗しても、控えた原本に全部戻す。学習表と years.py は変えない(前日の買い目 timed-v1 が同じファイルを固定している)。
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys

import apply_entry as M1
import apply_flow as A
import apply_more as M0
import apply_reading as M

ROOT, L, HERE = A.ROOT, A.L, A.HERE
SPEC = ROOT / "specs/246-correction-from-2026"
PATCHES = {"first_day": (ROOT / "specs/242-eve-correction/first-day.patch", "3ebad20c5ac3e38286f32cba4bcd815cc6e0ff0185038f4f852ae624fd6d8596"),
           "from_2026": (SPEC / "code.patch", "219d2da6b6d5fbb45d7d9abe1a1defc237fdf5c5fbf96b4011989ae1142b408f")}
STAGED = ROOT / "artifacts/roi_loop/limited-early/bundle"  # freeze.py manifest 2026 --root で封をした束
MANIFEST = "docs/roi-loop-20261211/limited-v1.json"
MANIFEST_SHA = "44255bc3660924f36ade98aea80c364171c6be17c2e576529c200b84283cb1b0"
BUNDLE = "artifacts/roi_loop/limited/"
SAME = ("base_1999.parquet", "horses.parquet", "ukc_pedigree_1999.parquet", "sed.parquet", "B_1999.parquet", "S_1999.parquet")  # 本番の学習表と同じはずのもの
KEEP = A.OUT / "apply-early246"  # 当てる前の原本
EXPECTED = ROOT / "artifacts/roi_loop/limited-reading/day-flow/2026-12-20"  # 12-23 に別の場所で通した 12-20 の結果
APPROVED = (dt.date(2026, 12, 24), dt.date(2026, 12, 25))  # 利用者が 2026-12-24 に承認(「準備して入れてよい」・同日「今から入れる」)
PARTS = (A, M0, M1, M)


def staged_files() -> list[str]:
    return sorted(str(p.relative_to(STAGED)) for p in STAGED.rglob("*") if p.is_file())


def originals() -> list[str]:
    """控えるもの: コード・lock 3 本・manifest・今の木と golden。"""
    v1 = [str(p.relative_to(ROOT)) for p in (ROOT / BUNDLE / "v1").rglob("*") if p.is_file()]
    return sorted({MANIFEST, *M.LOCKS, *(L + p.name for p in HERE.glob("*.py")), *v1})


def timed_integrity() -> str:
    """前日の買い目(timed-v1)の固定が崩れていないこと。"""
    r = A.sh(A.PY, "-c", "import sys; sys.path.insert(0,'scripts/roi_loop/timed_v1'); import run; print(run.integrity())")
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]


def problems(now: dt.datetime) -> list[str]:
    bad = [f"PATCH_CHANGED:{k}" for k, (p, want) in PATCHES.items() if A.sha(p) != want]
    bad += [f"PATCH_CHANGED:{m.__name__}" for m in PARTS if A.sha(m.PATCH) != m.PATCH_SHA]
    if (r := A.sh("git", "apply", "--check", str(A.PATCH))).returncode:
        bad.append("ALREADY_APPLIED_OR_CHANGED:" + r.stderr[:200])
    if (i := A.integrity()) != "[]" or not (M.self_ok("t30") and M.self_ok("t60")):
        bad.append("INTEGRITY:" + i)
    if (i := timed_integrity()) != "[]":
        bad.append("TIMED_INTEGRITY:" + i)
    if "ACTIVE = (2026,)" not in (HERE / "years.py").read_text():
        bad.append("YEARS_ALREADY_REGISTERED")
    if not (STAGED / MANIFEST).is_file() or A.sha(STAGED / MANIFEST) != MANIFEST_SHA:
        bad.append("STAGED_MANIFEST")
    bad += [f"TABLE_DIFFERS:{f}" for f in SAME if A.sha(STAGED / BUNDLE / "table" / f) != A.sha(ROOT / BUNDLE / "table" / f)]
    if not EXPECTED.is_dir():
        bad.append("EXPECTED_MISSING")
    if not APPROVED[0] <= now.date() <= APPROVED[1]:
        bad.append("OUTSIDE_APPROVED_DATES")
    if not dt.time(11) <= now.time() <= dt.time(18):
        bad.append("OUTSIDE_WINDOW")
    if A.race_day(now.date()):
        bad.append("RACE_DAY")
    return bad


def run(*cmd: str) -> None:
    if (r := A.sh(*cmd)).returncode:
        raise RuntimeError(f"{cmd[:4]}:{(r.stdout + r.stderr)[-800:]}")


def restore() -> None:
    kept = json.loads((KEEP / "files.json").read_text())
    with M.held():
        for f, want in kept.items():
            src = KEEP / "files" / f
            if A.sha(src) != want:
                raise SystemExit(f"KEPT_FILE_CHANGED:{f}")
        for f in kept:
            (ROOT / f).write_bytes((KEEP / "files" / f).read_bytes())
        M.checked()
        if (i := timed_integrity()) != "[]":
            raise SystemExit("TIMED_INTEGRITY:" + i)


VERIFY = """
import sys, json, datetime as dt, pathlib, tempfile
sys.path.insert(0, 'scripts/roi_loop/limited')
import numpy as np, pandas as pd
import run as RN, live as LV, years as Y, flow as FL, more as MR, entry as EN, reading as RD
b = Y.for_year(2026); man = LV.manifest(b)
bad = [k for k, m in (('flow', FL), ('more', MR), ('entry', EN), ('reading', RD)) if not m.on(b) or man[k] != m.seal(b)]
g = pd.read_parquet(b.out / 'golden_raw_scores.parquet')
s = LV.raw_scores(pd.read_parquet(b.out / 'golden_x.parquet').set_index(['race_id', 'horse_id']), man, b)
if not np.array_equal(s.to_numpy(), g[[f'raw_{i}' for i in range(1, 6)]].to_numpy()): bad.append('golden')
day, want = dt.date(2026, 12, 20), pathlib.Path(sys.argv[1])
with tempfile.TemporaryDirectory() as t:
    out = pathlib.Path(t); RN.morning(day, out)
    RN.decide(day, dt.datetime.combine(day, dt.time(23), RN.JST), out)
    d = lambda p: {r['race_id']: r for r in RN.decisions(p / 'decisions.jsonl')}
    x, w = d(out / str(day)), d(want)
    keys = ('status', 'horses', 'odds', 'p', 'ev', 'candidates')
    ok = sum(all(x[r].get(k) == w[r].get(k) for k in keys) for r in w if r in x)
if len(x) != len(w) or ok != len(w): bad.append(f'day:{ok}/{len(w)}')
print(json.dumps({'bad': bad, 'races': len(x), 'same': ok, 'candidates': sum(len(r.get('candidates') or []) for r in x.values())}))
"""


def verify() -> dict:
    r = A.sh(A.PY, "-c", VERIFY, str(EXPECTED))
    if r.returncode:
        raise RuntimeError("verify:" + r.stderr[-800:])
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if got["bad"]:
        raise RuntimeError(f"verify:{got}")
    return got


def switch() -> None:
    """使い始める年を 2026 に変え、束を置き換え、lock を作り直す。"""
    with M.held():
        run("git", "apply", str(PATCHES["from_2026"][0]))
        for f in staged_files():
            name = f.rsplit("/", 1)[1]
            if f.startswith(BUNDLE + "table/") and (name in SAME or name == "parity.json"):
                continue
            (ROOT / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(STAGED / f, ROOT / f)
        code = json.loads((ROOT / MANIFEST).read_text())["code"]["files"]
        if diff := [f for f, want in code.items() if A.sha(ROOT / f) != want]:
            raise RuntimeError(f"code_differs_from_manifest:{diff}")
        run(A.PY, "-m", "pytest", *M.TESTS, "-q", "-p", "no:cacheprovider")
        for n in ("freeze", "t30", "t60"):
            run(A.PY, L + f"{n}.py", "lock")
        M.checked()
        if (i := timed_integrity()) != "[]":
            raise RuntimeError("timed_integrity:" + i)


def main(cmd: str) -> None:
    now = dt.datetime.now(A.JST)
    if cmd == "check":
        print(json.dumps({"problems": problems(now)}, ensure_ascii=False))
        return
    push = A.ledger
    if cmd == "undo":
        if not (KEEP / "files.json").exists() or "ACTIVE = (2026,)" not in (HERE / "years.py").read_text():
            raise SystemExit("NOTHING_TO_UNDO_OR_YEAR_REGISTERED")
        restore()
        push("limited_v1_early246_undo")
        print("undone")
        return
    if cmd != "apply":
        raise SystemExit("check|apply|undo")
    if bad := problems(now):
        raise SystemExit(f"NOT_APPLIED:{bad}")
    with M.held():
        shutil.rmtree(KEEP, ignore_errors=True)
        kept = {}
        for f in originals():
            (KEEP / "files" / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / f, KEEP / "files" / f)
            kept[f] = A.sha(ROOT / f)
        (KEEP / "files.json").write_text(json.dumps(kept, indent=1))
    try:
        A.ledger = lambda kind, **_: print("ok", kind, flush=True)  # 途中の段は台帳に書かず、最後に 1 行だけ
        A.DATES, M0.APPROVED, M1.APPROVED, M.APPROVED = (APPROVED,) * 4
        for m in PARTS:
            m.KEEP = KEEP / m.__name__  # 段ごとの控えは 246 の中(段ごとの道具で戻さない)
        with M.held():
            run("git", "apply", str(PATCHES["first_day"][0]))  # flow.py・entry.py はまだどの lock にも入っていない
        for m in PARTS:
            m.main("apply")
        switch()
        got = verify()
        push("limited_v1_early246_apply", manifest_sha256=MANIFEST_SHA, patches=",".join(A.sha(p)[:12] for p in [PATCHES["first_day"][0], *(m.PATCH for m in PARTS), PATCHES["from_2026"][0]]))
    except BaseException as e:
        restore()
        raise SystemExit(f"RESTORED:{e}") from e
    print(json.dumps({"applied": True, "lock": A.sha(HERE / "lock.json")[:12], **got}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
