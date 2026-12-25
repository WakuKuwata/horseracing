"""第 25 回の形を本番で使うための一式を作る(specs/251)。学び方・列・式は r25_score.fit と同じで、重みを保存することだけが違う。

  live/.venv/bin/python scripts/roi_loop/info_screen/r25_make.py fill                 # 2027 年用: 2026 年のレースの過去走を、本番の表と本番の関数で作り直す(文章の欠けを埋める)
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_make.py fit YEAR SEED        # YEAR = 2026 | 2027(その年より前だけで学ぶ)
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_make.py same                 # 2026 年のネットが、採点で使った点数と同じか
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_make.py bundle YEAR          # 重み・列の読み方・市場と補正とネットの強さを 1 つの置き場に
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_make.py served               # 本番の計算の関数(1 レースずつ)が、2026 年の採点の点数を再現するか
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import r25_net as M

N, ROOT, SEEDS = M.N, M.N.ROOT, (1, 2, 3)
WORK = M.OUT.parent / "serve"
KEEP = [i for i, c in enumerate(M.COLUMNS) if c not in M.CYB]
RUNS_TABLE = ROOT / "artifacts/stable-run-reading/staging-v1/2027H1"


def fill() -> None:
    """r.npy・t.npy の 2026 年のレースの行だけを、本番の `net.tensor` で作り直したもの(<WORK>/r2026.npy・t2026.npy)。"""
    from scripts.stable_race_net import bundle as B
    from scripts.stable_race_net import net as S
    half = RUNS_TABLE / B.deep.MODEL
    table, scale = B.deep.reading.typed(pd.read_parquet(half / B.deep.RUNS_FILE)), json.loads((half / B.deep.MODEL_FILE).read_text())["scale"]
    q = pd.read_parquet(N.HOME / "rows.parquet")
    late = np.flatnonzero(q.race_date.str[:4].eq("2026"))
    rows = N.rows().iloc[late].reset_index(drop=True)
    N.require(rows.horse_id.tolist() == q.horse_id.iloc[late].tolist() and rows.race_id.tolist() == q.race_id.iloc[late].tolist(), "R25_ROWS")
    r, t = np.zeros((len(rows), *np.load(N.HOME / "r.npy", mmap_mode="r").shape[1:]), "float32"), np.zeros((len(rows), N.RP.RUNS), "float32")
    past = B.deep.reading.Followers(table)
    for day, on in rows.groupby(rows.race_date.astype(str).str[:10], sort=False):
        d = dt.date.fromisoformat(day)
        found = past.past(set(on.horse_id), d)
        for race_id, g in on.groupby("race_id", sort=False):
            race = {"track_code": int(g.track_code.iloc[0]), "distance": float(g.distance.iloc[0]), "venue": race_id[4:6], "level": float(g.idm.astype(float).mean()), "size": len(g)}
            r[g.index], t[g.index], _ = S.tensor(g[["horse_id", "jockey_id"]].astype({"jockey_id": str}), race, d, found, scale)
    old_r, old_t = (np.asarray(np.load(N.HOME / f"{p}.npy", mmap_mode="r")[late]) for p in ("r", "t"))
    gap = np.abs(r - old_r).max(axis=(0, 1))
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / "r2026.npy", r)
    np.save(WORK / "t2026.npy", t)
    note = {"rows": len(rows), "same_runs": bool(np.array_equal(t > 0, old_t > 0)), "items_changed": np.flatnonzero(gap > 1e-3).tolist(), "largest_gap_elsewhere": float(gap[gap <= 1e-3].max()),
            "zero_share_before": float((old_r[old_t > 0][:, 20:33] == 0).mean()), "zero_share_after": float((r[t > 0][:, 20:33] == 0).mean())}
    (WORK / "fill.json").write_text(json.dumps(note, indent=1))
    print(json.dumps(note), flush=True)


def fit(year: int, seed: int) -> None:
    path, began = WORK / f"{year}-{seed}", time.monotonic()
    if path.with_suffix(".npz").exists() or year not in (2026, 2027):
        raise SystemExit("NOT_NEEDED")
    q, past = N.fold(year)
    a, n = {p: np.load(N.HOME / f"{p}.npy", mmap_mode="r")[: len(q)] for p in N.PARTS}, int(past.sum())
    r, t = a["r"], a["t"]
    if year == 2027:
        late = np.flatnonzero(q.race_date.str[:4].eq("2026"))
        N.require(np.array_equal(late, np.arange(late[0], len(q))), "R25_ORDER")
        r = Joined(r[: late[0]], np.load(WORK / "r2026.npy", mmap_mode="r"))
        t = np.concatenate([t[: late[0]], np.load(WORK / "t2026.npy")])
    raw = np.asarray(a["x"])[:, KEEP]
    how = N.knots(raw[:n])
    first, size = N.races(q.race_id.to_numpy(str))
    x = N.read(raw, np.asarray(a["c"]), first, how)
    rank, old = q.finish_order.fillna(0).to_numpy(int), first < n
    net = N.learned(x[:n], r, t, rank, first[old], size[old], seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"), **net.w)
    if n < len(q):
        late = slice(n, len(q))
        q.loc[~past, N.KEY].assign(score=net.score(x[late], r[late], t[late], first[~old] - n, size[~old])).to_parquet(path.with_suffix(".parquet"), index=False)
    path.with_suffix(".json").write_text(json.dumps({"year": year, "seed": seed, "learned_through": q.race_date[n - 1], "races_learned": int(old.sum()), "how": how,
                                                     "material_sha": N.file_sha(N.HOME / "material.json"), "seconds": round(time.monotonic() - began)}))
    print(year, seed, n, round(time.monotonic() - began), flush=True)


class Joined:
    """2 つの表を続きの 1 つとして、行番号で読む(学習の関数が使うのは shape と行の選び出しだけ)。"""

    def __init__(self, a, b):
        self.a, self.b, self.shape = a, b, (len(a) + len(b), *a.shape[1:])

    def __getitem__(self, at):
        at = np.asarray(at)
        k = int(np.searchsorted(at, len(self.a)))
        return np.concatenate([self.a[at[:k]], self.b[at[k:] - len(self.a)]])


def same() -> None:
    for k in SEEDS:
        a, b = (pd.read_parquet(p).score.to_numpy() for p in (WORK / f"2026-{k}.parquet", M.OUT / f"no_cyb/2026-{k}.parquet"))
        print(k, float(np.abs(a - b).max()), float(np.corrcoef(a, b)[0, 1]), flush=True)


def served(home: Path) -> None:
    """2026 年の全レースを本番の `race_note` で 1 レースずつ計算し、採点で使った点数と比べる(文章は、採点の材料にあった走だけ)。文章が全部ある本番の入力での動きも出す。"""
    from scripts.stable_base2007 import run_deep
    from scripts.stable_race_net import bundle as B
    spec, nets = B.nets_of(home / "2026")
    half = RUNS_TABLE.parent / "2026H2" / B.deep.MODEL
    reading = B.deep.reading
    table, scale = reading.typed(pd.read_parquet(half / B.deep.RUNS_FILE)), json.loads((half / B.deep.MODEL_FILE).read_text())["scale"]
    rows = N.rows()
    rows = rows.loc[rows.race_date.astype(str).ge("2026-01-01")].reset_index(drop=True)
    f = [pd.read_parquet(M.OUT / f"no_cyb/2026-{k}.parquet") for k in SEEDS]
    want = rows[N.KEY].merge(f[0][N.KEY].assign(score=np.mean([x.score for x in f], axis=0)), on=N.KEY, how="left", validate="one_to_one").score
    want = (want - want.groupby(rows.race_id).transform("mean")).to_numpy()
    had = pd.MultiIndex.from_frame(pd.read_parquet(run_deep.SOURCES["words"], columns=N.KEY).astype(str))
    without = table.copy()
    without.loc[~pd.MultiIndex.from_frame(table[N.KEY]).isin(had), reading.WORDS] = np.nan
    out = {"horses": len(rows), "races": int(rows.race_id.nunique()), "spread": float(want.std())}
    for name, t in (("as_scored", without), ("as_served", table)):
        past, v = reading.Followers(t), np.full(len(rows), np.nan)
        for day, on in rows.groupby(rows.race_date.astype(str).str[:10], sort=False):
            day = dt.date.fromisoformat(day)
            found = {"reason": None, "past": past.past(set(on.horse_id), day)}
            for _, mine in on.groupby("race_id", sort=False):
                note = B.race_note(found, mine[B.CARDS].astype({"jockey_id": str}).reset_index(drop=True), mine, spec, nets, scale, day)
                v[mine.index] = [h["net"] for h in note["horses"]]
        out[name] = {"largest_gap": float(np.abs(v - want).max()), "mean_gap": float(np.abs(v - want).mean())}
    print(json.dumps(out), flush=True)


def strengths(year: int) -> dict:
    """市場・補正・net の強さ。確定の市場の上で、2012 年〜前の年だけで決める(r25.py の重みと同じ計算)。"""
    import r25_score as S
    r25, y = S.ready()
    a, d = "clean_free", y.d
    on = (y.year < year) & (y.year >= r25.FROM)
    r = r25.Y.Races(d.race_id.to_numpy()[on], np.zeros((0, 1)))
    b = r25.weights(r.st, r.size, y.off[on], y.dx[a][on], y.y[on])
    if year == 2026:  # 採点で使った重みと同じこと
        N.require(np.abs(b - y.learn(y.y, (a,))[a, 2026]).max() < 1e-12, "R25_WEIGHTS")
    return {"net": float(b[0]), "power": float(1 + b[1]), "scale": float(1 + b[2]), "races": len(r.st), "through": str(d.race_date[on].max().date())}


def bundle(year: int) -> None:
    from scripts.roi_loop.limited import racenet as RN
    from scripts.stable_race_net import bundle as B
    out = RN.HOME / str(year)
    if out.exists():
        raise SystemExit("EXISTS")
    notes, made = [json.loads((WORK / f"{year}-{k}.json").read_text()) for k in SEEDS], json.loads((N.HOME / "material.json").read_text())
    N.require(all(n["how"] == notes[0]["how"] and n["learned_through"] == notes[0]["learned_through"] for n in notes), "R25_FITS")
    w = strengths(year)
    out.mkdir(parents=True)
    for k in SEEDS:
        (out / f"net-{k}.npz").write_bytes((WORK / f"{year}-{k}.npz").read_bytes())
    numbers = [c for c in made["columns"] if c not in M.CYB]
    spec = {"columns": [*numbers, *made["kinds"]], "numbers": numbers, "kinds": [*map(list, made["kinds"].items())], "scale": notes[0]["how"],
            "nets": {n: N.file_sha(out / n) for n in B.NETS}}
    (out / B.SPEC_FILE).write_text(json.dumps(spec, ensure_ascii=False))
    B.nets_of(out)
    form = {"year": year, "rule": "第 25 回 clean_free(docs/roi-loop-20261211/r25-addendum-1.json)", "learned_through": notes[0]["learned_through"], "races_learned": notes[0]["races_learned"],
            "weights": {k: w[k] for k in ("net", "power", "scale")}, "weights_races": w["races"], "weights_through": w["through"], "columns_sha256": N.file_sha(out / B.SPEC_FILE)}
    (out / "form.json").write_text(json.dumps(form, ensure_ascii=False, indent=1))
    print(json.dumps(form, ensure_ascii=False), N.file_sha(out / "form.json"), flush=True)


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"fill": fill, "same": same, "served": lambda *v: served(Path(v[0]) if v else ROOT / "artifacts/roi_loop/limited-net/v1"), "bundle": lambda v: bundle(int(v)), "fit": lambda *v: fit(*map(int, v))}[c](*a)
