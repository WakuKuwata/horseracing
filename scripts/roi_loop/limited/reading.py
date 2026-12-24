"""第 19 回で合格した「過去走 8 走を 1 走ずつ読む点数」を limited-v1 に足す(specs/240-run-reading-correction)。

  training/.venv/bin/python scripts/roi_loop/limited/reading.py build 2027 [--root 置き場]   # 平地を完走した走 1 走 1 行(entry.py build の後)
  live/.venv/bin/python scripts/roi_loop/limited/reading.py fit 2027 [--root 置き場]          # 点数の式(研究の値だけで決まる)

使うのは予測年が FROM 以降の束だけ。2026 年の束も含む(2026-12-24・specs/246)。
- 補正 = 5 本の平均 + 文章の分(more.py)+ b ×(足し算の点数 + 木の点数)。木と文章の分は 239 のまま変わらない。
- 走の選び方・近さ・相手のその後は研究のコード(info_screen/reads.py)の raw_values・scaled をそのまま呼ぶ。式を決める計算も研究の r19.py のもの。
  ここにあるのは、元ファイルから 1 走 1 行を作るところと、封入・継ぎ足しだけ。
- 使うファイルは 239 と同じ成績(SED)・出走表(KYI)・流れ(SRB)だけ。新しい取得は無い。7 日以内の走は使わない。
- 学習表の終わりまでの走を束に置き、当日は年の初めで切ってその後の日を足す。走った日の出走表が欠けたら、その日の朝は作らない。
- 封入(manifest の reading)と違えば止まる。
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entry as EN  # noqa: E402
import years as Y  # noqa: E402

MR, FL, J, P = EN.MR, EN.FL, EN.J, EN.C.P


def _research():
    """info_screen/reads.py を名前の衝突なしに読む(sys.modules に入るので lock の対象にもなる)。中で読む cond は entry.py と同じもの。"""
    name = "roi_reading_reads"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "info_screen/reads.py")
        module = importlib.util.module_from_spec(spec)
        path, before = sys.path[:], sys.modules.get("cond")
        sys.modules["cond"] = EN.C
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path[:] = path
            sys.modules.pop("cond")
            if before is not None:
                sys.modules["cond"] = before
        sys.modules[name] = module
    return sys.modules[name]


V = _research()
FROM = 2026  # この予測年の束から使う(2026-12-24 利用者決定で 2027 から前倒し・specs/246)
KEYS, LAG = EN.KEYS, V.LAG
ADJ = "reading_adj"
HEADS = 2  # 重みの付け方の数(研究の run_pool.HEADS)
AT = {"horse_number": (9, 2), "distance": (63, 4), "track_code": (67, 1), "finish_order": (141, 2), "abnormal": (143, 1), "clock": (144, 4), "odds": (175, 6),
      "popularity": (181, 2), "last_3f": (262, 3), "corner_1": (309, 2), "corner_2": (311, 2), "corner_3": (313, 2), "corner_4": (315, 2), "weight": (333, 3), **V.SED}
ITEMS = [c for c in V.OWN if c not in V.FLOW_ITEMS]  # 流れの 9 項目は flow.py の表から作る
R_COLS = [*KEYS, "day", "distance", "track_code", "jockey", "n", "trouble", *ITEMS]


def on(b: Y.Bundle) -> bool:
    return b.year >= FROM


def paths(b: Y.Bundle) -> dict[str, Path]:
    return {"runs": b.table / "reading_runs.parquet", "scale": b.table / "reading_scale.json", "formula": b.out / "reading/formula.json", "tree": b.out / "reading/tree.txt"}


# ---------- 1 走 1 行 ----------
def cards(day: dt.date, body: bytes) -> pd.DataFrame:
    """出走表の全馬の、前日の指数(IDM)と騎手。"""
    rows = []
    for d in MR._records("KYI", 1022, day, body):
        rid, hid = P.race_and_horse(d, day)
        if rid is not None:
            rows.append({"race_id": rid, "horse_id": hid, "horse_number": P.number(d, 9, 2), "jockey": P.text(d, *EN.C.TEXT["jockey"]), "card": P.number(d, *V.KYI_IDM)})
    t = pd.DataFrame(rows)
    J.require(len(t) > 0 and not t.duplicated(KEYS).any(), f"KYI_KEYS:{day}")
    return t


def _signed(raw: bytes) -> float:
    s = raw.decode("ascii", "replace").replace(" ", "")
    return float(s) if s.lstrip("+-").isdigit() else np.nan


def run_rows(day: dt.date, sed: bytes, kyi: bytes) -> pd.DataFrame:
    """その日に平地を完走した馬 1 頭 1 行。式は研究の reads.runs と同じ(どれも同じレースの中だけで決まる)。"""
    rows = []
    for d in MR._records("SED", FL.R.SIZE["SED"], day, sed):
        rid, hid = P.race_and_horse(d, day)
        if rid is not None:
            rows.append({"race_id": rid, "horse_id": hid, "day": pd.Timestamp(P.text(d, 19, 8)), "jockey": P.text(d, *EN.C.SED["jockey"]), "diff": _signed(d[335:338]),
                         **{k: P.number(d, *v) for k, v in AT.items()}})
    r = pd.DataFrame(rows)
    J.require(r.day.eq(pd.Timestamp(day)).all(), f"SED_DAY:{day}")
    r = r[r.track_code.isin([1, 2]) & (r.finish_order > 0) & r.abnormal.fillna(0).eq(0)]
    J.require(not r.duplicated(KEYS).any(), f"SED_KEYS:{day}")
    r = r.merge(cards(day, kyi)[[*KEYS, "card"]], on=KEYS, how="left", validate="one_to_one")
    race = r.race_id
    mean = lambda x: x.groupby(race).transform("mean")  # noqa: E731
    finish_time, last_3f = (r.clock // 1000 * 60 + r.clock % 1000 / 10).round(1), (r.last_3f / 10).round(1)
    weight = r.weight.where(r.weight.between(300, 700))
    first = [r[f"corner_{i}"].where(r[f"corner_{i}"] > 0) for i in (1, 2, 3, 4)]
    n = r.groupby("race_id").horse_id.transform("size").astype(float)
    below, price = (n - 1).clip(lower=1), np.log(1 / r.odds.where(r.odds >= 1))
    r = r.assign(n=n, strength=mean(r.card), finish=0.5 - (r.finish_order - 1) / below,
                 time_gap=-((finish_time - finish_time.groupby(race).transform("min")) / r.distance * 1000).clip(upper=3),
                 last3f=(mean(last_3f) - last_3f).clip(-3, 3), beat=(r.popularity - r.finish_order) / below, popularity=price - mean(price),
                 trouble=((r.deokure.fillna(0) > 0) | (r.furi.fillna(0) > 0)).astype(float), early=0.5 - (first[0].fillna(first[1]).fillna(first[2]) - 1) / below,
                 gain=(first[3] - r.finish_order) / below, bw_diff=r["diff"].where(weight.notna() & r["diff"].abs().lt(100)).clip(-20, 20), bw_field=weight - mean(weight))
    r["day"] = r.day.astype("datetime64[ns]")
    return r[R_COLS]


def _one(day: dt.date, sed: Path) -> pd.DataFrame:
    kyi = EN.kyi_body(day)
    J.require(kyi is not None, f"KYI_MISSING:{day}")
    return run_rows(day, sed.read_bytes(), kyi)


def with_flow(r: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """流れの 9 項目(flow.py の 1 走 1 行から、研究と同じ式)を付け、研究と同じ並び(馬・日付)にする。"""
    f = FL.R.derive(FL._order(rows))[[*KEYS, *V.FLOW_ITEMS]]
    r = r.merge(f[f.horse_id.isin(r.horse_id.unique())], on=KEYS, how="left", validate="one_to_one")
    r = r.astype(dict.fromkeys([*KEYS, "jockey"], object)).assign(day=r.day.astype("datetime64[ns]"))
    return r.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)


def build(b: Y.Bundle) -> None:
    """成績と出走表の版が学習表と同じことは、flow.py build と entry.py build が確かめている。"""
    J.require(all(p.exists() for p in EN.paths(b).values()) and FL.path(b).exists(), "BUILD_FLOW_AND_ENTRY_FIRST")
    days = FL.files(EN.START, b.table_end)
    with ProcessPoolExecutor(4) as ex:
        r = pd.concat(ex.map(_one, *zip(*days, strict=True), chunksize=40), ignore_index=True)
    J.require(not r.duplicated(KEYS).any(), "READING_KEYS_AMBIGUOUS")
    r = r.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    p = paths(b)
    r.to_parquet(p["runs"], index=False)
    s = V.scale(with_flow(r, pd.read_parquet(FL.path(b))))
    p["scale"].write_text(json.dumps({"items": V.ITEMS, **s}, indent=1) + "\n")
    print(json.dumps({"runs": len(r), "days": len(days), "last": str(r.day.max().date())}))


# ---------- 点数 ----------
def split(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, m = len(V.NEAR), len(V.ITEMS)
    J.require(len(w) == HEADS * (c + 1 + m), "READING_WEIGHTS")
    return w[:HEADS * c].reshape(HEADS, c), w[HEADS * c:HEADS * (c + 1)], w[HEADS * (c + 1):].reshape(HEADS, m)


def score(values, w: np.ndarray, tree, trees: int) -> np.ndarray:
    """raw_values を scaled にした材料 → 馬ごとの 足し算 + 木。研究の r19.score と、share で平均した木と同じ。"""
    from scipy.sparse import csr_matrix
    v, near, today, there = values
    row, run = np.nonzero(there)
    out, share = np.zeros(len(there)), np.zeros(len(row))
    if not len(row):
        return out
    x, c, t = v[row, run], near[row, run], today[row, run]
    known, filled = np.isfinite(x).astype("float32"), np.nan_to_num(x)
    ptr = np.r_[0, np.cumsum(there.sum(1))]
    theta, kappa, beta = split(w)
    for h in range(HEADS):
        e = np.exp(np.clip(c @ theta[h].astype("float32"), -15, 15))
        m = csr_matrix((e, np.arange(len(e)), ptr), shape=(len(there), len(e)))
        out += (m @ filled / (m @ known + np.exp(kappa[h]).astype("float32"))) @ beta[h]
        share += e / (np.bincount(row, e, len(there)) + np.exp(kappa[h]))[row] / HEADS
    f = tree.predict(np.concatenate([x, c, t], axis=1), num_iteration=trees, raw_score=True, num_threads=3)
    return out + np.bincount(row, share * f, len(there))


def values(t: pd.DataFrame, r: pd.DataFrame, scale: dict):
    v, near, today, there = V.raw_values(t, r)
    return V.scaled(v, scale), near, today, there


def probe():
    """式が変わっていないかを確かめるための、作り物の 40 頭。"""
    g = np.random.default_rng(19)
    v, near, today = (g.normal(size=(40, V.RUNS, len(c))).astype("float32") for c in (V.ITEMS, V.NEAR, V.TODAY))
    v[g.random(v.shape) < 0.2] = np.nan
    return v, near, today, np.arange(V.RUNS) < g.integers(0, V.RUNS + 1, 40)[:, None]


def fit(b: Y.Bundle) -> None:
    """予測年 b.year の式。それより前の年だけで、研究の r19.py と同じ計算で決める。live の venv で動かす。"""
    sys.path.insert(0, str(HERE.parent / "info_screen"))
    import r19_score as S
    T = S.r19
    R, RP, k = T.R, T.RP, b.year
    f = T.final()
    T.final = lambda: f
    d, at, _ = T.material()
    p = T.Pairs(at)
    x, offset, y = T.table(p), (d.lq + d.f_old).to_numpy(), d.y.to_numpy()
    n = int((d.year < k).sum())
    race = d.race_id.to_numpy()[:n]
    size, won, m = pd.factorize(race)[0][-1] + 1, np.where(y[:n] > 0, 1.0, 0.0), int(p.ptr[n])
    begin = np.array(json.loads((T.OUT / f"scores/{k - 1}.json").read_text())["w"])
    w, nit = T.pool(p, n, RP.winner_loss(R.r6._softmax(offset[:n], d.race_id[:n]), won, race), size, begin)
    now = R.r6._softmax(offset[:n] + T.score(p, w)[:n], d.race_id[:n])
    tree = T.RD.Tree(p.row[:m], T.share(p, w)[:m], n)
    model, _ = T.RD.boost(x[:m], tree, RP.winner_loss(now, won, race), now * (1 - now), size, T.STEP * T.STEPS, threads=T.THREADS)
    del p, x, tree
    # 木の本数と b: それより前の年の、学習に使っていない年の点数だけで決める(r19.arms と同じ)
    s = pd.concat([pd.read_parquet(T.OUT / f"scores/{i}.parquet") for i in range(T.START, k)], ignore_index=True).assign(t0=0.0)
    e = d[(d.year >= T.START) & (d.year < k)].merge(s, on=KEYS, how="left", validate="one_to_one").sort_values(R.WK, kind="stable").reset_index(drop=True)
    J.require(e.pool.notna().all(), "SCORES_MISSING")
    lost = {i: -(e.y * np.log(R.r6._softmax((e.lq + e.f_old + e.pool + e[f"t{i}"]).to_numpy(), e.race_id))).sum() for i in range(0, T.STEP * T.STEPS + 1, T.STEP)}
    trees = min(lost, key=lost.get)
    q = paths(b)
    q["formula"].parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(q["tree"]))
    import lightgbm as lgb
    info = {"b": T.r15.weight(e.assign(s=e.pool + e[f"t{trees}"])), "trees": trees, "w": w.tolist(), "iterations": int(nit), "rows": n, "pairs": m,
            "fit_years": f"2003〜{k - 1}", "scale": json.loads((T.OUT / "scale.json").read_text()),
            "probe": score(probe(), w, lgb.Booster(model_file=str(q["tree"])), trees).tolist()}
    q["formula"].write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({c: info[c] for c in ("b", "trees", "iterations", "rows", "pairs")}))


# ---------- 封入と当日 ----------
def seal(b: Y.Bundle) -> dict:
    p = paths(b)
    f = json.loads(p["formula"].read_text())
    J.require(json.loads(p["scale"].read_text()) == f["scale"] and f["scale"]["items"] == V.ITEMS, "READING_SCALE_DIFFERS_FROM_RESEARCH")
    return {"from": FROM, "items": V.ITEMS, "near": V.NEAR, "today": V.TODAY, "runs": V.RUNS, **f, "runs_sha256": MR.sha(p["runs"]), "tree_sha256": MR.sha(p["tree"]),
            "evidence": "docs/roi-loop-20261211/r19.json(REPLACE)"}


def _past(day: dt.date, horses: set[str], b: Y.Bundle, cut: dt.date) -> tuple[pd.DataFrame, list[dt.date]]:
    """対象の馬と、過去に一緒に走った馬の、7 日前までの全部の走。"""
    path, before = paths(b)["runs"], [("day", "<", pd.Timestamp(cut))]
    days = FL.files(cut, day - dt.timedelta(days=LAG))
    new = [_one(d, p) for d, p in days]
    keys = pd.concat([pd.read_parquet(path, columns=KEYS, filters=before), *(t[KEYS] for t in new)], ignore_index=True)
    mates = set(keys.horse_id[keys.race_id.isin(keys.race_id[keys.horse_id.isin(horses)].unique())])
    r = pd.concat([pd.read_parquet(path, filters=[("horse_id", "in", sorted(mates)), *before]) if mates else pd.DataFrame(columns=R_COLS),
                   *(t[t.horse_id.isin(mates)] for t in new)], ignore_index=True)
    flow = pd.read_parquet(FL.path(b))
    flow = pd.concat([flow[flow.race_date < pd.Timestamp(cut)], *(FL.day_rows(d, p) for d, p in days)], ignore_index=True)
    return with_flow(r, flow), [d for d, _ in days]


def attach(feats: pd.DataFrame, day: dt.date, b: Y.Bundle, want: dict, cut: dt.date | None = None) -> tuple[pd.DataFrame, dict]:
    """当日の特徴に、b × 点数(reading_adj)を足す。want は manifest の reading。cut は束の表を切る日(既定は束の年の 1/1)。"""
    import lightgbm as lgb
    p = paths(b)
    J.require(ADJ not in feats.columns and [want[k] for k in ("items", "near", "today", "runs")] == [V.ITEMS, V.NEAR, V.TODAY, V.RUNS], "READING_COLUMNS")
    J.require(MR.sha(p["runs"]) == want["runs_sha256"] and MR.sha(p["tree"]) == want["tree_sha256"], "READING_FILES_CHANGED")
    w, tree = np.array(want["w"]), lgb.Booster(model_file=str(p["tree"]))
    J.require(np.allclose(score(probe(), w, tree, want["trees"]), want["probe"], rtol=0, atol=1e-6), "READING_PROBE_CHANGED")
    body = EN.kyi_body(day)
    J.require(body is not None, f"KYI_MISSING:{day}")
    k = cards(day, body)
    k = k.assign(level=k.card.groupby(k.race_id).transform("mean"), size=k.groupby("race_id").horse_id.transform("size").astype(float), day=pd.Timestamp(day))
    race = feats[["race_id", "distance"]].assign(distance=feats.distance.astype(float), track_code=feats.track_type.astype("string").map(EN.CODES).astype(float)).drop_duplicates()
    t = k.merge(race, on="race_id", validate="many_to_one").astype(dict.fromkeys([*KEYS, "jockey"], object)).sort_values(["race_id", "horse_number"], kind="stable").reset_index(drop=True)
    r, days = _past(day, set(t.horse_id), b, cut or b.cut_history)
    x = values(t, r, want["scale"])
    s = pd.Series(want["b"] * score(x, w, tree, want["trees"]), index=pd.MultiIndex.from_frame(t[KEYS]))
    adj = s.reindex(pd.MultiIndex.from_frame(feats[KEYS])).to_numpy()
    J.require(np.isfinite(adj).all(), "READING_ADJ_NOT_FINITE")
    runs = x[3].sum(1)
    return feats.assign(**{ADJ: adj}), {"sed_days": len(days), "last": str(days[-1]) if days else None, "horses_without_runs": int((runs == 0).sum()),
                                       "mean_runs": round(float(runs.mean()), 2)}


def add(ff: pd.DataFrame, man: dict) -> np.ndarray | float:
    """5 本の平均に足す分。封入の無い束は 0。"""
    if "reading" not in man:
        return 0.0
    v = ff[ADJ].to_numpy(float)
    J.require(np.isfinite(v).all(), "READING_ADJ_NOT_FINITE")
    return v


if __name__ == "__main__":
    a = sys.argv[2:]
    root = Path(a[a.index("--root") + 1]).resolve() if "--root" in a else Y.ROOT
    {"build": build, "fit": fit}[sys.argv[1]](Y.staged(int(a[0]), root))
