"""30 分前の組合せの値段を、複勝のオッズで 2・3 着を推定して作り直す(docs/roi-loop-20261211/exotic-place-legs-design-20261219.md)。

  training/.venv/bin/python scripts/roi_loop/exotic/place_legs.py same     # 2 着以降も単勝で作ると、開発の候補の表とビット一致すること
  training/.venv/bin/python scripts/roi_loop/exotic/place_legs.py combos   # 候補の表(30 分前・3 券種)→ artifacts/roi_loop/exotic/pl/
  training/.venv/bin/python scripts/roi_loop/exotic/place_legs.py price    # 値段の推定の誤差(当たった組の 実際 ÷ 推定)。回収率は出さない
  training/.venv/bin/python scripts/roi_loop/exotic/place_legs.py judge    # 1 回だけ: 入れ子・最終の 1 案・条件

組の確率: 1 着は単勝の確率 p、2 着以降は複勝の比 s(レース内で合計 1)を使う(Harville の 2 着以降を s に替えたもの)。
  P(i→j) = p_i × s_j / (1 − s_i)、P(i→j→k) = p_i × s_j / (1 − s_i) × s_k / (1 − s_i − s_j)。s = p なら Harville と同じ。
市場: p = qw(30 分前の単勝)・s = qp(30 分前の複勝)。モデル: p = M1 の単勝・s = M1 の複勝(どちらもレース内で合計 1)。
候補の組・再校正・買い方・入れ子・条件は exotic-dev-v1(dev.py)と同じ。2019 年以降は読まない。
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402

ROOT, DOC = D.ROOT, D.DOC
PL = D.OUT / "pl"
PREREG = DOC / "exotic-place-legs-prereg.json"
RESULT = DOC / "exotic-place-legs-results.json"
PRICE = DOC / "exotic-place-legs-price.json"
TP = "tyb"
JUDGE_KINDS = ("trio", "trifecta")  # 値段の誤差のばらつきが今の推定より小さくなった券種だけ(exotic-place-legs-price.json)
Z_PL = NormalDist().inv_cdf(1 - 0.05 / 90)
CODE = ["scripts/roi_loop/exotic/place_legs.py", "scripts/roi_loop/exotic/dev.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def legs(p: np.ndarray, s: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """orders(組の数 × 頭数)の並びの確率。演算の順は dev.harville と同じ(s = p ならビット一致)。"""
    v, left = np.ones(len(orders)), np.ones(len(orders))
    for k in range(orders.shape[1]):
        i = orders[:, k]
        v = v * ((p if k == 0 else s)[i] / left)
        left = left - s[i]
    return v


def race_combos(pw, sw, qw, qs, kind):
    size, ordered, _, top, _ = D.KINDS[kind]
    pick = np.argsort(-pw, kind="stable")[: min(top, len(pw))]
    combos = list(itertools.permutations(pick, size) if ordered else itertools.combinations(sorted(pick), size))
    arr = np.array(combos)
    if ordered:
        return combos, legs(pw, sw, arr), legs(qw, qs, arr)
    pm, qm = 0.0, 0.0
    for perm in itertools.permutations(range(size)):  # dev.harville と同じ順で 6 通りを足す
        pm = pm + legs(pw, sw, arr[:, perm])
        qm = qm + legs(qw, qs, arr[:, perm])
    return combos, pm, qm


def build(out: Path, second: str) -> None:
    """second = "place"(複勝の比)か "win"(単勝 = 開発と同じ)。"""
    b = pd.read_parquet(ROOT / f"artifacts/roi_loop/winplace/{D.BASES[TP]}.parquet",
                        columns=["race_id", "horse_number", "race_date", "year", "qw", "qp", "M1_p_win", "M1_p_place",
                                 "started"])
    b = b[b.year.between(D.FIRST, D.LAST) & b.M1_p_win.notna()]
    D.need(b.M1_p_place.notna().all(), "P_MISSING")
    pay, sales = pd.read_parquet(D.OUT / "payouts.parquet"), pd.read_parquet(D.OUT / "sales.parquet")
    out.mkdir(parents=True, exist_ok=True)
    for kind in D.KINDS:
        size, ordered, takeout, _, _ = D.KINDS[kind]
        won = pay[pay.kind == kind].groupby("race_id").apply(lambda g: dict(zip(g.combo, g.yen)), include_groups=False).to_dict()
        sold = set(sales[(sales.kind == kind) & (sales.n_paid > 0)].race_id)
        listed = set(sales[sales.kind == kind].race_id)
        rows = []
        for rid, g in b.sort_values(["race_id", "horse_number"]).groupby("race_id", sort=True):
            D.need(rid in listed, f"RESULT_UNKNOWN:{rid}")
            if rid not in sold:
                continue
            nums, started = g.horse_number.to_numpy(), g.started.to_numpy(bool)
            pw = g.M1_p_win.to_numpy(float)
            pw, qw = pw / pw.sum(), g.qw.to_numpy(float) / g.qw.sum()
            if second == "place":
                sw = g.M1_p_place.to_numpy(float)
                sw, qs = sw / sw.sum(), g.qp.to_numpy(float) / g.qp.sum()
            else:
                sw, qs = pw, qw
            cs, pm, qm = race_combos(pw, sw, qw, qs, kind)
            w = won[rid]
            for c, a, q in zip(cs, pm, qm, strict=True):
                key = "-".join(f"{nums[i]:02d}" for i in c)
                refund = not started[list(c)].all()
                rows.append((rid, g.race_date.iat[0], int(g.year.iat[0]), key, a, q, (1 - takeout) / q,
                             0.0 if refund else w.get(key, 0.0), refund))
        t = pd.DataFrame(rows, columns=["race_id", "race_date", "year", "combo", "pm", "qm", "price", "yen", "refund"])
        t["hit"] = t.yen > 0
        t.to_parquet(out / f"combos_{TP}_{kind}.parquet", index=False)
        print(second, kind, len(t), t.race_id.nunique(), flush=True)


def same() -> None:
    tmp = PL / "same-check"
    build(tmp, "win")
    for kind in D.KINDS:
        a = pd.read_parquet(tmp / f"combos_{TP}_{kind}.parquet")
        b = pd.read_parquet(D.OUT / f"combos_{TP}_{kind}.parquet")
        D.need(a.equals(b), f"NOT_SAME:{kind}")
        print(kind, "same", len(a))
    rng = np.random.default_rng(0)
    p, s = rng.dirichlet(np.ones(10)), rng.dirichlet(np.ones(10))
    for kind in D.KINDS:
        size, ordered = D.KINDS[kind][:2]
        allc = np.array(list(itertools.permutations(range(10), size) if ordered else itertools.combinations(range(10), size)))
        tot = legs(p, s, allc).sum() if ordered else sum(legs(p, s, allc[:, perm]).sum() for perm in itertools.permutations(range(size)))
        D.need(abs(tot - 1) < 1e-9, f"NOT_ONE:{kind}")
        print(kind, "sums to", tot)


def price() -> None:
    """値段の推定の誤差。開発 2010〜2018 の、有効で当たった候補の組の log(実際の払戻 ÷ 推定の値段)。回収率は出さない。"""
    out = {}
    for name, folder in (("win_harville", D.OUT), ("place_legs", PL)):
        for kind in D.KINDS:
            t = pd.read_parquet(folder / f"combos_{TP}_{kind}.parquet")
            t = t[t.year.isin(list(D.DEV)) & t.hit & ~t.refund]
            r = np.log(t.yen / 100 / t.price)
            out.setdefault(kind, {})[name] = {"hits": int(len(t)), "mean_log_ratio": float(r.mean()),
                                              "sd_log_ratio": float(r.std()), "median_ratio": float(np.exp(r.median())),
                                              "corr_log": float(np.corrcoef(np.log(t.yen / 100), np.log(t.price))[0, 1])}
    PRICE.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def judge() -> None:
    D.need(not RESULT.exists(), "ALREADY_JUDGED")
    reg = json.loads(PREREG.read_text())
    for p, v in {**reg["code_sha256"], **reg["data_sha256"]}.items():
        D.need(sha(ROOT / p) == v, f"CHANGED:{p}")
    D.OUT, D.BASES, D.Z_SELECT = PL, {TP: D.BASES[TP]}, Z_PL
    D.KINDS = {k: D.KINDS[k] for k in JUDGE_KINDS}
    bk = D.books()
    nested, picks = [], {}
    for y in D.NESTED:
        i = D.choose(bk, range(D.DEV.start, y))
        D.need(i is not None, f"NO_PLAN:{y}")
        picks[y] = {k: v for k, v in bk[i].items() if k != "days"}
        nested.append(bk[i]["days"][bk[i]["days"].year == y])
    nest = D.summary(pd.concat(nested))
    f = D.choose(bk, D.DEV)
    fs = D.summary(bk[f]["days"])
    se_score = fs["se"] * math.sqrt(fs["days"] / (fs["days"] / len(D.DEV) * D.SCORE_YEARS))
    need_roi = 1 + Z_PL * se_score
    cond = {
        "1_nested_lower95_gt_1": nest["lower95"] > 1,
        "2_nested_years_gt_1_at_least_4": sum(v > 1 for v in nest["by_year"].values()) >= 4,
        "3_nested_top10_zeroed_gt_1": nest["roi_top10_zeroed"] > 1,
        "4_nested_realized_over_expected_in_range": 0.85 <= nest["realized_over_expected"] <= 1.15,
        "5_final_dev_roi_ge_needed": fs["roi"] >= need_roi,
    }
    res = {"prereg_sha256": sha(PREREG), "z_select": Z_PL, "nested_picks": picks, "nested": nest,
           "final_plan": {k: v for k, v in bk[f].items() if k != "days"}, "final_dev": fs,
           "scoring_needed_roi": need_roi, "conditions": cond, "go_to_scoring": all(cond.values())}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("nested", "final_plan", "final_dev", "scoring_needed_roi", "conditions",
                                          "go_to_scoring")}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    {"same": same, "combos": lambda: build(PL, "place"), "price": price, "judge": judge}[sys.argv[1]]()
