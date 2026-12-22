"""診断: 初出走の馬の見分け(2026-12-20・既読の 2019〜2026 年・方向の参考だけ・採否には使わない)。

    live/.venv/bin/python scripts/roi_loop/debut_study.py ukc       # UKC の原本から 1 頭 1 行(最初に出た版): 生年月日・馬主・生産者・母
    live/.venv/bin/python scripts/roi_loop/debut_study.py frame     # 初出走の馬の候補の列(すべてレース日より前の結果だけで作る)
    live/.venv/bin/python scripts/roi_loop/debut_study.py groups    # 候補ごとに、予測・市場・実際の勝ち数
    live/.venv/bin/python scripts/roi_loop/debut_study.py lift      # 予測の上に線形の補正を足すと、勝ち馬 NLL がどれだけ良くなるか

- 予測は S+K 入りの土台の開発の予測(gap_conditions の frame・その時点より前だけで学習)。
- 候補(土台に無いもの): 母の産駒(兄弟)の成績・生産者・馬主・調教師の初出走の成績・父の初出走の成績・生まれ月。
  人や馬の成績は、そのレース日より前のレースだけで数える(同じ日は入れない)。
- lift: 半期ごとに、それより前の半期だけで条件付きロジットの係数を決める(2019 年の 2 半期は学習だけ)。同じレースのオッズは入れない。
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/roi_loop/debut_study"
BASE = ROOT / "artifacts/roi_loop/timed/root/artifacts/roi_loop/limited/table-2026/base_1999.parquet"
ROWS = ROOT / "artifacts/stable-base2007/develop/rows-v1/rows.parquet"
GAP = ROOT / "artifacts/roi_loop/gap_conditions/frame.parquet"
K = 30.0  # 縮小の強さ(期待の勝ち数で 30 頭分)


def ukc() -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scrape/src"))
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
    from scripts.jrdb_loop_probe197 import common as C
    rows = []
    for day, path in C.raw_days("UKC", dt.date(1999, 1, 1), dt.date(2026, 11, 8)):
        for data in C.records("UKC", path):
            blood = C.text(data, 1, 8)
            if not re.fullmatch(r"[0-9]{8}", blood):
                continue
            born = C.text(data, 158, 8)
            rows.append({"horse_id": horse_id_from_blood_no(blood, race_year=day.year), "seen": day,
                         "sire": C.text(data, 50, 36) or None,
                         "dam": (C.text(data, 86, 36) + "|" + C.text(data, 170, 4)) if C.text(data, 86, 36) else None,
                         "birth": pd.to_datetime(born, format="%Y%m%d", errors="coerce") if born else pd.NaT,
                         "owner": C.text(data, 178, 40) or None, "breeder": C.text(data, 220, 40) or None})
    u = pd.DataFrame(rows).sort_values(["horse_id", "seen"], kind="stable").drop_duplicates("horse_id", keep="first")
    OUT.mkdir(parents=True, exist_ok=True)
    u.to_parquet(OUT / "ukc_first.parquet", index=False)
    print(json.dumps({"horses": len(u), "owner": float(u.owner.notna().mean()), "breeder": float(u.breeder.notna().mean()),
                      "birth": float(u.birth.notna().mean())}))


def _prior(events: pd.DataFrame, key: str, targets: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """targets の各行(key・race_date)に、events の key が同じで race_date がそれより前の cols の合計を付ける。"""
    e = events.dropna(subset=[key]).groupby([key, "race_date"])[cols].sum().sort_index()
    e = e.groupby(level=0).cumsum().reset_index().sort_values("race_date")
    t = targets[[key, "race_date"]].reset_index().dropna(subset=[key]).sort_values("race_date")
    m = pd.merge_asof(t, e, on="race_date", by=key, allow_exact_matches=False)
    return m.set_index("index")[cols].reindex(targets.index).fillna(0.0)


def frame() -> None:
    g = pd.read_parquet(GAP)
    g["race_date"] = pd.to_datetime(g.race_date)
    d = g[g.career.eq(0)].copy()  # 2007 年からの出走が 0(=初出走)
    u = pd.read_parquet(OUT / "ukc_first.parquet")
    d = d.merge(u.drop(columns=["seen"]), on="horse_id", how="left", validate="many_to_one")
    b = pd.read_parquet(BASE, columns=["race_id", "horse_id", "race_date", "career_starts", "won", "q", "field_size"])
    b = b[b.q.notna() & b.field_size.gt(0)].copy()
    b["race_date"] = pd.to_datetime(b.race_date)
    b["won"] = b.won.astype(float)
    b["uni"] = 1.0 / b.field_size  # 一様の見込み
    b = b.merge(u[["horse_id", "sire", "dam", "owner", "breeder"]], on="horse_id", how="left", validate="many_to_one")
    r = pd.read_parquet(ROWS, columns=["race_id", "horse_id", "trainer_id"])
    b = b.merge(r, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    deb = b[b.career_starts.eq(0)]
    cols = ["won", "q", "uni"]
    out = d[["race_id", "horse_number", "horse_id", "race_date"]].copy()
    # 母の産駒(兄弟): 全レースの成績(自分は除く=自分はまだ走っていない)
    s = _prior(b, "dam", d, cols)
    sib_h = b.groupby(["dam", "horse_id"]).race_date.min().rename("race_date").reset_index().assign(n=1.0)
    out["sib_horses"] = _prior(sib_h, "dam", d, ["n"])["n"].to_numpy()
    w1 = b[b.won.eq(1)].groupby(["dam", "horse_id"]).race_date.min().rename("race_date").reset_index().assign(n=1.0)
    out["sib_winners"] = _prior(w1, "dam", d, ["n"])["n"].to_numpy()
    out["sib_starts"] = (s.uni > 0).astype(float) * 0 + _prior(b.assign(n=1.0), "dam", d, ["n"])["n"].to_numpy()
    out["sib_win_index"] = ((s.won + K / 10) / (s.uni + K / 10)).to_numpy()  # 勝ち ÷ 一様の見込み(縮小)
    out["sib_q_index"] = ((s.q + K / 10) / (s.uni + K / 10)).to_numpy()  # 市場の評価 ÷ 一様
    # 生産者・馬主・調教師・父: 初出走のレースだけの成績
    for key in ("breeder", "owner", "trainer_id", "sire"):
        p = _prior(deb, key, d, cols)
        name = key.replace("_id", "")
        out[f"{name}_win_index"] = ((p.won + K * 0.08) / (p.uni + K * 0.08)).to_numpy()
        out[f"{name}_q_index"] = ((p.q + K * 0.08) / (p.uni + K * 0.08)).to_numpy()
        out[f"{name}_debuts"] = p.uni.to_numpy() * 0 + _prior(deb.assign(n=1.0), key, d, ["n"])["n"].to_numpy()
    out["birth_doy"] = d.birth.dt.dayofyear.to_numpy()
    out["age_days"] = (d.race_date - d.birth).dt.days.to_numpy()
    out.to_parquet(OUT / "frame.parquet", index=False)
    print(json.dumps({"debut_rows": len(out), "races": int(out.race_id.nunique()),
                      "coverage": {c: float(out[c].notna().mean()) for c in ["birth_doy"]},
                      "sib_any": float((out.sib_horses > 0).mean()), "breeder_seen": float((out.breeder_debuts > 0).mean())}))


def _data() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = pd.read_parquet(GAP)
    g["race_date"] = pd.to_datetime(g.race_date)
    x = pd.read_parquet(OUT / "frame.parquet")
    d = g.merge(x.drop(columns=["horse_id", "race_date"]), on=["race_id", "horse_number"], how="left", validate="one_to_one")
    d["debut"] = d.career.eq(0)
    return d, x


GROUPS = {
    "sib": ["sib_win_index", "sib_q_index"],
    "breeder": ["breeder_win_index", "breeder_q_index"],
    "owner": ["owner_win_index", "owner_q_index"],
    "trainer": ["trainer_win_index", "trainer_q_index"],
    "sire": ["sire_win_index", "sire_q_index"],
    "birth": ["birth_doy"],
}


def groups() -> None:
    d, _ = _data()
    x = d[d.debut].copy()
    rep = {"debut_rows": len(x), "shinba_rows": int(x.joken_code.eq("A1").sum()), "groups": {}}
    keys = {
        "兄弟の勝ち(縮小後の勝ち ÷ 一様)": pd.qcut(x.sib_win_index.rank(method="first"), 5, labels=False),
        "兄弟の市場の評価": pd.qcut(x.sib_q_index.rank(method="first"), 5, labels=False),
        "兄弟の勝ち上がり": np.select([x.sib_horses.eq(0), x.sib_winners.eq(0), x.sib_winners.div(x.sib_horses).ge(0.5)], ["0 兄弟なし", "1 勝った兄弟なし", "3 半分以上が勝ち"], "2 一部が勝ち"),
        "生産者の初出走の勝ち": pd.qcut(x.breeder_win_index.rank(method="first"), 5, labels=False),
        "生産者の初出走の市場の評価": pd.qcut(x.breeder_q_index.rank(method="first"), 5, labels=False),
        "馬主の初出走の勝ち": pd.qcut(x.owner_win_index.rank(method="first"), 5, labels=False),
        "馬主の初出走の市場の評価": pd.qcut(x.owner_q_index.rank(method="first"), 5, labels=False),
        "調教師の初出走の勝ち": pd.qcut(x.trainer_win_index.rank(method="first"), 5, labels=False),
        "父の初出走の勝ち": pd.qcut(x.sire_win_index.rank(method="first"), 5, labels=False),
        "生まれ月": pd.cut(x.birth_doy, [0, 59, 90, 120, 151, 400], labels=["1 1〜2 月", "2 3 月", "3 4 月", "4 5 月", "5 6 月〜"]).astype(object),
        "レースの種類": x.joken_code.map({"A1": "新馬"}).fillna("新馬以外(未勝利など)"),
    }
    for name, k in keys.items():
        rows = []
        for v, s in x.groupby(np.asarray(k, dtype=object)):
            rows.append({"value": str(v), "n": int(len(s)), "model": float(s.p.sum()), "market": float(s.q.sum()), "wins": int(s.win.sum())})
        rep["groups"][name] = rows
        print("##", name)
        for r_ in rows:
            print(f"  {r_['value']}: n={r_['n']} 予測 {r_['model']:.0f} 市場 {r_['market']:.0f} 実際 {r_['wins']}"
                  f"(実際÷予測 {r_['wins'] / r_['model']:.2f}・実際÷市場 {r_['wins'] / r_['market']:.2f})")
    (OUT / "groups.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


def _clogit(X: np.ndarray, base: np.ndarray, race: np.ndarray, win: np.ndarray, l2: float = 1.0) -> np.ndarray:
    from scipy.optimize import minimize
    codes, inv = np.unique(race, return_inverse=True)

    def f(beta):
        s = base + X @ beta
        m = np.zeros(len(codes))
        np.maximum.at(m, inv, s)
        e = np.exp(s - m[inv])
        z = np.bincount(inv, e, len(codes))
        p = e / z[inv]
        ll = (win * (s - m[inv] - np.log(z[inv]))).sum()
        gr = X.T @ (win - p * np.bincount(inv, win, len(codes))[inv])
        return -ll + 0.5 * l2 * beta @ beta, -gr + l2 * beta

    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def _nll(base: np.ndarray, race: np.ndarray, win: np.ndarray) -> np.ndarray:
    codes, inv = np.unique(race, return_inverse=True)
    m = np.zeros(len(codes))
    np.maximum.at(m, inv, base)
    z = np.bincount(inv, np.exp(base - m[inv]), len(codes))
    lp = base - m[inv] - np.log(z[inv])
    return -np.bincount(inv, win * lp, len(codes))  # レースごと


def _design(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """初出走の馬だけに効く列(他の馬は 0)。値は log をとって標準化・欠けは 0 + 欠けの印。"""
    parts = [d.debut.astype(float).to_numpy()[:, None]]
    for c in cols:
        v = d[c].astype(float)
        v = np.log(v) if c.endswith("_index") else v
        mu, sd = v[d.debut].mean(), v[d.debut].std()
        z = ((v - mu) / sd).where(d.debut, 0.0)
        parts.append(z.fillna(0.0).to_numpy()[:, None])
        if v[d.debut].isna().any():
            parts.append((d.debut & v.isna()).astype(float).to_numpy()[:, None])
    return np.hstack(parts)


def lift() -> None:
    d, _ = _data()
    ok = d.win.groupby(d.race_id).transform("sum").eq(1)
    d = d[ok].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    d["half"] = d.race_date.dt.year.astype(str) + np.where(d.race_date.dt.month <= 6, "-1", "-2")
    halves = sorted(d.half.unique())
    race, win, base = d.race_id.to_numpy(), d.win.astype(float).to_numpy(), d.log_p.to_numpy()
    has_debut = d.debut.groupby(d.race_id).transform("any")
    shinba = d.joken_code.eq("A1")
    arms = {"印だけ(初出走かどうか)": [], **{k: v for k, v in GROUPS.items()}, "全部": sum(GROUPS.values(), [])}
    rep = {"arms": {}}
    scored = d.half.isin(halves[2:])
    ref = _nll(base, race, win)
    rid = pd.unique(race)
    first = pd.Series(range(len(d)), index=d.index).groupby(d.race_id).first()
    rh = d.loc[first.to_numpy()].set_index("race_id")
    mk = {t: _nll(d[f"log_q_{t}"].to_numpy(), race, win) for t in ("t10", "fin")}
    for name, cols in arms.items():
        X = _design(d, cols)
        add = np.zeros(len(d))
        betas = {}
        for h in halves[2:]:
            tr = (d.half < h).to_numpy()
            te = (d.half == h).to_numpy()
            beta = _clogit(X[tr], base[tr], race[tr], win[tr])
            add[te] = X[te] @ beta
            betas[h] = [round(float(b), 3) for b in beta]
        new = _nll(base + add, race, win)
        dif = pd.Series(new - ref, index=rid)
        rs = rh.reindex(rid)
        m_all = rs.half.isin(halves[2:]).to_numpy()
        m_deb = m_all & has_debut.groupby(d.race_id).first().reindex(rid).to_numpy()
        m_shi = m_all & shinba.groupby(d.race_id).first().reindex(rid).to_numpy()
        r = {"all": float(dif[m_all].mean()), "races_with_debut": float(dif[m_deb].mean()), "shinba": float(dif[m_shi].mean()),
             "n": {"all": int(m_all.sum()), "debut": int(m_deb.sum()), "shinba": int(m_shi.sum())},
             "halves_better_shinba": int(sum(dif[m_shi & (rs.half == h).to_numpy()].mean() < 0 for h in halves[2:])), "last_beta": betas[halves[-1]]}
        rep["arms"][name] = r
        print(name, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False), flush=True)
    rs = rh.reindex(rid)
    m_all = rs.half.isin(halves[2:]).to_numpy()
    m_shi = m_all & shinba.groupby(d.race_id).first().reindex(rid).to_numpy()
    rep["reference_shinba"] = {"model": float(ref[m_shi].mean()), "t10": float(mk["t10"][m_shi].mean()), "fin": float(mk["fin"][m_shi].mean())}
    print(json.dumps(rep["reference_shinba"]))
    _ = scored
    (OUT / "lift.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    {"ukc": ukc, "frame": frame, "groups": groups, "lift": lift}[sys.argv[1]]()
