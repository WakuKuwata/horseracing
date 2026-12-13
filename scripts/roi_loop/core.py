"""回収率ループの共通部品: 表の読み込み・派生列・賭けの精算・指標・判定(研究用)。

規約(docs/roi-loop-20261211/design.md):
- 100 円 flat。払戻は公式(単勝=official_win_payouts・他=exotic_odds の確定配当)。
- その券種の払戻が 1 行も無いレースの賭けは返還扱い(分母から除く)。
- 期間 D=開発(提案の調整に使ってよい)、V=検証(直近 3 年・判定専用)。
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "artifacts/roi_loop/panel"
DOCS = ROOT / "docs/roi-loop-20261211"
LEDGER = DOCS / "ledger.jsonl"

D_START, D_END = pd.Timestamp("2010-01-01"), pd.Timestamp("2023-11-08")
V_START, V_END = pd.Timestamp("2023-11-09"), pd.Timestamp("2026-11-08")
V_YEARS = [
    (pd.Timestamp("2023-11-09"), pd.Timestamp("2024-11-08")),
    (pd.Timestamp("2024-11-09"), pd.Timestamp("2025-11-08")),
    (pd.Timestamp("2025-11-09"), pd.Timestamp("2026-11-08")),
]
UNORDERED = {"quinella", "wide", "trio", "place"}


@dataclass
class Pattern:
    name: str
    angle: str  # 市場構造 / モデル期待値 / JRDB指数 / JRDB基準オッズ乖離 / 券種 / レース条件 / 合議 / 対照
    hypothesis: str
    price_basis: str  # "pre"=前日までの情報だけで選ぶ / "close"=確定オッズ・v5 p を使う
    bet_type: str  # win / place / quinella / wide / exacta / trio / trifecta
    select: Callable[[pd.DataFrame], pd.DataFrame]  # horses(派生列つき) -> bets(race_id, key)
    control: bool = False
    tags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- data

def load_panel(*, timed: bool = False):
    h = pd.read_parquet(PANEL / "horses.parquet")
    ex = pd.read_parquet(PANEL / "exotic.parquet")
    races = pd.read_parquet(PANEL / "races.parquet")
    races["race_date"] = pd.to_datetime(races.race_date)
    h["race_date"] = pd.to_datetime(h.race_date)
    if timed:
        keys = ["race_id", "horse_id"]
        n = len(h)
        h = h.merge(pd.read_parquet(PANEL / "timed_odds.parquet", columns=keys + ["odds_t10", "place_t10", "x_t10_min", "odds_tyb", "place_tyb", "x_tyb_min", "place_final_low"]),
                    on=keys, how="left")
        h = h.merge(pd.read_parquet(PANEL / "v5_timed.parquet"), on=keys, how="left")
        h = h.merge(pd.read_parquet(PANEL / "v5_ens15_final.parquet"), on=keys, how="left")
        h = h.merge(pd.read_parquet(PANEL / "p_pre.parquet"), on=keys, how="left")
        if (PANEL / "final_forecast.parquet").exists():  # 予想確定オッズ(final_forecast.py・ラウンド 6〜)
            h = h.merge(pd.read_parquet(PANEL / "final_forecast.parquet"), on=keys, how="left")
        if (PANEL / "new_info_f.parquet").exists():  # 市場の誤りの補正 f(new_info_f.py・発走前の情報だけ・ラウンド 8〜)
            h = h.merge(pd.read_parquet(PANEL / "new_info_f.parquet"), on=keys, how="left")
        if (PANEL / "new_info_f_nw.parquet").exists():  # 馬体重なし・毎年・seed 5 本平均(forward_step0.py・ラウンド 10〜)
            h = h.merge(pd.read_parquet(PANEL / "new_info_f_nw.parquet"), on=keys, how="left")
        if (PANEL / "new_info_f_wf.parquet").exists():  # 同じ補正を毎年学び直したもの(new_info_wf.py・ラウンド 9〜)
            h = h.merge(pd.read_parquet(PANEL / "new_info_f_wf.parquet"), on=keys, how="left")
        if (PANEL / "place_wide_horse.parquet").exists():  # 3 着以内確率(place_wide_study.py・ラウンド 7〜)
            h = h.merge(pd.read_parquet(PANEL / "place_wide_horse.parquet"), on=keys, how="left")
        if len(h) != n:
            raise ValueError("timed join changed the row count")
    return h, ex, races


# ---------------------------------------------------------------- 時点(timing)
# 選定に使う価格と勝率の出どころ。精算は常に公式払戻。
#   prev  = 前日の JRDB 基準オッズ(JRDB の予想値)と、それを入れて再予測した v5
#   t10   = 当日 10 時の単勝オッズ(JRDB SED)と、それで再予測した v5。発走まで 30 分以上あるレースだけ
#   final = 確定オッズと確定時の v5(15 seed 平均)= 事後の対照(買えない価格)なので候補にしない
TIMINGS = {
    "prev": {"odds": "k_kijun_odds", "p": "p_v5_prev"},
    "t10": {"odds": "odds_t10", "p": "p_v5_t10"},
    "tyb": {"odds": "odds_tyb", "p": "p_v5_tyb"},
    "final": {"odds": "odds", "p": "p_v5_ens15"},
}
T10_MIN_LEAD = 30.0
TYB_LEAD = (3.0, 30.0)  # 直前オッズは発走 3〜30 分前に取得されたものだけ使う(鮮度の上限)
FORECAST_COLUMNS = ["p_comb_tyb", "p_mkt_tyb", "fo_all_tyb", "fo_tyb", "p_comb_final", "fo_final",
                    "pc3_tyb", "pk3_tyb", "pc3_final", "pk3_final"]
PLACE = {  # 時点ごとの複勝の価格と 3 着以内確率(c=市場+前日モデル・k=市場だけ)。価格は複勝オッズの下限
    "tyb": {"price": "place_tyb", "c": "pc3_tyb", "k": "pk3_tyb"},
    "final": {"price": "place_final_low", "c": "pc3_final", "k": "pk3_final"},
}
FORECAST = {  # 時点ごとの「勝つ確率(c)・市場だけの確率(m)・勝った場合の予想確定オッズ(fo)」
    "tyb": {"c": "p_comb_tyb", "m": "p_mkt_tyb", "fo": "fo_tyb"},
    "final": {"c": "p_comb_final", "m": "p_comb_final", "fo": "fo_final"},
}
RESULT_COLUMNS = ["finish_order", "result_status", "win_payout", "place_payout"]
LATER = {  # その時点では知り得ない列(リーク検査でこれを消しても買い目が変わらないこと)
    "prev": ["odds", "popularity", "place_final_low", "odds_t10", "place_t10", "p_v5", "p_v5_ens15", "p_v5_final", "p_v5_t10", "pred_odds",
             "odds_tyb", "place_tyb", "p_v5_tyb", *FORECAST_COLUMNS],
    "t10": ["odds", "popularity", "place_final_low", "p_v5", "p_v5_ens15", "p_v5_final", "pred_odds",
            "odds_tyb", "place_tyb", "p_v5_tyb", *FORECAST_COLUMNS],
    "tyb": ["odds", "popularity", "place_final_low", "p_v5", "p_v5_ens15", "p_v5_final", "pred_odds", "p_comb_final", "fo_final",
            "pc3_final", "pk3_final"],
    "final": [],
}


def rank_in_race(h: pd.DataFrame, col: str, *, ascending: bool) -> pd.Series:
    """レース内順位。同値は馬番の小さい方を上にする(行の並び順に依存しない)。欠損は NaN。"""
    v = h[col]
    key = v if ascending else -v
    order = pd.DataFrame({"r": h.race_id, "k": key, "n": h.horse_number}).dropna(subset=["k"])
    order = order.sort_values(["r", "k", "n"])
    out = pd.Series(np.nan, index=h.index)
    out.loc[order.index] = order.groupby("r", sort=False).cumcount().to_numpy() + 1
    return out


def derive_timed(h: pd.DataFrame, timing: str) -> pd.DataFrame:
    """時点 timing の価格・勝率で選定用の列を作る。パターンは *_s・p_s・p_rank・ev_rank と前日の列だけを使う。"""
    src = TIMINGS[timing]
    h = derive(h)  # 前日の JRDB 列・is_flat など(*_s は下で上書き)
    odds = h[src["odds"]].where(h[src["odds"]] > 0)
    h["odds_s"] = odds
    inv = 1.0 / odds
    h["q_s"] = inv / inv.groupby(h.race_id).transform("sum")
    h["pop_s"] = rank_in_race(h, "odds_s", ascending=True)
    h["p_s"] = h[src["p"]]
    h["ev_s"] = h.p_s * h.odds_s
    h["p_rank"] = rank_in_race(h, "p_s", ascending=False)
    h["ev_rank"] = rank_in_race(h, "ev_s", ascending=False)
    h["pre_rank"] = rank_in_race(h, "p_pre", ascending=False)
    h["drift"] = np.log(h.odds_s / h.k_kijun_odds.where(h.k_kijun_odds > 0))
    f = FORECAST.get(timing)
    if f and f["c"] in h:
        h["c_s"], h["m_s"], h["fo_s"] = h[f["c"]], h[f["m"]], h[f["fo"]]
        h["evf_s"] = h.c_s * h.fo_s  # 勝つ確率 × 勝った場合の予想確定オッズ
        h["evf_rank"] = rank_in_race(h, "evf_s", ascending=False)
    pl = PLACE.get(timing)
    if pl and pl["c"] in h:
        h["place_s"], h["c3_s"], h["k3_s"] = h[pl["price"]], h[pl["c"]], h[pl["k"]]
    for fcol, sfx in (("f_nm", "n"), ("f_wf", "w"), ("f_nw", "v")):  # 判断時点の市場 × 補正: p = softmax(log q_s + f)、期待値 = p × その時点のオッズ
        if fcol not in h:
            continue
        z = np.log(h.q_s) + h[fcol]
        e = np.exp(z - z.groupby(h.race_id).transform("max"))
        h[f"p{sfx}_s"] = e / e.groupby(h.race_id).transform("sum")
        h[f"ev{sfx}_s"] = h[f"p{sfx}_s"] * h.odds_s
        h[f"ev{sfx}_rank"] = rank_in_race(h, f"ev{sfx}_s", ascending=False)
    h["timing_s"] = timing
    for c in ("p_v5", "odds", "popularity"):  # 時点の列以外を使わせない(使えば NaN で選定が空になる)
        if c in h and timing != "final":
            h[c] = np.nan
    for c in LATER[timing] + RESULT_COLUMNS:  # その時点より後の列と結果は選定表から消す
        if c in h:
            h[c] = np.nan
    return h


def eligible_races(h: pd.DataFrame, timings: list[str]) -> set:
    """全時点で出走馬全員の価格がそろうレース(t10 は発走まで 30 分以上)=時点比較の共通レース。"""
    ok = pd.Series(True, index=h.race_id.unique())
    for t in timings:
        col = TIMINGS[t]["odds"]
        full = (h[col] > 0).groupby(h.race_id).all()
        ok &= full.reindex(ok.index).fillna(False)
        if t == "t10":
            lead = h.groupby("race_id").x_t10_min.first()
            ok &= lead.reindex(ok.index).ge(T10_MIN_LEAD).fillna(False)
        if t == "tyb":
            lead = h.groupby("race_id").x_tyb_min.first()
            ok &= lead.reindex(ok.index).between(*TYB_LEAD).fillna(False)
    return set(ok[ok].index)


def derive(h: pd.DataFrame, *, noise_sigma: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """選定用の派生列。close の価格は *_s 列(ノイズ模擬ではここだけが変わる)。"""
    h = h.copy()
    odds = h.odds.where(h.odds > 0)
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(len(h))
        odds = odds * np.exp(noise_sigma * z - noise_sigma**2 / 2)
    g = h.groupby("race_id", sort=False)
    h["odds_s"] = odds
    inv = 1.0 / odds
    h["q_s"] = inv / inv.groupby(h.race_id).transform("sum")
    h["pop_s"] = h.odds_s.groupby(h.race_id).rank(method="first")
    # v5 の p は確定オッズを入力にした OOS 予測。ノイズ時は p を固定し価格だけ動かす(楽観側の近似)
    h["ev_s"] = h.p_v5 * h.odds_s
    h["p_rank"] = g.p_v5.rank(method="first", ascending=False)
    h["ev_rank"] = h.ev_s.groupby(h.race_id).rank(method="first", ascending=False)
    # JRDB 前日(pre)
    for col, asc in (("k_idm", False), ("k_sogo_index", False), ("k_chokyo_index", False), ("k_info_index", False),
                     ("k_jockey_index", False), ("k_kyusha_index", False), ("k_gekiso_index", False),
                     ("k_manken_index", False), ("k_kijun_odds", True)):
        h[col.removeprefix("k_") + "_rank"] = g[col].rank(method="first", ascending=asc)
    kinv = 1.0 / h.k_kijun_odds.where(h.k_kijun_odds > 0)
    h["q_kijun"] = kinv / kinv.groupby(h.race_id).transform("sum")
    h["drift"] = np.log(h.odds_s / h.k_kijun_odds.where(h.k_kijun_odds > 0))
    h["is_flat"] = h.track_type.ne("障")
    return h


def period_of(dates: pd.Series) -> pd.Series:
    out = pd.Series("", index=dates.index)
    out[(dates >= D_START) & (dates <= D_END)] = "D"
    out[(dates >= V_START) & (dates <= V_END)] = "V"
    return out


# ---------------------------------------------------------------- bet builders

def single(sel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"race_id": sel.race_id.to_numpy(), "key": sel.horse_number.astype(int).astype(str).to_numpy()})


def combos(h: pd.DataFrame, rank_col: str, top: int, bet_type: str, *, mask=None, ascending=True) -> pd.DataFrame:
    """各レースで rank_col の上位 top 頭のボックス(馬連/ワイド/3連複は無順序・馬単/3連単は全順列)。"""
    d = h if mask is None else h[mask]
    d = d[d[rank_col].notna()].sort_values(["race_id", rank_col], ascending=[True, ascending])
    d = d.groupby("race_id", sort=False).head(top)
    k = 3 if bet_type in ("trio", "trifecta") else 2
    ordered = bet_type in ("exacta", "trifecta")
    rows = []
    for rid, nums in d.groupby("race_id", sort=False).horse_number:
        nums = [int(x) for x in nums]
        if len(nums) < k:
            continue
        gen = itertools.permutations(nums, k) if ordered else itertools.combinations(sorted(nums), k)
        rows.extend((rid, "-".join(map(str, c))) for c in gen)
    return pd.DataFrame(rows, columns=["race_id", "key"])


def formation(h: pd.DataFrame, axis_mask, partner_mask, bet_type: str) -> pd.DataFrame:
    """軸 1 頭 × 相手(無順序 2 頭券種: 馬連/ワイド)。"""
    axis = h[axis_mask][["race_id", "horse_number"]]
    part = h[partner_mask][["race_id", "horse_number"]]
    m = axis.merge(part, on="race_id", suffixes=("_a", "_b"))
    m = m[m.horse_number_a != m.horse_number_b]
    a, b = m.horse_number_a.astype(int), m.horse_number_b.astype(int)
    key = np.where(a < b, a.astype(str) + "-" + b.astype(str), b.astype(str) + "-" + a.astype(str))
    return pd.DataFrame({"race_id": m.race_id.to_numpy(), "key": key}).drop_duplicates()


# ---------------------------------------------------------------- settlement

def settle(bets: pd.DataFrame, bet_type: str, ex: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame(columns=["race_id", "race_date", "stake", "payout"])
    pay = ex[ex.bet_type.eq(bet_type)]
    sold = set(pay.race_id.unique())
    b = bets[bets.race_id.isin(sold)].drop_duplicates()
    b = b.merge(pay[["race_id", "key", "payout_yen"]], on=["race_id", "key"], how="left")
    b["payout"] = b.payout_yen.fillna(0.0)
    b["stake"] = 100.0
    b = b.merge(races[["race_id", "race_date"]], on="race_id", how="left")
    return b[["race_id", "race_date", "key", "stake", "payout"]]


# ---------------------------------------------------------------- metrics

def _boot(day_stake: np.ndarray, day_pay: np.ndarray, b: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(day_stake)
    idx = rng.integers(0, n, size=(b, n))
    return day_pay[idx].sum(1) / day_stake[idx].sum(1)


def metrics(s: pd.DataFrame, n_races_total: int, *, boot: int = 4000, seed: int = 20261211) -> dict:
    if s.empty or s.stake.sum() == 0:
        return {"n_bets": 0, "roi": None}
    stake, pay = s.stake.sum(), s.payout.sum()
    roi = pay / stake
    hits = s[s.payout > 0].payout.sort_values(ascending=False).to_numpy()
    day = s.groupby("race_date")[["stake", "payout"]].sum()
    br = _boot(day.stake.to_numpy(), day.payout.to_numpy(), boot, seed)
    se = float(br.std(ddof=1))
    z = (roi - 1.0) / se if se > 0 else 0.0
    p_one = 0.5 * math.erfc(z / math.sqrt(2))
    top10 = hits[:10].sum()
    return {
        "n_bets": int(len(s)),
        "n_races": int(s.race_id.nunique()),
        "coverage": s.race_id.nunique() / n_races_total,
        "n_days": int(len(day)),
        "n_hits": int(len(hits)),
        "hit_rate": len(hits) / len(s),
        "roi": float(roi),
        "ci_lo": float(np.quantile(br, 0.025)),
        "ci_hi": float(np.quantile(br, 0.975)),
        "se": se,
        "p_one_sided": float(p_one),
        "top5_share": float(hits[:5].sum() / pay) if pay > 0 else None,
        "roi_ex_top10": float((pay - top10) / stake),
        "profit_yen": float(pay - stake),
    }


def paired_diff(sa: pd.DataFrame, sb: pd.DataFrame, *, boot: int = 4000, seed: int = 20261211) -> dict:
    """同じ開催日で対にした ROI 差(a − b)。賭けの無い日は賭け金 0 として残す。"""
    da = sa.groupby("race_date")[["stake", "payout"]].sum()
    db = sb.groupby("race_date")[["stake", "payout"]].sum()
    days = da.index.union(db.index)
    da, db = da.reindex(days, fill_value=0.0), db.reindex(days, fill_value=0.0)
    if da.stake.sum() == 0 or db.stake.sum() == 0:
        return {"diff": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(boot, len(days)))
    a_s, a_p, b_s, b_p = (x.to_numpy() for x in (da.stake, da.payout, db.stake, db.payout))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = a_p[idx].sum(1) / a_s[idx].sum(1) - b_p[idx].sum(1) / b_s[idx].sum(1)
    diff = a_p.sum() / a_s.sum() - b_p.sum() / b_s.sum()
    return {"diff": float(diff), "ci_lo": float(np.nanquantile(d, 0.025)), "ci_hi": float(np.nanquantile(d, 0.975))}


def year_rois(s: pd.DataFrame) -> list[float | None]:
    out = []
    for a, b in V_YEARS:
        part = s[(s.race_date >= a) & (s.race_date <= b)]
        out.append(float(part.payout.sum() / part.stake.sum()) if part.stake.sum() > 0 else None)
    return out


MAX_POINTS_PER_RACE = 10
CLOSE_COLUMNS = ["odds", "popularity", "p_v5", "pred_odds", "finish_order", "result_status", "win_payout",
                 "place_payout", "odds_s", "q_s", "pop_s", "ev_s", "p_rank", "ev_rank", "drift"]


def verdict(m: dict, *, dev_roi: float | None, years: list, stress10: float | None, price_basis: str,
            m_cum: int) -> tuple[str, list[str]]:
    if not m.get("roi"):
        return "REJECT", ["no bets"]
    fails = []
    if m["roi"] <= 1.0:
        fails.append("ROI<=1")
    if m["p_one_sided"] >= 0.05 / max(m_cum, 1):
        fails.append(f"p>={0.05 / max(m_cum, 1):.2g}(Bonferroni M={m_cum})")
    if not all(y is not None and y > 1.0 for y in years):
        fails.append("not all 3 years >1")
    if m["coverage"] < 0.10:
        fails.append("coverage<10%")
    if m["n_hits"] < 100:
        fails.append("hits<100")
    if m["roi_ex_top10"] <= 1.0:
        fails.append("ex-top10<=1")
    if price_basis == "close" and (stress10 is None or stress10 <= 1.0):  # timed は時点そのものが価格の検証
        fails.append("noise0.10<=1")
    if dev_roi is None or dev_roi <= 1.0:
        fails.append("D<=1")
    if not fails:
        return "CANDIDATE", []
    watch = (m["roi"] > 1.0 and m["p_one_sided"] < 0.05 and m["coverage"] >= 0.05
             and sum(1 for y in years if y is not None and y > 1.0) >= 2)
    return ("WATCH" if watch else "REJECT"), fails


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
