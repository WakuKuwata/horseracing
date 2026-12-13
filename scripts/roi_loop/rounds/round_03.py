"""ラウンド 3(2026-12-11): 前日情報だけのモデル p_pre(pre_model.py)と、ラウンド 2 で V に 100% 超が出た 2 族の D 側の詰め。

p_pre は D 後半(2017〜2023-11)と V だけに値がある(D 前半は予測しない)= p_pre の型の D 回収率は 2017〜2023 の値。
ラウンド 2 の学び: 市場混合 EV(E14)と「モデル 1 位軸 × 割安相手の馬連」(X14)だけが V で 100% 超。
ただし V を見て作った派生なので新しい検定として数え、D の足切りを必須にする。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import PANEL, Pattern, combos, formation, single  # noqa: E402

ROUND = 3
_PPRE = pd.read_parquet(PANEL / "p_pre.parquet")


def with_pre(h):
    d = h.merge(_PPRE, on=["race_id", "horse_id"], how="left")
    d.index = h.index
    d["pre_rank"] = d.groupby("race_id").p_pre.rank(method="first", ascending=False)
    d["ev_pre_kijun"] = d.p_pre * d.k_kijun_odds  # 前日に計算できる期待値(基準オッズで換算)
    d["ev_pre_close"] = d.p_pre * d.odds_s  # 確定オッズで換算(close)
    return d


def W(mask_fn):
    return lambda h: (lambda d: single(d[mask_fn(d)]))(with_pre(h))


def mix_ev(h, a):
    lp = a * np.log(h.q_s) + (1 - a) * np.log(h.p_v5)
    w = np.exp(lp)
    return w / w.groupby(h.race_id).transform("sum") * h.odds_s


PATTERNS = [
    Pattern("C01_win_fav_r3", "対照", "単勝 1 番人気(再現)", "close", "win", W(lambda h: h.pop_s == 1), control=True),

    # 前日情報だけ(pre)
    Pattern("P01_win_preEVk1.2", "前日モデル", "前日モデル勝率 × 基準オッズ > 1.2(前日に買える期待値)", "pre", "win",
            W(lambda h: h.ev_pre_kijun > 1.2)),
    Pattern("P02_win_preEVk1.1_cap30", "前日モデル", "前日期待値 > 1.1 かつ基準 30 倍未満", "pre", "win",
            W(lambda h: (h.ev_pre_kijun > 1.1) & (h.k_kijun_odds < 30))),
    Pattern("P03_win_pretop_kpop3plus", "前日モデル", "前日モデル 1 位が基準人気 3 位以下", "pre", "win",
            W(lambda h: (h.pre_rank == 1) & (h.k_kijun_popularity >= 3))),
    Pattern("P04_place_pretop_kplace1.8", "前日モデル", "前日モデル 1 位で基準複勝 1.8 倍以上の複勝", "pre", "place",
            W(lambda h: (h.pre_rank == 1) & (h.k_kijun_place_odds >= 1.8))),
    Pattern("P05_quinella_pre12", "前日モデル", "馬連 前日モデル 1-2 位の 1 点", "pre", "quinella",
            lambda h: combos(with_pre(h), "pre_rank", 2, "quinella")),
    Pattern("P06_wide_pre1_x_pre2to4", "前日モデル", "ワイド 前日モデル 1 位軸 × 2〜4 位(3 点)", "pre", "wide",
            lambda h: (lambda d: formation(d, d.pre_rank == 1, d.pre_rank.between(2, 4), "wide"))(with_pre(h))),
    # 前日モデル × 確定オッズ(close)
    Pattern("P11_win_preEVc1.15", "前日モデル", "前日モデル勝率 × 確定オッズ > 1.15(当日売れなかった前日評価馬)", "close", "win",
            W(lambda h: h.ev_pre_close > 1.15)),
    Pattern("P12_win_preEVc1.05_v5EV1.05", "合議", "前日モデルと v5 の両方で期待値 > 1.05", "close", "win",
            W(lambda h: (h.ev_pre_close > 1.05) & (h.ev_s > 1.05))),
    # ラウンド 2 の 2 族を D で詰めたもの(V を見た後の派生)
    Pattern("E21_win_mixev0.5_1.1", "モデル期待値", "市場混合を 5:5 にした EV>1.1(より強く削る)", "close", "win",
            W(lambda h: mix_ev(h, 0.5) > 1.1)),
    Pattern("E22_win_mixev0.3_1.1_cap50", "モデル期待値", "市場混合 3:7 EV>1.1・50 倍未満(大穴の 1 発依存を外す)", "close", "win",
            W(lambda h: (mix_ev(h, 0.3) > 1.1) & (h.odds_s < 50))),
    Pattern("X21_quinella_ptop_x_mixev", "券種", "馬連 モデル 1 位軸 × 市場混合 EV>1.05 の相手(4 頭まで)", "close", "quinella",
            lambda h: (lambda d: formation(d, d.p_rank == 1, (d._mev > 1.05) & (d.p_rank > 1) & (d._mevr <= 4), "quinella"))(
                h.assign(_mev=mix_ev(h, 0.3), _mevr=mix_ev(h, 0.3).groupby(h.race_id).rank(method="first", ascending=False)))),
    Pattern("X22_quinella_ptop_x_ev1.1_pre", "合議", "馬連 モデル 1 位軸 × EV>1.1 かつ前日モデル上位 5 位の相手", "close", "quinella",
            lambda h: (lambda d: formation(d, d.p_rank == 1, (d.ev_s > 1.1) & (d.ev_rank <= 4) & (d.p_rank > 1) & (d.pre_rank <= 5),
                                           "quinella"))(with_pre(h))),
]
