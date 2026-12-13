"""ラウンド 4(2026-12-11): 時点の軸。ラウンド 1〜3 の主要な型を 前日 / 当日 10 時 / 確定 の 3 時点で採点する。

利用者の要望: 発走 x 分前で買い目が変わるので、時点ごとに回収率の高いものを検証したい。
各時点で、価格(odds_s・q_s・pop_s)と v5 の勝率(p_s・その時点のオッズで再予測)が入れ替わる。前日モデル p_pre は時点によらない。
v5 は 15 seed 平均(ラウンド 1〜3 の seed 1 単体から変更)。精算は公式払戻。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Pattern, combos, formation, single  # noqa: E402

ROUND = 4
TIMINGS = ["prev", "t10", "final"]


def W(mask_fn):
    return lambda h: single(h[mask_fn(h)])


def mix_ev(h, a=0.3):
    w = np.exp(a * np.log(h.q_s) + (1 - a) * np.log(h.p_s))
    return w / w.groupby(h.race_id).transform("sum") * h.odds_s


PATTERNS = [
    Pattern("T_C01_win_fav", "対照", "単勝 1 番人気(時点ごとの 1 番人気)", "timed", "win", W(lambda h: h.pop_s == 1), control=True),
    Pattern("T_M03_win_odds6_21", "市場構造", "6〜21 倍帯", "timed", "win", W(lambda h: h.odds_s.between(6, 21))),
    Pattern("T_E01_win_ev1.0_cap21", "モデル期待値", "v5 期待値>1.0・21 倍未満", "timed", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.odds_s < 21))),
    Pattern("T_E02_win_ev1.2_20to40", "モデル期待値", "v5 期待値>1.2 × 20〜40 倍(過去に残った細胞)", "timed", "win",
            W(lambda h: (h.ev_s > 1.2) & h.odds_s.between(20, 40))),
    Pattern("T_E04_win_evtop_ge1", "モデル期待値", "レース内 v5 期待値 1 位を 1.0 超の時だけ", "timed", "win",
            W(lambda h: (h.ev_rank == 1) & (h.ev_s > 1.0))),
    Pattern("T_E11_win_ev1.2_6to40", "モデル期待値", "v5 期待値>1.2 × 6〜40 倍", "timed", "win",
            W(lambda h: (h.ev_s > 1.2) & h.odds_s.between(6, 40))),
    Pattern("T_E14_win_mixev1.1", "モデル期待値", "市場と 3:7 で混ぜた期待値>1.1", "timed", "win",
            W(lambda h: mix_ev(h) > 1.1)),
    Pattern("T_P01_win_preEV1.2", "前日モデル", "前日モデル勝率 × その時点のオッズ > 1.2", "timed", "win",
            W(lambda h: h.p_pre * h.odds_s > 1.2)),
    Pattern("T_P02_win_preEV1.1_cap30", "前日モデル", "前日モデル勝率 × その時点のオッズ > 1.1・30 倍未満", "timed", "win",
            W(lambda h: (h.p_pre * h.odds_s > 1.1) & (h.odds_s < 30))),
    Pattern("T_X02_quinella_p12", "券種", "馬連 v5 勝率 1-2 位の 1 点", "timed", "quinella",
            lambda h: combos(h, "p_rank", 2, "quinella")),
    Pattern("T_X14_quinella_ptop_x_ev1.1", "券種", "馬連 v5 1 位軸 × 期待値>1.1 の相手(期待値上位 4 頭)", "timed", "quinella",
            lambda h: formation(h, h.p_rank == 1, (h.ev_s > 1.1) & (h.ev_rank <= 4) & (h.p_rank > 1), "quinella")),
    Pattern("T_X21_quinella_ptop_x_mixev", "券種", "馬連 v5 1 位軸 × 市場混合期待値>1.05 の相手(4 頭まで)", "timed", "quinella",
            lambda h: (lambda m: formation(h, h.p_rank == 1, (m > 1.05) & (h.p_rank > 1)
                                           & (m.groupby(h.race_id).rank(method="first", ascending=False) <= 4), "quinella"))(mix_ev(h))),
]
