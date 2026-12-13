"""ラウンド 7(2026-12-11): 複勝・ワイド(資料 win-market-odds-20261211 の続き・確定市場を物差しにした検証の購入側)。

時点: 直前(JRDB TYB・発走 3〜30 分前)/ 確定(参照)。8 頭以上のレースだけ(複勝が 3 着まで払う)。
- 複勝の価格はその時点の複勝オッズの下限(直前は TYB、確定は SED の確定複勝下限)。精算は公式の複勝配当。
- 3 着以内確率・組確率は place_wide_study.py が D(2023-01〜11-08)で決めたロジスティック
  (c = 単勝市場の Harville + 複勝市場 + 前日モデル、k = 市場だけ)。
- ワイドの価格は単勝市場からの推定(0.775 ÷ 組確率・λ 0.75/0.70)。市場だけの確率で期待値を作ると
  ほぼ一定(0.775 前後)になる循環があるので(Codex)、主比較は「前日モデルを足した組確率 ÷ 市場だけの組確率」の上位。
- 前日モデル p_pre は JRDB の基準オッズ(前日の予想オッズ)を含む。投票プールのオッズは使っていない。
- V を見る前に型を固定(既読期間の探索採点)。1 レース 10 点まで。
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core as C  # noqa: E402
from core import Pattern, single  # noqa: E402

ROUND = 7
TIMINGS = ["tyb", "final"]
_PAIRS = None


def pairs(h: pd.DataFrame) -> pd.DataFrame:
    """選定表の時点の組の表(市場+モデル pcp・市場だけ pkp・推定価格 est)。その時点の列だけを読む。"""
    global _PAIRS
    if _PAIRS is None:
        _PAIRS = pd.read_parquet(C.PANEL / "place_wide_pair.parquet")
    t = h.timing_s.iloc[0]
    d = _PAIRS[["race_id", "key", f"pcp_{t}", f"pkp_{t}", f"est_wide_{t}"]]
    d = d[d.race_id.isin(set(h.race_id[h.odds_s.notna()]))]
    return d.set_axis(["race_id", "key", "pcp", "pkp", "est"], axis=1)


def top_pairs(score, mask_fn, k=10):
    def sel(h):
        d = pairs(h)
        d = d[mask_fn(d)]
        d = d.assign(s=score(d)).sort_values(["race_id", "s", "key"], ascending=[True, False, True])
        return d.groupby("race_id", sort=False).head(k)[["race_id", "key"]]
    return sel


def P(mask_fn):
    return lambda h: single(h[h.c3_s.notna() & mask_fn(h)])


PATTERNS = [
    Pattern("R7_C01_place_fav", "対照", "複勝 1 番人気(時点ごと・8 頭以上)", "timed", "place",
            lambda h: single(h[(h.pop_s == 1) & h.c3_s.notna()]), control=True),
    Pattern("R7_P01_place_ev1.0", "複勝", "3 着以内確率(市場+前日モデル)× 複勝オッズ下限 > 1.0", "timed", "place",
            P(lambda h: h.c3_s * h.place_s > 1.0)),
    Pattern("R7_P02_place_ev1.1", "複勝", "3 着以内確率(市場+前日モデル)× 複勝オッズ下限 > 1.1", "timed", "place",
            P(lambda h: h.c3_s * h.place_s > 1.1)),
    Pattern("R7_P03_place_mkt_ev1.0", "複勝(市場だけ)", "3 着以内確率(市場だけ)× 複勝オッズ下限 > 1.0(前日モデルを使わない対照)", "timed", "place",
            P(lambda h: h.k3_s * h.place_s > 1.0)),
    Pattern("R7_W01_wide_ev1.0", "ワイド", "組確率(市場+前日モデル)× 推定ワイド価格 > 1.0 の上位 10 組", "timed", "wide",
            top_pairs(lambda d: d.pcp * d.est, lambda d: d.pcp * d.est > 1.0)),
    Pattern("R7_W02_wide_ev1.2", "ワイド", "組確率(市場+前日モデル)× 推定ワイド価格 > 1.2 の上位 10 組", "timed", "wide",
            top_pairs(lambda d: d.pcp * d.est, lambda d: d.pcp * d.est > 1.2)),
    Pattern("R7_W03_wide_ratio1.2", "ワイド", "組確率 前日モデルあり ÷ 市場だけ ≥ 1.2 の上位 10 組(価格を使わない比較)", "timed", "wide",
            top_pairs(lambda d: d.pcp / d.pkp, lambda d: d.pcp / d.pkp >= 1.2)),
    Pattern("R7_W04_wide_mkt_ev1.0", "ワイド(市場だけ)", "組確率(市場だけ)× 推定ワイド価格 > 1.0 の上位 10 組(λ の違いだけが残る参照)", "timed", "wide",
            top_pairs(lambda d: d.pkp * d.est, lambda d: d.pkp * d.est > 1.0)),
]
