"""ラウンド 1: 角度を広く散らした最初の提案(2026-12-11)。

角度: 対照 / 市場構造 / モデル期待値(v5) / JRDB 前日指数 / JRDB 基準オッズとの乖離 / 券種 / レース条件 / 合議。
pre = 前日の KYI(指数・基準オッズ)と出走表だけで選ぶ。close = 確定オッズや v5 p(確定オッズ入力)で選ぶ=参考扱い。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Pattern, combos, formation, single  # noqa: E402

ROUND = 1


def W(mask_fn):
    return lambda h: single(h[mask_fn(h)])


flat = lambda h: h.is_flat  # noqa: E731

PATTERNS = [
    # ---- 対照(判定しない・基準の再現)
    Pattern("C01_win_fav", "対照", "単勝 1 番人気(既知帯 ≈79%)", "close", "win", W(lambda h: h.pop_s == 1), control=True),
    Pattern("C02_win_all", "対照", "単勝 全馬(≈控除後 75〜80%)", "close", "win", W(lambda h: h.odds_s > 0), control=True),
    Pattern("C03_place_fav", "対照", "複勝 1 番人気(既知 ≈85%)", "close", "place", W(lambda h: h.pop_s == 1), control=True),
    Pattern("C04_win_kijun_fav", "対照", "単勝 基準人気 1 位(前日の本命)", "pre", "win",
            W(lambda h: h.k_kijun_popularity == 1), control=True),

    # ---- 市場構造(close)
    Pattern("M01_win_pop2_3", "市場構造", "2〜3 番人気は 1 番人気より過小評価されやすい", "close", "win",
            W(lambda h: h.pop_s.isin([2, 3]))),
    Pattern("M02_place_pop1_odds_ge2", "市場構造", "1 番人気が 2 倍以上(抜けた本命不在)の複勝は配当が厚い", "close", "place",
            W(lambda h: (h.pop_s == 1) & (h.odds_s >= 2.0))),
    Pattern("M03_win_odds6_21", "市場構造", "6〜21 倍帯は過去最良の帯(≈82%)。上積みが残るか", "close", "win",
            W(lambda h: h.odds_s.between(6, 21))),

    # ---- モデル期待値(v5・close)
    Pattern("E01_win_ev1.0_cap21", "モデル期待値", "期待回収率>100% かつ 21 倍未満(本番の上限つき方策)", "close", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.odds_s < 21))),
    Pattern("E02_win_ev1.2_20to40", "モデル期待値", "過去に唯一残った細胞: 期待回収率>120% × 20〜40 倍", "close", "win",
            W(lambda h: (h.ev_s > 1.2) & h.odds_s.between(20, 40))),
    Pattern("E03_win_ev1.1", "モデル期待値", "期待回収率>110% 全オッズ", "close", "win", W(lambda h: h.ev_s > 1.1)),
    Pattern("E04_win_evtop_ge1", "モデル期待値", "レース内で期待回収率 1 位の馬を、1.0 を超える時だけ 1 点", "close", "win",
            W(lambda h: (h.ev_rank == 1) & (h.ev_s > 1.0))),
    Pattern("E05_place_ptop_notfav", "モデル期待値", "モデル 1 位が市場 1 番人気でない時、その馬の複勝", "close", "place",
            W(lambda h: (h.p_rank == 1) & (h.pop_s > 1))),
    Pattern("E06_win_ev1.0_odds5_15", "モデル期待値", "中位オッズ 5〜15 倍で期待回収率>100%", "close", "win",
            W(lambda h: (h.ev_s > 1.0) & h.odds_s.between(5, 15))),

    # ---- JRDB 前日指数(pre)
    Pattern("J01_win_idm1", "JRDB指数", "IDM 1 位の単勝(JRDB の能力指数は市場より先行するか)", "pre", "win",
            W(lambda h: h.idm_rank == 1)),
    Pattern("J02_win_sogo1_kpop3plus", "JRDB指数", "総合指数 1 位なのに基準人気 3 位以下=前日の市場見立てより強い", "pre", "win",
            W(lambda h: (h.sogo_index_rank == 1) & (h.k_kijun_popularity >= 3))),
    Pattern("J03_place_idm1_kpop4plus", "JRDB指数", "IDM 1 位で基準人気 4 位以下の複勝", "pre", "place",
            W(lambda h: (h.idm_rank == 1) & (h.k_kijun_popularity >= 4))),
    Pattern("J04_win_gekiso1_k10to50", "JRDB指数", "激走指数 1 位 × 基準 10〜50 倍(穴の激走)", "pre", "win",
            W(lambda h: (h.k_gekiso_rank == 1) & h.k_kijun_odds.between(10, 50))),
    Pattern("J05_win_info1_kpop2plus", "JRDB指数", "情報指数 1 位(厩舎情報)で基準人気 2 位以下", "pre", "win",
            W(lambda h: (h.info_index_rank == 1) & (h.k_kijun_popularity >= 2))),
    Pattern("J06_win_chokyo1_kpop4plus", "JRDB指数", "調教指数 1 位で基準人気 4 位以下(調教の好調を市場が見落とす)", "pre", "win",
            W(lambda h: (h.chokyo_index_rank == 1) & (h.k_kijun_popularity >= 4))),
    Pattern("J07_place_sogo1_kplace2", "JRDB指数", "総合指数 1 位で基準複勝オッズ 2.0 倍以上の複勝", "pre", "place",
            W(lambda h: (h.sogo_index_rank == 1) & (h.k_kijun_place_odds >= 2.0))),
    Pattern("J08_win_honmei_most_kpop2plus", "JRDB指数", "JRDB 本紙◎(特定情報◎最多)が基準人気 2 位以下", "pre", "win",
            W(lambda h: (h.k_tokutei_honmei > 0)
              & (h.k_tokutei_honmei == h.groupby("race_id").k_tokutei_honmei.transform("max"))
              & (h.k_kijun_popularity >= 2))),
    Pattern("J09_win_manken1_k20plus", "JRDB指数", "万券指数 1 位 × 基準 20 倍以上", "pre", "win",
            W(lambda h: (h.manken_index_rank == 1) & (h.k_kijun_odds >= 20))),
    Pattern("J10_win_idm_gap", "JRDB指数", "IDM 1 位が 2 位に 5 以上差 = 能力が抜けている", "pre", "win",
            W(lambda h: (h.idm_rank == 1)
              & (h.k_idm - h.groupby("race_id").k_idm.transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else s.max()) >= 5))),

    # ---- JRDB 基準オッズとの乖離(close: 確定オッズを見る)
    Pattern("K01_win_drift_out_idm3", "基準オッズ乖離", "前日基準より 1.5 倍以上売れなかった IDM 上位 3 頭(過度な見放し)", "close", "win",
            W(lambda h: (h.drift > 0.405) & (h.idm_rank <= 3))),
    Pattern("K02_win_steam_5to30", "基準オッズ乖離", "前日基準の 2/3 以下まで売れた 5〜30 倍(当日の賢い金に乗る)", "close", "win",
            W(lambda h: (h.drift < -0.405) & h.odds_s.between(5, 30))),
    Pattern("K03_place_steam_pop1", "基準オッズ乖離", "前日基準より売れて 1 番人気になった馬の複勝", "close", "place",
            W(lambda h: (h.drift < -0.2) & (h.pop_s == 1))),

    # ---- 券種(組合せ)
    Pattern("X01_wide_idm12", "券種", "ワイド IDM 1-2 位の 1 点", "pre", "wide",
            lambda h: combos(h, "idm_rank", 2, "wide")),
    Pattern("X02_quinella_p12", "券種", "馬連 モデル 1-2 位の 1 点", "close", "quinella",
            lambda h: combos(h, "p_rank", 2, "quinella")),
    Pattern("X03_trio_p123", "券種", "3連複 モデル上位 3 頭の 1 点", "close", "trio",
            lambda h: combos(h, "p_rank", 3, "trio")),
    Pattern("X04_trio_sogo_box4", "券種", "3連複 総合指数上位 4 頭ボックス(4 点)", "pre", "trio",
            lambda h: combos(h, "sogo_index_rank", 4, "trio")),
    Pattern("X05_wide_ptop_x_ev", "券種", "ワイド モデル 1 位軸 × 期待回収率>100% の相手", "close", "wide",
            lambda h: formation(h, h.p_rank == 1, (h.ev_s > 1.0) & (h.p_rank > 1) & (h.ev_rank <= 4), "wide")),
    Pattern("X06_quinella_idm1_x_kpop2to6", "券種", "馬連 IDM 1 位軸 × 基準人気 2〜6 位(5 点以内)", "pre", "quinella",
            lambda h: formation(h, h.idm_rank == 1, h.k_kijun_popularity.between(2, 6) & (h.idm_rank > 1), "quinella")),
    Pattern("X07_exacta_p1_to_p23", "券種", "馬単 モデル 1 位 → 2・3 位(2 点)", "close", "exacta",
            lambda h: formation_ordered(h)),

    # ---- レース条件 × 期待値(close)
    Pattern("R01_win_ev1.0_cap21_maiden", "レース条件", "新馬・未勝利は情報が薄く市場が粗い", "close", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.odds_s < 21) & h.race_class.isin(["新馬", "未勝利"]))),
    Pattern("R02_win_ev1.0_cap21_small", "レース条件", "10 頭以下の少頭数は売上が薄く歪みやすい", "close", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.odds_s < 21) & (h.field_size <= 10))),
    Pattern("R03_win_ev1.0_cap21_heavy", "レース条件", "重・不良は能力表が崩れ市場が追いつかない", "close", "win",
            W(lambda h: (h.ev_s > 1.0) & (h.odds_s < 21) & h.going.isin(["重", "不"]))),
    Pattern("R04_win_idm1_dirt_kpop2plus", "レース条件", "ダートは能力どおり決まりやすい: IDM 1 位 × 基準人気 2 位以下", "pre", "win",
            W(lambda h: (h.idm_rank == 1) & (h.track_type == "ダ") & (h.k_kijun_popularity >= 2))),

    # ---- 合議
    Pattern("G01_win_consensus_odds3", "合議", "モデル 1 位 = IDM 1 位 = 総合指数 1 位で 3 倍以上", "close", "win",
            W(lambda h: (h.p_rank == 1) & (h.idm_rank == 1) & (h.sogo_index_rank == 1) & (h.odds_s >= 3))),
    Pattern("G02_place_idm1_sogo1_notkfav", "合議", "IDM・総合指数とも 1 位で基準人気 2 位以下の複勝", "pre", "place",
            W(lambda h: (h.idm_rank == 1) & (h.sogo_index_rank == 1) & (h.k_kijun_popularity >= 2))),
]


def formation_ordered(h):
    import pandas as pd

    a = h[h.p_rank == 1][["race_id", "horse_number"]]
    b = h[h.p_rank.isin([2, 3])][["race_id", "horse_number"]]
    m = a.merge(b, on="race_id", suffixes=("_a", "_b"))
    key = m.horse_number_a.astype(int).astype(str) + "-" + m.horse_number_b.astype(int).astype(str)
    return pd.DataFrame({"race_id": m.race_id.to_numpy(), "key": key.to_numpy()})
