# ラウンド 1 の結果

- ラウンド定義の sha256: `5bc2cb8de313b220`(V の採点前に凍結)
- 検証 V: 2023-11-09〜2026-11-08 の 10,383 レース / 開発 D: 2010-01-01〜2023-11-08 の 47,879 レース
- 累積の検定本数 M = 2(D で 100% 超の足切りを通った非対照の型だけを数える・Bonferroni の片側水準 0.025)
- 精算の自己検査: 勝馬の単勝払戻と確定オッズ×100 の相対差 中央値 0.0000・払戻のあるレース 100.00%

| 判定 | パターン | 角度 | 券種 | 価格 | V 回収率 [95%] | 年別 (Y1/Y2/Y3) | 賭け数 | 購入レース(被覆) | 的中 | 上位10除く | ノイズ0.1/0.2 | D 回収率 | 落ちた条件 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REJECT | E02_win_ev1.2_20to40 | モデル期待値 | win | close | 114.4% [72%, 157%] | 101%/150%/94% | 602 | 555 (5%) | 25 | 58.1% | 92%/87% | 107.0% | p>=0.025(Bonferroni M=2)・not all 3 years >1・coverage<10%・hits<100・ex-top10<=1・noise0.10<=1 |
| REJECT | E04_win_evtop_ge1 | モデル期待値 | win | close | 95.8% [83%, 109%] | 77%/98%/112% | 6,278 | 6,278 (60%) | 532 | 83.1% | 91%/87% | 98.3% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | R03_win_ev1.0_cap21_heavy | レース条件 | win | close | 95.1% [73%, 119%] | 83%/72%/131% | 666 | 459 (4%) | 68 | 66.2% | 85%/81% | 101.1% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・coverage<10%・hits<100・ex-top10<=1・noise0.10<=1 |
| REJECT | K02_win_steam_5to30 | 基準オッズ乖離 | win | close | 94.1% [86%, 102%] | 93%/86%/102% | 6,010 | 4,304 (41%) | 584 | 89.6% | — | 85.0% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E01_win_ev1.0_cap21 | モデル期待値 | win | close | 91.7% [85%, 98%] | 88%/92%/96% | 6,800 | 4,798 (46%) | 803 | 88.7% | — | 97.1% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E03_win_ev1.1 | モデル期待値 | win | close | 90.0% [77%, 104%] | 89%/83%/98% | 5,305 | 3,658 (35%) | 326 | 74.2% | — | 99.4% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | K03_place_steam_pop1 | 基準オッズ乖離 | place | close | 89.4% [88%, 91%] | 89%/87%/92% | 5,328 | 5,328 (51%) | 3,818 | 88.9% | — | 85.8% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E06_win_ev1.0_odds5_15 | モデル期待値 | win | close | 88.5% [81%, 97%] | 85%/97%/84% | 4,174 | 3,320 (32%) | 412 | 85.0% | — | 98.0% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | X05_wide_ptop_x_ev | 券種 | wide | close | 88.4% [82%, 95%] | 88%/93%/84% | 10,852 | 6,045 (58%) | 1,329 | 83.1% | — | 90.5% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | E05_place_ptop_notfav | モデル期待値 | place | close | 88.3% [84%, 93%] | 88%/86%/91% | 1,354 | 1,354 (13%) | 722 | 86.0% | — | 87.2% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | X02_quinella_p12 | 券種 | quinella | close | 87.7% [83%, 92%] | 88%/88%/87% | 10,004 | 10,004 (96%) | 1,691 | 85.2% | — | 83.1% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | R01_win_ev1.0_cap21_maiden | レース条件 | win | close | 86.0% [76%, 96%] | 86%/88%/83% | 2,926 | 2,052 (20%) | 324 | 79.3% | — | 99.4% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | G02_place_idm1_sogo1_notkfav | 合議 | place | pre | 84.9% [82%, 88%] | 82%/87%/86% | 2,880 | 2,880 (28%) | 1,506 | 83.1% | — | 85.2% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | J08_win_honmei_most_kpop2plus | JRDB指数 | win | pre | 83.8% [78%, 90%] | 80%/84%/87% | 4,079 | 3,353 (32%) | 811 | 80.1% | — | 86.1% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | J10_win_idm_gap | JRDB指数 | win | pre | 83.6% [77%, 91%] | 76%/82%/93% | 1,692 | 1,692 (16%) | 691 | 78.6% | — | 82.5% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | M02_place_pop1_odds_ge2 | 市場構造 | place | close | 83.3% [82%, 85%] | 84%/83%/83% | 7,834 | 7,834 (75%) | 4,707 | 83.0% | — | 82.3% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | J05_win_info1_kpop2plus | JRDB指数 | win | pre | 82.6% [76%, 89%] | 85%/86%/77% | 3,180 | 3,180 (31%) | 641 | 78.1% | — | 81.9% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | J07_place_sogo1_kplace2 | JRDB指数 | place | pre | 82.4% [74%, 91%] | 76%/86%/87% | 737 | 737 (7%) | 274 | 75.4% | — | 81.8% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・coverage<10%・ex-top10<=1・D<=1 |
| REJECT | X03_trio_p123 | 券種 | trio | close | 82.4% [76%, 89%] | 83%/87%/77% | 10,004 | 10,004 (96%) | 931 | 77.9% | — | 85.2% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | J02_win_sogo1_kpop3plus | JRDB指数 | win | pre | 82.4% [71%, 95%] | 76%/98%/74% | 1,317 | 1,317 (13%) | 215 | 70.9% | — | 79.6% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | R04_win_idm1_dirt_kpop2plus | レース条件 | win | pre | 82.1% [73%, 91%] | 73%/85%/88% | 2,356 | 2,356 (23%) | 441 | 75.4% | — | 84.1% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | J03_place_idm1_kpop4plus | JRDB指数 | place | pre | 81.5% [75%, 88%] | 77%/82%/86% | 1,637 | 1,637 (16%) | 525 | 76.3% | — | 82.1% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | X07_exacta_p1_to_p23 | 券種 | exacta | close | 80.6% [76%, 85%] | 82%/81%/79% | 20,008 | 10,004 (96%) | 1,615 | 78.6% | — | 80.6% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | J01_win_idm1 | JRDB指数 | win | pre | 80.0% [76%, 84%] | 77%/85%/79% | 10,383 | 10,383 (100%) | 2,837 | 77.3% | — | 81.1% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | X01_wide_idm12 | 券種 | wide | pre | 79.8% [76%, 84%] | 74%/85%/80% | 10,383 | 10,383 (100%) | 2,614 | 76.0% | — | 79.5% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | G01_win_consensus_odds3 | 合議 | win | close | 79.6% [70%, 89%] | 77%/88%/74% | 924 | 924 (9%) | 212 | 74.1% | — | 85.5% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・coverage<10%・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | M03_win_odds6_21 | 市場構造 | win | close | 78.9% [76%, 81%] | 80%/76%/80% | 39,920 | 10,283 (99%) | 2,963 | 78.3% | — | 83.0% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | R02_win_ev1.0_cap21_small | レース条件 | win | close | 78.8% [63%, 95%] | 73%/61%/104% | 723 | 572 (6%) | 102 | 58.9% | — | 95.3% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・coverage<10%・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | J04_win_gekiso1_k10to50 | JRDB指数 | win | pre | 78.2% [62%, 96%] | 77%/83%/75% | 2,590 | 2,561 (25%) | 114 | 59.0% | — | 89.4% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | M01_win_pop2_3 | 市場構造 | win | close | 78.2% [76%, 81%] | 78%/80%/77% | 20,766 | 10,383 (100%) | 3,433 | 77.5% | — | 79.7% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | J06_win_chokyo1_kpop4plus | JRDB指数 | win | pre | 76.4% [50%, 107%] | 56%/56%/107% | 273 | 273 (3%) | 32 | 38.6% | — | 83.8% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・coverage<10%・hits<100・ex-top10<=1・D<=1 |
| REJECT | X06_quinella_idm1_x_kpop2to6 | 券種 | quinella | pre | 76.0% [73%, 79%] | 77%/76%/75% | 47,025 | 10,383 (100%) | 3,260 | 73.4% | — | 77.7% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | X04_trio_sogo_box4 | 券種 | trio | pre | 75.2% [71%, 80%] | 76%/78%/72% | 41,532 | 10,383 (100%) | 2,074 | 71.1% | — | 74.7% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・D<=1 |
| REJECT | K01_win_drift_out_idm3 | 基準オッズ乖離 | win | close | 73.2% [62%, 86%] | 83%/68%/70% | 4,122 | 3,635 (35%) | 229 | 60.7% | — | 81.7% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・ex-top10<=1・noise0.10<=1・D<=1 |
| REJECT | J09_win_manken1_k20plus | JRDB指数 | win | pre | 70.8% [49%, 96%] | 47%/91%/74% | 1,888 | 1,888 (18%) | 48 | 39.8% | — | 79.4% | ROI<=1・p>=0.025(Bonferroni M=2)・not all 3 years >1・hits<100・ex-top10<=1・D<=1 |
| CONTROL | C03_place_fav | 対照 | place | close | 85.2% [84%, 86%] | 86%/84%/85% | 10,383 | 10,383 (100%) | 6,811 | 85.0% | — | 83.7% |  |
| CONTROL | C01_win_fav | 対照 | win | close | 79.0% [77%, 81%] | 79%/79%/78% | 10,383 | 10,383 (100%) | 3,503 | 78.5% | — | 77.9% |  |
| CONTROL | C04_win_kijun_fav | 対照 | win | pre | 76.4% [74%, 79%] | 77%/75%/77% | 10,350 | 10,350 (100%) | 3,271 | 75.6% | — | 77.9% |  |
| CONTROL | C02_win_all | 対照 | win | close | 71.6% [69%, 74%] | 69%/72%/73% | 142,500 | 10,383 (100%) | 10,397 | 69.5% | — | 72.5% |  |

## 仮説

- **C01_win_fav**: 単勝 1 番人気(既知帯 ≈79%)
- **C02_win_all**: 単勝 全馬(≈控除後 75〜80%)
- **C03_place_fav**: 複勝 1 番人気(既知 ≈85%)
- **C04_win_kijun_fav**: 単勝 基準人気 1 位(前日の本命)
- **M01_win_pop2_3**: 2〜3 番人気は 1 番人気より過小評価されやすい
- **M02_place_pop1_odds_ge2**: 1 番人気が 2 倍以上(抜けた本命不在)の複勝は配当が厚い
- **M03_win_odds6_21**: 6〜21 倍帯は過去最良の帯(≈82%)。上積みが残るか
- **E01_win_ev1.0_cap21**: 期待回収率>100% かつ 21 倍未満(本番の上限つき方策)
- **E02_win_ev1.2_20to40**: 過去に唯一残った細胞: 期待回収率>120% × 20〜40 倍
- **E03_win_ev1.1**: 期待回収率>110% 全オッズ
- **E04_win_evtop_ge1**: レース内で期待回収率 1 位の馬を、1.0 を超える時だけ 1 点
- **E05_place_ptop_notfav**: モデル 1 位が市場 1 番人気でない時、その馬の複勝
- **E06_win_ev1.0_odds5_15**: 中位オッズ 5〜15 倍で期待回収率>100%
- **J01_win_idm1**: IDM 1 位の単勝(JRDB の能力指数は市場より先行するか)
- **J02_win_sogo1_kpop3plus**: 総合指数 1 位なのに基準人気 3 位以下=前日の市場見立てより強い
- **J03_place_idm1_kpop4plus**: IDM 1 位で基準人気 4 位以下の複勝
- **J04_win_gekiso1_k10to50**: 激走指数 1 位 × 基準 10〜50 倍(穴の激走)
- **J05_win_info1_kpop2plus**: 情報指数 1 位(厩舎情報)で基準人気 2 位以下
- **J06_win_chokyo1_kpop4plus**: 調教指数 1 位で基準人気 4 位以下(調教の好調を市場が見落とす)
- **J07_place_sogo1_kplace2**: 総合指数 1 位で基準複勝オッズ 2.0 倍以上の複勝
- **J08_win_honmei_most_kpop2plus**: JRDB 本紙◎(特定情報◎最多)が基準人気 2 位以下
- **J09_win_manken1_k20plus**: 万券指数 1 位 × 基準 20 倍以上
- **J10_win_idm_gap**: IDM 1 位が 2 位に 5 以上差 = 能力が抜けている
- **K01_win_drift_out_idm3**: 前日基準より 1.5 倍以上売れなかった IDM 上位 3 頭(過度な見放し)
- **K02_win_steam_5to30**: 前日基準の 2/3 以下まで売れた 5〜30 倍(当日の賢い金に乗る)
- **K03_place_steam_pop1**: 前日基準より売れて 1 番人気になった馬の複勝
- **X01_wide_idm12**: ワイド IDM 1-2 位の 1 点
- **X02_quinella_p12**: 馬連 モデル 1-2 位の 1 点
- **X03_trio_p123**: 3連複 モデル上位 3 頭の 1 点
- **X04_trio_sogo_box4**: 3連複 総合指数上位 4 頭ボックス(4 点)
- **X05_wide_ptop_x_ev**: ワイド モデル 1 位軸 × 期待回収率>100% の相手
- **X06_quinella_idm1_x_kpop2to6**: 馬連 IDM 1 位軸 × 基準人気 2〜6 位(5 点以内)
- **X07_exacta_p1_to_p23**: 馬単 モデル 1 位 → 2・3 位(2 点)
- **R01_win_ev1.0_cap21_maiden**: 新馬・未勝利は情報が薄く市場が粗い
- **R02_win_ev1.0_cap21_small**: 10 頭以下の少頭数は売上が薄く歪みやすい
- **R03_win_ev1.0_cap21_heavy**: 重・不良は能力表が崩れ市場が追いつかない
- **R04_win_idm1_dirt_kpop2plus**: ダートは能力どおり決まりやすい: IDM 1 位 × 基準人気 2 位以下
- **G01_win_consensus_odds3**: モデル 1 位 = IDM 1 位 = 総合指数 1 位で 3 倍以上
- **G02_place_idm1_sogo1_notkfav**: IDM・総合指数とも 1 位で基準人気 2 位以下の複勝
