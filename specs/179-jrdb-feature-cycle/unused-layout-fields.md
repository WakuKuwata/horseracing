# 現行JRDBレイアウトの未使用項目一覧

確認日: 2026-11-10。原項目の意味・時点と初回採否は [inventory.md](inventory.md) を参照。

現行レイアウトで target=skip または canonical_only の全項目を、既存の純メタデータ定義 all_layouts() からhelper展開後に抽出した。予約領域を含み、別名の同一レイアウトは重複計上しない。対象154項目（skip146、canonical_only8）。

原本の有無・DB保存・モデルによる間接利用・意味的妥当性・当時の版は別の状態。脚質・系統は生値を直接使わず変換後をv5で利用する例外がある。CYB・CHA・SKBには現在レイアウト実装がなく、公開仕様から inventory.md に整理した。全JRDB配信種別を実装済みという意味ではない。

## BAC

出所: [bac.py](../../scrape/src/horseracing_scrape/jrdb/layout/bac.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| kaisu | 87 | 8 | X | skip |
| course | 97 | 1 | X | skip |
| kaisai_kubun | 98 | 1 | X | skip |
| sannyu_1_man | 151 | 5 | Z | skip |
| sannyu_2_man | 156 | 5 | Z | skip |
| win5_flag | 177 | 1 | Z | skip |
| yobi | 178 | 5 | X | skip |

## KYI

出所: [kyi.py](../../scrape/src/horseracing_scrape/jrdb/layout/kyi.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| idm | 55 | 5 | Z | skip |
| jockey_index | 60 | 5 | Z | skip |
| info_index | 65 | 5 | Z | skip |
| reserved_index_1 | 70 | 5 | Z | skip |
| reserved_index_2 | 75 | 5 | Z | skip |
| reserved_index_3 | 80 | 5 | Z | skip |
| sogo_index | 85 | 5 | Z | skip |
| predicted_style | 90 | 1 | 9 | skip |
| distance_aptitude | 91 | 1 | 9 | skip |
| josho_do | 92 | 1 | 9 | skip |
| rotation | 93 | 3 | Z | skip |
| kijun_odds | 96 | 5 | Z | skip |
| kijun_popularity | 101 | 2 | Z | skip |
| kijun_place_odds | 103 | 5 | Z | skip |
| kijun_place_popularity | 108 | 2 | Z | skip |
| tokutei_marks | 110 | 15 | Z | skip |
| sogo_marks | 125 | 15 | Z | skip |
| ninki_index | 140 | 5 | Z | skip |
| chokyo_index | 145 | 5 | Z | skip |
| kyusha_index | 150 | 5 | Z | skip |
| chokyo_arrow | 155 | 1 | 9 | skip |
| kyusha_hyoka | 156 | 1 | 9 | skip |
| jockey_rentai_rate | 157 | 4 | Z | skip |
| gekiso_index | 161 | 3 | Z | skip |
| hoof_code | 164 | 2 | 9 | skip |
| omo_aptitude | 166 | 1 | 9 | skip |
| class_code | 167 | 2 | 9 | skip |
| reserved_169 | 169 | 2 | X | skip |
| blinker | 171 | 1 | X | skip |
| prev_result_keys | 204 | 80 | 9 | skip |
| prev_race_keys | 284 | 40 | 9 | skip |
| reserved_325 | 325 | 2 | X | skip |
| marks | 327 | 7 | 9 | skip |
| turf_aptitude_code | 334 | 1 | X | skip |
| dirt_aptitude_code | 335 | 1 | X | skip |
| reserved_346 | 346 | 1 | X | skip |
| earned_prize_man | 347 | 6 | Z | skip |
| shutoku_prize_man | 353 | 5 | Z | skip |
| joken_class | 358 | 1 | 9 | skip |
| tenkai_indices | 359 | 20 | Z | skip |
| pace_prediction | 379 | 1 | X | skip |
| tenkai_positions | 380 | 15 | Z | skip |
| tenkai_mark | 395 | 1 | X | skip |
| distance_aptitude_2 | 396 | 1 | 9 | skip |
| owner_assoc_code | 445 | 2 | 9 | skip |
| uma_kigo_code | 447 | 2 | 9 | skip |
| index_ranks | 449 | 12 | Z | skip |
| jockey_win_rate | 461 | 4 | Z | skip |
| jockey_show_rate | 465 | 4 | Z | skip |
| transport_kubun | 469 | 1 | X | skip |
| soho | 470 | 8 | 9 | skip |
| taikei | 478 | 24 | X | skip |
| taikei_sogo | 502 | 9 | 9 | skip |
| uma_tokki | 511 | 9 | 9 | skip |
| start_index | 520 | 4 | Z | skip |
| deokure_rate | 524 | 4 | Z | skip |
| reference_prev | 528 | 2 | 9 | skip |
| reference_prev_jockey_code | 530 | 5 | X | skip |
| manken_index | 535 | 3 | Z | skip |
| manken_mark | 538 | 1 | 9 | skip |
| demotion_flag | 539 | 1 | 9 | skip |
| gekiso_type | 540 | 2 | X | skip |
| rest_reason_code | 542 | 2 | 9 | skip |
| flags_16 | 544 | 16 | X | skip |
| nyukyu_nth | 560 | 2 | Z | skip |
| nyukyu_date | 562 | 8 | 9 | skip |
| nyukyu_days_before | 570 | 3 | Z | skip |
| hoboku_saki | 573 | 50 | X | skip |
| hoboku_rank | 623 | 1 | X | skip |
| kyusha_rank | 624 | 1 | 9 | skip |
| reserved_625 | 625 | 398 | X | skip |

## UKC

出所: [ukc.py](../../scrape/src/horseracing_scrape/jrdb/layout/ukc.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| color_code | 46 | 2 | 9 | skip |
| uma_kigo_code | 48 | 2 | 9 | skip |
| sire_birth_year | 166 | 4 | 9 | skip |
| dam_birth_year | 170 | 4 | 9 | skip |
| damsire_birth_year | 174 | 4 | 9 | skip |
| owner_assoc_code | 218 | 2 | 9 | skip |
| birthplace | 260 | 8 | X | skip |
| sire_line_code | 277 | 4 | X | canonical_only |
| damsire_line_code | 281 | 4 | X | canonical_only |
| reserved_285 | 285 | 6 | X | skip |

## KZA

出所: [kza.py](../../scrape/src/horseracing_scrape/jrdb/layout/kza.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| comment | 86 | 40 | X | skip |
| comment_date | 126 | 8 | X | skip |
| this_year_stats | 134 | 33 | Z | skip |
| last_year_stats | 167 | 33 | Z | skip |
| career_stats | 200 | 40 | Z | skip |
| reserved_248 | 248 | 23 | X | skip |

## CZA

出所: [cza.py](../../scrape/src/horseracing_scrape/jrdb/layout/cza.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| comment | 80 | 40 | X | skip |
| comment_date | 120 | 8 | X | skip |
| this_year_stats | 128 | 33 | Z | skip |
| last_year_stats | 161 | 33 | Z | skip |
| career_stats | 194 | 40 | Z | skip |
| reserved_242 | 242 | 29 | X | skip |

## TYB

出所: [tyb.py](../../scrape/src/horseracing_scrape/jrdb/layout/tyb.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| idm | 11 | 5 | Z | skip |
| jockey_index | 16 | 5 | Z | skip |
| info_index | 21 | 5 | Z | skip |
| odds_index | 26 | 5 | Z | skip |
| paddock_index | 31 | 5 | Z | skip |
| reserved_index_1 | 36 | 5 | Z | skip |
| sogo_index | 41 | 5 | Z | skip |
| gear_change | 46 | 1 | 9 | skip |
| leg_condition | 47 | 1 | 9 | skip |
| tyb_win_odds_snapshot | 73 | 6 | Z | skip |
| tyb_place_odds_snapshot | 79 | 6 | Z | skip |
| odds_taken_at | 85 | 4 | 9 | skip |
| odds_mark | 95 | 1 | X | skip |
| paddock_mark | 96 | 1 | X | skip |
| sogo_mark | 97 | 1 | X | skip |
| batai_code | 98 | 1 | X | skip |
| kehai_code | 99 | 1 | X | skip |
| reserved_104 | 104 | 23 | X | skip |

## HJC

出所: [hjc.py](../../scrape/src/horseracing_scrape/jrdb/layout/hjc.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| wakuren_1_number | 81 | 2 | X | skip |
| wakuren_1_yen | 83 | 7 | Z | skip |
| wakuren_2_number | 90 | 2 | X | skip |
| wakuren_2_yen | 92 | 7 | Z | skip |
| wakuren_3_number | 99 | 2 | X | skip |
| wakuren_3_yen | 101 | 7 | Z | skip |
| reserved_432 | 432 | 10 | X | skip |
| reserved_442 | 442 | 1 | X | skip |

## SED

出所: [sed.py](../../scrape/src/horseracing_scrape/jrdb/layout/sed.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| jrdb_indices | 183 | 61 | Z | skip |
| winner_name | 244 | 12 | X | skip |
| first_3f | 259 | 3 | 9 | canonical_only |
| biko | 265 | 24 | X | skip |
| reserved_289 | 289 | 2 | X | skip |
| final_place_odds_low | 291 | 6 | Z | skip |
| odds10_win | 297 | 6 | Z | skip |
| odds10_place | 303 | 6 | Z | skip |
| corner_1 | 309 | 2 | 9 | canonical_only |
| corner_2 | 311 | 2 | 9 | canonical_only |
| corner_3 | 313 | 2 | 9 | canonical_only |
| corner_4 | 315 | 2 | 9 | canonical_only |
| first_3f_lead_diff | 317 | 3 | 9 | skip |
| last_3f_lead_diff | 320 | 3 | 9 | skip |
| course | 340 | 1 | X | skip |
| running_style_code | 341 | 1 | X | canonical_only |
| honshokin_man | 356 | 5 | Z | skip |
| shutoku_man | 361 | 5 | Z | skip |
| race_pace_flow | 366 | 2 | 9 | skip |
| uma_pace_flow | 368 | 2 | 9 | skip |
| corner4_course | 370 | 1 | 9 | skip |

## SRB

出所: [srb.py](../../scrape/src/horseracing_scrape/jrdb/layout/srb.py)。

| 宣言名 | 位置(1始まり) | バイト長 | 型 | 現行区分 |
|---|---:|---:|---|---|
| corner_positions_1 | 63 | 64 | X | skip |
| corner_positions_2 | 127 | 64 | X | skip |
| corner_positions_3 | 191 | 64 | X | skip |
| corner_positions_4 | 255 | 64 | X | skip |
| pace_up_position | 319 | 2 | 9 | skip |
| race_comment | 343 | 500 | X | skip |
| reserved_843 | 843 | 8 | X | skip |

## 宣言件数

件数には複数の意味を束ねた領域を含む。独立した特徴量候補数ではない。

| ファイル | skip | canonical_only |
|---|---:|---:|
| BAC | 7 | 0 |
| KYI | 71 | 0 |
| UKC | 8 | 2 |
| KZA | 6 | 0 |
| CZA | 6 | 0 |
| TYB | 18 | 0 |
| HJC | 8 | 0 |
| SED | 15 | 6 |
| SRB | 7 | 0 |
