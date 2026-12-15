# 2026 年版の手順のコードを git に入れるための一覧(219 §14 の続き・2026-12-15)

**目的**: 本番の 2026 年版モデル一式(129 本)を作り直すのに要るコードを git に記録し、作業ツリーが壊れても手順を失わないようにする。
**2026-12-15 利用者の判断「この案で」により、群 A・E1・B・関連テスト・C をコミットした**(`2adca94b`・`5e25a0f5`・`c19d6a52`)。群 D・E2・設定は入れていない。

## 集め方

1. 本番の有効化文書 `config/source-exclusive-model180.json` が照合するコード(129 本)。
2. 学習の登録文書(180・182・185・186・190)が照合するコード。
3. 今回の作り直し(§14)で使った学習の入口・校正・0.648 の計算・本番の配信の入口を読み込んだときに、実際に読まれたリポジトリ内のファイル(import と `runpy` の両方)。
4. 採用文書(204・annual15・校正・203)を作ったスクリプトと、walk-forward の学習時の版(修正前)。

合計 294 本。うち 155 本は既に git にあり HEAD と同じ。残り 139 本を下の 4 群に分けた。秘密の値は含まれていない
(`password` などに当たった行は、環境変数の名前や「URL にパスワードが無いこと」の検査だけ)。

## 群 A: 本番の照合に入る(推奨: 入れる) — 97 本

本番の朝のジョブが sha で照合しているファイル。今の作業ツリーの版がそのまま本番で動いている版なので、コミットは「本番のコードの記録」になる。
コミットしても作業ツリーのバイトは変わらないので、照合(朝のジョブ)には影響しない。
うち 12 本は追跡済みで HEAD と違う(M)。差分は作業ツリーの版=照合値の版。

| 場所 | 本数 | ファイル |
|---|---|---|
| `betting/src/horseracing_betting` | 1 | `cli.py`(M: 5 insertions(+)) |
| `features/src/horseracing_features` | 1 | `cli.py`(M: 5 insertions(+)) |
| `live/src/horseracing_live` | 5 | `__main__.py`(M: 8 insertions(+), 3 deletions(-)), `cli.py`(M: 5 insertions(+)), `jrdb_shadow_index179.py`, `source_exclusive180.py`, `source_exclusive180_seal.py` |
| `scrape/src/horseracing_scrape` | 1 | `cli.py`(M: 5 insertions(+)) |
| `scrape/src/horseracing_scrape/jra` | 1 | `cli.py`(M: 5 insertions(+)) |
| `scrape/src/horseracing_scrape/jrdb` | 3 | `cli.py`(M: 5 insertions(+)), `fetch.py`(M: 29 insertions(+), 10 deletions(-)), `request_gate.py` |
| `scrape/src/horseracing_scrape/jrdb/research179` | 3 | `decode.py`, `layouts.py`, `receipts.py` |
| `scripts` | 3 | `jrdb179_adopt.py`, `source_exclusive_ops.sh`, `source_operations_172.py`(M: 31 insertions(+), 3 deletions(-)) |
| `scripts/jrdb179_forward` | 3 | `__main__.py`, `capture.py`, `common.py` |
| `scripts/jrdb_clr_update195` | 1 | `canonical.py` |
| `scripts/jrdb_feature_probe181` | 6 | `cycle.py`, `evaluate.py`, `features.py`, `register.py`, `runner.py`, `scoring_bridge.py` |
| `scripts/jrdb_feature_probe182` | 4 | `cycle.py`, `evaluate.py`, `register.py`, `runner.py` |
| `scripts/jrdb_feature_probe185` | 5 | `cycle.py`, `evaluate.py`, `features.py`, `register.py`, `runner.py` |
| `scripts/jrdb_feature_probe186` | 5 | `cycle.py`, `evaluate.py`, `features.py`, `register.py`, `runner.py` |
| `scripts/jrdb_loop_probe197` | 3 | `common.py`, `features_k.py`, `features_s.py` |
| `scripts/jrdb_production183` | 3 | `model.py`, `morning.py`, `release.py` |
| `scripts/jrdb_production187` | 4 | `model.py`, `past.py`, `past_io.py`, `release.py` |
| `scripts/jrdb_production191` | 3 | `model.py`, `relative.py`, `release.py` |
| `scripts/jrdb_production201` | 3 | `features.py`, `model.py`, `sources.py` |
| `scripts/jrdb_production203` | 1 | `model.py` |
| `scripts/jrdb_production204` | 1 | `model.py` |
| `scripts/jrdb_race_probe190` | 6 | `cycle.py`, `evaluate.py`, `features.py`, `objective.py`, `register.py`, `runner.py` |
| `scripts/source_exclusive180` | 16 | `activate.py`, `additions.py`, `cutover.py`, `entries.py`, `entries_collect.py`, `export.py`, `manual.py`, `morning.py`, `official.py`, `quality.py`, `reasons.py`, `register.py`, `rolling_history.py`, `service.py`, `serving_policy.py`, `settlement.py` |
| `serving/src/horseracing_serving` | 1 | `cli.py`(M: 5 insertions(+)) |
| `training/src/horseracing_training` | 2 | `cli.py`(M: 5 insertions(+)), `market_ev.py`(M: 20 insertions(+)) |
| `training/src/horseracing_training/jrdb_feature_cycle179` | 7 | `availability.py`, `binding.py`, `cli.py`, `features.py`, `model.py`, `records.py`, `store.py` |
| `training/src/horseracing_training/source_exclusive180` | 5 | `contract.py`, `dataset.py`, `evaluate.py`, `runner.py`, `schema.py` |

## 群 B: 学習の手順だけで使う(推奨: 入れる) — 16 本

本番は照合していないが、学習の登録文書が照合するか、学習の入口が読み込むファイル。2026 年版の作り直し(と 2b の年次の学び直し)に要る。

| 場所 | 本数 | ファイル |
|---|---|---|
| `scrape/src/horseracing_scrape/jrdb/research179` | 2 | `__init__.py`, `collector.py` |
| `scripts/jrdb_clr_probe192` | 3 | `evaluate.py`, `features.py`, `runner.py` |
| `scripts/jrdb_loop_probe197` | 7 | `evaluate.py`, `features_b.py`, `features_b2.py`, `features_sr.py`, `fit.py`, `groups.py`, `odds_timing.py` |
| `scripts/jrdb_morning184` | 1 | `pipeline.py` |
| `training/src/horseracing_training/jrdb_feature_cycle179` | 2 | `__init__.py`, `metrics.py` |
| `training/src/horseracing_training/source_exclusive180` | 1 | `__init__.py` |

## 群 C: `artifacts/` の中のスクリプト(推奨: 入れる・`git add -f` が要る) — 23 本・計 244 KB

`/artifacts` は `.gitignore` の対象。204・annual15・walk-forward・校正・0.648 の学習と、採用文書を作ったスクリプト。
学習の登録文書がこれらの**絶対パスと sha** を照合するので、場所を移さず、そのパスのまま `git add -f` で 1 本ずつ入れる(データやモデルは入れない)。

| 場所 | 本数 | ファイル |
|---|---|---|
| `artifacts/sk-10am-ability-no-current-odds` | 1 | `experiment.py` |
| `artifacts/sk-10am-annual-early-stop-20261124` | 1 | `experiment.py` |
| `artifacts/sk-10am-annual15-20261124` | 1 | `experiment.py` |
| `artifacts/sk-10am-blend209` | 1 | `parents.py` |
| `artifacts/sk-10am-finish-oof207` | 3 | `calibration.py`, `teachers.py`, `winner.py` |
| `artifacts/sk-10am-finish205` | 1 | `fit_finish.py` |
| `artifacts/sk-10am-market204` | 2 | `experiment.py`, `relative_evaluation.py` |
| `artifacts/sk-10am-residual-payout-20261123` | 1 | `experiment.py` |
| `artifacts/sk-10am-walk-forward-20261123` | 1 | `walk_forward.py` |
| `artifacts/sk-10am-walk-forward-20261123/revisions/evaluation-column-fix` | 1 | `walk_forward.py` |
| `artifacts/source-adoption201/annual15-deployment-20261125` | 3 | `deploy.py`, `official_replay.py`, `shadow_replay.py` |
| `artifacts/source-adoption201/early-sk-market204-deployment-20261120` | 2 | `deploy.py`, `test_market_selection.py` |
| `artifacts/source-adoption201/early-sk10am-deployment-20261119` | 2 | `deploy.py`, `test_early_selection.py` |
| `artifacts/source-adoption201/followup-quality-20261119` | 1 | `replay.py` |
| `artifacts/source-adoption201/sk204-calibration207-deployment-20261120` | 2 | `deploy.py`, `test_calibration.py` |

## 群 D: 並行の作業の変更(推奨: 入れない・持ち主の判断) — 3 本

読み込みはされるが、どの照合にも入っていない追跡済みのファイルで、作業ツリーに未コミットの変更がある(JRA 公式の取得・変更の解析・配信の CLI)。
2026 年版の作り直しには関係しない。別の作業の途中の可能性があるので、この一覧からは外す。

| 場所 | 本数 | ファイル |
|---|---|---|
| `scrape/src/horseracing_scrape/jra` | 1 | `fetch.py`(M: 14 insertions(+), 3 deletions(-)) |
| `scrape/src/horseracing_scrape/jra/parse` | 1 | `changes.py`(M: 12 insertions(+), 1 deletion(-)) |
| `serving/src/horseracing_serving` | 1 | `pipeline.py`(M: 2 insertions(+), 2 deletions(-)) |

## 群 E: 朝の運用の設定が照合するコード(一覧の外で見つかったもの)

本番の朝の処理の設定(`config/jrdb-morning184.json`・`config/jrdb-morning184-20261128.json`)も、別にコードの sha を照合している。
そのうち群 A〜D に入っておらず、git に無いか HEAD と違うもの。

**E1: 同じ系統の朝の処理(推奨: 群 A と一緒に入れる) — 9 本**

| 場所 | 本数 | ファイル |
|---|---|---|
| `scrape/src/horseracing_scrape/jra` | 1 | `policy.py`(M: 5 insertions(+), 1 deletion(-)) |
| `scripts/jrdb_morning184` | 6 | `collector.py`, `common.py`, `history.py`, `install.py`, `scheduler.py`, `t15_audit.py` |
| `scripts/source_exclusive180` | 2 | `calendar.py`, `history.py` |

`jra/policy.py` は追跡済みで HEAD と違う(M)。照合値と一致する作業ツリーの版が朝の処理で動いている版。

**E2: 別の系統(安定予測・shadow199・前向き記録など。推奨: この一覧では入れない・別の判断) — 98 本**

2026 年版モデルの作り直しには関係しないが、同じ朝の処理が照合している。同じ「git に無い」問題を抱えているので、別に扱う価値がある。

| 場所 | 本数 | ファイル |
|---|---|---|
| `scripts` | 5 | `jrdb_annual15_forward.py`, `jrdb_clock_residual_forward.py`, `jrdb_clock_residual_model.py`, `jrdb_market_floor_forward.py`, `jrdb_stable_slot_publish.py` |
| `scripts/jrdb_archive200` | 89 | `ability_ablation.py`, `candidate_sources.py`, `long_dataset.py`, `morning_dataset.py`, `morning_model.py`, `no_current_odds_loop.py`, `no_current_odds_search.py`, `odds_ablation.py`, `refine_stable_features.py`, `refine_stable_search.py`, `stable_accuracy_search.py`, `stable_dirt_annual_adopted_runtime.py`, `stable_dirt_distance_release.py`, `stable_dirt_documented_exposure_runtime.py`, `stable_dirt_draw_release.py`, `stable_dirt_opponent_release.py`, `stable_dirt_opponent_weight_release.py`, `stable_dirt_pace_release.py`, `stable_dirt_release.py`, `stable_dirt_residual_shadow.py`, `stable_dirt_season_release.py`, `stable_dirt_season_shadow.py`, `stable_flat_annual_release.py`, `stable_flat_connection_history_release.py`, `stable_flat_connection_release.py`, `stable_flat_exposure_specialist_release.py`, `stable_flat_peer_release.py`, `stable_flat_turn_specialist_release.py`, `stable_flat_ukc_age_release.py`, `stable_forecast.py`, `stable_goal_annual_dirt_v20_bac_turn_2023.py`, `stable_goal_annual_dirt_v21_turn_specialist_2021.py`, `stable_goal_annual_dirt_v23_documented_exposure.py`, `stable_goal_dirt_new_bac_turn_july.py`, `stable_goal_dirt_new_connection_history.py`, `stable_goal_dirt_new_connection_history_july.py`, `stable_goal_dirt_new_connection_history_native.py`, `stable_goal_dirt_new_peer_composition.py`, `stable_goal_dirt_new_peer_july.py`, `stable_goal_dirt_new_peer_noids_july.py`, `stable_goal_dirt_new_turn_specialist_july.py`, `stable_goal_dirt_new_ukc_age_july.py`, `stable_goal_turf_ukc_birth_age.py`, `stable_history_sources.py`, `stable_obstacle_clock_followup.py`, `stable_obstacle_clock_release.py`, `stable_obstacle_clock_study.py`, `stable_obstacle_collateral_release.py`, `stable_obstacle_conditional_reliability.py`, `stable_obstacle_features.py`, `stable_obstacle_form_release.py`, `stable_obstacle_halfyear_release.py`, `stable_obstacle_idm_followup.py`, `stable_obstacle_idm_release.py`, `stable_obstacle_model.py`, `stable_obstacle_shift_release.py`, `stable_obstacle_v4_hierarchical_context.py`, `stable_obstacle_v4_partial_transfer.py`, `stable_obstacle_v4_risk_transfer.py`, `stable_probability_shadow.py`, `stable_recent_teacher_flat_release.py`, `stable_recent_teacher_obstacle.py`, `stable_specialist_search.py`, `stable_three_year_race_ledger.py`, `stable_trip_incident_increment.py`, `stable_trip_incident_research.py`, `stable_turf_annual_adopted_runtime.py`, `stable_turf_clock_profile_release.py`, `stable_turf_clock_release.py`, `stable_turf_connection_release.py`, `stable_turf_identity_release.py`, `stable_turf_matchup_amplified_release.py`, `stable_turf_matchup_graph.py`, `stable_turf_release.py`, `stable_v10_dirt_opponent_ratings.py`, `stable_v12_v4_joint_scores.py`, `stable_v13_forward_residuals.py`, `stable_v14_conditional_order.py`, `stable_v14_connection_residuals.py`, `stable_v15_clock_cutoff_profiles.py`, `stable_v6_obstacle_collateral_form.py`, `stable_v7_dirt_transfer_search.py`, `stable_v7_hurdle_full_walkforward.py`, `stable_v7_hurdle_native_inputs_walkforward.py`, `stable_v7_probability_probe.py`, `stable_v7_probability_reliability.py`, `stable_v8_turf_distance_form.py`, `stable_v9_turf_clock_conditions.py`, `stable_v9_turf_collateral_study.py` |
| `scripts/jrdb_clr_shadow199` | 3 | `build.py`, `capture.py`, `score.py` |
| `training/src/horseracing_training/jrdb_feature_cycle179` | 1 | `runner.py` |

## 関連する未追跡のテスト(推奨: 群 A・B と一緒に入れる) — 90 本

上のパッケージのテストで、git に入っていないもの(live 2 本, scripts/tests 80 本, training 8 本)。結果は下の「テストの状態」。

## テストの状態

本番の作業ツリーで、関連する未追跡のテスト 90 本を実行した(2026-12-15)。**すべて通過**: scripts 1,298 件・training 124 件・live 51 件。
(写しで実行したときの失敗は成果物が無いためで、本番の作業ツリーでは起きない。)

## 入れないもの

- 設定 `config/*.json`(未追跡 14 本): 有効化文書は適用の道具が書き換えるので、コミットするとその後の適用のたびに差分になる。入れるなら別の判断。
  `config/source-exclusive-model180.json.morning180.lock` はロックなので入れない。
- データ・モデル・受領(`artifacts/` の parquet・model.txt・json): 大きく、sha で照合されている。git には入れない。

## コミットの分け方(案)

1. 群 A と E1(本番の照合に入るコード)
2. 群 B と関連テスト(学習の手順)
3. 群 C(`git add -f` で artifacts 内のスクリプトだけ)

`git add -A`・`git stash` は使わず、ファイルを名指しする。コミットの前後で、群 A の sha が有効化文書の照合値と一致することを確かめる。
