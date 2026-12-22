# Source-only contract

許可元はjrdb/jra_officialのみ。policyにsource_contract_version=jrdb-jra-native180-v1、allowed_sources、netkeiba_enabled=false、near_post_source=jra_official、jrdb_enabled=trueを正の条件として必須化。欠落/不正は拒否。

人物モデルID: jrdb:jockey:NNNNN / jrdb:trainer:NNNNN。馬は正式血統登録番号から決定論で正規ID、race_id12桁。人物と血統分類を旧DBの値へ翻訳しない。公式原本から新crosswalkを作る場合もsource/hashと照合条件を保存する。

旧id_mappings/vocab/running_style_tree/line_map/bloodline_for/rows_v5が生成経路に現れたらSOURCE_NOT_EXCLUSIVE。比較用の旧予測読取は評価側に限り、生成側へ戻さない。

CLIはdry-run既定。--sendは明示private profile/binding/独立モデルsource証明を要求する。禁止先GET/clientを作らない。未知ID、列/版/原本不足、unsupported year、歴史遅れはtyped refusal。会員値/認証/URLを標準ログへ出さない。

## 列・時点・モデルの受入

各raw列から原本kind/版、decoder/semantic rule、source filter、lag/集計、出力特徴までを列別仕様とcontent hashで固定する。raw人物overlay前に旧人物IDを集計しない。DATA_READYは原本bytes照合と旧表・旧保存行・禁止HTTPのspy下での再生成を必要とする。179からの再利用は原本CASと公開仕様・純粋な変換実装に限り、旧派生行/shardを新入力の証明にしない。

通常・手動・公式aliasの内部でも旧対応表、名前だけの推測結合、`nk:`除去による結合へ到達しない。policyとactivationのsource contractを照合し、欠落・不正・不一致・モデル不足はtyped unavailable。同contractで品質適合したpure100を優先し、原版不足時は同contractの適合pure77を使用できる。旧V5/179/旧headsへの自動fallbackは禁止。旧モードへの復旧は別の記録済み切替操作とする。

学習境界は対象年の前年末、評価上限は2026-11-08、将来推論範囲は2026-11-09〜12-31として分離する。当日推論には直前開催（11/21なら11/14・15を含む）のnative結果/未確定の説明と履歴水位receiptを要求する。source purityとhistorical PIT証明は別属性。正式SEDの実人物をKYI予定人物へ戻さない。

旧V5の比較入力は自身の保存予測だけ。新native語彙を旧V5に入れて比較しない。共通raceの全頭・日付・label・価格が一致し、候補と基準それぞれのrace数の95%以上を比較できることを要求する。NLL適格100race以上・20開催日以上、95%日bootstrap20,000回/seed20261116のΔNLL上限<+0.002、ECE<=max(旧*1.5,旧+0.001)、有限raw[0,1]を学習前に固定する。不足はINSUFFICIENT。統計的優越や前向き収益を主張しない。

2026単勝は各15seed、2019〜2025診断は各3seed、top2/top3はnative77の各3seed。着内は採用単勝とrun/field/価格/source contractをbindし、順序不整合は非表示。120成功、全開始144（smoke予約6を含む）、42,600worker秒（smoke予約120秒を含む）、2worker/各1thread、各fit600秒、RSS合計16GiB上限。中断を計上し、完全一致した完成artifactだけを再利用する。

current popularity は学習・推論とも `derived_price_rank_v1`（同一active全頭の価格昇順、同価格は馬番順）とし、既存odds_rankと一致させる。rawのJRDB人気と、そこから作るprev_popularity/prev_beat_marketは変更しない。公式単複に人気列が無いことを理由に推論だけNAへ変えない。意味定義を別schema hashへ固定し、元77列exportを上書きしない。running_styleは当日値がモデル列に無く、過去のprev_running_styleのみを使う。

独立着内は旧head自身の保存予測がある固定上限2026-08-23までを品質比較期間とし、両armへ同じ期間制限をfit前に登録する。単勝の評価上限11/8・前年末学習境界・当日native履歴水位は別物。着内のraw binary loglossは馬単位平均、日単位のloss差和/頭数bootstrap95%上限<+0.002と同じECE限界、両arm共通coverage95%以上、100race/20日以上を要求する。Brier/Σpも報告しraw確率を正規化しない。

## 配備後の履歴と更新

初回切替時の `source_mode_started_at` をentry/morning/履歴登録後も保持する。そのJST日より前の旧保存予測だけを `legacy_historical` / source contract nullとして表示し、source-onlyへ再認定しない。当日以降はnative系列のみ、設定不正時は両系列とも読まず未提供。entry等の再登録後も、各computeのbyte-exact activation snapshotと同じregistration/quality/日付別historyの検証により既存native77/100を保持する。

日次更新は未提供レースのREFUSED証跡を残し後続を処理する。部分成功は確定済receiptを保持し、jobはFAILED/native_status=NATIVE_DAY_REFRESH_PARTIAL、自動retry 0とする。policy/contract不正はfatal停止。Race/出走のロック後に新native系列のより新しいcomputed_atがあれば古いrunの保存を拒否し、公式価格の巻き戻しも拒否する。
