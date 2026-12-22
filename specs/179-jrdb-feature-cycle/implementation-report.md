# 179 実装・受入報告

**Date**: 2026-11-11  
**Code**: T001〜T076 受入完了  
**Operations**: T077〜T084 未実行。実データのREADY・精度改善・利益・前向き12開催日の証拠は未成立。

## 変更した動作

JRDB研究用のcollector/decoder、観測来歴、時点選択、43列の追加特徴、登録型学習runner、独立採点、既存quoteのshadow/精算/handoffを実装した。入口は [jrdb_feature_cycle_179.py](../../scripts/jrdb_feature_cycle_179.py)。手動CLIからだけ起動し、API/worker/本番モデルの自動経路へは登録していない。

追加特徴はT1調教構造12列、T2中間調教17列、M1入厩・休養6列、M2施設・輸送5列、E1ブリンカー3列。CHA時計は原整数を保存しても、単位未確認のため初回の学習入力にはしない。T2の原指数をpoint-in-timeへ使用するには算出材料・訂正版の監査と両証跡SHAを要求する。空欄・未知コード・遅着を0や「問題なし」へ変換しない。

研究で取得した原本・新項目はownerの `artifacts/jrdb-feature-cycle179/` にCAS/Parquet/JSONとして保存する。新しい業務DB表や列は追加していない。既存JRDB業務保存は従来の契約のまま。raw/receipt/decoded row/bindingを別の識別情報にし、年アーカイブ・要求との対応不明・後日取得を当時朝の原版へ昇格しない。誤配信や不正行も原本を残し、利用対象から拒否する。

既存の市場連動V5とは別に、77基準列の意味を使うB179を対照にする。train-onlyカテゴリ、前年末の学習境界、3seed→選抜最大2群15seed→探索union最大1を固定した。主NLLは1着同着を除く完全レース、raw/経済の別診断は完全な同着結果も保持する。foldの主評価row数と、診断用を含む保存予測の母集団を区別する。

登録・入力・runtime・code・モデル・全頭キーのSHA、成功/失敗attempt、費用を保存する。552成功fit/564試行、1thread、RSS16GiB・12worker時間の上限と子process停止を実装した。179の合成実booster fitは消失した初期tmpも含め保守的上限5fit、歴史実学習は0。fake trainerのjob数を実学習として数えていない。

shadowは追加特徴だけを09:00 JSTに凍結し、既存174朝featuresと既存DecisionQuoteの同じ価格を使用する。V5保存予測差≤1e−12、全頭/馬番一致、quote後30秒以内かつ発走前を要求し、B179と候補の予測を別sidecarへ保存する。再起動しても同じquoteを再推論しない。公式精算は元の購入価格を維持し、同着を含む全勝馬の払戻が揃わないレースを経済集合から除外する。

`register-shadow`を計画のCLIに追加し、候補最大1・将来12予定日・全モデル・code/runtime・174/B179互換auditをcanonical pathへcreate-onceで固定した。別の`--out`でも候補やhorizonを交換できない。互換auditの未取得/改変/不一致を拒否し、意味互換の不成立はINCOMPATIBLE_BASE_FEATURESとする。既存175の通常閾値やloaderを変更せず、formal_display_eligibility=falseを保持する。

## 検証

主要回帰の実行結果は以下。追加確認は重複を含むので合算して固有テスト数とはしない。

| 範囲 | 結果 | 証跡（owner artifact root内） |
|---|---|---|
| trainingの179全試験＋既存market_ev | 177成功 | acceptance/final-training.xml |
| scrapeのJRDB unit＋研究offline | 205成功・1skip | acceptance/final-scrape.xml |
| liveの179全試験＋既存near_post/score | 47成功 | acceptance/final-live.xml |
| CLIの追加部分停止・export・ingest接続確認 | 15成功 | acceptance/final-cli-export.xml |
| 買わない同着勝馬の公式払戻だけが未公表の確認 | 1成功 | acceptance/final-unpublished.xml |
| stage reportの台帳SHA・固定選抜再計算とCLI接続 | 10成功 | acceptance/final-stage-audit.xml |

上記JUnitをclassname/nameで重複排除すると431成功・1skip。stage reportを外部編集して進級群や候補を変えられないよう、すべてのconsumerで検証済SCORED eventのSHAを照合し、screen/confirm/unionの固定選抜を再計算する。候補固定試験16件もこの配置変更後に確認した。

LHAskipは任意依存lhafile未導入によるもので、LZH実復号の成功とは数えていない。研究ZIP経路、要求target対応、共有gateのlegacy/research HEAD/GET競合は隔離fixtureで確認した。本番controlへのfake要求は送っていない。

関連57ファイルのruff check/format、git diff --checkを通過。原本・認証・モデルartifactはgitignore領域にあり、外部JSON入力の読取で親directoryの権限を変更しない。Parquetの辞書キー欠落/None、list/tuple/ndarrayはlossless codecで往復し、改変・破損・異内容path再利用を拒否する。

独立担当はrunner/scoreの主実装を呼ばず、NumPy/素の数式によるNLL/raw/ECE、日paired20,000反復・固定5仮説99%CI、選抜、公式/proxy会計、native Booster保存再予測を検算した。別担当は時点・完全キー・M1/E1・直前走・未来/同日不変の20条件を別truth tableで検証した。追加fitは0。最新集約は `acceptance/independent-v2.json`（回帰集約は `acceptance/regression-v2.json`）、原証跡は `acceptance/independent-ml.json` と `verification/independent-features.json`。

合成12日分を圧縮時計で、朝freeze→observer→3予測→公式精算→handoffまで通した。12日が揃っても購入12件では従来の最低300件に届かずINSUFFICIENTになること、欠測日/払戻未公表/途中horizonを完了へ変えないことを確認した。これは実開催の前向き成績ではない。

## 性能の測定範囲

| 合成100万行 | 実測 | 目標 |
|---|---|---|
| 実CLI KYI inventory（100ファイル、1.024GB） | 15.909秒、最大RSS約149MiB | 120秒・16GiB以内 |
| prepare_dataset（77基準＋43追加列が構築済みの入力、全行保持、8評価年） | 91.328秒、最大RSS約4.29GiB | 600秒・16GiB以内 |

`acceptance/performance-v2.json` が最新集約。原証跡は `performance-inventory.json` と `performance-dataset-final.json`、再現scriptも同領域に保存した。実原本のthroughput、DB exportと特徴builderを含む全体のthroughputは未測定で、この測定から達成を推定しない。inventoryの測定後に入れた変更は他CLI経路とdecoderのformatのみで、測定時source SHAも原証跡へ保持している。

## 独立レビューの採否と配置調整

以下を採用した。年度archiveのdaily誤分類防止、要求kind/date/year一致、朝の実開始時刻、直前走が利用不能な際の古い走への後退禁止、取消の先行除外、ラベル/払戻の分離、凍結validator共通化、モデル/コード/互換証跡固定、馬番照合、0投資反復を条件付けて除外しない経済CI、lossless Parquet、外部入力読取の権限不変。独立検算で閾値の等号を買うと期待していた合成fixtureは、strict EV>1.2に合わせて修正し、政策は変更していない。

完全キー結合はdatasetsから独立した `binding.py` に配置し、CLIから呼ぶ。datasetsは結合・特徴生成済みの追加列を全頭へattachする。horizon/候補固定はregistrationの基盤に加えCLIとlive helperへ置き、別CLI `register-shadow`で実行する。精算I/Oは `shadow_io.py` に分離した。これらは計画上の責務を変えず、共有moduleの循環依存と既存業務経路へのimportを避けるための配置調整。

最終ドキュメントの独立レビューで、上記のbinding呼出元とaudit拒否理由の表現を実装へ合わせた。検証数・性能値・実運用未実施・測定範囲は原証跡と照合した。

## 残る実データ条件とrollback

T077〜T084は未実行。必要条件は、旧取得processの停止/反映/再起動とrollout証跡、確認済み取得計画、実CYB/CHA/SKBの取得と意味/版/coverage監査、成績前の共通dataset登録、実screen/confirm、実際の174/B179互換audit、候補がある場合の将来12開催日である。READY0/期間不足/候補なしなら、それぞれ理由つき停止証跡を残す。現在、精度改善や正式表示更新を裏付ける結果はない。

fetch.pyの共有gate変更は現在の作業ツリーに準備したが、稼働processへの適用・再起動は未実行。captureはVERIFIED rolloutのowner/旧gateなしprocess=0/fetch・gate SHAを要求し、送信直前にもcanonical policy/blackout/間隔を確認する。request途中クラッシュのin_flightを自動解除しない。

停止時は179の手動研究コマンドを停止し、immutable原本/失敗/会計を保持する。共有fetchのrollbackは取得processを停止して179の差分だけを戻し、共通controlを確認して再起動する。DB migrationは無い。開始前から存在した他featureの変更は編集・revertしていない。既存主勝率・業務DB・元DecisionQuote・表示は本作業で更新していない。
