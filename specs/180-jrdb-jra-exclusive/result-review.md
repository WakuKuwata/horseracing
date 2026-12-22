# 180 JRDB・JRA公式限定移行の実行結果

2026-11-16。実モデルの再学習・品質の独立評価と本番切替を完了。旧構成への実復旧を確認後、新構成のAPI・ops API・workerを最終起動した。保存証跡と実PIDの独立最終監査も43項目PASS・不備0。

## データと依存の置換

- 2007-01-06〜2026-11-08、937,475行・66,089平地レースをJRDB正本と17,918原本memberから再生成。旧人物対応表・旧語彙木・netkeiba履歴・旧V5派生行の生成入力read 0。人物は正式SED/KYI codeの独立namespace。
- T2/M1の23列をKYI/CYB原本から再生成し、全値・欠損・キー・順序を独立検証。旧179派生shardのread 0。
- 11/14・15はJRA公式結果原本で補完し、履歴938,460行、69平地レース＋3障害除外、未説明0。公式結果で証明できない確定全頭odds・実騎手/調教師code・脚質は欠損を保持。予定人物値で実績を埋めない。
- 公式2026年間calendar PDFを保存し、11/12月を画像・PDF図形で独立照合。履歴ゲートは予定開催日の各場全12レースと全頭を照合する。公式な全レース中止の例外は未対応のため安全側で拒否。
- native entries→公式header/変更/価格→特徴量→nativeモデル→DB予測→APIの全頭receiptを結び、旧表アクセスと旧モデルfallbackを拒否する。過去の保存記録は変更しない。

## 学習と検証

固定条件120件をすべて完了（成功120、失敗0）。2026本番36fit、2019〜2025診断84fit。全120モデルで保存予測の再計算誤差0。worker累積3,745.29秒（smoke予約120秒別）、最大2worker合算RSS13,164,052,480 bytesで登録上限内。追加探索・閾値の変更はしていない。

2026単勝の旧V5共通2,783レース。候補coverage100%、旧基準96.264%。開催日bootstrap20,000回、95%上限ΔNLL<+0.002と固定ECE上限で判定。

| モデル | NLL | 旧V5との差 | 差の95%区間 | ECE | 判定 |
|---|---:|---:|---|---:|---|
| 旧V5 | 1.91294060 | — | — | 0.00224515 | 比較基準のみ |
| native77 | 1.91063430 | -0.00230630 | [-0.00486795, +0.00022691] | 0.00198827 | 非劣化PASS |
| native100 | 1.91023334 | -0.00270725 | [-0.00625967, +0.00063508] | 0.00231591 | 非劣化PASS |

点推定は改善したが区間に0を含むため、優越性が確定したとは言えない。100対77はΔNLL -0.00040095、区間[-0.00311244,+0.00232788]で、77対比の非劣化診断も不通過。追加23列の効果を証明したものではない。採用ゲートは事前固定の旧V5対比を維持。

着内は旧head自身の保存予測との共通2,131レース（2026-08-23まで）。top2はECE0.00392412が固定上限0.00388085を超えてFAIL・使用しない。top3はPASS。承認されたtop3は独立値として表示可能だが、既知の確率順序に違反すればレース全体の着内値を非表示とする。

## 証跡

- `artifacts/source-exclusive180/dataset-base/qualification.final.json` と `column-lineage-v2.json`: 正本と原本の全行照合。
- `dataset-additions/independent-review.json`: 追加23列の独立照合。
- `registration.json`: data/code/schema/固定条件/閾値/予算の学習前固定。
- `training/complete.json`、`training/completed/`: 全120fit・モデル・保存予測のreceipt。
- `quality/report.json`、`quality/independent-review.json`: 旧基準自身の保存予測との比較と独立再計算。
- `history/through-20261115-v2/`: 原本補完・公式calendar・canonical/fast seal・水位。
- `calendar/user-provided-20261116/`、`calendar/verified-20261116/calendar-receipt.json`: ユーザー提示の公式PDF原本と照合。
- `deployment/`: 切替前DB、実プロセス、設定、rollbackと切替後の監査を保存する。秘密情報はprivateの0600ファイルだけに保存し出力しない。

## 本番と検証の範囲

新source-only期間はnative77/100の通過版のみを使用し、証跡不足ならtyped unavailable。初回切替日より前の旧予測は `legacy_historical` と明記し、そのsourceを再認定しない。100版には当日09:00前のgenuine daily KYI/CYB原版・指数の承認・同一全頭のsealが必要で、無ければ77版。現時点で将来開催の実09:00 sealと直前公式quoteは未観測。未来の取得成功や前向きROIは未証明。

2026用モデルの配信期間は2026-12-31まで。次年は別の前年末学習・品質登録が必要。日次履歴の補完とentry/morning receipt登録は明示的手動操作で行い、自動スケジュールは追加していない。

## 実切替・復旧結果

- 初回source-only境界は `2026-11-16T03:59:02.639551+00:00`（JST11/16）。entry/morning/再配備でもこの境界を保持する。
- 最終activation: `d7b03b052ec7887b3b96e256bca6dfc607f2ae1022c07a56419d06d01e5ab694`。実設定は `config/source-exclusive-model180.json`、実取得設定は `config/source-operations.json`。44本番source pin一致、学習時固定21source変更0。
- 最終PID: API3539、ops API3541、worker3544。所有者・開始時刻・絶対argv・policy/contract/許可元とTTL30秒を照合した。PIDはこの検証時点の値であり今後の再起動では変わる。
- job0→worker停止→job0→API停止→job0の下で切替。旧89source/設定へのbyte-exact復旧と3プロセス再起動を実行し、34レースの予測応答と日次応答が切替前と完全一致。その後新構成を再配備した。
- 最終nativeでも旧34レースと日次は `legacy_historical` の注記だけを追加し、他の値は完全一致。11/16・21の未入力はnative unavailable、旧モデルfallbackなし。
- 8業務テーブル（予測、推奨、購入、判断、印等）は切替前後・実復旧の各段階で件数と全行SHAが一致。実行中/queued job0。切替による新native予測・購入等の業務行作成0。
- 直接呼べた旧4入口を含む5つの実CLIで、REFUSED・OS終了コード2・HTTP/DBwrite/fit0を確認。adopt旧入口がmain返り値を捨てる問題も実検証で修正し、v2 patch/source/activationへ固定した。初回証跡と旧patchは保存。
- 主要回帰：native学習/推論125、API全unit326（最終source/readonly26）、source launcher/policy127、ops/boundary214、routes/morning等291、activation関連50が通過。各件数は異なる実行群・重複を含むため合算しない。frontend518/admin46と型/build/OpenAPI照合も通過。
- 日次の一部未提供は確定済receiptを保持し、未完了をFAILED/PARTIALとして自動retryしない。native新run・新価格の巻き戻しを拒否。CLIは単レース590秒/日次3590秒の協調的SIGALRMを持ち、親側timeout600/3600より先に終了を試みる。C拡張等でsignalが遅れる場合まで含めたhard deadlineの証明ではない。
- 秘密情報を含む可能性がある未知例外文は公開しない。専用型と静的public code許可集合だけを監査理由へ通し、generic/typed両方の合成tokenで非露出を確認。

現在の有効モードはJRDB/JRA限定。今後の開催日には、運用手順に沿ったnative entryの取得・登録と前開催までの履歴更新が必要。100列版を使う日は09前のgenuine KYI/CYB原版・承認・sealを作成/登録する。現在これら将来の実入力を捏造した登録はなく、次の開催の実quote・09seal・前向きROI観測は残る。これは移行の未接続ではなく、配信時の必須入力ゲートである。

## 独立最終監査

`artifacts/source-exclusive180/deployment/independent-final-review.json` は43項目PASS/不備0（物理SHA `4cc886ec4e6fd4d002a8835e8abcc0f867fd1e679d1958f3c516170aaef1d3f5`）。別担当が追加HTTP/DB接続/書込/fitなしで、current44pin・凍結21source・36本番seed原本・品質/履歴/fastseal/calendar原本pin、初回境界、34race/日次の全JSON差分、8業務table、9回job0 gate、5CLIの実OS2拒否を再計算した。さらにpsで最終3PIDのuid/開始時刻/絶対argvを再照合して一致した。

T001〜T018は完了。全将来レースの取得成功、09前原版の実成立、精度優越・前向きROIは完了の意味に含めない。必要な当日入力が不足する場合には旧sourceへ戻さず、理由付き未提供のまま運用する。
