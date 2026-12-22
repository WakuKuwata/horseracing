# 2024Q4公式配当原本の取得結果

回収率・高い的中頻度・十分な購入機会の同時条件は未達のまま。今回は、前年の実配当を使う検証を可能にするための原本取得であり、新しい収益検証には数えない。

## 結果

事前固定した2024年10～12月の公式成績表70件について、既存pilot1件を保持し、残69件を保存した。総量50,094,959bytes。全70原本のSHAは互いに異なり、対象の欠落・重複・記録外ファイルはなかった。新規69件の保存記録とnative最終状態は一致し、未確認の保存は残っていない。

独立raw-only監査は初回PASS。348個の入力・sourceのハッシュを実監査前に固定し、前後不変を確認した。native保存APIの完了から次の保存操作開始までの最小間隔21.108秒、監視開始から保存開始までの最大経過44.194秒（上限45秒）、同一監視下のPDF保存は最大2件（上限3件）だった。この間隔はfsync時刻を独立に計測したものではない。期限切れによる送信前のNO_ACTIONはPDF試行に数えず、元の監視記録も保持した。

原本の確認はPDFヘッダー・終端・サイズ・SHAまで。PDF本文の抽出、払戻と教師の照合、モデルfit、ROI採点はいずれも0。研究データ以外の本番・DB変更も0。

## 取得範囲と限界

JRAの2024年成績表ページ上で観測した実リンクを、元の会場・回次・日次順に全件固定した。取得前に既知の収集producer/serviceが動いていないことを、引数・設定値を出力しない役割metadataで確認し、有効時間付きの監視を更新した。これらは既知producerの観測時点の確認であり、外部の全操作や将来の排他、queueが空であることの証明ではない。

取得はブラウザの公開静的ファイル保存を1件ずつ観測したもの。物理GETが69回だけだったこと、ブラウザ内部のretry/range/redirectがなかったこと、176共有DB limiterと同一であることは証明していない。既存pilotは再取得していない。元の失敗・診断・限定修正の証跡と、取得前のprotocol/sourceは保持した。

## 次の検証

全70件の字体・見出し・頁構成・罫線を先に棚卸しし、単一pilotへ固定された抽出器を一般化する。未知字体や構造を黙って読み飛ばさず保留し、全件coverageを報告する。配当抽出は教師から分離して保存し、その後にレース同一性・全頭・順位・取消/中止/同着を別処理で照合する。画像と独立監査を通った全頭ラベルだけを研究用に公開する。

既存metadataの839レース、全頭整合821レース、価格正常819レースは異なる段階の母数であり、今回の70原本取得だけではどの母数の配当復元も確定しない。成功した一部だけで固定対象全体の検証が成立したとは扱わない。

ラベル復元後、別の事前固定計画で2024年以前を学習に使う2025年評価と、その次年評価を検討する。今回の過去データは未参照holdoutや購入時点価格の証拠ではない。追加収益screen累計6件・90条件・同時条件候補0は変わらない。

## 再現資料

- [取得計画](../plan/highhit-place-pdf-acquisition-20261107.md)
- [事前固定protocol](../../artifacts/highhit-place-pdf-acquisition-20261107/protocol.json)
- [native最終状態](../../artifacts/highhit-place-pdf-acquisition-20261107/native-final-state.json)
- [独立監査](../../artifacts/highhit-place-pdf-acquisition-20261107/seal-independent/audit.json)
- [全70原本一覧](../../artifacts/highhit-place-pdf-acquisition-20261107/seal-independent/raw-only-manifest.json)
- [独立監査前の348 bindings](../../artifacts/highhit-place-pdf-acquisition-20261107/seal-independent/protocol.json)
- [監査コードの14合成検査とimport限定修正](../../artifacts/highhit-place-pdf-acquisition-20261107/seal-audit-validation/validation.json)
- [単一PDFからの配当復元結果](highhit-pdf-payout-recovery-20261107.md)
