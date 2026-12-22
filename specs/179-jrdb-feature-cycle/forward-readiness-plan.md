# 179 前向き入力・接続の解消計画

2026-11-15。利用者の「T2指数の監査証跡と馬IDの対応を含め、残っている入力・接続の問題を解消」に基づく。元学習batch・保存モデル・採点・統計基準は変更しない。本番モデル切替と正式採用は範囲外。

## 実装方針

1. T2の証拠resolverを追加する。公式の指数材料・列版・定義と修正告知のCAS、独立review、当日のdaily原版・KYI対応・取得/処理時刻を検査してから、凍結builderへ監査フラグを渡す。再取得による訂正は別版で保存し、09:00 sealを変更しない。過去年間archiveをPITへ格上げしない。
2. 同raceのKYI公式ID/馬番/馬名と既存morning/quoteを、既存alias規則のmaster・mapping・名前条件で対応させる。業務IDのrekey、無条件prefix除去、部分fieldへの縮小はしない。read-onlyの一貫したsnapshotに基づく研究用bridge receiptとして保存する。
3. training登録とforward runtime登録を分ける。旧登録のsourceとモデルを保持し、現在の朝builderと推論に使う実装の互換性を明示検証した新しいoperational registrationを作る。旧source gateを無条件に解除しない。
4. observer専用の新read-only role/profileを作る。必要列だけSELECT、既存role/ACL/業務データ・表示は保持する。実接続でidentity・権限・timeoutを確認し、通常実行はownerへfallbackしない。
5. 既存174の朝入力とDecisionQuoteを読むqualification harnessを用意する。全field・77基準列・V5保存予測・同じ価格・quote後30秒/発走前・09:00 sealを実データで確認できるようにする。実原版/実V5 quoteが来る前にREADYとしない。

## 完了状態の分離

- `PREPARED`: コード・監査定義・role/profile・source/model固定・実ID bridge・拒否試験が整った状態。
- `WAITING_ORIGINAL_INPUT`: 次の実開催の09:00原版、又はV5 DecisionQuoteがまだない状態。ソフトウェアの未実装と区別する。
- `READY_FOR_FORWARD_REGISTRATION`: 実入力による全gateが通った状態。ここでのみ候補と将来12開催日を別途登録する。

12日観測の完了、正式175互換、最低300点と既存の採用条件を、準備完了と混同しない。証跡が成立しない項目は拒否理由を保存し、監査済みフラグの捏造や条件緩和はしない。

## 分担と検証

ID bridge担当とT2 resolver担当を並走させ、rootが統合・source/runtime・least-privilege接続を実装する。T2の定義と設計は独立担当が確認済み。各処理の拒否fixtureを先に作り、rootと別担当が相互に実装・実データ証跡を検証する。会員実値・認証・生quoteはprivate artifactだけに保存する。
