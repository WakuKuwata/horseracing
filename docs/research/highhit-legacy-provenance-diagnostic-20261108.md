# 既存2,995レースの来歴presence診断

固定した2025年797レース・2026年2,198レースについて、現在のDBの `exotic_payouts` 来歴群は2,995件すべて未登録だった。参照jobも0件で、2本目のSELECTは不要として実行していない。この結果は固定群の現在の保存状態だけを表す。払戻が誤っている、原資料が実際に欠落している、DB全体に他の証拠がない、という結論には使わない。

別スクリプトで保存出力を検算し、固定sorted ID集合との全2,995キー一致・重複なし、全件present=false/source=unknown/job=null、job行0を確認した。返却2,995行・SELECT1回・Q2未試行、rollbackと接続closeの成功、子集計とprovider集計、private出力SHAも一致した。個別ID・接続先・資格情報・SQL・払戻値は公開していない。この検算による新SQL・DB接続・元ジョブ再実行は0。

RO/RR/5秒は、凍結childが全返却行に要求するtransaction-stateガードと実行成功から確認した。生の状態列は保存出力では除かれているため、今回別にサーバ状態を再観測したとは呼ばない。child入力67・provider入力68、および共通runtime2,869ファイルは現在のSHAがすべて固定値と一致した。原出力は3ファイルだけで変更せず、3ファイルの閉包manifestは検算時に別場所へ後作成したもので、元実行時の耐久保存時刻を証明するreceiptではない。

別の3列メタデータ棚卸しでは、対象2,995レースの8,916行はすべて保存sourceがnetkeiba、coverage分類がpartialだった。JRA-VAN/JRA official分類は観測されていない。partialは保存分類であり、実際に公開positive行が欠けているとの認定ではない。現在のparser経路とsource分類も、各歴史行を作成したコード版や公開一覧の完備性を証明しない。

childのmock7件とproviderのfake5件、各Ruffは初回PASS。元source・固定protocol・静的レビュー・失敗履歴は保持した。runtime収集初回の停止は、独立の固定fake診断で宣言依存typing-extensionsの取りこぼしを確認し、元2,197ファイルを変更しない別の限定収集で解消している。今回の実DB presence診断自体は初回成功であり、runtime準備の再試行と混同しない。秘密値を使用するproviderを本検算から実行していない。

正式評価に必要な2025/26の公開払戻一覧と各精算行の完全な対応証拠は、引き続き未確認である。新2024Q4の631レース・8,971頭の精算検算とは証拠区分を分ける。次は[別の探索専用計画](../plan/highhit-place-return-exploratory-pass-20261108.md)に従い、legacyの弱い精算根拠を明示して固定6fit・18条件を一度評価するためのsource/runtimeを準備中で、この短報時点の新fit・ROI採点は0。正式計画・元sourceは上書きしない。

closing価格proxy、予測時点の発売頭数/k、モデル入力の時点資格、非一様coverage、既読探索の制約は残る。探索が通過しても正式採用・goal達成にはしない。既存6screen・90条件の同時条件通過候補は0件のままであり、ユーザーの目標は未達である。

- [独立保存metadata検算](../../artifacts/highhit-official-provenance-readonly-20261108/postrun-evidence/independent-audit-first.json) — SHA `1335ff563b978b7162a5fa5da88107cd1cd0f8fe855e35b8614edf2ff75d75ce`
- [検算の事前固定](../../artifacts/highhit-official-provenance-readonly-20261108/postrun-evidence/audit-protocol-first.json) — SHA `4d4a0c12fcdda224c0d5d3716e7d717adc55ef9a3a3e904d3e2d6c61b10b32f7`
- [原出力3ファイルの後作成manifest](../../artifacts/highhit-official-provenance-readonly-20261108/postrun-evidence/original-run-three-files-postrun-manifest.json)
- [source分類のメタデータ棚卸し](../../artifacts/highhit-next-roi-readiness-20261108/source-category-inventory.json) — SHA `d742cd727af5d83874db6df45a4af127157f83d8b5615e8000ed50cfc48bb710`
- [runtime初回停止記録](../../artifacts/highhit-official-provenance-readonly-20261108/runtime-authoring/first-execution-status.json) / [別scopeの独立診断完了](../../artifacts/highhit-official-provenance-readonly-20261108/runtime-authoring/independent-diagnostic-completion-first.json)
