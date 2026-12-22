# 全70文書の原画像bankと独立pixel監査

回収率・的中頻度・購入機会の同時条件は未達で、追加収益screen6件90条件・採用候補0は変わらない。今回は配当候補のデータQAを進めた。新しい全頭ラベル公開・学習・ROI再採点は0。

## 完了した処理

固定70原本の先頭6頁ずつ、420原頁から全840物理パネルの画像を作った。最初に既知pilotの6頁・12カードを描画し、二者が全18 PNGを別々に表示して、見出し・単複欄全体・次券種との境界・footerの表示範囲を確認した。初回を封印後に照合し、不一致はなかった。この確認は表示範囲の検査で、金額転記や全出走者の確認ではない。

全件処理では同じsource/runtime/描画条件のpilot6 PNGをbyte copyで継承し、残414頁だけ新たに描画した。このstageのnative描画は合計420回。最終出力は420原頁・840カード・105索引・839読取sheet・coordinator専用の例外19列で、manifest自身を含む2,649ファイル、1,414,304,114 bytesだった。全体中止の1パネルは全列fallbackの個別カードを残し、読取sheetの上限へ収めるための縮小や対象除去はしていない。

全件処理は初回exit0。851repo入力と591runtimeを前後SHA照合した。全2,649ファイルの集合とSHAも一致した。pypdfのxrefに関する警告66行は保存し、原PDFの変更や再保存は行っていない。

## 別実装で確認した範囲

独立監査は主bankをimportせず、元inventoryの見出し/頭数baselineから全840 viewportとpixel位置・カード寸法を再構成した。全840カードの元region、ID caption、白い接合余白を検査し、105索引・839読取sheet・例外19列も元PNGとの全pixel対応を照合した。公開manifestに私有の例外一覧や期待値が混入していないこと、全ID/batch/ファイル集合も確認した。

414新規と6継承のreceipt、原本SHA、保存geometry、source/runtime/描画条件、smokeの両確認記録を照合した。継承6頁は元receiptと実PNGのSHA・全画像recordが一致し、hardlinkではなかった。独立監査も初回exit0で、3,515repo入力/出力と591runtimeが前後不変だった。

これは保存された画像のpixel保持と来歴の監査であり、独立したPDF再描画ではない。raw PDFはSHA/sizeのためのbinary readのみで、監査器によるPDF parser/native open、OCR、金額転記は0。保存receiptの呼出回数を確認したことと、物理的なnative呼出を独立に計測したことを区別する。

## 検査履歴と読取の継続

主sourceは初回の合成6件とRuffがPASS、sourceを変更せずprepare/smoke/fullを各1回実行した。source作成中に見つけたsetのJSON比較2箇所は実行前にsorted listへ直しており、実データ失敗や再試行ではない。

独立sourceも初回の合成6件とRuffがPASS。実行前の静的レビューで、原PDF engine openの表記、viewport-dispositionの全840照合、継承PNGのreceipt/binding対応、最終smoke closure再検査を補足した。元sourceは保存した。レビュー記録の保存前SHA guardは親の同時編集を検知して停止したが、source/合成/実監査の失敗ではなく、旧SHAの記録を上書きしていない。

二者の金額読取は全840 ID・105固定batchを対象に進行中。抽出済みの馬番/円額・期待件数・他者初回・教師・私有例外mapを渡さず、個別原カードから自由長の単複ペア、不明、見切れを保存する。各batchの二者初回を封印してから比較し、金額一致だけで全頭ラベルへ昇格しない。初回記録数は進行中のため、[各readerの保存先](../../artifacts/highhit-pdf-payout-image-qa-20261107/readers/)と[担当/入力範囲](../../artifacts/highhit-pdf-payout-image-qa-20261107/reader-assignments.json)で管理する。

全出走者の照合は別工程で、紙面の馬番の行順と、保存結果の順位・出走状態を別証拠として扱う。発売開始時k・購入時点価格・未参照/前向き成績の不足も残る。本工程だけで予測精度や回収率の改善を示したとは判定しない。

## 証跡

- [画像bankの初回実行](../../artifacts/highhit-pdf-payout-image-bank-20261107/full-first.json)
- [全件summary](../../artifacts/highhit-pdf-payout-image-bank-20261107/full01/coordinator-only/summary.json)
- [二者のpilot表示範囲確認](../../artifacts/highhit-pdf-payout-image-bank-20261107/smoke-viewport-comparison.json)
- [主sourceの初回合成検査](../../artifacts/highhit-pdf-payout-image-bank-20261107/source-validation/validation.json)
- [独立監査結果](../../artifacts/highhit-pdf-payout-image-bank-independent-20261107/run01/audit.json)
- [独立sourceの初回合成検査](../../artifacts/highhit-pdf-payout-image-bank-independent-20261107/source-validation/validation.json)
- [全頭照合の計画](../plan/highhit-pdf-fullfield-join-20261108.md)
