# 原画像の二者初回読取と配当候補のbatch照合

全840 ID・105固定batchは既存の画像QA計画、画像bankの公開manifest、reader-assignments.jsonのまま変更しない。reader A/Bは各batchの初回を別のexclusive JSONへ封印する。他者や候補の値を見る前の記録を上書きしない。これはデータQAであり、新しい収益screenではない。

人物・owner資格は元assignmentを変更せず、別のowner補足と各初回receiptで拘束する。採用したA分担はrootがB001～B020、calibration担当がB021～B060、independent担当がB061～B105、Bはmetrics担当が全840 IDである。比較CLIはreader-a/bというファイル役割・現batch・SHA・読取内容を検査するが、人名/agent名/ownerの自動認証はしない。任意のreader名literalをコードで強制せず、actor資格は別補足をfreezeして確認する境界を維持する。

独立意見はreader Bによるsource/schema-onlyの6点を採用する。ID/画像/印字identityの拘束、不明同士の一致を拒否、multiplicityの保持、現batch一致後だけ候補ペアへアクセス、例外の構造不明を隠さないこと、私有出力と前後SHAである。

## 入力と順序

公開manifestが指定する現batchのID順・全8件・重複/余剰なしを両初回へ要求する。公開cardからfullpage・PDF SHA・頁/列へ戻るtraceと、各読取の画像SHAを照合する。印字年月日/会場/回次/開催日数/競走番号をA/Bと原候補で比較し、catalogから未読値を補わない。番組順変更でIDを入れ替えない。

公開reading itemの通常形式はresized/source_card_SHA/imageの既存検査を維持する。oversize形式だけはexact keys `{ids,use_individual_card}`、idsが現ID一件だけ、use_individual_cardのimage recordが現card.imageと全欄一致する場合に許可imageへ加える。他ID・余剰ID・画像record差・余剰keyは拒否する。

最初に二者の現batchだけを比較する。marker・単勝/複勝label・次券種境界=true、clip=false、全pair clear、数値はboolでない整数、観測件数=自己array長を必要とする。null/unknown/uncertain同士は成功にしない。自由長pairを1/2/3件へ強制せず、重複馬番は理由付きHELD。並びを保持して比較し、順序だけの相違も診断へ残し自動sortで解消しない。

A/Bの一致を確認後に、そのIDの既定candidate statusを読む。既定exceptionは再分類せず構造台帳へ残し、人間のstate不一致/不明も記録する。通常候補でもtie/cancelled/unknown観察はHELD。通常・明瞭・一致した現IDだけpositive_pairsの馬番/整数円へアクセスする。原候補の単複listと順序付きで比較する。

保存docのJSON decodeには未選択IDのfieldが存在し得るが、未来batch・二者不一致・不明・既定exceptionのpositive_pairsへアクセスしない。プログラムのアクセスとJSON機械decodeの範囲を区別し、将来値をエラーや公開ログへ出さない。CountingDict等の小合成でアクセス順序を検証する。

原候補は既存の独立計算監査と原manifestのSHAを継承する。選択docのpanel/streamと現batch画像・二者初回・public manifest、source/tests/本計画・レビュー・実runtimeを実比較前にfreezeする。入力/source/runtimeと両初回を前後SHA照合する。新PDF取得/再描画/教師/DB/価格/モデルは参照しない。

## 出力と資格

新exclusive coordinator-only出力へ全8 IDのledgerと不一致/不明理由を残す。stdout/公開例外は集計とerrorclass/phaseだけ。詳細tracebackや読値は私有のまま保存する。正常一致の最上位statusも `AMOUNT_MATCH_PENDING_PIXEL_AUDIT_AND_FULLFIELD` とし、全順位・状態・予測時k・全頭0・ラベル資格・ROI成功へ昇格しない。

初回の転記差は後続witnessへ分離し、不一致を同じ処理の再実行で消さない。コードの初回失敗は保持し、独立診断後の限定1回以外は再試行しない。両初回をまだ持たないbatchは未完了として残す。global coverageは105batchの全8件と全840 IDを最後に照合する。

CLIは単一batchの --protocol と --out に限定する。1worker/1thread、JSON8MiB、gzip行16MiB/stream128MiB、1batch8 ID、入力repo上限5000を運用cap案とし、truncateや自動拡張は行わない。通常件数の制限を読取schemaへ持ち込まない。合成は不明/null/bool、重複/順序/余剰、画像ID、未来/不一致/例外への非access、前後SHA/私有失敗を中心に最小限とする。
