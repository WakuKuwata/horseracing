# 各IDの独立二者読取を保つ担当分割

元の全840 ID・105固定8件batch、公開画像/空schema、reader-assignments.json、既存初回記録は変更しない。今後の未読範囲だけ、A streamをteamで分担する。B streamは引き続きhighhit_price_metricsが全105batchを担当する。

| Stream | 担当 | 固定batch | ID数 |
| --- | --- | --- | ---: |
| A | root | B001–B020 | 160 |
| A | calibration_candidate_review | B021–B060 | 320 |
| A | highhit_price_independent | B061–B105 | 360 |
| B | highhit_price_metrics | B001–B105 | 840 |

各IDはA側の一担当とB側の異なる一担当が、他者の初回・抽出候補・教師/順位/結果を見ずに独立初回を封印する。同じ二人が全840を読んだとは表現せず、「AteamとBstream、各IDの二者初回」と報告する。画像生成者/保存pixel監査者の兼務をpipeline独立性と混同しない。

この分割はrootと二つの独立意見で支持された。未読範囲のownerを先に固定し、既露出・兼務を明記、重複/欠落なし、担当外や未封印readerへ値/不一致位置/期待件数を漏らさないことを条件とする。人物/ownerの資格は比較CLIが自動検証しないため、別の固定supplementと担当の初回receipt、最後のglobal coverage照合で拘束する。

rootは旧pilot/代表22頁と新smokeへの露出を保持する。calibration担当はsource/schemaとParquet footerだけで行値/順位/配当は未読。independent担当は保存pixel処理のsource/集計と旧pilot構造画像への露出を保持し、割当範囲の個別金額転記は未実施。B担当は画像bank作者と旧画像確認歴を各recordへ記し、記憶のない露出を未参照と断定しない。どの担当も未参照ROI検証とは呼ばない。

新owner補足は全batch→ID→A/B ownerの対応と、現時点の既存初回のSHAをexclusive保存してから新担当が画像を読む。元assignmentのSHA/schemaはbase契約のまま使い、追加のrole supplement SHAを新初回recordへ付ける。既存初回は書き換えない。担当の交代・例外や不明は別記録とし、黙って担当を替えたり、初回を再転記して置換したりしない。

全員が同じ自由長pair/null/clear/clip/可視stateのschemaを用いる。stateは表示領域の観察であり、全順位の同着不在を保証しない。既定exceptionは後段で再分類せず、両初回後の別構造witnessへ分ける。比較は当該batchの両初回が封印された後だけ、出力はcoordinator-private、公開は集計のみ。

私有の実結果join/教師/勝者ledgerを人間が監査する作業は、両streamの全初回封印後に回す。先に実行する主joinは私有child計算と公開aggregateのみにし、rootを含む画像担当へrace/horse/rank/winner詳細を表示しない。source/schema/footerの確認は継続できる。担当が自分の範囲を終えても、未封印担当へ値・期待件数・相違位置を知らせない。

本補足は作業の壁時計時間を短縮するもので、金額の正しさ、全頭資格、予測時点k/価格、ROIや採用候補数を変更しない。
