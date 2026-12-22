# 現行と今回の追加情報

| 系統 | 現行利用 | 今回の扱い | 予測に使える時点・制限 |
|---|---|---|---|
| native77 | 市場価格、馬・条件、過去着順、直近後3F順位、着差、人物の因果的集計 | 同じ保存モデル/3又は15seedを対照に再利用 | 180のsource/価格/全頭契約を保持 |
| native100の追加23列 | CYB中間調教T2＋KYI入厩/休養M1 | 現100自身の保存予測を2026 secondary対照 | 実本番は09前のgenuine原版/指数承認/全頭sealが必要 |
| P: SED過去走 | 初期通過位置・最後の記録corner位置・JRDB推定前3Fの相対順位は未使用 | 16数値列。直近eligible源の7指標＋各last3mean＋源数max3＋源レースからの日数 | 正式SED、対象日−7暦日以下にas-of。7日は実到着/PIT証明の代理にはならない |
| T: CHA本追切 | 現100には未使用。旧179で12条件列を探索したのみ | 時計なしT1の12列（4数値/8カテゴリ）を新native全頭へ原本再生成 | 前日公開予定と真正09前原版は別。未確認course/work_state/paired_classは全NA |
| PR: 学習期間 | 現行は2007から前年末まで | Pと同じ特徴値のまま、学習例を直前7暦年へ限定 | 過去全履歴を使う既存career等の特徴定義は変更しない。変更はfit対象期間だけ |
| KYI IDM/総合/基準odds等 | 未使用 | 保留 | 材料/再計算/版の監査が必要。rawがあるだけで利用可としない |
| KYI M2放牧・輸送 | 未使用 | 保留 | 輸送codeの意味未確認。名称カテゴリはtrain-only辞書が必要 |
| KYI E1ブリンカー | 未使用 | 今回は再探索しない | 旧179の3seedではΔNLL+0.00005516、一次不通過。弱い根拠で予算を増やさない |
| CHA追切時計/指数 | 未使用 | 今回除外 | 単位/年代・改訂の立証が未完了。Pでは同じ過去race内の時計由来rankを導出するが、絶対時計を入力しない |
| SKB詳細馬具/脚元 | 未使用、保存raw0 | 保留 | 対象race後の値を今走へ使わない。将来は配信後の過去走として別監査 |
| TYB直前/パドック | 未使用 | 保留 | 発走15分前の実保存版が必要。終了後の累積版を直前版とみなさない |
| KZA/CZA週成績 | native因果集計のみ | 新週集計の流用はしない | 週後の成績を週内へ戻さない |

P16はearly_position/最後の記録corner/early→最後の進退/推定前3F相対rank/後3F相対rank/そのbalance/最後corner→finishの改善と各last3平均。最初cornerが未知なら後のcornerから埋めない。最後位置は最後の有効記録を使い、4列目固定にしない。順位の0/99/範囲外はUnknown、全active馬の有効時計が揃わない過去raceのrankもUnknown。last3meanはvalid値の平均(min_periods1)、源数は値の有効数ではなくeligible過去走数。

正式SED2144ファイル、KYI2144/CHA1968 memberを原本SHAで照合。CHA1964原本/887537行は現承認形式、2008年4原本/1473行だけpayload54byteで現62byte形式に非対応。特定旧版/破損とは断定せずUNSUPPORTED_RECORD_LENGTHとして原本/receiptを残し、そのT追加値をUnknownにする。937475対象行は削除しない。

新特徴は `artifacts/jrdb-feature-probe181/dataset/` のP/T Parquetとlineage/manifest/componentsとして保存し、業務DBへは書き込まない。原本は元CASを保持。元144列は値・型・順序を変更しない。本番44source、既存学習21sourceとpolicy/activation/modelも変更しない。
