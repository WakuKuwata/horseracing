# 発走前記録CLIの数値型保存境界と限定再実行

2026年11月7日。新CLIの初回run01は7.06秒で停止した。新規native推論・fitに入る前、raw-race_horsesのParquet保存で `ArrowInvalid: Could not convert Decimal('55') ... double, jockey_weight object` を検出した。原source/223bindings protocol/run01/部分Parquet/失敗と実行ログを保持する。DBはREAD ONLY/RR、当日結果は存在COUNTのみ、着順・払戻値は未読である。

独立診断は、履歴 `load_frames` が `pd.read_sql(coerce_float=True)` でNumericをfloatへ変換する一方、targetを `pd.DataFrame(SQL dicts)` で追加するとDecimalが残り、concat後にfloatとDecimalが同じobject列へ混在する型境界と確定した。独立合成で同じArrowInvalidを再現し、`DataFrame.from_records(records, coerce_float=True)` をtargetのraces/entries両方へ使えば、数値6列が元loaderと同じfloat64となり、元数値とParquet roundtripが一致することを確認した。

原run.py/contract.pyを変更せず、新retry01.pyを静的派生として保存する。変更はtarget_racesとtarget_entriesの2constructorを上記の原loader同等変換へ揃えること、変換前target SQL dictをDecimal文字列のraw JSONで別保存すること、型修正の注記だけに限定する。モデル・固定λ・138特徴・時刻/価格/field/COUNT/正式admissionガードを変更しない。任意の補完や価格の丸め・勝敗による除外をしない。

元constructorへ戻すと原モジュールと一致するAST証明、Decimal/null/複数列/原値保存の合成、独立レビューを通過させ、supplemental source・計画・原失敗・型診断を別protocolに固定してから新run02へ一度だけ実行する。実日付と時計を再取得し、その時点で未来の対象を選び直す。原run01や旧9snapshotを適格へ昇格せず、古い価格/予測を新時点へ付け替えない。新規fit/本番/DB更新/HTTP取得0。実native予測回数は別に記録する。
