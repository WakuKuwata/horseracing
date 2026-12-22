# 公式ページXと保存nk:Xの精算用identity観測

原表示の27順位・8単複払戻の別抽出は一致したが、保存予測のhorse_idがnk:X、公式URI参照がXのためreader初回はliteral照合で停止した。初回failure/source/原物は保持し、単純なprefix除去や名前結合で通さない。原予測・選抜・ID・DBは変更しない。

既存jra/alias.pyの同一レース文脈の対応規則を基準に、既に発走後guardを通過した福島1R/東京1Rだけ、現在のidentity metadataをREAD ONLY/REPEATABLE READで観測する。5SELECT（clock前後2、27候補の出走ID/馬番/started/馬名join1、X/nk:X最大54master候補1、netkeiba/horse最大27mapping候補1）以内、接続/statement timeout5秒。取得capは28/55/28で、資格上限27/54/27を超えた1行をoverflow検知に使う。結果・払戻・特徴をqueryせず、クレデンシャルは既存安全providerの固定AST/5field検査をメモリ内で再利用し、env/argv/出力へ記録しない。生例外は表示せずclass/phaseだけ。rollback/closeを記録する。

取得したraw metadataをqualification前に先封印する。候補はsame-race X/nk:Xが一意で、元stored forecast ID・馬番・started集合が一致することが必要。nk別名ではplain masterが無く、mappingがmissing/unmappedであり、master名とjoin名が公式の非空表示名へ厳格一致するときだけ、今回snapshotの精算用対応を認める。未知状態・mapped/conflict/rejected・二重master・欠損/異名・field変化はhold。名前一致だけを同一性の証明にしない。全頭を満たしたrace単位でのみ資格を出す。

primary_reference_id=X と stored_candidate_id=nk:X は別列に保持する。これは現在の精算identity観測であり、9:27の予測時点にその名前・mapping情報が保存されていたと遡及しない。新入力を予測特徴へ戻さず、モデル/全93選抜は不変。新fit/native0、DB書込0。

source・既存alias契約・namespace独立診断・全原物・候補・安全provider/source review/runtimeを事前freezeする。11個の閉じたfake境界検査は初回PASS。独立source/designレビュー後に1snapshotだけ取得し、結果を別担当が再判定する。このmetadataが揃ってから原readerの有限1retryを別source/outで行う。失敗を消さず、同じreaderの2回目retryは禁止。元DB予備判定とgoal/adopt=falseは維持し、identity観測だけをROI改善と呼ばない。
