# 2026-11-08 発走前記録の全予測再構成

**36レース497頭の発走前予測を、保存した原入力から独立再構成できた。価格・時計・全頭・固定選抜条件を満たす対象は29レース395頭のまま。今日の着順・払戻はまだ読んでおらず、回収率や目標達成は未確定である。**

既存6本のモデルについて36×6=216回の独立native推論を初回で完了した。原履歴4表からの138特徴、各モデルのencoder入力、補正・混合・表示head、研究複勝head、保存履歴のcareer/gap整合、モデル/校正器/係数の学習期限を照合した。全頭確率の最大誤差は約1.44×10^-15。追加学習・DB/HTTP・当日結果払戻の読取は0。

encoder比較では、going/weatherの空カテゴリがすべて欠損・codes=-1・順序一致の場合だけ、既知のArrowカテゴリ型表現差を厳密に同値として扱った。432箇所がこの条件に該当し、それ以外は厳密一致。値の補完やカテゴリの自由な読み替えはしておらず、ファイルbyte-identicalと呼ぶ範囲ではない。

別担当は、684個の監査input/source binding、隔離233ファイル、全capture manifest、現在の固定runtime7,044ファイル、46個のrepo import元、206個の非System native元のSHAと参照関係を確認した。LightGBMが静的連結情報で要求するlibomp1ファイルを初回実行前に明示追加し、未登録originを自動追加/無視していない。監査前後のSHAは一致した。元worktreeの変更は追認せず、前日に固定した同じ研究recipeを隔離コピーから再現した。

## 支持する範囲

今日のcapture時に保存したruntime情報はPython/NumPy/Pandasのversionとthreadsだけで、完全なruntime byte closureではなかった。その原記録は変更せず、別に事前固定した現在の監査runtimeで全出力を再構成した。**当時の完全runtimeを後から保存したという証明ではなく、現在の固定環境による再現一致の証拠**である。

発売開始頭数の原本や、固定研究n/kから作る複勝scoreが実払戻事象の較正済み確率であることは、この監査だけでは証明しない。保存価格はその判断時に利用できた値で、最終配当の保証でもない。登録18条件を結果で選び直さず、保存post後の全頭結果と原本に裏付けられた単勝・複勝払戻へ接続する。未確定・未取込・不整合を0円にしない。

29対象は09:29:12 JSTに登録され、93行の条件別選択（重複あり）は09:32:30に耐久保存した。最初の保存postは09:45で、別式の選抜再計算も完全一致した。登録・選抜時に保存したpending flagは書き換えず、この別記録で監査完了を示す。1日だけの損益や利益を目標達成とせず、本番切替・購入は行っていない。

- [発走前登録と選抜の記録](highhit-forward-20261108.md)
- [全予測の独立再構成結果](../../artifacts/highhit-forward-capture-independent-20261108/coordinator-private/run-first/audit.json)
- [全監査素材の別担当metadata確認](../../artifacts/highhit-forward-capture-independent-20261108/full-audit-metadata-review-first.json)
- [過去データ18条件の未達結果](highhit-place-return-temporal-audit-20261108.md)

目標は未達、goalはactiveのまま。次の作業は固定対象の原本精算と未確定理由の記録である。
