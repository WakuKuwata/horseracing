# Research: 179 JRDB特徴量サイクル

作成: 2026-11-10。実装・会員追加取得・DB接続・実学習は行わず、既存コード・manifest・公開仕様を確認した。初期調査は [inventory.md](inventory.md)、独立レビューは [plan-review.md](plan-review.md)。

## D1. 対象と対照

**Decision**: 市場連動v5を実用参照とし、179の時点制約・学習内カテゴリを満たす同条件対照B179を作る。候補はB179の入力に5群を個別追加する。既存主勝率モデルは変更しない。

**Rationale**: v5の77入力（数値66・カテゴリ11）と15seedを確認。legacy direct_return_model.pyは全期間でカテゴリをfactorizeし、既存build_featuresはmutableな現在データを読む。新入力を追加したモデルとの公正比較は、保存v5の再現と179対照への増分を分ける必要がある。

**Alternatives**: v5の成績と候補を直接比較するだけではデータ・時点・辞書修正が混ざる。既存CLIを丸ごと再実行する案もtrain-only要件を満たさないため不採用。

## D2. 保存先

**Decision**: 原本CAS、取得イベント、正規化Parquet、immutable manifestを、永続的なowner checkoutの artifacts/jrdb-feature-cycle179/ に保存する。新DB・migration・業務表への書込みはしない。

**Rationale**: 版・朝freeze・候補ごとの再現に追記保存が適する。元の artifacts/jrdb/ は読取参照し、移動・上書きしない。同じblobを再取得しても観測イベントは別で、昔へ格上げしない。

**Alternatives**: 既存jrdb_files/業務表への全列追加は178の限定取込と指数防止に波及する。研究用DB追加はこの範囲では不要。

## D3. 取得・研究decoder

**Decision**: scrape/jrdb/research179/を新設。JrdbFetcher・URL生成・archive.extract・split_records・decode_fieldの純処理を再利用し、許可列の独立レイアウトを持つ。業務CURRENT_VERSION・all_layouts・値オブジェクト・skipを変えない。

**Rationale**: URLのKIND_DIRSにはCYB/CHA/SKBがあるが、既存cli.ingest_archive_bytesはbuild_meta/CURRENT_VERSION/decode_fileを強制し、3種は未登録のため既存fetch CLIをそのまま利用できない。

**Alternatives**: 業務registryへ指数入りレイアウトを登録すると178 leak-guardを破る。生ファイルを単に取得できることと、既存業務取込可能であることは別。

## D4. 共有送信gate

**Decision**: fetch.pyに後方互換のfile gateを追加し、全JrdbFetcherのHEAD/GETを通す。canonical owner rootはGit common dirから解決し、control dirはownerの artifacts/jrdb/control/ に統一する。明示環境パスは絶対パスかつowner identity一致を要求。テストはtemp gateを明示注入する。

**Rationale**: 現在の間隔はprocess内のみ。研究collectorだけのロックでは既存clientとの同時送信を防げない。

**Alternatives**: 排他を運用宣言だけに頼る案は不採用。DB limiter新設も不要。共通変更の反映は開催終了後に全JRDB取得processを止めて行う。旧processが残る間は共有保証なし。

gateはflockを要求終了まで保持し、last_finished UTCから最小間隔を空ける。lock取得後と待機後にcanonical policyを再読し、enabled/間隔/blackoutを検査する。要求種別・対象年は既存URLパターンから解決し、不明なら無送信。HTTP例外でもfinallyで終了時刻を更新。時刻逆行・破損・lock30秒超過・policy不明は無送信。URL/認証/配信値はcontrol状態へ残さない。

## D5. 時点と歴史版

**Decision**: 当時保存・当時同内容公表・後日取得歴史版・不明の4証拠区分。学習・報告を historical_revised と point_in_time の別バッチにし、混ぜない。前向きはprospective_originalのみ。

**Rationale**: CHAは再作成で馬場差・指数が変わる旨を明記。Last-Modifiedやファイル日付だけでは当時の版を証明できない。研究の業務版優先順位と予測時点の版選択を分離する。

**Alternatives**: 一律前日配信と見なして当時再現を主張する案は棄却。歴史探索の仮定公表時刻はKYI/CYB/CHA=前日23:59:59、正式SED/SRB/SKB=翌木19:00 JSTと固定するが、実証拠ではなく常にproxy表記。非通常開催は予定を推測せずその時点を不明とする。

## D6. 初回の列とCHA単位

**Decision**: [features契約](contracts/features.md)の5群のみ。時計の物理単位が未立証のCHAテン/中間/終いは原整数を保持するが、初回の学習列・差・加速から除外する。T1は日付・コース・強さ・F数・回数・併せ等の検証済み構造化情報で成立を監査する。時計追加は単位根拠を登録した次バッチ。

**Rationale**: 公開CHA仕様はZZ9/3bytesで、秒/0.1秒を明記しない。平均区間と最後1Fも異なる。推測変換を避けても調教の構造化情報は検証可能。

**Alternatives**: 0.1秒と仮定、無単位の数値差で先に学習、T1を無期限停止、の各案は不採用。公開仕様で分かる部分だけを初回レシピへ固定する。T2の供給者指数は別単位として原整数で使い、物理時計とは混ぜない。

## D7. 期間と不足

**Decision**: 学習開始は全腕2007年。項目導入前・公表前は追加列をNAにするが基準の過去履歴を削らない。有効開始年Aは成績を見ず、必須項目の意味・版・コード・継続提供を監査して決める。共通評価はmax(2019, max(A)+2)〜2026-11-08。少なくとも3完全年と2026部分年、150開催日、各fold学習50,000頭を要求する。

**Rationale**: 非空欄だけで開始年を決めるとブリンカーや休養の対象外を誤判定する。既存2007年からの情報を落とすことも新特徴の効果と混ざる。

**Alternatives**: 全列が2007年からあると仮定、群ごとに異なる成績窓で順位付け、成績を見て開始年を動かす案は不採用。共通期間なしはINCOMPARABLE。不足群を外すのは監査段階のみで、スコア後に分母を縮めない。

## D8. 学習・確率・統計

**Decision**: LightGBM binary300round、現行パラメータ、seed1〜3→1〜15。全処理はfold train-only。新校正・early stopping・ハイパラメータ探索なし。raw予測をseed平均してから主NLLだけrace normalizeする。raw LogLoss/Brier/ECE・EVはrawのまま。ECEは既存equal-mass10bin/tie-safeを使用する。

単体5仮説のBonferroniとして両側99%区間（0.5/99.5percentile）、開催日paired ratio bootstrap20,000回、seed20261110。和集合は選択後探索専用。

**Rationale**: 正規化NLLだけ改善してraw確率が悪化する例を防ぐ。lossのseed平均をensemble成績と呼ばない。

**Alternatives**: ECEの等幅/等質量混在、3seed候補と15seed対照、和集合への5群補正流用、検証年で校正fitは不採用。

## D9. 前向き接続

**Decision**: 既存174の朝特徴と単一DecisionQuoteを読取参照し、追加09時freezeと候補の並走結果を別artifactへ保存。候補計算を既存captureのdeadline内に入れない。開始・停止は手動。

**Rationale**: 既存175 CandidateEnsembleは77入力向けで、candidate_racesは朝の既存列だけを渡す。追加列を登録しただけでは動かない。既存near_postも朝特徴→判断時市場置換であり、騎手等をその場で再構築しない。

**Alternatives**: ensemble_dirとして既存175へ直接登録、あとから追加特徴を再構築、独自に二度目の価格取得、は不採用。179レポートは既存表示更新規則と同じ条件を参考に測定するが、正式な175採用互換は未成立と明記する。

## D10. 実行環境・予算

**Decision**: live/.venvのPython3.12.13を研究CLI共通runtimeにする。確認版: pandas3.0.3/numpy2.5.0/LightGBM4.6.0/pyarrow24.0.0/httpx0.28.1/SQLAlchemy2.0.51。既存依存で足り、lock更新は原則なし。native版/OSも実験manifestに固定する。

**Rationale**: liveはscrape/trainingを持ち、特徴・原本の両方を扱える。新しいsys.path操作や別環境の混用を避ける。

**Alternatives**: 個別venvの混用は再現性が弱い。全対象年数F≤8なら最大69F=552fit、smoke最大12fit。max2 worker×各1thread、合計RSS16GiB、総worker時間12hを上限とし、超過は停止して部分結果を保存する。

## 未確認事実を設計未決にしない規則

CYB/CHA/SKBの実充足・コード・当時版は未取得のため未測定。設計上は監査・拒否・探索専用・不足群を固定したので、確認できないまま無制限に推測実装しない。plan段階で会員取得や学習を実行する必要はない。未知の値の扱いは上記契約で解決済みで、残るのは実装時のdata gateである。
