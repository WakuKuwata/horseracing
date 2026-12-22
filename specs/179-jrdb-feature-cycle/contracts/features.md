# Contract: 179許可列・時点・特徴定義

全列はjrdb179_接頭辞を付け、以下の集合を初回schemaとする。原値のdecodeと、モデル入力への許可は別。式/コード表/欠損をschema SHAへ含める。公開コードの意味を確認できない列はsemantic gateで不許可とし、成績を見る前に固定する。

## 共通

- source rowは選択した同じraceのKYIを介してhorse_idへ結ぶ。date/horse_number単独・名前の推測結合は禁止。
- 対象時点は追加群の朝09:00 JST。過去比較はrace_date<対象日かつ依存版が利用可能な履歴だけ。同日情報は使わない。
- 数値欠損はNaN。理由別metadataは台帳へ残し、モデルへ理由別の大量ダミーは足さない。コード00無は意味が立証済みの場合だけ0にし、空欄を0にしない。
- 追加カテゴリはNFKC・前後/連続空白正規化だけ。施設名の類似文字列推測統合はしない。fold trainの頻度50以上だけ個別値、稀少は__RARE__、trainに無い値はNaN。codebookで固定された有限コードは安定tokenで保持するが、model cat mappingはtrain内。
- 自己差に必要な過去値がない場合はNaN。最終値の後方補完や未知を0で置換しない。結果後の今走情報は一切参照しない。

## T1: 本追切 v1（時計なし）

| 列suffix | 型 | 定義 |
|---|---|---|
| workout_days | 数値 | 対象レース日−CHA調教日（日）。0〜60の外はINVALID |
| reps | 数値 | 本追切当日の回数。公表仕様の1桁整数、非正値は未確認としてNaN |
| furlongs | 数値 | 調教F。1〜9の符号、単位はF |
| paired_age | 数値 | 併せ相手の年齢。2〜30の外はINVALID |
| weekday/course/work_kind/work_state/rider | カテゴリ5列 | 曜日/コース/追切種類/追い状態/乗り役のコード |
| paired_result/paired_kind/paired_class | カテゴリ3列 | 相手情報のコード。空欄は併せ無しまたは不明で、先着0等にしない |

原本のテン/中間/終いF・各指数も研究decoderで位置と原整数を監査するが、unit_status=UNVERIFIEDの時計、及びCHAの加工指数は初回のfeature orderに入れない。0.1秒・加速・区間差・自己時計差を推測で作らない。単位が後から立証されても同バッチ中は列を足さず、次レシピにする。

## T2: 中間調教 v1

- 数値4列: workout_index、finish_index、week_before_index、workout_minus_week_before。いずれもCYBの供給者指数単位。差は両値が有効な場合のみ。
- コース使用7列: 坂/W/ダ/芝/プール/障害/ポリの01/00を1/0へ。空欄や別コードはNaN。
- カテゴリ6列: training_type、course_type、distance_type、focus_type、quantity_grade、finish_change_code。
- 一週前項目の導入前はNaN。左詰めのZZ9は許可済み数値文法でtrimし、異常を黙って0にしない。
- KYIの専門紙由来の調教指数・厩舎指数、CYB総合評価・コメントは入れない。
- 指数算出材料・版の監査が足りなければhistorical_revisedの探索だけ。point-in-time用の成績支持を付けない。

## M1: 入厩・休養 v1

- 数値5列: starts_since_entry、stable_days=対象日−入厩日、provided_stable_days、second_in_stable=1(starts_since_entry==2)、stable_days_x_rest56。
- stable_daysは0〜730日。未来・範囲外はINVALID。提供日数は仕様上「今走前に入厩」の列なので、stable_days不一致を即全行破棄せず、両値を分けてfunnelへ記録する。提供日数は0〜999の確認済みコード範囲、対象外はNaN。
- rest56=1(days_since_last≥56)、履歴なしはNaN。積はどちらか不明ならNaN。
- カテゴリ1列: rest_reason。空欄はUNKNOWN/NOT_APPLICABLEの根拠を台帳へ保存し、健康とみなさない。
- 入厩日そのものを絶対日付の数値として入れず、既存days_since_last/tataki_2に対する増分を測る。

## M2: 放牧・輸送 v1

- カテゴリ2列: facility_name、transport_code。
- 数値3列: facility_changed、transport_changed、facility_changed_x_rest56。
- changedは同馬の直近365日以内の直前の出走で、比較する双方が利用可能かつ同一定義のときの不一致indicator。それ以外はNaN。現在の放牧先は近走の施設を含むため、位置や距離には変換しない。
- 施設の勝率、放牧先ランク、厩舎ランクは初回に入れない。施設名の辞書はfold train内に限定。

## E1: ブリンカー v1（KYI限定）

- カテゴリ1列: blinker_code（1初装着、2再装着、3装着）。
- 数値2列: blinker_first=1(code==1)、blinker_rewear=1(code==2)。有効な他コードなら0、空欄はNaN。空欄を非装着とする根拠がない限り、着脱差は作らない。
- 初回schemaはKYI限定に固定する。SKBの詳細馬具は棚卸し・保存/時点検証対象に留め、今回のE1へ後から追加しない。前走SKB遅着を使わない試験は行う。

## Data gateと期間固定

1. 原本/版、公開コード、上記必須列、KYI完全キーを監査する。rawの非空欄率では判定しない。
2. 群のanchor: T1=有効な日付+コース+追切種類、T2=タイプまたは量評価と有効な指数、M1=入厩日と何走目、M2=輸送と施設情報、E1=KYI行/馬具コード解釈。対象外と判明した状態は既知の有効状態として数え、意味不明は数えない。
3. 各年の原本/完全キー供給率≥95%、T1/T2/M1/M2はanchorの意味を解釈できる率≥80%を最低条件とする。希少状態のE1は別に、非空欄ブリンカーの公開コード妥当率≥99%かつ各完全年の有効コード≥200件を要求する（2026部分年は年初から200件）。空欄はUNKNOWNのまま特徴をNaNにし、非装着と推測しない。これは希少な記載を学習する候補であり全馬の装着状態を網羅するとは主張しない。スコア後の閾値変更は禁止し、不成立はDATA_NOT_READY。
4. A_gは2007年以降で、その年から2026-11-08まで各年が条件を満たす最初の完全年。補助列（一週前等）の未導入ではA_gを動かさない。導入時期が未証明の再生成歴史値はproxyモードでのみA_gを定める。
5. DATA_READY群のA=max(A_g)、学習開始は全腕2007年、評価開始=max(2019,A+2)。導入前は追加NAのまま古い基準履歴を保持する。≥3完全年＋2026部分年、≥150開催日、各fold≥50,000学習頭がなければINCOMPARABLEで順位/本検証停止。
6. 対象外・低充足群と理由、共通期間を、スコアを読む前に一度固定する。共通期間確定後の部分群による年削除・欠測馬削除を禁止。

## 必須試験

future/same-day invariance、history-truncate parity、先読みする訂正版/遅着、未知code、空欄/00、CHA単位未立証の列拒否、CYB左詰め、正規ID結合、全頭left join、train-only辞書、同じMorningFreezeでの保存モデル再予測、業務skip/leak-guard不変。
