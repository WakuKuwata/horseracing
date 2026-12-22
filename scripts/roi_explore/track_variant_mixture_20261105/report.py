"""Render the completed fixed V-transfer experiment, without scoring or fitting."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/track-variant-mixture-20261105"
QA = ROOT / "artifacts/track-variant-mixture-independent-20261105"
DEST = ROOT / "docs/research/track-variant-mixture-20261105.md"
HELPER = ROOT / "scripts/roi_explore/member_preweight_calibration_20261104/report.py"
spec = importlib.util.spec_from_file_location("track_variant_mix_report_tables", HELPER)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def read(path):
    return json.loads(path.read_text())


def primary_metrics(accuracy):
    rows = []
    for head in ("win", "top2", "top3"):
        for metric in ("logloss", "brier", "ece"):
            before = accuracy["arms"]["control"]["heads"][head][metric]
            after = accuracy["arms"]["candidate"]["heads"][head][metric]
            rows.append([head + "/" + metric, T.value(before), T.value(after), T.value(after-before)])
    return T.table(["主preweight品質指標", "元6本", "補正6本", "差"], rows)


def accounting(record):
    rows = []
    for arm, label in (("control", "元6本"), ("candidate", "補正6本")):
        p = record["arms"][arm]
        rows.append([label, p["n_bets"], p["n_hits"], f'{p["stake_yen"]:,}',
            f'{p["return_yen"]:,}', f'{p["profit_yen"]:+,}', T.pct(p["roi"]),
            f'{p["max_drawdown_yen"]:,}', f'{p["profit_with_top5_returns_zero_yen"]:+,}'])
    return T.table(["条件", "買い目", "的中", "投資円", "払戻円", "損益円", "回収率", "最大DD円", "上位5払戻を除いた損益円"], rows)


def main():
    result, decision = read(OUT / "score-report.json"), read(OUT / "decision.json")
    for path in (OUT / "fit-complete.json", OUT / "selfcheck-report.json", QA / "preflight/result.json", QA / "full/result.json"):
        if read(path)["status"].upper() != "PASS":
            raise ValueError("Training, input audit, selfcheck and full independent audit must pass")
    accuracy = result["accuracy"]["preweight"]["primary"]
    primary = result["roi"]["downstream151"]["preweight"]["ev1_flat100cap10"]
    nll, roi = accuracy["differences"], primary["candidate_minus_control"]
    conclusion = "通過" if decision["continuation_allowed"] else "不通過"
    lines = ["# 固定した過去走日の馬場差推定を現行6メンバーへ移植した増分", "",
        f"2026年11月5日。固定1候補を7年×3seedで検証した。**追加継続条件は{conclusion}。**", "",
        f"主勝者NLLは{accuracy['arms']['control']['winner_nll']:.8f}→{accuracy['arms']['candidate']['winner_nll']:.8f}（差{nll['winner_nll']:+.8f}）。主151回収率は{T.pct(primary['arms']['control']['roi'])}→{T.pct(primary['arms']['candidate']['roi'])}、利益差{roi['profit_yen']:+,}円。", "",
        f"固定基準での精度改善支持は{'あり' if decision['accuracy_increment_supported'] else 'なし'}、主151の回収率・利益改善支持は{'あり' if decision['historical_roi_increment_supported'] else 'なし'}。予測精度と購入成績の結論を分ける。", "",
        "## 検証した変更と原入力の再現", "",
        "joint125×seed42/43/44の061速度5列（平均/最高/直近3/前走/件数）だけを差替え、anchor138×同3seedの130保存cacheと各1/6で混合した。joint3側への変更による6本混合の増分であり、全6本を速度補正して再学習した実験ではない。SD/日齢/KF/相対能力/厳密過去TE/テン3F欠損学習は合成していない。", "",
        "111の元sourceから061を再構築し、snapshot958,011行の原5列はfloat64値・有限bit・NaN位置まで全一致した。ところが前回screenのclean素材は不整合history2raceを除外し、元の15有効観測が削られていた。共通原観測47件のセルmu/std/zにも差があり、前回の原5列を使うだけで124行/106raceが変化する。補正済みzの直接移植は履歴QA差を合成するため採らなかった。", "",
        "今回移植したのは、前回clean historyから推定済みのrace別V（秒/km）だけである。race_id/date/venue/surface/going/distanceを照合し、元111の全740,386有効観測・時計・mu/stdを保持して、t_adj=t+V×distance/1000、新z=clip((元mu−t_adj)/元SD,±5)とした。V=0は原zをbit-copy。固定bad407の15観測はV0で残し、その他の参照欠落はfailとした。count/欠測を変えず、5列以外の全列・index・順序・dtype・カテゴリを保持した。", "",
        "V推定用clean poolと最終集約用original111 poolを分けている。旧補正zを一切コピーせず、元111上でVを再推定したとも称しない。既知の不整合履歴15件を品質修復せず引き継ぐ点と、最終のbest/recent3等が前回clean84版と同じではない点を限界として残す。", "",
        "Vは同馬同surfaceの過去3有効z・race同一馬集合の中央値・class onehot10＋能力のridge20（prior能力傾き1）から作った同日他race時計残差である。推定は過去有効100race/同class10raceを要し、全当日予測後に更新、自己raceを除く他3race以上のmedianをn/(n+3)で縮約、±2秒/kmへclipした。クラス/能力/ペース等の交絡を除き切った物理馬場差ではない。原推定のsource・日次係数・V・独立証跡を固定し、今回の回帰再fit/閾値選択は0。", "",
        "履歴dのprior/係数は<d、同日donorはdで自己race除外、対象日Dの特徴はd<Dの二段cutoffを維持した。OOF block内の先行日の既知履歴は後日の特徴に使えるが、tree/finalencoderはblock前だけを学ぶ。", "",
        "## 学習・校正・混合", "",
        "2020〜2026×seed42/43/44の21outer、校正inner7本ずつを含む168boosterを各900roundで新規学習した。元125列/順序、PL Top3、2007〜前年末、STARTED/DNF/同着/完備の元契約、元training TE10、体重mask .5/seed20260810、colsample1.0、自然テン3F、LightGBM4.6.0 nativeを固定した。原TE bindingは置換せず、全fitの予測用TE encoder/maps・recipe・行数/キー/分割/時点を旧対応本体へ照合した。", "",
        "新7innerのfull過去OOF rawから元方式isotonicを21器再fitした。full/preweight双方で新モデル・新校正器を使うためfullはA/Aではない。preweightは当日weight/weight_diff/carried_weight_ratioだけmaskし、prev_weightを保持した。", "",
        "原joint補正β/γ・候補自身centered_logp・anchor3・各1/6・132同年/同regime過去年λ・131eps0・151係数を双方固定した。係数/λの再fitは0。元6本混合と対照full/preweightの全頭parityを検査した。これは固定係数を移送した差替え増分であり、補正を含むモデルの最適性能上限ではない。", "",
        "## 予測精度", "", T.accuracy_rows(result), "", primary_metrics(accuracy), "",
        "主preweightは2021〜2026-08-23。2020は表示λ初期化年で、全7年もallとして併記。主全19,574race/268,368頭、NLL適格19,543race/606日、品質完備19,573race/268,352頭。seed数を独立race数にせず、同じ6本ensembleの1予測を比較する。Top2/3は同λの派生headで、非勝者同着とtie-free確率和kの不一致は元教師の参考診断として残した。", "",
        "### 年別preweight", ""]
    rows = []
    for year, a in result["accuracy"]["preweight"]["by_year"].items():
        d, b = a["differences"], a["nll_bootstrap"]
        rows.append([year, T.value(d["winner_nll"]), T.ci([b["ci_low"], b["ci_high"]]), T.value(d["top2_logloss"]), T.value(d["top3_logloss"]), T.value(d["win_ece"])])
    lines += [T.table(["年", "NLL差", "98.75%CI", "Top2 LL差", "Top3 LL差", "ECE差"], rows), "",
        "## 主の下流151購入", "", T.roi_rows(result, "downstream151"), "",
        "主preweight・EV>1.0の会計と下振れ診断：", "", accounting(primary), "",
        T.table(["年", "元回収率", "補正回収率", "損益差円", "元最大DD円", "補正最大DD円"],
            [[year, T.pct(v["control"]["roi"]), T.pct(v["candidate"]["roi"]),
                f'{v["candidate"]["profit_yen"]-v["control"]["profit_yen"]:+,}',
                f'{v["control"]["max_drawdown_yen"]:,}', f'{v["candidate"]["max_drawdown_yen"]:,}']
             for year, v in primary["by_year"].items()]), "",
        "2022〜2026-06-21の14,893race/205,786頭/482日。主preweight・EV>1.0・各100円・EV順最大10頭・上限1000円、残額現金。EV>1.2/fullは固定感度。元unweighted MEV15・q・原過去年係数を固定し能力pだけ差替えた。保存価格×勝者の参考決済で、発走前の実収益ではない。", "",
        f"主買い目は追加{primary['turnover']['added']['n_bets']}点（{primary['turnover']['added']['n_hits']}的中）、除外{primary['turnover']['removed']['n_bets']}点（{primary['turnover']['removed']['n_hits']}的中）。払戻差{primary['arms']['candidate']['return_yen']-primary['arms']['control']['return_yen']:+,}円、投資差{primary['arms']['candidate']['stake_yen']-primary['arms']['control']['stake_yen']:+,}円、損益差{roi['profit_yen']:+,}円。", "",
        "## 判断時オッズの151購入", "", T.roi_rows(result, "quote151"), "",
        "111と全頭field一致する131race/1,761頭/4日（2026-08-15〜08-23）だけ。qはO_J逆数の全頭正規化、MEVはO_J版77入力に元unweighted15本を適用したraw平均後clipで全頭正規化しない。保存current_ens15とparity、15本のschema/2025末cutoff/300roundを確認し、固定2026係数と公式払戻で精算した。", "",
        "## 能力pからの直接購入", "", "長期保存価格：", "", T.roi_rows(result, "direct_closing"), "", "判断時オッズ＋公式払戻：", "", T.roi_rows(result, "quote"), "",
        "判断時preweight・直接flat100の会計：", "", accounting(result["roi"]["quote"]["preweight"]["flat100"]), "",
        "EV>1.2のflat100/budget1000を固定。長期は2021〜2026-06-21の18,213race、判断時主flat100/副budget1000。購入は予測pとO_Jで選び、精算だけ公式payoutを使う。389全raceや10月31日までを測ったのではない。125/138入力は事後snapshotで、当時捕捉済み特徴ではない。", "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4000・seed20261105・98.75%CI。無購入日も含め、ROI差は各反復の払戻/投資比、利益差は共通race当たり。片腕0投資が1反復でもあればROI CIはnull、利益CIは全反復を使う。保存seed結果に条件付きで、再学習分散や過去全探索の多重性を解消しない。", "",
        T.table(["判定", "結果"], [["主NLL＋品質の精度改善支持", decision["accuracy_increment_supported"]], ["主151 ROI/利益改善支持", decision["historical_roi_increment_supported"]], ["両方の改善支持", decision["joint_accuracy_roi_supported"]], ["点推定継続", decision["continuation_allowed"]]]), "",
        T.table(["継続条件", "結果"], list(decision["continuation_conditions"].items())), "",
        "精度支持は主NLL差<0かつCI上端<0、Top2/3 LL差≤+.0005、ECE差≤+.001。ROI支持は主ROI差と共通race利益差の両CI下端>0。継続は主NLL点差負・品質guard・主151ROI/利益点差正・判断時直接flat100利益差非負/候補買目あり・固定混合/独立監査PASSのAND。結果後にV/列/期間/seed/購入規則を選び直さず、can_adopt=false/eligible_for_verdict=false。", "",
        "## 結果の解釈", "",
        f"主の買い目変更は追加{primary['turnover']['added']['n_bets']}点/{primary['turnover']['added']['n_hits']}的中と除外{primary['turnover']['removed']['n_bets']}点/{primary['turnover']['removed']['n_hits']}的中で、主損益差は{roi['profit_yen']:+,}円。能力予測のNLL改善を、そのまま期待値による選抜・払戻の改善とは扱わない。", "",
        ("今回の固定した差替えは回収率改善の継続条件を満たさなかった。精度側の信号と購入成績を区別して研究成果を保存し、この結果から購入閾値・混合係数・V定義を再調整して改善成功へ置き換えることはしない。本番への反映は見送る。" if not decision["continuation_allowed"] else "固定した点推定の継続条件を満たした。ただし既往参照済み期間での研究結果であり、今回だけで本番採用や将来回収率を確定しない。"), "",
        "## 保存・検証・限界", "",
        "専用51テストと対象Ruffを通過した。準備の初回は原観測の日付解像度[s]と診断Parquet再読の[ms]のdtype比較で停止した。原source/protocol/logを保持し、独立再現と740,386日付のns全値/NaT/0時一致を確認した後、診断比較用コピーの日付1列だけns化した。観測そのもの・元matrixのdtype・zero全列A/A・V式/閾値/対象は変えず、数値finitebitの一致条件を維持した。初回停止時の追加model fitは0。", "",
        "採点CLIの初回呼び出しはrootの必須--out指定漏れでargparse exit2となった。source/log/command/exitを保持し、独立担当が採点本体の実行前・成果物0件であることを確認した後、source変更0で引数だけ訂正して1回実行した。追加の学習・混合計算は0。", "",
        "訂正呼び出しはpreweight/fullの全計算と48台帳の保存後、相対出力パスをROOT相対SHAへ変換する末尾処理で停止し、メモリ上の集計辞書を失った。全56保存物のSHAとsource/log/traceを別保全し、元採点プログラムは3回目を起動していない。新しい独立補助で保存予測と全台帳の全キー/p/EV/選択/払戻/race・day会計を別式で照合し、固定seed・B・CI・全対象の集計辞書を再計算して出版した。元authorの未保存辞書との全値一致は証明できず、後続full監査の統計値照合は同じ固定oracleによる再確認である。異なる第二の独立採点実装との一致や、数値再計算0とは扱わない。本体/OOF/混合の独立再生と、元保存台帳の独立照合は維持した。", "",
        "原入力zero全列A/A、5round/2OOFのplain perrace・zero batch・candidate batch計6booster/3校正器、実zero2026s42 outer900roundの旧本体bytes/全予測A/A1booster/校正fit0を別に実施した。主168booster/21器と合わせ175booster/24校正器。native marginのみbatch化しrace softmaxを維持した。", "",
        "全168新outer/inner本体・前処理/校正器/metadata/fit trace、全OOF margin/raw/教師/キー、全outer3head、6混合成分、全16購入条件/32race-day会計を保存。独立担当が全入力・新旧336joint本体・quote15本体・OOF校正・全頭予測・混合・元保存会計を検算し、指標/CI/判定を再構成した。anchor3はcache来歴/不変の検証で、年次本体再推論ではない。", "",
        "過去に参照した開発期間と4日の判断時診断であり、未使用holdoutではない。本番・DB・旧source/成果物は変更していない。", ""]
    for path, label in [(ROOT / "docs/plan/track-variant-mixture-20261105.md", "固定計画"), (OUT / "diagnostic/result.json", "原5列と履歴差の全行診断"), (OUT / "input-summary.json", "移植と準備"), (OUT / "protocol.json", "全依存固定"), (OUT / "fit-complete.json", "全21outer完了"), (OUT / "score-report.json", "全指標・会計・CI"), (QA / "score-recovery/result.json", "独立した集計辞書の再構成・出版"), (OUT / "score-attempt02/flow-certificate.json", "出版停止の制御フロー・保全証跡"), (OUT / "decision.json", "最終固定判定"), (OUT / "selfcheck-report.json", "保存仕様点検"), (QA / "preflight/result.json", "独立全入力検算"), (QA / "full/result.json", "独立全本体・会計検算"), (OUT / "completion-validation.json", "最終検証")]:
        lines.append(f"- [{label}]({path})")
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    print(str(DEST), flush=True)


if __name__ == "__main__":
    main()
