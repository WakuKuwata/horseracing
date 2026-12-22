"""Render the audited finite coefficient-refit experiment without new scoring."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/track-variant-stack-refit-20261105"
QA = ROOT / "artifacts/track-variant-stack-refit-independent-20261105"
DEST = ROOT / "docs/research/track-variant-stack-refit-20261105.md"
HELPER = ROOT / "scripts/roi_explore/member_preweight_calibration_20261104/report.py"
spec = importlib.util.spec_from_file_location("vstack_report_tables", HELPER)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
C1, C2 = "refit_minus_transfer", "refit_minus_control"
NAMES = {C1: "C1 再fit−V固定係数", C2: "C2 再fit−現行F"}


def read(path):
    return json.loads(path.read_text())


def arm_records(result, kind, regime, policy="ev1_flat100cap10"):
    first = result["roi"][kind][regime][C1][policy]
    second = result["roi"][kind][regime][C2][policy]
    if first["arms"]["candidate"] != second["arms"]["candidate"]:
        raise ValueError("Both contrasts must refer to the same final candidate")
    return {"現行F・元方式再現": second["arms"]["control"],
            "馬場差V・元F係数固定": first["arms"]["control"],
            "馬場差V・係数再fit": second["arms"]["candidate"]}


def accuracy_table(result, quote=False):
    rows = []
    source = result["quote_accuracy"] if quote else result["accuracy"]
    for regime in ("preweight", "full"):
        for contrast in (C1, C2):
            a = source[regime][contrast] if quote else source[regime][contrast]["primary"]
            d, b = a["differences"], a["nll_bootstrap"]
            rows.append([regime+"/"+NAMES[contrast], a["arms"]["control"]["n_eligible_races"],
                T.value(a["arms"]["control"]["winner_nll"], 9), T.value(a["arms"]["candidate"]["winner_nll"], 9),
                T.value(d["winner_nll"], 9), T.ci([b["ci_low"], b["ci_high"]], digits=9),
                T.value(d["top2_logloss"], 9), T.value(d["top3_logloss"], 9), T.value(d["win_ece"], 9)])
    return T.table(["比較", "NLL適格race", "参照NLL", "再fit NLL", "NLL差", "98.75%CI", "Top2 LL差", "Top3 LL差", "win ECE差"], rows)


def roi_table(result, kind):
    rows = []
    for regime in ("preweight", "full"):
        for contrast in (C1, C2):
            for policy, r in result["roi"][kind][regime][contrast].items():
                d, c, n = r["candidate_minus_control"], r["arms"]["control"], r["arms"]["candidate"]
                rows.append([regime+"/"+NAMES[contrast]+"/"+policy, r["n_races"],
                    f'{c["n_bets"]}/{c["n_hits"]}', f'{n["n_bets"]}/{n["n_hits"]}',
                    T.pct(c["roi"]), T.pct(n["roi"]), f'{d["profit_yen"]:+,}',
                    T.ci(d["roi_ci9875"], 100., 3), T.ci(d["profit_per_common_race_ci9875"], digits=6)])
    return T.table(["比較/購入規則", "race", "参照買目/的中", "再fit買目/的中", "参照回収率", "再fit回収率", "利益差円", "ROI差CI・pt", "共通1race利益差CI・円"], rows)


def accounts(result, kind):
    return T.table(["主preweight/EV1", "買い目", "的中", "投資円", "払戻円", "利益円", "回収率", "最大DD円", "上位5払戻0の利益円"],
        [[name, p["n_bets"], p["n_hits"], f'{p["stake_yen"]:,}', f'{p["return_yen"]:,}',
          f'{p["profit_yen"]:+,}', T.pct(p["roi"]), f'{p["max_drawdown_yen"]:,}',
          f'{p["profit_with_top5_returns_zero_yen"]:+,}'] for name, p in arm_records(result, kind, "preweight").items()])


def main():
    result, decision = read(OUT / "score-report.json"), read(OUT / "decision.json")
    for path in (OUT / "prepare-receipt.json", OUT / "smoke-report.json", OUT / "fit-complete.json",
                 QA / "preflight.json", QA / "full/result.json"):
        if read(path)["status"].upper() != "PASS":
            raise ValueError("All phases must pass before publishing")
    first = result["accuracy"]["preweight"][C1]["primary"]
    second = result["accuracy"]["preweight"][C2]["primary"]
    c1 = result["roi"]["closing"]["preweight"][C1]["ev1_flat100cap10"]
    c2 = result["roi"]["closing"]["preweight"][C2]["ev1_flat100cap10"]
    q1 = result["roi"]["quote"]["preweight"][C1]["ev1_flat100cap10"]
    q2 = result["roi"]["quote"]["preweight"][C2]["ev1_flat100cap10"]
    success = decision["joint_accuracy_roi_supported"]
    lines = ["# 馬場差補正の能力予測に合わせた市場混合係数の年次再学習", "",
        "2026年11月5日。過去の結果を踏まえ、固定したV-onlyの下流適合を25回の係数最適化で完遂した。",
        f"**今回の方法による予測精度と歴史回収率の両方の改善支持は{'あり' if success else 'なし'}。** 本番は変更しない。", "",
        f"主C1（係数再fit−固定移送）の最終市場混合NLL差は{first['differences']['winner_nll']:+.9f}、回収率は{T.pct(c1['arms']['control']['roi'])}→{T.pct(c1['arms']['candidate']['roi'])}、利益差{c1['candidate_minus_control']['profit_yen']:+,}円。", "",
        f"実用参照C2（完成pipelineの現行比）のNLLは{second['arms']['control']['winner_nll']:.9f}→{second['arms']['candidate']['winner_nll']:.9f}、回収率は{T.pct(c2['arms']['control']['roi'])}→{T.pct(c2['arms']['candidate']['roi'])}、利益差{c2['candidate_minus_control']['profit_yen']:+,}円。", "",
        f"判断時151・131raceの主政策利益差はC1 {q1['candidate_minus_control']['profit_yen']:+,}円、C2 {q2['candidate_minus_control']['profit_yen']:+,}円。点差と区間支持を分けて読む。", "",
        "## 選定と既往との違い", "",
        "過去の馬場差補正Vは能力NLL差−.002012、98.75%CI上端も負だったが、旧151係数をそのまま移送した購入はROI103.40→103.39%、利益差−110円で旧継続条件に不通過だった。異質U追加も能力精度を改善した一方、ROI増加の区間は0を跨ぎ判断時直接利益が減った。これらの旧判定は変更しない。", "",
        "今回は能力pをさらに変更せず、そのpに合わせた市場q/MEV/能力の組合せ係数を各年の前年までのOOSだけで学び直す未検証部分を優先した。固定PLの別stage重み、休養明け順序、人のrecent pairは既存の近接負結果や重複が多く、今回は保留した。Uも同時に再fitして良い方を選ぶことはしていない。Vは年次本体・前処理・OOF/校正器が保存・監査済みという再現性も選定根拠にした。独立担当も同じ優先順位に到達した。", "",
        "今回の精度対象は市場を含む最終出力であり、能力19,543raceの旧NLLへ新利得を加算しない。能力直接購入の既知−860円は今回係数を変えても不変なので、今回のAND判定へ持ち込まない。新たな最終151の比較として固定登録し、旧gateを救済した研究とはしない。", "",
        "## 固定したモデル・時点・比較", "",
        "F=元6member能力勝率、V=固定した馬場差補正能力勝率。softmax(a log q+b log MEV+c log ability)の3係数を使用した。C1=candidate(V再fit)−transfer(Vへ元F係数固定移送)は再fitの純増分、C2=candidate−control(Fを原方式で再fitしたA/A)は現行比。両方を全報告し、良い比較へ主を変更しない。", "",
        "元151と同じ2020以降expanding・最初の2020/21はfit専用・各年y未満でfit・2022〜26で評価、bounds[0,5]、NLL/L-BFGS-B/ftol1e-13/gtol1e-8/maxiter1000を固定。reduced(q/MEV)を各年初期[1,0]からfitし、F/Vのfull/preweightは同じreduced係数+[0]から開始した。5年×(reduced1+F2+V2)=25回。booster/isotonic/特徴量学習0、追加探索/拡大0。係数は指数であり、パーセントの寄与率ではない。", "",
        "全21,535race/298,217頭を元151入力層から再構成し、warmup6,642race/92,431頭を保持した。原151の評価14,893race/205,786頭/482日と全元列は一致し、Vは全頭field/key/date/馬番を照合して結合。独立入力再構築も全値最大差0だった。係数再fitは未来の評価年や判断時結果を使わない。", "",
        "Fの再fit係数は元151へabs1e-8、全頭pはabs1e-10、EV1/EV1.2の購入集合と会計はexact一致を要求した。実測はreduced5/F10の全15再現fitで係数差0・確率差0・保存買い目exactだった。Vtransferも前回全頭下流p/購入へ照合した。旧driverのsource変更は既存のoriginal-source-recovery証跡を検証し、履歴のdriverを実行/importして過去の学習を再現したと偽らない。", "",
        "## 最終市場混合の予測精度", "", accuracy_table(result), "",
        "主preweightは全14,893race。Top2/3は同じ132同年/regimeの過去年λと131eps0を混合後winへ適用した派生診断で、市場専用の新stage校正ではない。元教師の非勝者同着とtie-freeな和kの不一致を留保する。ECEは全頭pool equal-mass10、LLはclip1e-15。", ""]
    quality = []
    arms = {"現行F": second["arms"]["control"], "V固定係数": first["arms"]["control"], "V再fit": first["arms"]["candidate"]}
    for head in ("win", "top2", "top3"):
        for metric in ("logloss", "brier", "ece"):
            quality.append([head+"/"+metric, *[T.value(a["heads"][head][metric], 9) for a in arms.values()]])
    lines += [T.table(["主preweight品質", *arms], quality), "", "### 年別preweightの差", ""]
    annual = []
    for year, aa in result["accuracy"]["preweight"][C1]["by_year"].items():
        bb = result["accuracy"]["preweight"][C2]["by_year"][year]
        r1, r2 = c1["by_year"][year], c2["by_year"][year]
        annual.append([year, T.value(aa["differences"]["winner_nll"], 9), T.value(bb["differences"]["winner_nll"], 9),
            T.pct(r2["control"]["roi"]), T.pct(r1["control"]["roi"]), T.pct(r1["candidate"]["roi"]),
            f'{r1["candidate"]["profit_yen"]-r1["control"]["profit_yen"]:+,}',
            f'{r2["candidate"]["profit_yen"]-r2["control"]["profit_yen"]:+,}'])
    lines += [T.table(["年", "C1 NLL差", "C2 NLL差", "現行ROI", "V固定ROI", "V再fit ROI", "C1利益差円", "C2利益差円"], annual), "",
        "## 保存価格による購入試算", "", accounts(result, "closing"), "", roi_table(result, "closing"), "",
        "主政策はpreweight・EV>1・各100円・EV降順最大10頭・上限1000円・余り現金。EV1.2/fullは固定感度。確定側保存価格×winnerによる参考払戻であり、発走前実行利益や公式実収益ではない。DDの同日順はrace_id、上位5払戻0は投資を残した感度で新規購入規則ではない。", "",
        "## 判断時オッズ＋公式払戻の151診断", "", accounts(result, "quote"), "", roi_table(result, "quote"), "",
        "2026-08-15〜23の131race/1,761頭/4日に限定。qはO_J逆数全頭正規化、MEVは元unweighted15本のO_J入力raw平均後clipで、全頭正規化しない。旧15本体再推論/当時current_ens15パリティの保存監査閉包を検証し、その保存値を今回再利用した。今回新たなnative再生は0。F/V能力は年次snapshot/保存予測由来の事後再構築で、当時捕捉した能力入力ではない。2026係数は2025末までのclosing材料でfitしているため、判断時の分布に専用適合したものでもない。389raceや10/31へ広げず、4日の少標本診断を長期と同じ証拠にしない。", "",
        "判断時の最終pの精度：", "", accuracy_table(result, quote=True), "",
        'この4日ではC2の勝者NLL差の区間は負だが、win ECEは.015682→.016815（差+.001133）と悪化した。参考として主精度の許容幅+.001との比較では超えており、判断時の品質全体が改善したとは扱わない。これは診断上の留保で、新しい採否条件を後付けしたものではない。', "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4000・seed20261105・98.75%CI。ROIは各反復の払戻/投資比、無購入レース/日も共通母数へ残す。0投資反復が一つでもあればROI CI=null、共通1race利益差は全反復。保存した係数/予測pipeline条件付きの標本変動で、bootstrap内の係数再fitや過去研究全体の探索多重性を含まない。", ""]
    rows = []
    for contrast, d in decision["contrasts"].items():
        rows.append([NAMES[contrast], d["accuracy_increment_supported"], d["historical_roi_point_improvement"],
            d["historical_roi_increment_supported"], d["quote_roi_point_improvement"], d["quote_roi_increment_supported"]])
    lines += [T.table(["比較", "精度改善支持", "歴史ROI/利益点改善", "歴史ROI/利益支持", "判断時ROI/利益点改善", "判断時ROI/利益支持"], rows), "",
        f"両比較の精度・歴史ROI支持と独立PASSのAND：{success}。精度支持はNLL差<0・CI上端<0・Top2/3 LL差≤+.0005・win ECE差≤+.001。ROI支持はROI/共通1race利益差の両CI下端>0。quoteの点差と支持は別表示し、少標本の良さだけで主結論を入れ替えない。", "",
        "今回の25主fitは全て完遂し、追加探索/拡大学習0。本番切替はせず、can_adopt=false / eligible_for_verdict=false / untouched_holdout=false。既往の反復参照済み開発期間を、新たに未使用holdoutと呼ばない。", "",
        "## 検証・費用・保存", "",
        "作者の主係数最適化25（reduced5/F再現10/V新10）と合成smoke5、独立の歴史SLSQP25と合成4を分ける。総数59は数値最適化call数で、booster/isotonic学習は全工程0。旧Vモデルの過去175booster等を今回の費用に加算しない。26単体テストは実最適化0でPASS。", "",
        "独立担当はbuilder/scorer/元fit_stackをimportせず、別式gradient/Hessian・SLSQPで全25の目的値とKKTを確認した。author係数の最適性確認後、その係数を別式で全確率/3head・両比較の全16購入条件/32race-day会計・年別/リスク/区間/判定へ適用して照合した。独立solverの有限精度による別馬券を正解として強制していない。", "",
        "独立合成検査の初回は、KKTの2−(2−.3)をliteral .3へexact比較したfixtureが5.55e-17差で停止した。歴史データ/主fitの読取前で、合成2fitのみ完了していた。失敗source/logを保全し、rootの独立算術診断後、binary-exact .25のfixtureだけに変えて1回再実行した。solver本体/許容/入力/候補は変更0。再試行2fitを含む独立合成4fitを上記へ計上し、失敗/診断を本fit前SHAへ結合した。", ""]
    lines += ["独立full初回は、作者receiptのstatusを文字列PASSと想定したassertで停止した。作者receiptはphaseのstatus:PASSの後へoptimizer detailを展開し、同名statusが数値終了コード0に上書きされていた。記録スキーマの不整合であり、全25でsuccess=true・status=0、上位fit-completeはPASSであった。初回は独立歴史最適化前に停止したため追加fit0。作者source/receipt/係数/予測/本protocolと凍結済み独立sourceは変更せず保全した。", "",
        "独立診断後、旧full監査のコピーをnested補助sourceへ保存し、status=0かつsuccess=trueを明示検査する限定版を一度だけ実行した。実計算の式・solver・時点・閾値・許容は変えていない。補助sourceを再計算前の専用SHAへ固定し、全25最適性/全採点をその版で確認した。元の独立sourceがそのまま最後まで成功したとはしない。この追加証跡も最終閉包へ含める。", "",
        "別担当の補助診断スクリプトは最初にworkspaceの親階層を1つ誤り、データ読取前に停止した。失敗を保全し、rootによるパス階層の独立確認後、パスと比較コピーのindexだけを直して一度だけ実行した。診断はモデルfit/採点0で、主入力や保存keyの列値/順序は変更していない。", ""]
    for path, label in ((ROOT / "docs/plan/track-variant-stack-refit-20261105.md", "固定計画"),
            (OUT / "protocol.json", "本fit前の固定SHA"), (OUT / "prepare-receipt.json", "warmup込み入力準備"),
            (OUT / "fit-complete.json", "主25fit完了"), (OUT / "control-aa.json", "原151再現"),
            (OUT / "coefficients-control.json", "現行Fの年次係数"), (OUT / "coefficients-variant.json", "Vの新年次係数"),
            (OUT / "score-report.json", "全指標/会計/区間"), (OUT / "decision.json", "固定判定"),
            (QA / "preflight.json", "独立入力照合"), (QA / "full/result.json", "独立最適性/採点監査"),
            (OUT / "completion-validation.json", "最終SHA検証")):
        lines.append(f"- [{label}]({path})")
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    print(str(DEST), flush=True)


if __name__ == "__main__":
    main()
