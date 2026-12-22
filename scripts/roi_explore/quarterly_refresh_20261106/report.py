"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/quarterly-refresh-20261106"
DEST = ROOT / "docs/research/quarterly-refresh-20261106.md"
QA = ROOT / "artifacts/quarterly-refresh-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "年次V84", "variant": "四半期V84"}
COMPARISONS = {"variant_minus_static": "四半期−年次V84（主）", "variant_minus_control": "四半期V84−基準77（副）"}


def read(path):
    return json.loads(Path(path).read_text())


def link(path, label):
    return f"[{label}]({path})"


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in rows]])


def number(value, digits=6):
    return "UNKNOWN" if value is None else f"{value:.{digits}f}"


def yen(value):
    return f"{value:+,.0f}円"


def percent(value):
    return "—" if value is None else f"{value*100:.2f}%"


def interval(value, multiplier=1., suffix="", digits=6):
    return "UNKNOWN" if value is None else f"[{value[0]*multiplier:+.{digits}f}, {value[1]*multiplier:+.{digits}f}]{suffix}"


def policy_rows(report, policies):
    rows = []
    for policy in policies:
        for arm in ARMS:
            p = report["policies"][policy]["arms"][arm]
            rows.append([policy, NAMES[arm], p["n_bets"], p["n_hits"], f'{p["stake_yen"]:,.0f}円',
                         f'{p["return_yen"]:,.0f}円', yen(p["profit_yen"]), percent(p["roi"]), f'{p["max_drawdown_yen"]:,.0f}円'])
    return table(["購入規則", "条件", "買い目", "的中", "賭金", "払戻", "損益", "回収率", "最大DD"], rows)


def accuracy_table(report):
    names = {"winner_nll": "勝者NLL", "win_ece": "勝率ECE", "win_binary_logloss": "勝率binary logloss",
             "win_brier": "勝率Brier", "implied_top2_logloss": "Top2 logloss", "implied_top3_logloss": "Top3 logloss",
             "implied_top2_brier": "Top2 Brier", "implied_top3_brier": "Top3 Brier"}
    return table(["指標（小さい方がよい）", *[NAMES[a] for a in ARMS]],
                 [[label, *[number(report["accuracy"]["arms"][a][key]) for a in ARMS]] for key, label in names.items()])


def comparison_table(report, policy):
    rows = []
    for name, label in COMPARISONS.items():
        accuracy = report["accuracy"]["contrasts"][name]
        p = report["policies"][policy]["contrasts"][name]
        rows.append([label, number(accuracy["differences"]["winner_nll"]), interval(accuracy["nll_difference_family95_ci"]),
            number(p["roi_difference"]*100, 2) if p["roi_difference"] is not None else "UNKNOWN",
            interval(p["roi_difference_family95_ci"], 100., "pt", 2), yen(p["profit_difference_yen"]),
            interval(p["profit_difference_per_race_family95_ci"], 1., "円/race", 2)])
    return table(["比較", "NLL差", "NLL 97.5%CI", "回収率差pt", "回収率 98.75%CI", "合計損益差", "1race損益差 98.75%CI"], rows)


def main():
    long, replay, decision = (read(OUT / n) for n in ("report.json", "replay-report.json", "decision.json"))
    summary, audit = read(OUT / "input-summary.json"), read(QA / "full/result.json")
    unit = read(OUT / "unit-validation.json")
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 年次固定から四半期ごとの再学習への変更", "", "2026年11月6日。特徴量を増やさず、同じV84を各四半期より前の全履歴で学び直す方法を固定条件で検証した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"] * 100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}、精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可、未使用holdoutではない。現行6混合への自動延長0本。', "",
        "## 優先順位と検証した介入", "",
        "直近の相対能力・相手次走・実3走・騎手馬経験・距離応答・相手事前能力時計補正は、V84への追加による精度と回収率の同時改善を確認できなかった。今回は特徴量の積み増しを止め、未検証だった学習更新頻度を優先した。出生月/正確な年齢、過去ラップ形状は原料と捕捉時点の確認が先になる。市場log(q)offsetは060で既に検証済み。", "",
        "月次・直近18か月の案と四半期・全期間の案を独立に比較し、既知の直近成績だけを選ばず同じ24,855レースを保てる後者を採った。今回の結果は四半期更新の検証であり、月次更新を試した結果とは呼ばない。", "",
        "control=元143 weighted77、static=保存された年次V84、variant=四半期V84。主比較variant−staticが更新手続きの増分、副比較variant−controlは既存V7も含む全体差。主比較を基準77との差だけで判定しない。", "",
        "2019〜2026の各Q1は旧年次V84の3seedを再利用。2019〜2025の4月1日/7月1日/10月1日と2026年4月1日、計22締切×3seed=66本を新学習した。各締切Cの学習は2007年開始の元データからdate<Cだけを元行順で抽出し、C≤date<次四半期にだけ適用する。後の締切による過去四半期の予測上書きは行わない。", "",
        "判断時確認には2026年7月1日締切の別3本を用い、実学習末日2026年6月21日の同じモデルを8〜10月に固定適用した。10月再学習を含む四半期運用の再現ではなく、7月固定モデルの診断である。", "",
        "元84列・binary300round・3seed・params・nativeを固定し、新特徴量0。辞書は各締切前の学習値だけから作り直し、OOF重みは同じ計算式を各学習集合で再正規化する。したがってbooster、辞書、同じ重み手続きの更新bundleを評価し、係数だけの純粋効果とは呼ばない。", "",
        "## 原料・学習時点・再利用証明", "",
        "原prepared918187行/64701レースの実日付は2007-01-06〜2026-06-21。設定上限6月26日と実末日を区別する。旧3frameをbyte copyし、全欄・行順・dtype・float bits・KEY・価格・教師を保持した。Top2/3教師availabilityによる新たな学習行選別は行わない。", ""]
    evaluation = summary["evaluation"]
    cohorts = summary["cohorts"]
    lines += [table(["集合", "頭", "レース", "日"], [
        ["長期採点", evaluation["rows"], evaluation["races"], evaluation["days"]],
        *[[n, cohorts[n]["rows"], cohorts[n]["races"], cohorts[n]["days"]] for n in ("judged389", "nearpost21")]]), "",
        "固定143 OOF重みは2019〜2025の321271行で、teacherは各年の前年まで。先に学習KEYへ限定し、present値のoof_train_through<当該行のyearを要求する。2026追加行はcoverageがなくneutral1。同じEV重み式(center1.2/width.2/amplitude1)、complete-race規則を使い、締切ごとのvector SHAとcoverageを保存した。異なる学習集合に旧重みvector bytes不変は要求しない。", "",
        "各8年のJan1について、date<Jan1とyear<Yの集合・順序・float bits、辞書、float32 design、重みvector、params、旧77/V84のmatched48receiptを照合した。Q1はこの同一条件の旧年次モデルを再利用し、追加fit0。将来のlabel/category/OOFを変更しても、それより前のtrain/maps/weightsが変わらない純関数テストも独立に確認する。", "",
        "学習締切より前だけを使うことと、後から保存された原料が当時すべて捕捉されていたことは別。元Vのclock・教師・ID・metadata・クラス混合の留保を継承する。判断時価格O_Jは保持するが、静的条件の同時刻捕捉までは認証しない。既読開発期間であり未使用holdoutではない。", "",
        "## 長期精度", "",
        "各seedのraw binary sigmoid pを先に平均し、その後全STARTED field内で和1にする。", "", accuracy_table(long), "",
        "Top2/3は同勝率からHarville λ=(1,1)で導いた診断であり、専用head/校正を新学習したものではない。complete教師・非勝者同着の旧留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long, ("budget1000", "flat100")), "", comparison_table(long, "budget1000"), "",
        "strict EV>1.2。長期主budget1000はEV順最大10頭、同点馬番/馬ID、100円単位均等floor、余り現金。副flat100は全該当100円。長期は100×保存確定側odds×y_winのproxy精算で、発走前の実行利益ではない。DDは保存日/race ID順。", "", comparison_table(long, "flat100"), "",
        "## 年別結果", ""]
    rows = []
    for year, a in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year, *[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS], *[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年", "NLL四半期−年次", "NLL四半期−基準", "ROI基準", "ROI年次", "ROI四半期"], rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged, ("flat100", "budget1000")), "", comparison_table(judged, "flat100"), "",
        "保存判断時オッズで選抜し公式payout_yenで精算、placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。四半期側は7月固定モデルであり、10月更新の効果は未検証。", "",
        table(["購入入替", "追加件数/的中", "除外件数/的中", "共通件数/的中"], [[label, *[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added", "removed", "common")]] for n, label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near, ("flat100", "budget1000")), "", comparison_table(near, "flat100"), "",
        "1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。", "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4000回/seed20261106。NLL2比較97.5%CI、ROI/共通1レース利益差は2比較×2policy98.75%CI。無購入日/レースも共通母数に保持し各反復で比率を再計算、0投資反復ならROI CI=null、単日はCI UNKNOWN。保存3seed所与の標本変動で、再学習分散や研究全体の多重探索は解消しない。", ""]
    rows = []
    for n, label in COMPARISONS.items():
        d = decision["contrasts"][n]
        rows.append([label, *["支持あり" if d[k] else "支持なし" for k in ("accuracy_supported", "historical_roi_supported", "judged_roi_supported")], "通過" if d["followup_eligible"] else "不通過"])
    lines += [table(["比較", "精度", "長期ROI", "判断時ROI", "次段階候補資格"], rows), ""]
    for n, label in COMPARISONS.items():
        bad = [k for k, v in decision["contrasts"][n]["followup_conditions"].items() if not v]
        lines += [f'{label}の不通過条件: {", ".join(bad) if bad else "なし"}。', ""]
    rows = [[p, NAMES[a], yen(long["policies"][p]["arms"][a]["profit_top5_returns_zero_yen"])] for p in ("budget1000", "flat100") for a in ARMS]
    lines += ["最大5払戻をゼロにした感度診断（選択条件には使わない）:", "", table(["規則", "条件", "損益"], rows), "",
        "精度支持はNLL差の点推定<0/CI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通1レース利益差の両CI下端>0。次段階は両比較で長期NLL負/品質guard/主ROI利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。統計的支持と点推定資格を分ける。結果を見て期間・seed・学習頻度・購入規則を選び直さない。", "",
        "## 保存と再現性", "",
        f'主66booster＋7月固定replay3＋smoke1×3round＋neutralAA1×300round＝計71、calibrator0。neutralAAは旧V84の2026seed1本体bytesと全頭raw/pがbit一致。作者unit {unit["test_count"]}件/Ruff、独立synthetic/preflight/fullがPASS。各実行の成否と閉ログを保存する。', "",
        "作者materials/prepareの初回は26件中1件でfixtureの整数→浮動小数dtype差が起き、Ruffも未使用import3件を検出した。失敗source・閉ログと独立診断を保存し、fixtureの期待dtypeと未使用importを修正した唯一の限定retryで26件PASS。run/replay/metrics/decideの28件は初回PASS。学習条件や結果に基づく再試行ではない。", "",
        "unit wrapperは作成中で未importの補助complete.pyもglobでSHA採取していた。元unit結果・manifestを変更せず、source-scope.jsonで数値core7モジュールと対象testsを明示して現sourceとの一致を確認し、当時の補助sourceも元SHAとexact一致するbytesで保存した。最終補助sourceは別に最終manifestへ束縛する。", "",
        "独立syntheticの初回にもfixtureのindex不備があった。indexが3以降のOOF表に.loc[0]で変更するとNaN KEYの新行が作られ、正しいKEY事前選別で除かれるため、意図した不正teacher検査になっていなかった。失敗QA source・閉ログを保存し、rootの独立診断に基づき対象をbad.index[0]へ直す2か所だけの限定retryを認めた。実データ採点・学習の失敗ではない。", "",
        "独立preflightは全frame/route/四半期範囲/strict-prior辞書/重み/Jan再利用証明を別実装で照合する。cutoff-schedule.jsonと3routing parquetに各行のmodel_cutoff/reuse_annual/schedule_roleを保存した。主学習前に数値core/計画/入力/runtimeをSHA固定し、その後にcore/計画を変更しない。", "",
        f'独立full {audit["status"]}: 長期114本体(旧77の24＋年次V84の24＋四半期66)、7月固定3本体を加えたunique117本体をnativeで再推論。長期保存rawを持つV24＋新66=90本体のmarginも照合する。旧77の24本体は保存rawがないため、全114本のraw保存一致とは呼ばない。replayは3条件×3seed×2集合の18推論であり18本のfitではない。', "",
        "18購入条件/36race・day台帳、全精度/年度/CI/固定判定を照合。2026replay年度aggregate witnessは追加fit/score/bootstrap0。本体/spec/receipt/全対象raw/p/全会計/source copies/閉ログ/最終SHAを保存する。監査・report・最終化はfit0。", "",
        "本番/DB/旧source・成果物を変更しない。can_adopt=false/eligible_for_verdict=false/untouched_holdout=false。有限69本screenであり、月次や現行6混合へ自動延長しない。", "",
        "## 証跡", ""]
    paths = [ROOT / "docs/plan/quarterly-refresh-20261106.md", OUT / "protocol.json", OUT / "input-summary.json", OUT / "cutoff-schedule.json", OUT / "annual-reuse-proof.json", OUT / "fit-complete.json", OUT / "report.json", OUT / "replay-report.json", OUT / "decision.json", QA / "preflight/result.json", QA / "full/result.json", OUT / "completion-validation.json", OUT / "completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()
