"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/opponent-next-20261106"
DEST = ROOT / "docs/research/opponent-next-20261106.md"
QA = ROOT / "artifacts/opponent-next-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "馬場補正V84", "variant": "相手次走88"}
COMPARISONS = {"variant_minus_static": "相手88−V84（主）", "variant_minus_control": "相手88−基準77（副）"}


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
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 相手馬の保存履歴内初回次走から過去走の相手水準を表す検証", "", "2026年11月6日。ユーザー指定の1候補を固定し、3seed×8年の24モデルで検証した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"] * 100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定による次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}。精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可、未使用holdoutではない。追加96本・現行6メンバー混合への自動拡張0本。', "",
        "## 何を検証したか", "",
        "前回の距離・馬場・速度の条件集約4列はV84への増分を確認できなかったため引き継がない。今回は過去走Rの相手が後にどの水準で走ったかを利用する。BTのR時点順位やVの当日時計とは異なる情報である。検討したS−R速度差は採用せず、絶対S速度の1bundleだけを成績確認前に固定した。独立担当の提案を反映して時点と初回次走の選び方を決めた。", "",
        "対象馬h・予測日Tについて、保存IDが同じ全STARTED平地履歴からR<Tの最新3走を取る。Rは速度値の有無で絞らない。各Rの相手o≠hの次走Sは全surfaceの全STARTED出走から先に一意に決め、その後で0<S−R≤60日・S<T・RとSが同じcanonical芝/ダート・Sの補正速度zが有限の条件を適用する。中止/時計欠損/別surfaceのSを飛ばして次々走を拾わない。取消は実出走と数えない。同日情報もすべて除外する。", "",
        "各Rの適格相手数nと相手水準L=ΣzS/(n+5)を計算する。対象馬自身を必ず除き、n0はL=NaN。4列は①最新3Rの有効Lをexp(−(T−R日)/365)で重み付けした平均、②最新RそのもののL、③適格peer link数Σn、④Σn/Σ(R全STARTED数−1)。最新Rのn0を古い有効Rへ置き換えない。365日はe-foldであり、60/3/5/365は設計値で、探索しない。", "",
        "Rなしは平均/最新NaN・count0・coverageNaN、Rあり分母>0でn0ならcoverage0。LASTは適格Sの最大日付でXへ入れない。件数は同じ相手/Sが異なるRに重複し得るlink数で、独立した馬数ではない。成長・状態・クラス/距離等の変化や再出走選択の影響を含み、真のレース水準の因果補正と同定しない。", "",
        "## 素材と時点監査", "",
        "保存race68,498、entry970,647、STARTED965,617、cancelled5,030。結果なしSTARTED14件も初回Sの選定から落とさない。旧V補正済みz747,430観測の全ファイルbytesを保ち再推定しない。地方・海外等の未収録出走は保証できず、『保存履歴内の初回次走』である。別prefixの同一馬推定をせず保存IDだけを使う。", "",
        table(["予測日を適用する前のlink分類", "件数"], [[k, v] for k, v in summary["link_audit"]["reasons"].items()]), "",
        "上記eligibleはTの切戻し前。実際の各行ではさらにS<Tと自己除外を適用した。", ""]
    rows = []
    for cohort, c in summary["cohorts"].items():
        f = c["feature_audit"]
        rows.append([cohort, c["rows"], f["target_no_flat_history_rows"], f["target_with_evidence_rows"], c["nonmissing"]["oppnext_level_last"], f["opponent_R_observation_links_used"], f["self_links_excluded_after_cutoff"]])
    lines += [table(["準備集合", "頭", "過去Rなし", "次走根拠あり", "最新RのLあり", "適格link使用数", "除いた自己link"], rows), "",
        "全準備入力は2007〜2026-06-26の918,187行/64,701race。元の全列・順序・dtype・float bitsを保持し、新4列と診断日付だけappendした。長期・判断時・直前の共通評価母集団は変更しない。", "",
        table(["評価集合", "期間", "レース", "頭", "開催日"], [["長期", "2019〜2026-06-21", 24855, 343883, 807], ["判断時", "2026-08-15〜10-04", 389, 5254, 15], ["直前", "2026-10-31", 21, 265, 1]]), "",
        "全て参照済み開発期間の事後再構築で、当時保存された新特徴や将来未使用holdoutではない。保存結果/metadataが後日修正された有効時刻や全外部出走までは認証しない。原Vの時計zを実測馬場差として同定したとはしない。", "",
        "## 同じ条件の対照", "",
        "control=元143 weighted77、static=旧馬場差V84、variant=V84+今回4列の88。前回条件集約の新88モデルを使わない。元77/V84保存本体各24本を再利用し、新88だけ3seed×2019〜2026の24本を300round学習した。2007開始/前年末cutoff、行順・カテゴリ辞書・OOF重みbytes・元params・LightGBM4.6.0 nativeを一致させた。3seed raw binary pを平均してから全STARTED頭で和1へ正規化した1ensembleとして採点する。市場特徴を含むbinary screenで、現行joint/anchor6混合の増分ではない。", "",
        "## 長期精度", "", accuracy_table(long), "",
        "勝者NLLを主とする。Top2/3は同勝率からHarville λ=(1,1)で導いた診断で、専用head/校正器をfitした結果ではない。元complete-results集合とrank≤kの非勝者同着の留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long, ("budget1000", "flat100")), "", comparison_table(long, "budget1000"), "",
        "strict EV>1.2。長期主budget1000はEV順最大10頭に100円単位の均等配分、余り現金。副flat100は全該当100円。長期の払戻は保存確定側オッズ×勝者の参考精算であり、発走前の実行利益ではない。DDは日付/race_id順。", "",
        "## 年別結果", ""]
    rows = []
    for year, a in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year, *[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS], *[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年", "NLL相手−V", "NLL相手−基準", "ROI基準", "ROI V", "ROI相手"], rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged, ("flat100", "budget1000")), "", comparison_table(judged, "flat100"), "",
        "判断時主はflat100。保存判断時オッズで選抜し公式payout_yenで精算、placeholder wonを使わない。15開催日の少標本。DDは日付/保存発走時刻/race_id順。", "",
        table(["判断時購入入替", "追加件数/的中", "除外件数/的中", "共通件数/的中"], [[label, *[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added", "removed", "common")]] for n, label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near, ("flat100", "budget1000")), "", comparison_table(near, "flat100"), "",
        "直前は1開催日の診断。開催日CIとTop2/3はUNKNOWN。無購入ROIはnullで、0%や改善成功としない。", "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4,000回、seed20261106。NLLは2比較を考慮した97.5%CI、ROIと共通1race利益差は2比較×2policyの98.75%CI。無購入レース/日も分母へ残しROI比は各反復で再計算、0投資反復があればROI CIはnull。固定保存seed所与の標本変動で、再学習分散・研究全探索の多重性を解消しない。", ""]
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
        "## 再現性・中断と限定修正", "",
        "新boosterは主24本＋smoke1本3round＋neutral A/A1本300round＝計26本、calibrator0。モデル接続smoke・A/A・本学習はそれぞれ初回実行。A/Aは旧V84の2026seed1本体bytes/全頭raw/pを完全再現した。70専用テスト/Ruffと独立25syntheticケースPASS。", "",
        "準備前のfeatures/prepare unit初回は空観測dateのpandas解像度差で31PASS/1FAIL、fit/実採点0。旧sourceと失敗receiptを保全し、独立診断後に日付比較1条件をdatetime64[ns]配列の厳密比較へ変更、限定retry1回で32PASS。初回stdoutは非redirectだったため、保存抜粋はtool出力からの転記と明記し完全live logと称しない。", "",
        "実準備初回はArrow文字列のrace_id全配列をhorse×lagごとに変換して遅延した。独立小probeで原因と同値性を確認後SIGINTで中断しexit130、source/原料SHA一致を確認して部分出力・閉ログを保全。レースID配列の一度のcacheと同index参照への2行差だけで特徴実装を修正した。定義/式/定数/時点/コホートを変えず、70テストを再検証。中断時fit/実採点0、長期特徴未保存。準備は限定retry1回で約44秒・全件PASSし、初回を成功扱いしない。prepare側の追加変更は中断証跡をSHAへ含める列挙だけ。", "",
        "独立QAの初回lintは継承sourceの未使用import1件を検出し、独立診断で当該importだけ削除して限定再checkでPASS。数学変更・fit0。main前に603 input/source bindingsを固定した。以後core source/params/plan変更なし。", "",
        "独立preflightは全965,617linkの13列と全準備918,187＋判断時5,254＋直前265行を別の辞書/bisect/math.fsum式で検算。全旧列bits・NaN・LAST一致、float64最大差8.882e−16≤1e−10、float32cast差は全cohort0。自馬除外/R<S<T/元観測pool不変も確認した。", "",
        f'独立fullは新旧72本体の保存sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを再推論した。旧77の24本体には保存rawがないため保存raw parityとはしない。18購入条件・36race/day台帳、全精度/年別/CI/固定判定を照合し{audit["status"]}。監査fit0。', "",
        "本番・DB・旧source/成果物・外部取得・購入・自動化の変更0。新モデル本体/spec/receipt/全頭raw/p/全会計と閉ログを保存した。最終source copiesとSHA manifestも保存する。", "", "## 証跡", ""]
    paths = [ROOT / "docs/plan/opponent-next-20261106.md", OUT / "protocol.json", OUT / "input-summary.json", OUT / "fit-complete.json", OUT / "report.json", OUT / "replay-report.json", OUT / "decision.json", QA / "preflight/result.json", QA / "full/result.json", ROOT / "artifacts/opponent-next-prepare-attempt01-20261106/interruption.json", OUT / "completion-validation.json", OUT / "completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()


