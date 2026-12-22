"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/speed-state-20261104"
DEST = ROOT / "docs/research/speed-state-validation-20261104.md"
QA = ROOT / "artifacts/speed-state-independent-20261104"
ARMS = ("control", "static", "state")
NAMES = {"control": "基準77", "static": "静的84", "state": "逐次87"}
COMPARISONS = {"state_minus_static": "逐次−静的（主）", "state_minus_control": "逐次−基準（副）"}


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
    long, replay, decision = (read(OUT / name) for name in ("report.json", "replay-report.json", "decision.json"))
    preflight, audit = read(QA / "preflight/result.json"), read(QA / "full/result.json")
    labels = read(QA / "label-diagnostic/result.json")
    selfcheck = read(OUT / "selfcheck-report.json")
    if any(d["status"] != "PASS" for d in (preflight, audit, selfcheck, labels)):
        raise ValueError("All independent/body audits must pass before reporting")
    if any(decision[key] != audit["decision"][key] for key in
           ("contrasts", "extension_allowed", "can_adopt", "eligible_for_verdict")):
        raise ValueError("Independent and primary decisions differ")
    judged, nearpost = (replay["cohorts"][c] for c in ("judged389", "nearpost21"))
    quality = long["accuracy"]["arms"]
    primary = long["policies"]["budget1000"]["arms"]
    continuation = "通過" if decision["extension_allowed"] else "不通過"
    lines = ["# 速度指数の逐次状態推定：予測精度・回収率の固定比較", "",
        f"2026年11月4日。新48本を学習し、保存基準24本を含む全72本体・全頭予測・全購入会計を監査した。事前の継続条件は**{continuation}**。本番採用は行わない。", "",
        "**今回の固定案では、予測精度と回収率を同時に改善する効果は確認できなかった。**" if not decision["extension_allowed"] else "固定した継続条件を満たした。未使用の将来期間での確認が別途必要である。", "",
        f"長期の勝者NLLは基準{quality['control']['winner_nll']:.6f}、静的{quality['static']['winner_nll']:.6f}、逐次{quality['state']['winner_nll']:.6f}。同じ購入規則budget1000の回収率は基準{percent(primary['control']['roi'])}、静的{percent(primary['static']['roi'])}、逐次{percent(primary['state']['roi'])}だった。単なる速度情報の追加と、逐次推定の増分を分けて読む必要がある。", "",
        "## 同じ条件で比較した3構成", "",
        "同じweighted77・seed1/2/3・年別過去学習で比較した。基準77は既存保存24本を利用、静的84と逐次87は各24本を新規学習。現行6メンバー混合への差替え実験ではない。", "",
        "静的7列は原061のavg/best/recent3/last/countに、有効zの標本SDと最後の有効観測からの日数を追加。逐次はその同じ7列に状態平均・対象日の状態SD・最後の平均更新量を加えた。主比較は逐次−静的、副比較は逐次−基準。静的−基準は追加探索の選択材料にしない。", "",
        "原061と同じvenue×track×exact distance×going、過去日50race以上の完走馬平均時計セルからclip±5のzを作った。芝/ダ/障の全履歴、欠損・非完走・同日除外を双方で共有した。日次馬場差・斤量補正・時間QC・track別resetを追加していない。zはクラス混合セルに対する能力寄り指標である。", "",
        "フィルタは無ドリフトrandom walk。Q=.25/365日×経過日、R=1、初回有効観測日のprior mean0/P1を固定し、係数fit/グリッド/結果後調整は0。未観測はcount0・他NaN。対象日照会はposteriorを更新せず、SDだけ経過日に応じて投影する。Q/Rは未識別の設計仮定であり、状態SDは較正済みの真の能力誤差ではない。3状態列のbundleを検証したため、各列単独の効果は未分離である。", "",
        "## 対象データ", "",
        table(["集合", "期間", "レース", "頭数", "開催日", "決済/結果"], [
            ["長期OOS", "2019〜2026-06-21", 24855, 343883, 807, "保存odds×勝者の参考決済"],
            ["判断時", "2026-08-15〜10-04", 389, 5254, 15, "判断時価格O_Jで選択、公式払戻"],
            ["直前", "2026-10-31", 21, 265, 1, "公式払戻、Top2/3はUNKNOWN"]]), "",
        "全学習/年次対象は2007年以降918,187行。historyは元143 raw3表と既存6/27〜10/30 delta。goingは保存157の平地1,184raceで補完し、不足する障害40raceだけ6metadata列をrepeatable-read/read-onlyで追加取得した。原77・原0615・元期間のzは保持。元143の不正history2race除外を継承した。", "",
        "新速度/状態特徴は当該日より前の履歴から事後再構築したもので、当時保存された新入力ではない。履歴のgoing/結果は保存snapshotの値であり、当時の取得時刻まで保証する素材ではない。既往で参照済みの開発期間で、未使用holdoutではない。", "",
        "## 長期の精度", "", accuracy_table(long), "",
        "Top2/3は同じ正規化勝率から計算するHarville(lambda1)の派生確率で、専用headではない。ECEはequal-mass10。新たな校正器はfitせず、3seed raw probabilityを先に平均して全STARTED頭で正規化した。", "",
        "追加の教師監査で、dead_heat=falseは非勝者の同着まで除外する保証ではないと分かった。長期は非勝者を含む順位重複587race、Top2正例数が2を超える47race、Top3が3を超える60race。判断時は順位重複6race、Top2超過0/Top3超過1race（202608040204の3着同着で4正例）だった。不足ケースは0。ここでのTop2/3値は既存rank≤k二値ラベルとtie-freeなHarville確率の診断として限定して読む。新たな除外・教師・gate変更はしていない。一意の勝者を使う主NLL・単勝決済の計算には、このTopkの解釈問題は影響しない。", "",
        "## 長期の回収率", "", policy_rows(long, ("budget1000", "flat100")), "",
        "EV>1.2を厳密に使用。flat100は全該当馬100円、budget1000はEV順最大10頭へ100円単位で等配分し端数を現金に残す。基準・静的・逐次で閾値、配分、タイブレークを統一した。長期主はbudget1000。DDの順序は長期が日付/race_id順、再生が日付/保存発走時刻/race_id順。", "",
        comparison_table(long, "budget1000"), "",
        "NLLは2比較に各97.5%CI、回収率/損益は2比較×2購入規則に各98.75%CI。paired開催日bootstrap4000反復・seed20261104。利益支持は合計損益CIではなく1race当たり損益差CIを使う。保存3seedを条件とするCIで、再学習分散は確定推定しない。今回の比較内の補正であり、過去研究全体の探索多重性までは補正していない。", "",
        "## 年別の長期比較", ""]
    rows = []
    for year, accuracy in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year, number(accuracy["contrasts"]["state_minus_static"]["differences"]["winner_nll"]),
                     number(accuracy["contrasts"]["state_minus_control"]["differences"]["winner_nll"]),
                     *[percent(p[a]["roi"]) for a in ARMS]])
    lines += [table(["年", "NLL逐次−静的", "NLL逐次−基準", "回収率基準", "回収率静的", "回収率逐次"], rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged, ("flat100", "budget1000")), "",
        comparison_table(judged, "flat100"), "",
        "判断時主はflat100。公式払戻が正の馬を勝者とし、元frameのwonを決済に使わない。15日の少標本であり、長期と同じ強さの将来証拠にはならない。", "",
        "## 直前21レース", "", accuracy_table(nearpost), "", policy_rows(nearpost, ("flat100", "budget1000")), "",
        "1日だけなので開催日CIはUNKNOWN。買い目0の場合の回収率はnullで、0%や成功と扱わない。Top2/3のラベルは未取得のまま保持した。", "",
        "## 事前条件による判定", ""]
    rows = []
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        rows.append([label, *["支持あり" if d[k] else "支持なし" for k in
                     ("accuracy_supported", "historical_roi_supported", "judged_roi_supported")],
                     "通過" if d["extension_allowed"] else "不通過"])
    lines += [table(["比較", "長期精度CI", "長期ROI/利益CI", "判断時ROI/利益CI", "点推定の継続条件"], rows), ""]
    for name, label in COMPARISONS.items():
        conditions = decision["contrasts"][name]["promotion_conditions"]
        failed = [k for k, v in conditions.items() if not v]
        lines += [f"{label}の不通過条件: {', '.join(failed) if failed else 'なし'}。", ""]
    lines += [f"両比較を満たす全体の継続判定は{continuation}。統計的な改善支持と、点推定による次段階継続を分離した。今回の固定Q/R・列bundleの評価であり、全ての状態推定法の有効性を断定しない。can_adopt=false / eligible_for_verdict=falseを維持し、本番モデルを変更していない。", "",
        "## 検証・保存", "",
        "35専用テストと対象sourceのRuffがPASS。2本の3round構造smokeはfull48本と別計上した。186個のsource/input/QA bindingを本学習前に固定し、モデル本体・feature spec/maps・重みSHA・全頭raw/p・receiptをcreate-onceで保存した。", "",
        f"独立raw時計→セル日集計→z全{preflight['independent_raw_z_rows']:,}件は元観測とキー/欠損/件数一致、最大差{preflight['raw_z_maximum_difference']:.3g}でabs1e-10以内。全918,187＋5,254＋265行の10特徴を数学的に照合し、別の有限精度規約再実装ではfloat32学習入力も完全一致した。原77・原0615・strictpast・結果/公式winnerも一致した。", "",
        "初回の独立監査では情報形分散更新との丸め差により9,181,870要素中1要素だけfloat32が1ULP違った。該当changeの元float64差は約1.09e-17、float32変換後差は約2.27e-13。数学tolの検査を保持し、同じ演算順の数値契約を別実装で照合する検査を追加した。候補source/入力/係数は変更0。失敗・旧source・ログ・診断をattempt01へ保全し、本学習protocolに結合した。", "",
        "保存仕様の自己点検は、初回に全72本体と長期/再生照合を終えた後、source SHA出力のPath型エラーでreceipt保存に失敗した。補助selfcheckだけ2箇所のPath変換を修正し、初回source/log/failureとhash API smokeを保全して全点検を再実行しPASS。学習/特徴/score source・本体・入力の変更や再学習は0。独立full監査は初回PASSである。", "",
        "全72保存本体の300round/全頭p、うち新48本の全頭raw marginも再読込して完全一致。2cohort各9本体を再予測し、18購入台帳と36race/day台帳を別の数理・購入実装で再集計した。独立判定も事前ルールに一致した。詳細値とCIは以下のJSONに保存している。", "",
        "- "+link(ROOT / "docs/plan/speed-state-validation-20261104.md", "固定計画"),
        "- "+link(OUT / "protocol.json", "本学習前protocol"),
        "- "+link(OUT / "report.json", "長期全結果・年度別結果・両購入規則"),
        "- "+link(OUT / "replay-report.json", "判断時/直前の全結果"),
        "- "+link(OUT / "decision.json", "固定条件の判定"),
        "- "+link(QA / "preflight/result.json", "独立全入力監査"),
        "- "+link(QA / "preflight-attempt01/diagnosis.json", "初回丸め差の診断・保全"),
        "- "+link(QA / "full/result.json", "独立72本体・全会計監査"),
        "- "+link(QA / "label-diagnostic/result.json", "同着・Top2/3正例数の追加監査"),
        "- "+link(OUT / "selfcheck-report.json", "保存仕様の自己点検"),
        "- "+link(OUT / "selfcheck-attempt01/failure.json", "自己点検の出力型エラーの保全"),
        "- "+link(OUT / "completion-validation.json", "最終hash検証・sourceコピー"), ""]
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    print(str(DEST), flush=True)


if __name__ == "__main__":
    main()
