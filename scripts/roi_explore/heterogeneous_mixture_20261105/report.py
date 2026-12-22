"""Publish fixed U results from saved, independently audited aggregates only."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/heterogeneous-mixture-20261105"
QA = ROOT / "artifacts/heterogeneous-mixture-independent-20261105"
DEST = ROOT / "docs/research/heterogeneous-mixture-20261105.md"
HELPER = ROOT / "scripts/roi_explore/member_preweight_calibration_20261104/report.py"
spec = importlib.util.spec_from_file_location("heterogeneous_report_tables", HELPER)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def read(path):
    return json.loads(path.read_text())


def accounting(record):
    rows = []
    for arm, label in (("control", "元6実体F"), ("candidate", "12実体・登録8枠U")):
        p = record["arms"][arm]
        rows.append([label, p["n_bets"], p["n_hits"], f'{p["stake_yen"]:,}',
            f'{p["return_yen"]:,}', f'{p["profit_yen"]:+,}', T.pct(p["roi"]),
            f'{p["max_drawdown_yen"]:,}', f'{p["profit_with_top5_returns_zero_yen"]:+,}'])
    return T.table(["条件", "買い目", "的中", "投資円", "払戻円", "損益円", "回収率", "最大DD円", "上位5払戻を0にした損益円"], rows)


def roi_table(result, category):
    return T.roi_rows(result, category).replace("共通race利益差CI・円", "共通1race当たり利益差CI・円")


def main():
    result, decision = read(OUT / "score-report.json"), read(OUT / "decision.json")
    for path in (OUT / "prepare-receipt.json", QA / "preflight.json", QA / "full/result.json"):
        if read(path)["status"].upper() != "PASS":
            raise ValueError("Preparation and independent audits must pass before publication")
    a = result["accuracy"]["preweight"]["primary"]
    r = result["roi"]["downstream151"]["preweight"]["ev1_flat100cap10"]
    q = result["roi"]["quote"]["preweight"]["flat100"]
    supported = decision["joint_accuracy_roi_supported"]
    lines = ["# 異質な木構造の保存候補を加えた混合の予測精度・回収率", "",
        "2026年11月5日。過去の検証から最優先の1構成を固定し、追加学習0で実際に採点した。",
        f"**予測精度と回収率の両方の改善支持は{'あり' if supported else 'なし'}。追加継続条件は{'通過' if decision['continuation_allowed'] else '不通過'}。** 本番は変更していない。", "",
        f"主preweightの勝者NLLは{a['arms']['control']['winner_nll']:.8f}→{a['arms']['candidate']['winner_nll']:.8f}（差{a['differences']['winner_nll']:+.8f}）。主151回収率は{T.pct(r['arms']['control']['roi'])}→{T.pct(r['arms']['candidate']['roi'])}、利益差{r['candidate_minus_control']['profit_yen']:+,}円。判断時直接flat100は{T.pct(q['arms']['control']['roi'])}→{T.pct(q['arms']['candidate']['roi'])}、利益差{q['candidate_minus_control']['profit_yen']:+,}円。", "",
        "## 選んだ方法と既往の扱い", "",
        "前回の馬場差速度補正は現行6本への差替えで精度改善を支持した一方、151回収率103.40→103.39%、判断時直接購入49.90→46.40%で継続しなかった。今回も精度だけで収益改善とは判定しない。テン3F欠損対応、preweight校正、strict-past TE、BT履歴、速度状態、相対能力、race bagging等の負結果を取り消していない。", "",
        "136のextra_trees(A)とleaves63/min_data100(B)は既に7年×3seedの精度改善が記録されていたが、正準Uを一つのensemble確率として回収率まで測る問いは残っていた。未知の追加特徴を増やす前に、根拠があり保存予測だけで試せるこの用途を優先した。独立担当も同じ選定に到達し、構成規則amendmentと校正・係数移送を確認した。固定stage重みや休養明けの順序情報、馬場差候補への下流係数再fitは今回未検証であり、改善量を主張しない。", "",
        "## 構成・保存物の再現範囲", "",
        "元6本混合Fに対しU=.75F+.125 mean3(A)+.125 mean3(B)。元6実体は各1/8、A/Bの6実体は各1/24で、12実体・8枠の既登録配分である。12各1/12への変更や良いseedの選択、A/B単独のROI比較、馬場差との併用は行わなかった。全候補seedへjoint-42の同年係数を移送し、各自のcentered logpを使った。", "",
        "A/Bの保存OOF校正後winを補正し、全seed確率を平均して一つのNLLと買い目を計算した。既往のseed別損失平均−.002009を今回の確率平均の成績へ代入していない。Top2/3は混合winから131eps0・132同年/同regimeの過去年λで生成し、元候補のhead平均を代用しない。", "",
        "42候補年次cacheは予測のみで、本体・前処理・校正器は当時保存されていない。今回の独立検証は306件の保全SHA、42cache/receipt、固定125列recipe・学習/評価ID・時点・OOF情報、保存全頭確率と混合演算までである。ハッシュ一致は学習真正性の遡及証明ではなく、追加候補年次42本をnative再生したとは称さない。9月の別cutoff本体も代用しなかった。新booster/校正器/係数fitは全て0。判断時MEV15は別の既存保存本体を再推論し、元保存値へ照合した。", "",
        "## 予測精度", "", T.accuracy_rows(result), "",
        "primaryは2021〜2026-08-23のpreweight。全19,574race/268,368頭、単独勝者NLL19,543race/606日、品質完備19,573race/268,352頭。2020はλ初期化年として全7年(all)にも示す。全保存出力は両regime各23,030race/316,426頭。モデル/seedを独立レースとして数えない。", "",
        "Top2/3は同じλの派生headである。元dead_heat=falseでも非勝者同着を含み得るため、rank≤k教師とtie-freeな確率和kの不一致は参考診断の留保として残す。教師・適格集合を結果後に変更しない。ECEは全頭poolのequal-mass10、LLはclip1e-15。", ""]
    quality = []
    for head in ("win", "top2", "top3"):
        for metric in ("logloss", "brier", "ece"):
            c = a["arms"]["control"]["heads"][head][metric]
            n = a["arms"]["candidate"]["heads"][head][metric]
            quality.append([head+"/"+metric, T.value(c), T.value(n), T.value(n-c)])
    lines += [T.table(["主preweight品質", "F", "U", "差"], quality), "", "### 年別preweight", ""]
    annual = []
    for year, value in result["accuracy"]["preweight"]["by_year"].items():
        d, b = value["differences"], value["nll_bootstrap"]
        annual.append([year, T.value(d["winner_nll"]), T.ci([b["ci_low"], b["ci_high"]]),
                       T.value(d["top2_logloss"]), T.value(d["top3_logloss"]), T.value(d["win_ece"])])
    lines += [T.table(["年", "NLL差", "98.75%CI", "Top2 LL差", "Top3 LL差", "win ECE差"], annual), "",
        "## 主151購入", "", roi_table(result, "downstream151"), "", accounting(r), "",
        "2022〜2026-06-21の14,893race/205,786頭/482日。preweight・EV>1・各100円・EV順最大10頭・上限1000円・余り現金。保存市場q/MEVと前年までの151係数を双方固定し、能力pだけF→Uへ変更した。対照の全能力/stack予測と購入会計を既存151へ照合した。確定側保存価格×winnerの払戻proxyであり、発走前実行利益や公式実収益ではない。EV1.2/fullの良い条件へ主を変更しない。", ""]
    annual = []
    for year, p in r["by_year"].items():
        c, n = p["control"], p["candidate"]
        annual.append([year, T.pct(c["roi"]), T.pct(n["roi"]), f'{n["profit_yen"]-c["profit_yen"]:+,}', c["max_drawdown_yen"], n["max_drawdown_yen"]])
    lines += [T.table(["年", "F回収率", "U回収率", "利益差円", "F最大DD円", "U最大DD円"], annual), "",
        "主の買い目入替：", "", T.table(["群", "買い目", "的中"], [[k, v["n_bets"], v["n_hits"]] for k, v in r["turnover"].items()]), "",
        "主151の利益差は2025年+4,810円が合計+4,740円を上回り、5年中増益は2年だった。full感度では回収率103.46→102.89%、利益差−4,410円である。主preweightの小幅な点改善だけを、入力条件や時期をまたいだ安定した収益改善とは扱わない。", "",
        "## 判断時オッズの151診断", "", roi_table(result, "quote151"), "",
        "同131race/1,761頭/4日へ限定。qはO_J逆数の全頭正規化、MEVは元unweighted15本をO_J入力で再推論しraw平均後clip、全頭正規化しない。2026係数を双方固定し、価格で選抜してから公式payout_yenで精算した。元current_ens15全頭parityも確認した。", "",
        "## 能力winから直接購入する診断", "", "長期保存価格：", "", roi_table(result, "direct_closing"), "",
        "判断時オッズ＋公式払戻：", "", roi_table(result, "quote"), "", accounting(q), "",
        "直接購入EV>1.2、flat100/budget1000を固定。判断時の131raceは2026-08-15〜23の4日だけで、389raceや10/31まで候補を再現したとはしない。125/138の年次snapshotと保存予測は当時捕捉した入力ではなく、実観測オッズと組み合わせた事後再構築診断である。少数日なので長期と同じ強さの証拠にしない。", "",
        "判断時直接flat100では追加5点は全敗、除外13点には2的中が含まれ、利益差−610円だった。この集合の勝者NLLも2.087788→2.090400と悪化方向である。長期NLLの支持と判断時の弱さを分けて残す。win ECEも主全期間では.002511→.002682と小幅悪化し、事前の許容幅内ではあるが全品質指標が改善したわけではない。", "",
        "## 不確実性と固定判定", "",
        "開催日paired bootstrap4000、seed20261105、98.75%CI。回収率は各反復の払戻/投資で再計算、無購入日/レースも残す。片腕投資0反復があればROI CI=null、共通1race当たり利益差は全反復を使う。保存モデル条件付きの標本変動で、再学習・選択分散、過去研究全体の試行多重性を解消しない。", "",
        T.table(["判定", "結果"], [["主NLL＋品質の精度改善支持", decision["accuracy_increment_supported"]],
            ["主151の歴史ROI/利益改善支持", decision["historical_roi_increment_supported"]],
            ["両方の改善支持", supported], ["独立監査PASS", decision["independent_validation_pass"]],
            ["追加継続条件", decision["continuation_allowed"]]]), "",
        T.table(["継続条件", "結果"], list(decision["continuation_conditions"].items())), "",
        "精度支持は主NLL差<0・CI上端<0・Top2/3 LL差≤+.0005・win ECE差≤+.001。ROI支持は主ROI/共通1race利益差の両CI下端>0。点継続は主NLL差負・品質guard・主151 ROI/利益差正・判断時直接flat100利益差非負/購入あり・固定配分/元6保持・独立PASSのANDで、統計的支持と別である。結果後に配分・係数・閾値・期間・seedを調整して成功へ置き換えない。", "",
        "全期間は反復参照済み開発データで、can_adopt=false / eligible_for_verdict=false / untouched_holdout=false。本番へ反映しない。", "",
        "## 保存と検証", "",
        "合成テスト、固定配分/全seed/joint42/全field・表示/公式決済/未来係数拒否・0投資bootstrapの検査を実行した。独立担当は候補生成/採点関数をimportせず、保存元cacheから全component/混合3head、全指標・16購入条件/32race-day台帳・年別/リスク/区間/判断を再構成した。監査の詳細と数値許容は以下の保存JSONを参照。", "",
        "独立preflight初回はsnapshotのdatetime.dateと比較対象のnumpy datetime64の型差で、日付assertが停止した。全316,426行について独立2担当が比較コピーのns変換後exact一致、NaT0・非midnight0を確認。初回source/log/protocol/失敗を保全し、比較コピー両側の型変換と回帰検査だけを追加して1回だけ再実行した。入力・候補・係数・評価条件の変更、精度/ROIの先行採点は0。この診断と失敗証跡も本採点前SHAへ結合した。", ""]
    for path, label in ((ROOT / "docs/plan/heterogeneous-mixture-20261105.md", "固定計画"),
            (OUT / "protocol.json", "採点前SHA固定"), (OUT / "prepare-receipt.json", "保存42候補の準備・来歴"),
            (OUT / "score-report.json", "全指標・会計・CI"), (OUT / "quote151-parity.json", "判断時MEV再現"),
            (OUT / "decision.json", "固定判定"), (QA / "preflight.json", "独立component事前照合"),
            (QA / "full/result.json", "独立全採点照合"), (OUT / "completion-validation.json", "最終SHA検証")):
        lines.append(f"- [{label}]({path})")
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    print(str(DEST), flush=True)


if __name__ == "__main__":
    main()
