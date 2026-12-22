"""Render the completed fixed preweight calibration experiment, without scoring."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/member-preweight-calibration-20261104"
QA = ROOT / "artifacts/member-preweight-calibration-independent-20261104"
DEST = ROOT / "docs/research/member-preweight-calibration-20261104.md"


def read(p):
    return json.loads(p.read_text())


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in rows]])


def value(x, n=6):
    return "UNKNOWN" if x is None else f"{x:.{n}f}"


def pct(x):
    return "null（投資0）" if x is None else f"{100*x:.2f}%"


def ci(x, multiplier=1., digits=6):
    return "UNKNOWN" if x is None else f"[{multiplier*x[0]:+.{digits}f}, {multiplier*x[1]:+.{digits}f}]"


def accuracy_rows(result):
    rows = []
    for regime in ("preweight", "full"):
        for scope in ("primary", "all"):
            a = result["accuracy"][regime][scope]
            d, b = a["differences"], a["nll_bootstrap"]
            rows.append([regime+"/"+scope, a["arms"]["control"]["n_eligible_races"],
                value(a["arms"]["control"]["winner_nll"]), value(a["arms"]["candidate"]["winner_nll"]),
                value(d["winner_nll"]), ci([b["ci_low"], b["ci_high"]]), value(d["top2_logloss"]),
                value(d["top3_logloss"]), value(d["win_ece"])])
    return table(["条件", "NLL適格race", "元NLL", "候補NLL", "NLL差", "98.75%CI", "Top2 LL差", "Top3 LL差", "win ECE差"], rows)


def roi_rows(result, category):
    rows = []
    for regime, policies in result["roi"][category].items():
        for policy, record in policies.items():
            if not isinstance(record, dict) or "arms" not in record:
                continue
            d = record["candidate_minus_control"]
            c, n = record["arms"]["control"], record["arms"]["candidate"]
            rows.append([regime+"/"+policy, record["n_races"], f'{c["n_bets"]}/{c["n_hits"]}', f'{n["n_bets"]}/{n["n_hits"]}',
                         pct(c["roi"]), pct(n["roi"]), f'{c["profit_yen"]:+,}', f'{n["profit_yen"]:+,}',
                         ci(d["roi_ci9875"], 100., 2), ci(d["profit_per_common_race_ci9875"], 1., 3)])
    return table(["条件", "race", "元買目/的中", "候補買目/的中", "元回収率", "候補回収率", "元利益円", "候補利益円", "ROI差CI・pt", "共通race利益差CI・円"], rows)


def main():
    result, decision = read(OUT / "score-report.json"), read(OUT / "decision.json")
    if any(read(p)["status"].upper() != "PASS" for p in (OUT / "selfcheck-report.json", QA / "full/result.json")):
        raise ValueError("Independent and serialization audits must pass before reporting")
    a = result["accuracy"]["preweight"]["primary"]
    r = result["roi"]["downstream151"]["preweight"]["ev1_flat100cap10"]
    passed = decision["continuation_allowed"]
    title = "継続条件を通過" if passed else "継続条件を満たさなかった"
    lines = ["# member OOF校正を馬体重公表前条件に合わせる検証", "",
        f"2026年11月4日。**最優先候補を実検証し、{title}。** 予測モデル本体を追加学習せず、現行6memberのjoint125側3本だけにpreweight専用校正器を使った。", "",
        f"主の勝者NLLは{a['arms']['control']['winner_nll']:.8f}→{a['arms']['candidate']['winner_nll']:.8f}（差{a['differences']['winner_nll']:+.8f}）。主下流151の回収率は{pct(r['arms']['control']['roi'])}→{pct(r['arms']['candidate']['roi'])}、利益差{r['candidate_minus_control']['profit_yen']:+,}円。精度と回収率の改善支持は別々に判定した。", "",
        "## 候補を選んだ理由", "",
        "速度状態推定・BT着順履歴は長期ROIの点上昇があっても、精度や判断時損益の継続条件を満たさなかった。今回は追加特徴や購入閾値の再調整より、明示的に残っていた入力と校正の構造差を優先した。", "",
        "候補1はmemberごとのOOF isotonicをpreweight入力で作る方法。calib_split.pyはOOF校正をfullでfitしてからpredict maskを有効にするため、発走前のscore分布と校正fit分布が異なる。134候補7・accuracy-doubt-and-proposalsの提案12はこの検証を未実施としていた。混合後の温度/isotonic補正や、テン3F欠損学習の差替えとは異なる。", "",
        "候補2は学習行のtarget encodingを厳密な過去日prefixへ合わせる変更。現行は他foldの未来学習行も使うが、outer評価への直接リークとは区別し、別途再学習が必要な候補とした。候補3は過去走日の馬場差を同日他raceから推定して時計観測を再評価する方法。既存061/KFにない情報だがclass・相手強度との交絡があり優先度を下げた。今回は候補1を実行し、2/3の改善は未確認である。", "",
        "## 固定した変更と再現性", "",
        "元controlのjoint125・seed42/43/44×2020〜2026の21outerとinner147本を固定した。追加booster学習0、新preweight isotonic21fit、原full校正再現のAA21fit。単体テスト内の小規模isotonic fitと32race×2regimeの推論smokeは主実験と別に扱う。テン3F入力は自然欠損のままで、新しい欠損学習candidate本体を流用していない。", "",
        "OOFは元の日付単位8分割・元STARTED順・固有TE/vocab・同じ教師を維持。strict-before-dayのinnerで予測し、outer対象年や判断時結果は校正fitへ入れない。OOF教師は完備全STARTEDで、1着同着の全winnerを1、DNF/失格を0とする元契約である。校正fitの母集団と単独勝者NLLの適格集合を混同しない。", "",
        "native marginだけをblockbatch推論し、その後は各raceへ元softmaxを適用した。32race/504頭×両regimeは旧perrace margin/rawとbit一致。原full OOFから再fitした全21器のx/y/clip・checksum・変換と元外側5列はexact一致した。約14,357,673頭のOOF標本は年/seedの重複込みであり、独立標本数ではない。", "",
        "変更した入力はweight/weight_diff/carried_weight_ratioの3列を全馬NaNにすることだけ。prev_weight・他122列は保持。新器は明示preweightだけ、fullは原器のまま。原補正β/γ・混合1/6・表示λ・151下流係数も固定移送し、candidate自身のcentered_logpで補正した。anchor138側3本は130の保存予測cacheを固定利用し、その年次本体を今回再推論したわけではない。新器と補正係数の同時再推定は測っていない。", "",
        "## 予測精度", "", accuracy_rows(result), "",
        "primaryは2021〜2026-08-23、allは2020〜2026-08-23。2020はstage λの初期化年のため主から外すと事前固定し、全7年も併記した。主全19,574race/268,368頭、勝者NLL適格19,543race/606開催日、品質完備19,573race/268,352頭。6member平均による1つのensembleを比較し、seed数を独立race数として数えない。", "",
        "Top2/3は同じ表示λを使う派生head。既存dead_heat=falseでも非勝者同着を含み得るため、rank≤k二値ラベルとtie-freeな確率和kとの参考診断であり、今回教師や除外を変更していない。ECEはequal-mass10、LLはclip1e-15。fullの同値はroutingによるA/Aで、新たな精度改善ではない。", "",
        "### 年別preweight", ""]
    rows = []
    for year, record in result["accuracy"]["preweight"]["by_year"].items():
        d, b = record["differences"], record["nll_bootstrap"]
        rows.append([year, value(d["winner_nll"]), ci([b["ci_low"], b["ci_high"]]), value(d["top2_logloss"]), value(d["top3_logloss"]), value(d["win_ece"])])
    lines += [table(["年", "NLL差", "98.75%CI", "Top2 LL差", "Top3 LL差", "ECE差"], rows), "",
        "## 主下流151の回収率", "", roi_rows(result, "downstream151"), "",
        "2022〜2026-06-21の14,893race/205,786頭/482日。主はpreweight・ev1_flat100cap10。EV>1.0、各100円・EV順最大10頭・上限1000円、余りは現金。EV>1.2とfullは固定感度で主へ切り替えない。市場q・元MEV・能力pの年次係数は双方で同じ過去年の保存値を使い、能力pだけを差し替えた。決済は保存価格による参考払戻で、発走前実利益や公式実収益ではない。", "",
        "## 判断時価格で151を使う追加診断", "", roi_rows(result, "quote151"), "",
        "同じsnapshot内の131race/1,761頭/4日（2026-08-15〜08-23）へ限定した。qはO_J逆数の全頭正規化、p_mevは元unweighted mev-ens15-v1の15本をO_J版77入力へ適用したraw確率平均のpostmean clipで、全頭正規化も③weightedへの置換もしていない。2026係数を双方固定し、公式払戻で精算した。保存current_ens15との全頭parity、全15bodyのschema/300round/2025末cutoffを検査した。今回の判断時151は買い目が変わらず、差0の区間はこの標本内の選択不変を示すもので、将来の効果が必ず0と確定するものではない。", "",
        "## 能力勝率から直接購入する診断", "", "長期保存価格：", "", roi_rows(result, "direct_closing"), "", "判断時価格＋公式払戻：", "", roi_rows(result, "quote"), "",
        "直接購入はEV>1.2、flat100とbudget1000を固定。判断時は価格による選抜の後で公式payout_yenを決済し、won placeholderを使わない。125/138入力は年次snapshotからの事後再構築で、当時その入力を捕捉して推論した記録ではない。389全raceや10/31まで検証できたという意味ではなく、4日の少標本を長期と同じ証拠にはしない。", "",
        "## 不確実性と事前判定", "",
        "paired開催日bootstrap4000・seed20261104・98.75%CI。無購入日も含み、利益差は共通race当たり、回収率差は各反復の払戻/投資から計算する。片腕0投資が1反復でもあればROI差CIはnull、利益差は全反復を残す。保存モデル条件付きのCIであり、再校正/再学習分散や過去研究全探索の多重性を解消しない。", "",
        table(["判定", "結果"], [["主NLL＋品質の精度改善支持", decision["accuracy_increment_supported"]],
            ["主151の歴史ROI/利益改善支持", decision["historical_roi_increment_supported"]],
            ["両方の改善支持", decision["joint_accuracy_roi_supported"]], ["点推定の継続条件", passed]]), "",
        table(["継続条件", "結果"], list(decision["continuation_conditions"].items())), "",
        "品質guardはTop2/3 LL差≤+.0005、win ECE差≤+.001。継続は主NLL点差負・品質guard・主151ROI/利益点差正・判断時直接flat100利益差非負/candidate買目あり・full全A/A・独立監査PASSのAND。統計的支持と点推定による継続を分けた。今回のjoint3校正だけの介入であり、全6memberの校正や校正一般の上限を測ったとはしない。本番・旧source/成果物・DBは変更せず、can_adopt=false/eligible_for_verdict=falseを維持する。", "",
        "## 保存と監査", "",
        "23テストと対象RuffがPASS。1115件のsource/input/runtime/model等を本校正fit前に固定した。旧joint168本と判断時MEV15本を参照し、新21校正器・全OOF full/preweight score/margin・全外側予測・6混合成分・16購入条件と32race/day台帳を保存した。DDの長期日内順はrace_id、判断時は保存post_time順である。", "",
        "元full校正の再現と新器の二重再ロードは保存仕様点検で確認した。別の独立監査では、joint全168本・TE/vocab・OOF時点、判断時MEV15本、原/候補の全確率と全会計・CI・固定判定を照合した。整数stack-PAVAによる検証用の曲線再構成と、元sklearnの有限精度閾値再現を分けて確認した。独立監査で候補の再選択やbooster再学習は行っていない。", "",
        "smokeの補助証跡manifestに自身の書込み前SHAを含めた自己参照1件があり、最終補助照合の初回が停止した。原manifest・失敗source/logを保持し、他10件の一致と完成したmanifest実物のSHAを別証跡で検証する限定修正を1回行った。本実験・主独立監査の再実行や予測値の変更はない。", ""]
    for path, label in [(ROOT / "docs/plan/member-preweight-calibration-20261104.md", "固定計画"),
            (OUT / "protocol.json", "1115件の固定protocol"), (OUT / "oof-complete.json", "OOF/21AA/21新器の完了"),
            (OUT / "score-report.json", "精度・全購入条件・CI・年別の全値"), (OUT / "quote151-parity.json", "判断時MEV15再現"),
            (OUT / "decision.json", "固定判定"), (QA / "full/result.json", "独立監査"),
            (OUT / "selfcheck-report.json", "保存仕様の自己点検"), (OUT / "completion-validation.json", "最終hash検証")]:
        lines.append(f"- [{label}]({path})")
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    print(str(DEST), flush=True)


if __name__ == "__main__":
    main()
