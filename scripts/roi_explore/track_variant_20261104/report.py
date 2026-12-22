"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/track-variant-20261104"
DEST = ROOT / "docs/research/track-variant-validation-20261104.md"
QA = ROOT / "artifacts/track-variant-independent-20261104"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "静的84", "variant": "補正84"}
COMPARISONS = {"variant_minus_static": "補正−静的（主）", "variant_minus_control": "補正−基準（副）"}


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
    prepared = read(OUT / "input-summary.json")
    preflight, audit, own = read(QA / "preflight/result.json"), read(QA / "full/result.json"), read(OUT / "selfcheck-report.json")
    if any(v["status"].upper() != "PASS" for v in (preflight, audit, own)):
        raise ValueError("Independent and saved-body checks must pass before reporting")
    judged, near = replay["cohorts"]["judged389"], replay["cohorts"]["nearpost21"]
    points, policy = long["accuracy"]["arms"], long["policies"]["budget1000"]["arms"]
    verdict = "通過" if decision["extension_allowed"] else "不通過"
    lines = ["# 過去走日の時計残差による速度指数補正の検証", "",
        f"2026年11月4日。固定1候補を全8年×3seedで検証した。**追加継続条件は{verdict}。**", "",
        f"主比較は補正84−静的84。長期NLLは{points['static']['winner_nll']:.6f}→{points['variant']['winner_nll']:.6f}、長期主budget1000回収率は{percent(policy['static']['roi'])}→{percent(policy['variant']['roi'])}。副対照の基準77はNLL{points['control']['winner_nll']:.6f}、同回収率{percent(policy['control']['roi'])}。", "",
        "## 検証した変更", "",
        "原061はクラス混合のコース条件別時計zで、過去走日の馬場差は控除していない。前回のKFは同じ原zから状態を推定したが、今回は観測時計自体を補正した。純粋な物理馬場差を同定する実験ではなく、クラス・事前能力を調整した他レース時計残差が予測へ役立つかを測る。", "",
        "各馬の同surface・過去日有効z直近3件の平均をprior3とし、現在FINISHED・z有効・prior3ありの同じ馬集合3頭以上で、raceのx=prior3のmedian、y=元clipped zのmedianを作った。芝/ダ別、class onehot10＋x、追加切片無しridge20、prior係数はclass0・能力傾き1。過去有効100raceかつ同class10race以上をdonorとする。全当日予測の後に統計を更新し、各raceを1票とした。", "",
        "grade A/B/C→G1/G2/G3とG1/G2/G3/Lを優先し、新馬/未勝利/条件勝数/OP等を正規化した。unknown classと障害はdonorにしない。馬の事前能力と回帰係数も過去走日dより前だけで作る。", "",
        "donor残差=(y−予測y)×元セルSD×1000/距離。対象過去race自身を丸ごと除いた、同日同venue×surface×goingの他raceを最低3つ使う。medianをn/(n+3)で縮約して±2秒/kmにclip。時計へV×距離/1000を加えてから、元061の同じmu/stdでzを再計算しclip±5した。V=0は原zをbit-copy。", "",
        "yがwinsorized zなので秒/kmは換算proxyであり、実測馬場差ではない。ペース・調子・成長・距離比例やgoing内一定の仮定等は残る。過去走日dの後半raceの情報を使えるのは、対象日D>dの履歴としてのみで、対象日当日の全結果を除外する。", "",
        "## 比較・素材・coverage", "",
        "前回speed-stateの保存weighted77とstatic84各24本を再利用し、補正static84の24本だけ新規学習した。主はvariant−static、副はvariant−control。静的7列の定義/本数を同じにして時計値だけを変え、KF3列は合成しない。現行joint/anchor6メンバーへの差替え効果は今回未検証である。", "",
        "原061の有効観測pool・欠測位置・件数・日齢を保持する。unsupported障害や不足時は補正0、unknown classの平地raceは既知他raceから補正を受けられる。最終の馬単位static7は元どおり全surface履歴を共有し、nuisance用priorだけsame-surfaceとした。", "",
        f"有効観測{prepared['observations']:,}件、donor race {prepared['donor_races']:,}、補正非ゼロrace {prepared['nonzero_variant_races']:,}、値が変わった観測{prepared['changed_observations']:,}件。coverageを見て定数/閾値を変更していない。詳細なclass不明・不足・clip等の内訳はinput-summaryと全race/run監査表に保存した。", "",
        table(["集合", "期間", "race", "頭", "日", "決済/結果"], [["長期OOS", "2019〜2026-06-21",24855,343883,807,"保存価格の参考決済"],
            ["判断時", "2026-08-15〜10-04",389,5254,15,"判断時オッズ＋公式払戻"],["直前","2026-10-31",21,265,1,"公式払戻・Top2/3 UNKNOWN"]]), "",
        "保存history3表・原観測・157のclass/grade metadataだけを用い、新DB/外部取得0。旧入力の全列をbit保持し、新7列だけappendした。2007以降918,187行を学習/年次対象とする。歴史結果とmetadataからの事後再構築で、当時捕捉済みの新特徴ではない。既往参照済み開発期間で、未使用holdoutではない。", "",
        "## 長期精度", "", accuracy_table(long), "",
        "3seed raw確率を平均した後、全STARTED頭で正規化。Top2/3は同じHarville λ1の派生診断で、非勝者同着を含み得る元rank≤kラベルとの解釈問題を残す。新head/校正器をfitせず、教師/適格集合も変更していない。", "",
        "## 長期回収率", "", policy_rows(long,("budget1000","flat100")), "", comparison_table(long,"budget1000"), "",
        "strict EV>1.2。flat100は全該当馬100円、budget1000はEV順最大10頭へ100円単位等配分・端数現金。長期主はbudget1000。保存odds×勝者の参考決済で、発走前の実利益とは呼ばない。DDは日付/race_id順。", "",
        "## 年別長期結果", ""]
    rows = []
    for year, a in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year,number(a["contrasts"]["variant_minus_static"]["differences"]["winner_nll"]),
            number(a["contrasts"]["variant_minus_control"]["differences"]["winner_nll"]),*[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年","NLL補正−静的","NLL補正−基準","ROI基準","ROI静的","ROI補正"],rows), "",
        "## 判断時389race", "",accuracy_table(judged), "",policy_rows(judged,("flat100","budget1000")), "",comparison_table(judged,"flat100"), "",
        "判断時主はflat100。予測勝率×O_Jで選抜して公式payout_yenで精算し、placeholder wonを使わない。DDは日付/保存発走時刻/race_id順。15日の少標本で、長期と同じ将来証拠ではない。", "",
        "## 直前21race", "",accuracy_table(near), "",policy_rows(near,("flat100","budget1000")), "",
        "1日の別診断。開催日CIはUNKNOWN、Top2/3も元ラベル未取得のためUNKNOWN。無購入のROIはnullとし、0%や改善成功と扱わない。", "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4000・seed20261104。NLLは2比較に各97.5%CI、ROI/利益は2比較×2policyに各98.75%CI。利益差は共通race当たりで評価し、ROIは各反復の払戻/投資比から計算。0投資で定義できない反復があればROI CIはnull。保存モデル条件付きであり、再学習分散や過去全研究の探索多重性を解消しない。", ""]
    rows=[]
    for name,label in COMPARISONS.items():
        d=decision["contrasts"][name]
        rows.append([label,*["支持あり" if d[k] else "支持なし" for k in ("accuracy_supported","historical_roi_supported","judged_roi_supported")],"通過" if d["extension_allowed"] else "不通過"])
    lines += [table(["比較","長期精度CI","長期ROI/利益CI","判断時ROI/利益CI","点推定継続"],rows), ""]
    for name,label in COMPARISONS.items():
        failed=[k for k,v in decision["contrasts"][name]["promotion_conditions"].items() if not v]
        lines += [f"{label}の不通過条件: {', '.join(failed) if failed else 'なし'}。", ""]
    lines += [f"全体の継続条件は{verdict}。長期NLL差負/ECE差≤+.001/主ROI・利益差正、判断時NLL差非正/主利益差非負/候補買目あり、独立監査PASSを両比較で要求した。統計的支持とは分ける。結果後に列/係数/期間/seed/購入閾値を再選択せず、can_adopt=false/eligible_for_verdict=falseを維持する。", "",
        "## 結果の解釈と次の検証", "",
        "補正による長期NLL・回収率の点推定は改善したが、主比較のNLLとROI/利益の信頼区間はゼロをまたぐ。勝率ECEは小幅悪化した。判断時389raceは主flat100で静的84と補正84の的中2件・払戻2,840円が同じで、損益差+100円は購入1件の削減による。副budget1000では47.41%→45.88%、損益差−2,000円と悪化した。購入配分への依存が残り、的中する馬が増えた証拠とは扱わない。", "",
        "長期主回収率は8年中7年で静的84を上回ったが、2020年は83.74%→62.98%へ悪化し、全期間最大DDも188,740円→326,340円へ増えた。平均回収率だけから安定性が改善したとは言えない。", "",
        ("固定した点推定の継続条件を満たしたため、次の優先検証は現行6メンバー混合への差替え増分である。まず補正0の原指数再構築5列と現行joint125の元入力を全行AAで照合する。今回の143系は不正履歴2raceを除外しており、旧joint入力の生成源との差があれば、履歴QA差と馬場補正の効果を切り分ける対照が必要になる。その後、補正定義を固定したまま現行側の保存モデル・校正・混合手順と対応させて検証する。本番採用や将来回収率の改善を確定する段階ではない。" if decision["extension_allowed"] else "固定した継続条件を満たさなかったため、この補正候補の現行6メンバー混合への追加検証は進めない。"), "",
        "## 保存と検証", "",
        "50専用テストと対象RuffがPASS。原観測再計算/旧static7/旧全入力列/float32学習入力を照合した。独立側は数理経路と有限精度規約経路を分け、prior・過去ridge・LORO・全補正観測/特徴を検証した。", "",
        "独立preflightの初回はgrade列のobject対Parquet nullable文字列dtypeの違いで停止した。68,498raceの値/欠損と他全列の厳密一致を独立確認し、初回source/log/診断を保持した上でgrade比較だけ共通nullable文字列へ揃えた。補正source・入力・式・閾値・数学tol/数値契約は変更していない。", "",
        "修正後の独立計算は、全原時計/事前能力/ridge/LORO/補正z/3cohortの数学tol・数値規約float32・旧列bitのassertを全て通過し、最後の監査Parquet保存でattrs内DataFrameのJSON化に停止した。元source・trace・partialを保持し、固定sourceの制御フロー到達を突合して末尾のsource/input再hashだけを別finish補助で完了した。この保存エラー後の数値再計算は0で、全値検証の2度目の再試行もしていない。失われた誤差最大値を捏造せず、atol1e−10上界と完全一致の通過のみ記録し、独立診断Parquet2本は未出版と明記した。", "",
        "主24binaryモデルは300roundでモデル本体・feature spec/maps・重みSHA・全頭raw/p・receiptを保存。neutral static84/300round AA1本とcandidate3round smoke1本を別計上、研究全体のbooster26本、校正器fit0。ridge係数は特徴生成内で過去日ごとに推定したもので、その日次推定はbooster本数に含めない。", "",
        "新24＋保存対照48の全72本体と、判断時/直前再生・全18購入台帳/36race-day会計・CI・判定を独立検算した。本番・旧source/成果物・DBを変更していない。", ""]
    for path,label in [(ROOT/"docs/plan/track-variant-validation-20261104.md","固定計画"),(OUT/"prepare-protocol.json","特徴準備の固定"),
        (OUT/"input-summary.json","coverage・全材料"),(OUT/"protocol.json","学習前固定"),(OUT/"report.json","長期全結果"),
        (OUT/"replay-report.json","判断時/直前全結果"),(OUT/"decision.json","固定判定"),(QA/"preflight/result.json","独立全入力監査"),
        (QA/"full/result.json","独立全本体・会計監査"),(OUT/"selfcheck-report.json","保存仕様点検"),(OUT/"completion-validation.json","最終検証")]:
        lines.append("- "+link(path,label))
    with DEST.open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    print(str(DEST),flush=True)


if __name__ == "__main__":
    main()


