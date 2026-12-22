"""Reconcile the exported decisions, outcome ledgers and sensitivity tables."""

from pathlib import Path

import pandas as pd
from second_audit import labels
from second_score import periods, stats
from second_select import OUT, check, save


def main():
    check(OUT / "audit.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    m = labels(x)
    x["clock"] = pd.to_timedelta(x.decision, unit="m").astype(str).str[7:]
    x["group"] = x.scope.map(
        {
            "tie": "市場首位同率",
            "different": "首位不一致・D2は別馬",
            "favorite": "首位不一致・D2が市場首位",
            "agree": "首位一致",
        }
    )
    base = dict(
        source="オッズ出所",
        race_date="日付",
        clock="判断時刻JST",
        race_id="レースID",
        class_name="クラス",
        distance="距離m",
        track_code="芝1ダート2",
        group="比較区分",
        field_size="頭数",
        horse_number="馬番",
        horse_id="馬ID",
        d_rank="D順位",
        low="単勝",
        market_rank="市場順位",
        market="支持率",
        d_p="D勝率",
        mean="8モデル平均勝率",
        value8="平均勝率と単勝の積",
        edge="平均勝率引く支持率",
        votes1="1位票",
        votes2="2位以内票",
        top_votes="3位以内票",
        one_horse_number="D1馬番",
        one_d_p="D1勝率",
        one_low="D1単勝",
        one_market="D1支持率",
        ability="D首位との差",
        market1_horse_number="市場首位馬番",
        market1_low="市場首位単勝",
        market1_market="市場首位支持率",
        sim="展開考慮勝率",
        one_sim="D1展開考慮勝率",
        front_full="先行確率",
        chance_held="4番手以下想定勝率",
        history_runs="履歴数",
        history_wins="履歴勝数",
        history_places="履歴3着内数",
        successful_styles="過去8走の3着内位置区分数",
        conv="推定勝ち切り率",
        one_conv="D1推定勝ち切り率",
        press_p="前方で勝利",
        rally_p="後方で勝利",
        bothways="小さい方",
        joint_win="両確率合計",
        excluded="旧案購入レース",
    )
    flags = {
        "original": "前回75",
        "primary": "主仮説39",
        "selected": "前半選定59",
        "115": "両方5以上115",
        "116": "勝ち切り116",
        "79": "併用79",
        "bothOther": "別馬15",
        "80": "市場首位80",
        "821": "旧案と115",
        "785": "旧案と79",
        "old": "旧購入馬",
    }
    ledger = x[list(base)].rename(columns=base)
    for k, title in flags.items():
        ledger[title] = m[k]
    files = []

    def write(name, b):
        dest = OUT / (name + "-ja.csv")
        b.round(8).to_csv(dest, index=False, encoding="utf-8-sig")
        files.append(dest)

    decision = ledger[x.d2].copy()
    decision["旧案購入馬番"] = decision.レースID.map(
        x[x.old].set_index("race_id").horse_number
    ).astype("Int64")
    assert decision.レースID.is_unique and len(decision) == 4066
    write("decisions", decision.sort_values(["日付", "レースID"]))
    for k, title in dict(
        early="最初の通過順",
        final_corner="最終通過順",
        final="確定単勝",
        win="的中",
        placed="3着内",
        refund="返還",
        paid="払戻円",
        one_paid="D1払戻円",
        market1_paid="市場首位払戻円",
    ).items():
        ledger[title] = x[k]
    ledger["収支円"] = ledger.払戻円 - 100
    for k, name, n, net in [
        ("original", "75", 75, 4150),
        ("115", "115", 115, 1560),
        ("79", "79", 79, 1830),
        ("bothOther", "15", 15, 1230),
        ("25", "25", 25, 660),
        ("116", "116", 116, 1650),
        ("selected", "59", 59, 600),
        ("785", "785", 785, 27940),
        ("821", "821", 821, 27670),
        ("old", "706", 706, 26110),
    ]:
        b = ledger[m[k] & x.source.eq("JRDB")]
        assert b.レースID.is_unique and len(b) == n and b.収支円.sum() == net
        if k not in ["original", "old", "785", "821"]:
            assert not b.旧案購入レース.any()
        write(name, b.sort_values(["日付", "レースID"]))
    write(
        "official",
        ledger[m["821"] & x.source.eq("JRA")].sort_values(["日付", "レースID"]),
    )
    # Diagnostic only. Always retain the same race-level exclusion.
    rows = []
    for cut in [0.04, 0.045, 0.05, 0.055, 0.06, 0.07]:
        for conv in [0.36, 0.37, 0.38, 0.39, 0.40]:
            for label, mask in {
                "追加": m["extra"],
                "首位一致": m["agree"],
                "前回75": m["original"],
            }.items():
                b = x[mask & x.source.eq("JRDB") & x.bothways.ge(cut) & x.conv.ge(conv)]
                for per, g in periods(b):
                    if per not in ["all", "early", "later"]:
                        continue
                    rows.append(
                        dict(
                            群=label,
                            期間=per,
                            両方の下限=cut,
                            勝ち切り下限=conv,
                            **stats(g),
                        )
                    )
    audit = pd.DataFrame(rows)
    write("sensitivity", audit)
    print(
        audit.query("群=='追加' and 期間=='all'")
        .pivot(index="両方の下限", columns="勝ち切り下限", values="roi")
        .round(2)
    )
    save("export", [Path(__file__), OUT / "audit.json", *files])


if __name__ == "__main__":
    main()
