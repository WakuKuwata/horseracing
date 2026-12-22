"""Post-selection controls, gate-by-gate failure cases, and Japanese ledgers."""

from pathlib import Path

import pandas as pd
from crowd_results import periods, report
from crowd_select import OUT, check, store


def main():
    check(OUT / "results.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    r = pd.read_parquet(OUT / "rules.parquet")
    pre = x.source.eq("JRDB") & x.year.lt(2024)
    print("Distinct early tickets", len(r[pre].T.drop_duplicates()))
    primary = r["rival.edge.over.forward"]
    stable = r["rival.edge.over.stable"]
    second = r["rival.rank.isolated.any"]
    d23 = r["reverse.pair5.diff6"]
    similar = x.dtop & ~x.old389race & x.reverse
    gates = {
        "合計35": x.confidence.ge(0.35),
        "差6": x.margin.ge(0.06),
        "騎手": x.push.ge(0),
        "見込80": x.ev.ge(0.8),
    }
    gates = pd.DataFrame(gates)
    assert (similar & gates.all(axis=1)).equals(x.focus)
    masks = {
        "45点": x.focus,
        "213点": similar & ~x.excluded,
        "23点": d23,
        "121点": stable,
        "63点": second,
        "175点": primary,
    }
    for k in gates:
        masks["不通過_" + k] = similar & ~gates[k] & gates.drop(columns=k).all(axis=1)
    masks["複数不通過"] = similar & (~gates).sum(axis=1).ge(2)
    # Include all D2-5 candidates except the market leader, then test consensus on the winner of this comparison.
    eligible = ~x.excluded & ~x.fav & x.d_rank.between(2, 5)
    assert not x[eligible].duplicated(["race_id", "edge8"]).any()
    chosen = eligible & x.edge8.eq(
        x.edge8.where(eligible).groupby(x.race_id).transform("max")
    )
    vote = x.top_votes.eq(8)
    rich = x.over.gt(0)
    assert (chosen & vote & rich).equals(stable)
    assert (chosen & x.frontgap.ge(0) & rich).equals(primary)
    masks.update(
        {
            "過剰_一致なし": chosen & ~vote & rich,
            "非過剰_一致": chosen & vote & ~rich,
            "非過剰_一致なし": chosen & ~vote & ~rich,
            "過剰_一致不問": chosen & rich,
            "一致_過剰不問": chosen & vote,
            "過剰_7以上": chosen & rich & x.top_votes.ge(7),
            "過剰_1pt以上": stable & x.over.ge(0.01),
            "過剰_2pt以上": stable & x.over.ge(0.02),
            "過剰_正差": stable & x.edge8.gt(0),
            "121_逆転": stable & x.reverse,
            "121_非逆転": stable & ~x.reverse,
            "121_市場勝率上": stable & x.full_M.gt(x.full_D),
            "121_逆転以外市場勝率上": stable & ~x.reverse & x.full_M.gt(x.full_D),
            "121_D勝率上": stable & x.full_M.le(x.full_D),
            "121_D2": stable & x.d_rank.eq(2),
            "121_D3": stable & x.d_rank.eq(3),
            "121_新馬": stable & x.debut,
            "121_新馬以外": stable & ~x.debut,
            "121_非重複63": stable & ~x.race_id.isin(x[second].race_id),
            "63_非重複121": second & ~x.race_id.isin(x[stable].race_id),
            "45_過剰": x.focus & rich,
            "45_非過剰": x.focus & ~rich,
            "45_新馬": x.focus & x.debut,
            "45_新馬以外": x.focus & ~x.debut,
            "45_6票以上": x.focus & x.first8.ge(6),
            "45_人気馬リスク": x.focus & x.m_trouble.ge(0.15),
            "45_相対先行": x.focus & x.frontgap.ge(0),
            "45_6票未満": x.focus & x.first8.lt(6),
            "45_支持30以上": x.focus & x.fav_market.ge(0.3),
            "45_支持30未満": x.focus & x.fav_market.lt(0.3),
            "旧532": x.old,
            "653点": x.old | stable,
        }
    )
    masks.update(
        {
            "59点": stable & x.reverse,
            "59_D2": stable & x.reverse & x.d_rank.eq(2),
            "59_D3": stable & x.reverse & x.d_rank.eq(3),
            "59_新馬以外": stable & x.reverse & ~x.debut,
            "59_新馬": stable & x.reverse & x.debut,
            "706点": (chosen & vote) | x.old,
            "174点": chosen & vote,
            "174_新馬以外": chosen & vote & ~x.debut,
        }
    )
    for key in ["45点", "59点", "121点", "174点", "213点"]:
        for year in range(2021, 2027):
            masks[f"{key}_{year}"] = masks[key] & x.year.eq(year)
    rows = []
    for k, mask in masks.items():
        for src in ["JRDB", "JRA"]:
            for per, g in periods(x[mask & x.source.eq(src)]):
                rows.append(dict(rule=k, source=src, period=per, **report(g, True)))
    files = []

    def write(name, b):
        dest = OUT / (name + "-ja.csv")
        b.to_csv(dest, index=False, encoding="utf-8-sig")
        files.append(dest)

    write("audit", pd.DataFrame(rows))
    x["clock"] = pd.to_timedelta(x.decision, unit="m").astype(str).str[7:]
    cols = dict(
        source="オッズ出所",
        race_date="日付",
        clock="判断時刻JST",
        race_id="レースID",
        track_code="芝1ダート2",
        distance="距離m",
        class_name="クラス",
        field_size="頭数",
        D_horse_number="D首位馬番",
        M_horse_number="市場首位馬番",
        D_low="D首位単勝",
        M_low="市場首位単勝",
        D_market="D首位支持率",
        M_market="市場首位支持率",
        q2="市場2位支持率",
        price_gap="市場上位支持差",
        full_D="D首位再推定勝率",
        full_M="市場首位再推定勝率",
        over="市場首位支持超過",
        under="D首位勝率超過",
        excess="2頭内市場首位支持超過",
        adv="見込回収率比D対市場",
        reverse="勝率と価格込みの順位逆転",
        excluded="旧案購入済",
    )
    ledger = x[x.dtop][list(cols)].rename(columns=cols).set_index("レースID")
    for k, m in {
        "旧案": x.old,
        "前回45": x.focus,
        "参考23": d23,
        "前半最優先175": primary,
        "安定121": stable,
        "逆転59": stable & x.reverse,
        "過剰不問174": chosen & vote,
        "支持差63": second,
        "補助73": r["rival.edge.relative.stable"],
    }.items():
        t = x[m].set_index("race_id")
        assert t.index.is_unique
        ledger[k + "馬番"] = t.horse_number.reindex(ledger.index).astype("Int64")
    for key, label in {
        "horse_number": "比較候補馬番",
        "edge8": "8モデル平均との差",
        "top_votes": "3位内票数",
        "d_rank": "D順位",
        "low": "比較候補単勝",
    }.items():
        ledger[label] = x[chosen].set_index("race_id")[key]
    write("decisions", ledger.reset_index().sort_values(["日付", "レースID"]).round(8))
    detail = dict(
        **cols,
        horse_number="選択馬番",
        horse_id="馬ID",
        d_rank="D順位",
        market_rank="市場順位",
        low="判断単勝",
        market="選択馬支持率",
        mean="8モデル平均勝率",
        edge8="平均勝率引く支持率",
        top_votes="3位内票数",
        first8="首位票数",
        push="先行傾向",
        frontgap="市場首位との先行確率差",
        m_trouble="市場首位位置不利等確率",
        final="確定単勝",
        M_final="市場首位確定単勝",
        D_final="D首位確定単勝",
        win="的中",
        paid="払戻円",
        refund="返還",
        D_paid="D首位払戻円",
        M_paid="市場首位払戻円",
    )
    ticket = x[list(detail)].rename(columns=detail)
    ticket["追加121"] = stable
    ticket["追加59"] = stable & x.reverse
    ticket["過剰不問174"] = chosen & vote
    ticket["収支円"] = ticket.払戻円 - 100
    for k, m in {
        "45": x.focus,
        "23": d23,
        "121": stable,
        "59": stable & x.reverse,
        "174": chosen & vote,
        "63": second,
        "175": primary,
        "653": stable | x.old,
        "213": similar & ~x.excluded,
    }.items():
        b = ticket[m & x.source.eq("JRDB")]
        assert b.レースID.is_unique and len(b) == int(k)
        write(k, b.sort_values(["日付", "レースID"]).round(8))
    write("official", ticket[(x.old | stable) & x.source.eq("JRA")].round(8))
    store("audit", [Path(__file__), OUT / "results.json", *files])


if __name__ == "__main__":
    main()
