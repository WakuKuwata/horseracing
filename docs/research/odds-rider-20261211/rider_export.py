"""Export one pre-race decision per race and separate settlement ledgers."""

from pathlib import Path

import pandas as pd
from rider_inputs import OUT, check, save
from rider_score import load, summary


def main():
    check(OUT / "audit.json")
    z, masks = load()
    market = z[z.fav].set_index("race_id")
    model = z[z.dtop].set_index("race_id").loc[market.index]
    assert (
        market.index.is_unique
        and model.index.is_unique
        and market.decision.equals(model.decision)
    )
    labels = {"D": "D1位", "M": "市場1位"}
    z["side"] = "その他"
    z.loc[z.dtop, "side"] = "D1位"
    z.loc[z.fav, "side"] = "市場1位"
    z["time_jst"] = pd.to_timedelta(z.decision, unit="m").astype(str).str[7:]
    z["track"] = z.track_code.map({1: "芝", 2: "ダート"})
    common = dict(
        source="オッズ出所",
        race_date="日付",
        time_jst="判断時刻JST",
        race_id="レースID",
        track="馬場",
        distance="距離m",
        class_name="クラス",
    )
    race = z[z.fav][list(common)].rename(columns=common).set_index("レースID")
    assert len(race) == 1019 and race.馬場.notna().all()
    race["再推定勝率上位"] = market.stronger.map(labels)
    race["勝率差D引く市場pt"] = 100 * (market.full_D - market.full_M)
    race["その他勝率合計%"] = 100 * market.full_other
    rules = dict(
        old310="旧310",
        old389="旧389",
        main="基本判定",
        direct="勝率優先",
        incrementextra389="389外の追加",
        incrementextend310="310拡張",
        incrementextend389="389拡張",
    )
    for k, title in rules.items():
        pick = z[masks[k]].set_index("race_id")
        assert pick.index.is_unique
        race[title + "馬番"] = pick.horse_number.reindex(race.index).astype("Int64")
        if k in ("direct", "incrementextra389"):
            race[title + "判定"] = pick.side.reindex(race.index).fillna(
                "見送り" if k == "direct" else "追加なし"
            )
    cols = dict(
        horse_number="馬番",
        horse_id="馬ID",
        low="単勝オッズ",
        rider="騎手ID",
        prev_id="前走騎手ID",
        changed="乗替",
        rider_n="騎手集計数",
        start_idx="スタート指数",
        start_delay="出遅率%",
        gap_sd="前半差標準偏差秒",
        need="逃げ依存",
        flexible="控え可",
        trap="逃げ難",
        count0="逃げ数",
        trail_count="非逃げ数",
    )
    ratios = dict(
        push="先行傾向pt",
        push_diff="前走騎手との差pt",
        front_full="先行確率%",
        escape_full="逃げ確率%",
        cold_full="前半遅れ確率%",
        trouble_full="位置不利等確率%",
        dependence="逃げ時成績差pt",
        trail_top="非逃げ複勝率%",
        prob_full="再推定勝率%",
        ev="見込回収率%",
    )
    for side, x in [("D1位", model), ("市場1位", market)]:
        for k, title in cols.items():
            race[side + title] = x[k]
        for k, title in ratios.items():
            race[side + title] = 100 * x[k]
    files = []

    def write(k, df):
        dest = OUT / (k + "-ja.csv")
        df.sort_values(["オッズ出所", "日付", "判断時刻JST", "レースID"]).round(
            6
        ).to_csv(dest, index=False, encoding="utf-8-sig")
        files.append(dest)

    write("decisions", race.reset_index())
    info = {
        **common,
        **cols,
        "side": "選択対象",
        "d_rank": "D順位",
        "market_rank": "市場順位",
        "win": "的中",
        "paid": "払戻円",
        "refund": "返還",
    }
    table = z[list(info)].rename(columns=info)
    for k, title in rules.items():
        table[title] = masks[k].astype(int)
    for k, title in ratios.items():
        table[title] = 100 * z[k]
    table["収支円"] = table.払戻円 - 100
    write("tickets", table[masks[list(rules)].any(axis=1)])
    for name, key, n, hits, net in [
        ("532", "incrementextend389", 532, 148, 19820),
        ("143", "incrementextra389", 143, 50, 2770),
        ("direct", "direct", 135, 54, 1720),
        ("464", "incrementextend310", 464, 137, 18060),
    ]:
        a = table[masks[key] & z.source.eq("JRDB")]
        assert a.レースID.is_unique and (len(a), a.的中.sum(), a.収支円.sum()) == (
            n,
            hits,
            net,
        )
        write(name, a)
    # Post-selection diagnostics only. No new rule is fitted on these groups.
    rows = []
    for scope, b in {
        "追加143": masks.incrementextra389,
        "勝率優先": masks.direct,
        "追加のうち勝率逆転": masks.incrementextra389 & ~z.chosen,
    }.items():
        for per, c in {
            "全体": z.year.gt(0),
            "前半": z.year.le(2023),
            "後半": z.year.ge(2024),
        }.items():
            for group, sub in {
                "全馬": z.year.gt(0),
                "新馬戦": z.class_name.eq("新馬"),
                "新馬戦以外": z.class_name.ne("新馬"),
                "乗替": z.changed.eq(1),
                "継続": z.changed.eq(0),
                "乗替不明": z.changed.isna(),
                "履歴あり": z.role_runs.gt(0),
                "スタート指数あり": z.start_idx.notna(),
                "勝率とオッズの積が1以上": z.ev.ge(1),
                "勝率とオッズの積が1未満": z.ev.lt(1),
            }.items():
                v = z[b & c & sub & z.source.eq("JRDB")]
                if not len(v):
                    continue
                rows.append(dict(対象=scope, 期間=per, 内訳=group, **summary(v, True)))
    diag = pd.DataFrame(rows)
    dest = OUT / "breakdown-ja.csv"
    diag.to_csv(dest, index=False, encoding="utf-8-sig")
    files.append(dest)
    print(
        diag[diag.対象.eq("追加143") & diag.期間.ne("前半")][
            "期間 内訳 n hits roi net lo hi".split()
        ]
        .round(2)
        .to_string(index=False)
    )
    save("export", [Path(__file__), OUT / "audit.json", *files])


if __name__ == "__main__":
    main()
