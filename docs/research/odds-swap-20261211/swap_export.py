"""Horse-level paired evidence and controls on identical decision sets."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_raw import check
from scipy.optimize import linear_sum_assignment
from swap_analysis import choices
from swap_score import compare, metrics
from swap_select import OUT, PREV, save


def ledger(t, b):
    assert t.race_id.equals(b.race_id) and t.decision.equals(b.decision)
    ui = {
        "日付": t.race_date,
        "レースID": t.race_id,
        "オッズ出所": t.source,
        "判断時刻JST": pd.to_timedelta((t.decision * 60).round().astype(int), unit="s")
        .astype(str)
        .str[7:],
        "クラス": t.class_name,
        "芝ダ": t.track_code.map({1: "芝", 2: "ダート"}),
        "距離m": t.distance,
        "前崩れ予測": t.p_cleared,
        "馬変更": t.horse_id.ne(b.horse_id),
    }
    fields = dict(
        馬名="name",
        馬番="horse_number",
        馬ID="horse_id",
        D順位="d_rank",
        D勝率="d_p",
        市場順位="market_rank",
        市場支持率="market",
        時点単勝="low",
        平均勝率="mean",
        勝率変動係数="cv",
        期待回収倍率="consensus_ev",
        対象勝利順位="rr_pick",
        対象勝利スコア="p_run_pick",
        四角好位率="p_reach",
        上がり最速率="p_late_fastest",
        持続型率="p_run_sustained",
        前走着順="prev_finish",
        近三走上がり三位以内率="last3_top3end",
        四角="s4",
        残六百差秒="deficit",
        上がり順位="rank_end",
        着順="real_finish",
        対象勝利="specific",
        確定単勝="final",
        払戻円="paid",
    )
    for prefix, z in [("元候補", b), ("比較馬", t)]:
        ui.update({prefix + k: z[c] for k, c in fields.items()})
    return pd.DataFrame(ui)


def main():
    check(OUT / "analysis.json")
    x = pd.read_parquet(OUT / "analysis.parquet")
    m = choices(x)
    files = []

    def write(name, df):
        files.append(OUT / (name + ".csv"))
        df.to_csv(files[-1], index=False, encoding="utf-8-sig")

    ref = pd.read_csv(PREV / "maiden-JRDB-ja.csv", dtype=str).set_index("レースID")
    controls = []
    pool = x.focus & x.experience
    for k in ["changed", "transfer", "A", "B"]:
        f, alt = m[k]
        for src in ["JRDB", "JRA"]:
            t = (
                x[f & x.source.eq(src)]
                .sort_values(["race_date", "race_id"])
                .reset_index(drop=True)
            )
            if t.empty:
                continue
            b = x[alt].set_index("race_id").loc[t.race_id].reset_index()
            data = ledger(t, b)
            if k == "changed" and src == "JRDB":
                z = ref.loc[t.race_id]
                assert len(t) == 34 and data.馬変更.all()
                assert np.array_equal(z.馬ID, t.horse_id) and np.array_equal(
                    z.元候補馬ID, b.horse_id
                )
            if k != "changed":
                assert t.upper.all() and not t.excluded.any()
            for col in ["d_p", "mean", "market", "consensus_ev"]:
                a = (
                    x[pick(x, pool & x.race_id.isin(t.race_id), col)]
                    .set_index("race_id")
                    .loc[t.race_id]
                    .reset_index()
                )
                assert len(a) == len(t)
                same = t.horse_id.eq(a.horse_id)
                controls.append(
                    dict(
                        group=k,
                        source=src,
                        method=col,
                        common_hits=(same & a.win).sum(),
                        **metrics(a),
                        **compare(a, t),
                    )
                )
                data[col + "選択馬"] = a.name
                data[col + "払戻円"] = a.paid
            write(k + "-" + src + "-ja", data)
    write("controls", pd.DataFrame(controls))
    # Exploratory comparison on pre-race covariates only. No outcomes in matching.
    d = x[x.d_rank.le(3)].groupby("race_id")
    field = x.assign(
        top3_p=x.race_id.map(d.d_p.sum()), top3_win=x.race_id.map(d.win.sum())
    )

    def take(k):
        return field[m[k][0] & field.source.eq("JRDB")].copy()

    groups = {
        k: take(k)
        for k in [
            "changed",
            "changed_original",
            "low24",
            "other_d4low",
            "transfer",
            "A",
            "Aoutside",
            "B",
            "Boutside",
        ]
    }
    for a, b in [("low24", "other_d4low"), ("A", "Aoutside")]:
        t, u = groups[a], groups[b]

        def dist(col):
            return np.abs(t[col].to_numpy()[:, None] - u[col].to_numpy()[None, :])

        cost = (
            sum(
                (dist(c) / scale) ** 2
                for c, scale in dict(
                    mean=0.03,
                    market=0.04,
                    top3_p=0.10,
                    distance=400,
                    field_size=4,
                    year=2,
                ).items()
            )
            + dist("track_code") * 1000
        )
        i, j = linear_sum_assignment(cost)
        assert len(i) == len(t) and not dist("track_code")[i, j].any()
        groups[a + "_control"] = u.iloc[j]
        write(
            a + "-control",
            pd.DataFrame(
                dict(
                    race=t.race_id.to_numpy()[i],
                    control=u.race_id.to_numpy()[j],
                    cost=cost[i, j],
                )
            ),
        )
    rows = []
    for k, t in groups.items():
        winners = x[x.race_id.isin(t.race_id) & x.win]
        rows.append(
            dict(
                group=k,
                top3_pre=t.top3_p.mean(),
                top3_actual=t.top3_win.mean(),
                target_winners=winners.specific.sum(),
                route=t.route_ok.sum(),
                front_failed=t.cleared.sum(),
                market=t.market.mean(),
                **metrics(t),
            )
        )
    write("context", pd.DataFrame(rows))
    flags = pd.read_parquet(OUT / "flags.parquet").loc[x.source.eq("JRDB")]
    scores = pd.read_csv(OUT / "grid.csv").query("source=='JRDB'")
    tab = scores.pivot(index="rule", columns="period", values="roi")
    tab["duplicate"] = flags.T.duplicated()
    tab["zero2"] = scores[scores.period.eq("all")].set_index("rule").zero2
    write("distinct", tab.reset_index())
    save("export", [Path(__file__), OUT / "analysis.json", *files])


if __name__ == "__main__":
    main()
