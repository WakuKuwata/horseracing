"""Supplementary checks using only precomputed out-of-year forecasts."""

from pathlib import Path

import evaluate_resilience as e
import numpy as np
import pandas as pd

s, q, OUT = e.s, e.q, e.OUT


def main():
    for file in ["fits", "selection", "manifest", "audit"]:
        obj = s.eh.read(OUT / (file + ".json"))
        assert all(s.eh.sha(Path(k)) == v for k, v in obj.get("hashes", obj).items())
    z, y = q.load()
    sel = q.families(z)["fresh"]
    # Reconstruct independently from primitive columns.
    off = z.loc[z.D | z.prior372 | z.old27, "race_id"]
    test = (
        (z.distance > 1400)
        & ~z.race_id.isin(off)
        & (z.d_rank <= 5)
        & ((z.market_rank - z.d_rank) >= 1)
        & (z.d_p * z.low > 1)
    )
    assert (sel == test).all()
    valid = test & (z.all_n >= 3) & ((z.prob_mix - z.base_prob_mix) >= 0.01)
    both = valid & z.predicted.eq(z.preferred)

    def pick(mask):
        return (
            z[mask]
            .sort_values(
                ["prob_mix", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .drop_duplicates("race_id")
            .index
        )

    ix = pick(both)
    t = pd.read_csv(OUT / "tickets.csv", dtype={"レースID": str})
    assert set(
        zip(
            t.loc[t["fresh.choice"], "レースID"],
            t.loc[t["fresh.choice"], "馬番"],
            strict=True,
        )
    ) == set(zip(z.loc[ix, "race_id"], z.loc[ix, "horse_number"], strict=True))

    def paid(mask):
        js = pick(mask)
        return (
            pd.Series(y.loc[js, "paid"].to_numpy(), index=z.loc[js, "race_id"])
            .reindex(z.loc[ix, "race_id"])
            .to_numpy()
        )

    cmp = z.loc[ix, ["race_date", "source", "race_id"]].copy()
    cmp["base"] = paid(test)
    cmp["up"] = paid(valid)
    cmp["both"] = paid(both)
    rows = []
    for name, mask in [
        ("all", z.source.eq("JRDB")),
        ("later", z.source.eq("JRDB") & z.race_date.ge("2024")),
    ]:
        a = cmp[mask.loc[ix]]
        days = sorted(z.loc[mask, "race_date"].unique())
        w = e.sd.ev.weights(len(days))
        for k in ("base", "up"):
            diff = (
                (a.both - a[k])
                .groupby(a.race_date)
                .agg(["sum", "size"])
                .reindex(days, fill_value=0)
            )
            lo, hi = e.sd.ev.ci(e.sd.ev.ratios(*(w @ diff.to_numpy()).T))
            rows.append(
                dict(period=name, control=k, diff=(a.both - a[k]).mean(), lo=lo, hi=hi)
            )
    print(pd.DataFrame(rows))
    pd.DataFrame(rows).to_csv(OUT / "paired.csv", index=False)
    v = pd.read_parquet(OUT / "observed.parquet")
    u = pd.concat([z, y, v.drop(columns=q.tr.f.key + ["role"])], axis=1)
    u["actual"] = np.array(q.tr.SCENES)[v.scenario.astype(int)]
    u["group"] = np.select(
        [
            z.ahead & z.lead_n.ge(2) & z.lead_top.gt(0.3),
            z.ahead & z.lead_n.ge(2),
            ~z.ahead & z.chase_n.ge(2) & z.chase_top.gt(0.3),
            ~z.ahead & z.chase_n.ge(2),
        ],
        ["lead_high", "lead_low", "chase_high", "chase_low"],
        default="other",
    )
    u["actual_chase"] = u.placed.eq(1) & u.final_corner.gt(3)
    u["actual_hold"] = u.placed.eq(1) & u.early.between(1, 3)
    u["win_minus_d"] = u.win - u.d_p
    u["placed_minus_base"] = u.placed - u.base_prob_mix
    u["resist"] = np.select(
        [z.fast_total_n.ge(2) & z.fast_total_rel.gt(0), z.fast_total_n.ge(2)],
        ["fast_plus", "fast_minus"],
        default="unknown",
    )
    parts = []
    for name, mask in [
        ("all", z.source.eq("JRDB")),
        ("later", z.source.eq("JRDB") & z.race_date.ge("2024")),
    ]:
        for axis in ["group", "resist"]:
            a = (
                u[mask & ~u.short]
                .groupby([axis, "actual"])
                .agg(
                    n=("win", "size"),
                    p3=("placed", "mean"),
                    p3_delta=("placed_minus_base", "mean"),
                    win=("win", "mean"),
                    win_delta=("win_minus_d", "mean"),
                    late=("actual_chase", "mean"),
                    hold=("actual_hold", "mean"),
                )
                .reset_index()
                .rename(columns={axis: "profile"})
            )
            parts.append(a.assign(period=name))
    pd.concat(parts).to_csv(OUT / "styles.csv", index=False)
    cols = "source race_id race_date horse_id horse_number all_n lead_n chase_n deep_n lead_top chase_top fast_total_n slow_total_n fast_total_rel slow_total_rel lead_fast lead_normal lead_slow chase_fast chase_normal chase_slow preferred predicted prob_mix group resist".split()
    a = u[cols].copy()
    a.columns = "出典 レースID 日付 馬ID 馬番 履歴数 先行数 後方数 最終通過4番手以下回数 先行時補正実績 後方時補正実績 速い履歴 遅い履歴 高速時相対成績 低速時相対成績 先行速い 先行標準 先行遅い 後方速い 後方標準 後方遅い 得意予測 ペース予測 履歴込3着内率 脚質群 高速実績群".split()
    a["追加157"] = a.index.isin(ix)
    a.to_csv(
        OUT / "styles_by_horse.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression={"method": "gzip", "mtime": 0},
    )
    s.eh.write(
        OUT / "delivery.json",
        {
            str(k): s.eh.sha(k)
            for k in [
                Path(__file__),
                OUT / "audit.json",
                OUT / "styles.csv",
                OUT / "paired.csv",
                OUT / "styles_by_horse.csv.gz",
            ]
        },
    )


if __name__ == "__main__":
    main()
