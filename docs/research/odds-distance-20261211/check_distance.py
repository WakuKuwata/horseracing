"""Post-hoc robustness checks only. No change to the frozen selector."""

from pathlib import Path

import numpy as np
import pandas as pd
import score_distance as sd

s = sd.s
out = s.OUT / "checks"


def flags(z):
    m = z.model_pick
    a = m & z.short
    b = z.extension
    c = b & z.dirt & z.match
    course = z.venue + z.surface + z.distance.astype(str)
    assert not (c & (z.D_race | z.prior234)).any()
    f = {
        "over_match": b & z.match,
        "over_other": b & ~z.match,
        "dirt_match": c,
        "dirt_other": b & z.dirt & ~z.match,
        "turf_match": b & ~z.dirt & z.match,
        "mid_match": c & z.mid,
        "long_match": c & z.long,
        "plus_match": z.prior234 | c,
        "full_match": z.D | z.prior234 | c,
        "leave_two": a & ~course.isin(["小倉芝1200", "東京ダート1400"]),
    }
    # Nearest other quote within a multiplicative band. One comparison per race.
    target = z[m].set_index("race_id").low
    gap = np.log(z.low / z.race_id.map(target)).abs()
    other = (
        z[~m & gap.le(np.log(1.25))]
        .assign(gap=gap)
        .sort_values(["gap", "horse_number"])
        .drop_duplicates("race_id")
    )
    for name, mask in [("short", a), ("over", b), ("dm", c)]:
        q = mask & z.race_id.isin(other.race_id)
        f[name + "_pick"] = q
        f[name + "_peer"] = z.index.isin(other.index) & z.race_id.isin(
            z.loc[q, "race_id"]
        )
        assert q.sum() == f[name + "_peer"].sum()
        f[name + "_10_20"] = mask & z.low.ge(10) & z.low.lt(20)
    return f


def main():
    index = s.OUT / "manifest.json"
    assert all(s.eh.sha(Path(k)) == v for k, v in s.eh.read(index).items())
    z, y = s.load()
    f = flags(z)
    t = sd.attach_post(z, y)
    rows = []
    for src, panel in t.groupby("source"):
        panel = panel.assign(year=panel.race_date.str[:4].astype(int))
        for period, u in sd.et.periods(panel):
            if u.empty or period == "forward":
                continue
            days = sorted(u.race_date.unique())
            w = (
                sd.ev.weights(len(days))
                if period in ("all", "early", "later")
                else None
            )
            for key, flag in f.items():
                g = u.loc[flag.loc[u.index]]
                rows.append(
                    dict(
                        source=src,
                        period=period,
                        rule=key,
                        first_top3=int(g.early3.sum()),
                        final_top3=int(g.final_corner.between(1, 3).sum()),
                        finish_top3=int(g.finish.between(1, 3).sum()),
                        last3_top3=int(g.last3_actual.sum()),
                        finish_top5=int(g.finish.between(1, 5).sum()),
                        **sd.breakdown(g, days, w),
                    )
                )
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "robustness.csv", index=False)
    t["dirt_match"] = f["dirt_match"]
    t["extra_dirt"] = t.extension & t.dirt
    t["group"] = np.select(
        [t.D, t.market_pick, t.model_pick & t.short, t.extra_dirt, t.extension],
        ["D", "市場", "短距離モデル", "ダート追加", "芝見送り"],
        default="対象外",
    )
    cols = "source race_date race_id decision course horse_number frame group prior234 dirt_match d_rank market_rank low d_p market d_ev first3 pressure change_m order shape_votes cv going early final_corner last3_actual win paid".split()
    a = t[t.group.ne("対象外")][cols].copy()
    a.columns = "出典 日付 レースID 判断時刻 コース 馬番 枠 区分 前回234該当 ダート限定27該当 D順位 人気 単勝 D勝率 市場換算勝率 D期待倍率 過去前半順位比 先行型比率 距離増減m 上位の対応 構造一致数 勝率変動係数 確定馬場 最初の記録順位 最後の記録順位 上がり3位内 的中 払戻円".split()
    a.to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")
    s.eh.write(
        out / "manifest.json",
        {
            str(k): s.eh.sha(k)
            for k in [
                index,
                Path(__file__),
                out / "robustness.csv",
                out / "candidates.csv",
            ]
        },
    )


if __name__ == "__main__":
    main()
