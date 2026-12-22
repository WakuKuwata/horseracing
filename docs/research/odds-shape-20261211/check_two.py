"""Post hoc check of the broad 2-strong rule and overlap with prior additions."""

import analyze_shape as a
import pandas as pd


def main():
    saved = a.s.prev.read(a.OUT / "results.json")
    for name in ("races.csv", "tickets.csv"):
        assert a.sha(a.OUT / name) == saved["hashes"][name]
    races = pd.read_csv(a.OUT / "races.csv")
    t = pd.read_csv(a.OUT / "tickets.csv")
    assert not t.duplicated(["race_id", "horse_number"]).any()
    assert not races.race_id.duplicated().any()
    top = t["add"] & t.d_rank.le(3)
    two = top & t["shape"].eq(2)
    prior = t["fixed.prior_wide"]
    assert not ((two | prior) & t.D).any()
    flags = {
        "two": two,
        "middle": two & t.d_ev.gt(1.5),
        "agree6": two & t.shape_votes.ge(6),
        "less6": two & t.shape_votes.lt(6),
        "loose": top & t.loose.eq(2),
        "strict": top & t.strict.eq(2),
        "outside_prior": two & ~prior,
        "union": two | prior,
        "union_with_D": two | prior | t.D,
    }
    rows = []
    for source, panel in races.groupby("source"):
        for period, r in a.ev.subsets(panel):
            if not len(r):
                continue
            days = sorted(r.race_date.unique())
            w = a.ev.weights(len(days)) if period in ("all", "early", "later") else None
            selected = t.race_id.isin(r.race_id)
            for rule, flag in flags.items():
                d = a.score(t[selected & flag], days, w)
                if rule == "two" and "2" in saved[source][period]:
                    ref = saved[source][period]["2"]["top.any"]
                    assert all(d[k] == ref[k] for k in ("n", "hits", "net", "races"))
                rows.append(
                    dict(
                        source=source,
                        period=period,
                        rule=rule,
                        **{k: v for k, v in d.items() if not isinstance(v, list)},
                        lo=(d.get("roi_ci") or [None, None])[0],
                        hi=(d.get("roi_ci") or [None, None])[1],
                    )
                )
    dest = a.OUT / "posthoc"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "two.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
