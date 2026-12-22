"""Negative controls for observed features, excluding both case series and known tickets."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from home_raw import check
from upset_score import periods, summary
from upside_evidence import ledger
from upside_fit import OUT, UP, save


def main():
    check(OUT / "audit.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    old = pd.read_parquet(UP / "flags.parquet")
    rec = []
    base = []
    for label, flag in dict(old47=x.case47, old59=x.case59).items():
        t = x[flag & x.source.eq("JRDB")]
        w = t[t.win]
        odds = t.ev.sum() / t.joint.sum()
        base.append(
            dict(
                group=label,
                ev=t.ev.mean() * 100,
                rate=(t.win.mean() - t.joint.mean()) * odds * 100,
                mix=(w.low.mean() - odds) * t.win.mean() * 100,
                drift=t.paid.mean() - t.quote.mean(),
                roi=t.paid.mean(),
                prior_wins=w.idm_change.count(),
                trainer=w.trainer_id.nunique(),
                rider=w.jockey_id.nunique(),
            )
        )
    for scope, v in dict(race=x.eligible, strict=x.unseen).items():
        high = v & x.d_rank.between(6, 7) & x.market_rank.le(7)
        debut = v & x.d_rank.eq(5) & x.class_name.eq("新馬")
        for key, test in dict(
            high=high,
            outer=high & x.draw.ge(0.75),
            growing=high & x.idm_change.ge(0),
            rise=high & x.work_change.gt(0),
            debut=debut,
            long=debut & x.distance.gt(1400),
            trainer=debut & x.trainer.gt(0),
            jockey=debut & x.jockey.gt(0),
            sire=debut & x.sire_line.eq("1503"),
            long_supported=debut & x.distance.gt(1400) & x.market_rank.le(5),
            simple=v & x.mid & x.market_rank.le(5) & x.p_reach.ge(0.30),
        ).items():
            flag = pick(x, test, "p_reach" if key == "simple" else "share")
            if scope == "strict":
                assert not old.loc[flag].any().any()
            if key == "simple" and scope == "strict":
                ledger(x[flag]).to_csv(
                    OUT / "simple-ja.csv", index=False, encoding="utf-8-sig"
                )
            for src in ["JRDB", "JRA"]:
                for p, t in periods(x[flag & x.source.eq(src)]):
                    if p in ["all", "early", "later"]:
                        rec.append(
                            dict(
                                scope=scope,
                                rule=key,
                                source=src,
                                period=p,
                                **summary(t, True),
                            )
                        )
    pd.DataFrame(base).to_csv(OUT / "price.csv", index=False)
    pd.DataFrame(rec).to_csv(OUT / "transfer.csv", index=False)
    save(
        "transfer",
        [
            Path(__file__),
            OUT / "audit.json",
            OUT / "price.csv",
            OUT / "transfer.csv",
            OUT / "simple-ja.csv",
        ],
    )


if __name__ == "__main__":
    main()
