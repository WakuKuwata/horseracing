"""After selection: independent reconciliation, same-race and matched controls."""

from pathlib import Path

import numpy as np
import pandas as pd
import score_rebound as ev

r, s, OUT = ev.r, ev.s, ev.OUT


def main():
    for name in ("inputs", "selection", "manifest"):
        d = s.eh.read(OUT / (name + ".json"))
        assert all(s.eh.sha(Path(k)) == v for k, v in d.get("hashes", d).items())
    z, y = r.load()
    flags = r.grid(z)
    masks = ev.fields(z)
    orig = pd.read_csv(r.q.OUT / "tickets.csv", dtype={"レースID": str})
    immutable = orig[orig["fresh.choice"]]
    old_ids = set(immutable.レースID) | set(
        z.loc[z.prior372 | z.D | z.old27, "race_id"]
    )
    assert set(z.loc[z.old157, "race_id"]) == set(immutable.レースID)
    assert not z.loc[z.unused, "race_id"].isin(old_ids).any()
    j = z.source.eq("JRDB")
    target = z.target & j
    assert (len(z[target]), y[target].paid.sum(), y[target].win.sum()) == (38, 12690, 6)
    assert z[target].prev_valid.all()
    mask_rules = dict(
        subject="core.dirt.near_hidden",
        rank67="six.dirt.closer",
        fair="fair.dirt.proven",
        short="short.all.proven",
        any67="six.all.closer",
        alt67="six.all.opposite",
    )
    choices = {
        k: pd.Series(z.index.isin(flags[v]), index=z.index)
        for k, v in mask_rules.items()
    }
    for name, b in choices.items():
        assert not (b & ~z.unused).any() and z[b].race_id.is_unique
    m = choices["subject"]
    assert (
        z.loc[m, "d_rank"].between(4, 5)
        & z.loc[m, "band"]
        & z.loc[m, "hidden"]
        & z.loc[m, "d3gap"].le(0.02)
    ).all()
    # Match each of 38 within same surface and D rank to a distinct earlier-screen-ineligible
    # horse (same band and history lift, but mismatched forecast), by pD, quote and distance.
    ix = z[target].sort_values(["race_date", "horse_number"])
    ref = z[masks["near_miss"] & j].copy()
    ids = []
    for _, a in ix.iterrows():
        cand = ref[ref.dirt.eq(a.dirt) & ref.d_rank.eq(a.d_rank)]
        cost = (
            (cand.d_p - a.d_p).abs() / 0.02
            + (cand.low / a.low).map(np.log).abs() / 0.25
            + (cand.distance - a.distance).abs() / 400
        )
        idx = cost.idxmin()
        ids.append(idx)
        ref = ref[ref.race_id.ne(z.loc[idx, "race_id"])]
    choices["matched"] = pd.Series(z.index.isin(ids), index=z.index)
    assert len(set(z.loc[ids, "race_id"])) == 38
    # Priority for a previously selected arm in case multiple rules qualify.
    A = choices["rank67"]
    B = choices["fair"]
    choices["union"] = A | (B & ~z.race_id.isin(z.loc[A, "race_id"]))
    choices["union_alt"] = B | (A & ~z.race_id.isin(z.loc[B, "race_id"]))
    choices["nonoverlap"] = A & ~z.race_id.isin(z.loc[B, "race_id"])
    choices["union_short"] = choices["union"] | choices["short"]
    for k, a in list(choices.items()):
        if k not in ("subject", "fair", "rank67", "any67", "short"):
            continue
        choices[k + ".lower"] = a & z.d_gap.ge(1)
        choices[k + ".higher"] = a & z.d_gap.le(0)
        choices[k + ".old"] = a & z.experienced
        choices[k + ".unaligned"] = a & ~z.pace_aligned
        choices[k + ".target"] = a & z.d_rank.eq(6)
    choices["target"] = z.target
    choices["other"] = z.old157 & ~z.target
    choices["actualshift"] = z.target & z.eased
    choices["dirt"] = z.target & z.dirt
    choices["turf"] = z.target & ~z.dirt
    choices["gap"] = z.target & z.d3gap.gt(0.02)
    choices["resolved"] = z.target & z.reversal
    choices["unresolved"] = z.target & z.loss & ~z.reversal
    choices["hidden"] = z.target & z.hidden
    choices["gap_hidden"] = z.target & z.hidden & z.d3gap.le(0.02)
    choices["previous_wins"] = z.target & ~z.loss
    choices["close_to"] = z.target & z.d3gap.le(0.02)
    choices["old_others"] = z.old157 & z.d_rank.le(3) & z.band
    post = pd.read_parquet(r.q.OUT / "observed.parquet")
    t = pd.concat([z, y], axis=1)
    t["year"] = z.race_date.str[:4].astype(int)
    t["true_scene"] = np.array(r.q.tr.SCENES)[post.scenario.astype(int)]
    t["placed"] = post.placed
    t["strong_finish"] = post.final_corner.gt(3) & post.placed.eq(1)
    t["actual_lead"] = post.early.le(3)
    rows = []
    for src, panel in t.groupby("source"):
        for period, u in ev.sd.et.periods(panel):
            if u.empty or period == "forward":
                continue
            days = sorted(u.race_date.unique())
            w = (
                ev.sd.ev.weights(len(days))
                if period in ("all", "later", "early")
                else None
            )
            for k, b in choices.items():
                a = u[b.loc[u.index]]
                row = ev.sd.et.sc.metrics(a, days, w)
                row.update(ev.summaries(a))
                rows.append(
                    dict(
                        source=src,
                        period=period,
                        rule=k,
                        places=int(a.placed.sum()),
                        from_back=int(a.strong_finish.sum()),
                        pace_hit=a.true_scene.eq(a.predicted).sum(),
                        front=int(a.actual_lead.sum()),
                        **row,
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "checks.csv", index=False, encoding="utf-8-sig")
    a = pd.read_csv(OUT / "tickets.csv", dtype={"レースID": str})
    for k in ("subject", "rank67", "fair", "short", "union", "matched"):
        pairs = set(
            zip(
                z.loc[choices[k], "race_id"],
                z.loc[choices[k], "horse_number"],
                strict=True,
            )
        )
        a[k] = [(x, h) in pairs for x, h in zip(a.レースID, a.馬番, strict=True)]
        assert a[k].sum() == len(pairs)
    a.loc[a[["subject", "rank67", "fair", "short", "matched"]].any(axis=1)].to_csv(
        OUT / "additions.csv", index=False, encoding="utf-8-sig"
    )
    s.eh.write(
        OUT / "audit.json",
        {
            str(k): s.eh.sha(k)
            for k in [
                Path(__file__),
                OUT / "manifest.json",
                OUT / "checks.csv",
                OUT / "additions.csv",
            ]
        },
    )


if __name__ == "__main__":
    main()
