"""Paired day resampling and separately labeled post-selection diagnostics."""

from pathlib import Path

import pandas as pd
import score_cross as sc

c, ev, OUT = sc.c, sc.ev, sc.OUT


def compare(t, days, w, first, second):
    def counts(col):
        return (
            t[t[col]]
            .groupby("race_date")
            .paid.agg(["sum", "size"])
            .reindex(days, fill_value=0)
            .to_numpy(dtype=float)
        )

    x, y = counts(first), counts(second)

    def delta(a, b):
        return ev.ratios(a[..., 0], a[..., 1]) - ev.ratios(b[..., 0], b[..., 1])

    diff = x - y
    a, b = w @ x, w @ y
    lo, hi = ev.ci(delta(a, b))
    nlo, nhi = ev.ci((a[:, 0] - b[:, 0]) - 100 * (a[:, 1] - b[:, 1]))
    return dict(
        first=first,
        second=second,
        point_delta=delta(x.sum(axis=0, keepdims=True), y.sum(axis=0, keepdims=True))[
            0
        ],
        lower=lo,
        upper=hi,
        net_delta=diff[:, 0].sum() - 100 * diff[:, 1].sum(),
        net_lower=nlo,
        net_upper=nhi,
    )


def main():
    z, y = c.load()
    manifest = c.s.prev.read(OUT / "manifest.json")
    for name, digest in manifest["hashes"].items():
        assert (
            c.a.sha(Path(sc.__file__) if name == "score_cross.py" else OUT / name)
            == digest
        )
    design = c.s.prev.read(OUT / "selection.json")
    assert design == c.select(z, y)
    rules = sc.masks(z, design)
    t = pd.concat([z, y], axis=1)
    for k in ("chosen_focus", "filtered_union", "chosen_fresh"):
        t[k] = rules[k]
    new = c.grid(z)["fresh"]["back.narrow.m45"]
    flags = dict(
        narrow=new,
        prior_plus_narrow=z.prior233 | new,
        combined=z.D | z.prior233 | new,
        mismatch_low=t.chosen_focus & z.d_ev.le(1.5),
        mismatch_mid=t.chosen_focus & z.d_ev.gt(1.5),
        mismatch_third=t.chosen_focus & z.d_rank.eq(3),
        mismatch_split=t.chosen_focus & z.shape_votes.lt(6),
        mismatch_consensus=t.chosen_focus & z.shape_votes.ge(6),
        same_without_prior=z.focus & z.ms.eq(2) & ~z.prior166,
    )
    for market in range(1, 6):
        group = z.focus & z.ms.eq(market)
        for label, mask in dict(
            split=z.shape_votes.lt(6),
            consensus=z.shape_votes.ge(6),
            pair=z.overlap2.eq(2),
            different=z.overlap2.ne(2),
        ).items():
            flags[f"m{market}.{label}"] = group & mask
    pairs = []
    detail = []
    for source, panel in t.groupby("source"):
        for period, u in ev.subsets(panel):
            if u.empty:
                continue
            days = sorted(u.race_date.unique())
            w = ev.weights(len(days)) if period in ("all", "early", "later") else None
            if w is not None:
                for first, second in [
                    ("chosen_focus", "focus"),
                    ("filtered_union", "prior233"),
                ]:
                    pairs.append(
                        dict(
                            source=source,
                            period=period,
                            **compare(u, days, w, first, second),
                        )
                    )
            for key, flag in flags.items():
                d = sc.metrics(u[flag.loc[u.index]], days, w)
                detail.append(dict(source=source, period=period, rule=key, **d))
    dest = OUT / "checks"
    dest.mkdir(exist_ok=True)
    for name, rows in dict(paired=pairs, posthoc=detail).items():
        pd.DataFrame(rows).to_csv(
            dest / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    c.s.prev.write(
        dest / "hashes.json",
        {p.name: c.a.sha(p) for p in [Path(__file__), *dest.glob("*.csv")]},
    )


if __name__ == "__main__":
    main()
