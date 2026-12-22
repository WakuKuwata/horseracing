"""Cross the frozen forecast shapes with same-clock normalized win prices."""

from pathlib import Path

import analyze_shape as a
import numpy as np

s = a.s
OUT = s.OUT.with_name("odds-cross-20261211-v2")
NAMES = dict(enumerate(s.NAMES, 1))
PLAN = [
    "No refits. D unchanged. Descriptive 25 cells incl. empty, same thresholds.",
    "Focus: model 2, D1-3, gap>=3, 120<display<=200. Primary market 1 vs others.",
    "Compare agreement vs differences; check identities of top pair. Compare prior166, prior233.",
    "Select one market filter on focus, and one rule outside prior233, early JRDB only.",
    "Require >=15 bets and >=2 wins. Maximize net after erasing largest payout, "
    "then net and volume. Skip if stressed net <=0. Compare with no market filter.",
    "Later 2024+, full, yearly, separate JRA. Daily bootstrap. No production changes.",
]


def load():
    z, y = s.features()
    assert np.allclose(z.d_ev, z.d_p * z.low)
    assert z.low.gt(0).all()
    implied = 1 / z.low
    q = implied / implied.groupby(z.race_id).transform("sum")
    np.testing.assert_allclose(q, z.market, rtol=0, atol=1e-12)
    rank = q.groupby(z.race_id).rank(method="first", ascending=False)
    mat = z.assign(place=rank).pivot(index="race_id", columns="place", values="market")
    assert mat.count(axis=1).sum() == len(z)
    for k, params in {
        "ms": (1, 0.60),
        "ms_lo": (0.9, 0.60),
        "ms_hi": (1.1, 0.60),
    }.items():
        z[k] = z.race_id.map(s.classify(mat, *params)[0])
    for i in range(1, 6):
        z[f"q{i}"] = z.race_id.map(mat[i])
    # Ties at second in the market allow all equally priced runners.
    z["overlap2"] = (z.avg_rank.le(2) & q.ge(z.q2)).groupby(z.race_id).transform("sum")
    z["prior166"] = dict(s.gates(z))["fixed.prior_wide"]
    z["focus"] = z["add"] & z["shape"].eq(2) & z.d_rank.le(3)
    z["prior233"] = z.prior166 | z.focus
    z["fresh"] = z["add"] & ~z.prior233
    z["model"] = z["shape"].map(NAMES)
    z["market_shape"] = z.ms.map(NAMES)
    jr = z.source.eq("JRDB")
    assert [
        (jr & z[k]).sum() for k in ["D", "add", "focus", "prior166", "prior233"]
    ] == [151, 1207, 76, 166, 233]
    assert not (z.D & z["add"]).any()
    return z, y


def filters(z, market="ms"):
    m = z[market]
    return {
        "any": m.gt(0),
        **{f"m{i}": m.eq(i) for i in NAMES},
        "not1": m.ne(1),
        "not2": m.ne(2),
        "m12": m.le(2),
        "m345": m.ge(3),
        "m45": m.ge(4),
        "same": z["shape"].eq(m),
        "different": z["shape"].ne(m),
    }


def grid(z, market="ms"):
    f = filters(z, market)
    groups = {
        "focus": {
            k: z.focus & v for k, v in f.items() if k not in ("same", "different")
        },
        "fresh": {},
        "control": {},
    }
    top = z.d_rank.le(3)
    bands = dict(
        top=top, back=~top, back_high=~top & z.d_ev.gt(2), mid=top & z.d_ev.gt(1.5)
    )
    gates = dict(
        all=z["add"],
        stable=z.cv.le(0.08),
        narrow=z.rank_span.le(1),
        consensus=z.shape_votes.ge(6),
        split=z.shape_votes.lt(6),
    )
    for band, b in bands.items():
        for gate, g in gates.items():
            base = z.fresh & b & g
            groups["control"][f"{band}.{gate}"] = base
            for name, flag in f.items():
                if name != "any":
                    groups["fresh"][f"{band}.{gate}.{name}"] = base & flag
    return groups


def select(z, y):
    early = z.source.eq("JRDB") & z.race_date.lt(s.SPLIT)
    records, choices = {}, {}
    for family, candidates in grid(z).items():
        records[family] = stats = {}
        for name, flag in candidates.items():
            t = y[early & flag]
            net = int(t.paid.sum() - 100 * len(t))
            stats[name] = dict(
                n=len(t),
                hits=int(t.win.sum()),
                net=net,
                stress=net - (int(t.paid.max()) if len(t) else 0),
            )
        allowed = [k for k, v in stats.items() if v["n"] >= 15 and v["hits"] >= 2]
        best = max(
            allowed,
            key=lambda k: tuple(stats[k][j] for j in ("stress", "net", "n")),
            default=None,
        )
        choices[family] = dict(
            best=best, pick=best if best and stats[best]["stress"] > 0 else None
        )
    return dict(
        plan=PLAN,
        split=s.SPLIT,
        choices=choices,
        early=records,
        hashes={
            str(p): a.sha(p)
            for p in [
                Path(__file__),
                s.prev.SRC,
                *[Path(m.__file__) for m in (a, s, s.top, s.prev, a.evaluate45, a.ev)],
            ]
        },
    )


if __name__ == "__main__":
    design = select(*load())
    original = OUT.with_name("odds-cross-20261211-v1") / "selection.json"
    if original.exists():
        before = s.prev.read(original)
        for field in ("plan", "split", "choices", "early"):
            assert design[field] == before[field]
    OUT.mkdir(exist_ok=False)
    s.prev.write(OUT / "selection.json", design)
    for key, choice in design["choices"].items():
        print(key, choice, design["early"][key].get(choice["best"]))
