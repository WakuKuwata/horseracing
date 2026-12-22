"""Attribute error changes by class, keeping the other class at the locked forecast."""

import numpy as np
import pandas as pd
from . import hurdle_shrink_scores as scoring

prev, sc, n, c, OUT = scoring.prev, scoring.sc, scoring.n, scoring.c, scoring.OUT


def run():
    ev = c.sealed(c.read(OUT / "scores.json"), "evaluation_sha")
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert ev["report"] == proof["report_sha"] and proof["sha"] == c.file_sha(
        OUT / "predictions.npz"
    )
    assert ev["files"]["metrics"] == c.file_sha(OUT / "metrics.csv")
    _, prices, frozen = prev.load()
    z = sc.panel()
    ref = pd.read_parquet(sc.podium.OUT / "anchor.parquet")
    with np.load(OUT / "predictions.npz") as data:
        names = [
            "locked",
            "refit_scale_two",
            "refit_share_fixed",
            "refit_share_joint",
            "refit_limit_two_12",
            "refit_limit_two_48",
            "refit_limit_two_192",
            "veteran_only_50",
        ]
        pred = np.stack([data[k] for k in names])
    ref[sc.b.NEW] = pred[0]
    _, q = sc.s.rs.cohorts_for(ref, prices, frozen, True)
    marks = (
        z[n.K]
        .merge(q[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one")
        .market_group.fillna("absent")
        .to_numpy()
    )
    metrics = pd.read_csv(OUT / "metrics.csv").set_index(["model", "period"])
    assert z.groupby("race_id").op.nunique().eq(1).all()
    rows = []
    for period, a in [*sc.periods(z), *prev.without_first_half(z)]:
        y = a[n.EVENTS].to_numpy(float)
        ix = a.index.to_numpy()
        p, m = pred[:, ix], marks[ix]
        both = prev.score(p, y, m)
        contributions = np.zeros_like(both[:, :3])
        for j, label in enumerate(["maiden", "open"]):
            sel = a.op.eq(j).to_numpy()
            within = prev.score(p[:, sel], y[sel], m[sel])
            isolation = prev.score(np.where(sel[None, :, None], p, p[0]), y, m)
            contributions += isolation[:, :3] - both[0, :3]
            for i, name in enumerate(names[1:], 1):
                row = dict(
                    model=name,
                    period=period,
                    group=label,
                    races=a.race_id[sel].nunique(),
                    rows=sel.sum(),
                    two=a.jump_starts[sel].eq(2).sum(),
                    market_races=a.race_id[sel & (m != "absent")].nunique(),
                )
                for k, key in enumerate(prev.KEYS):
                    row["class_" + key] = within[i, k] - within[0, k]
                    row["only_" + key] = isolation[i, k] - both[0, k]
                rows.append(row)
        np.testing.assert_allclose(
            contributions, both[:, :3] - both[0, :3], atol=1e-12, rtol=0
        )
        expected = metrics.xs(period, level="period").loc[
            names, ["delta_" + k for k in prev.KEYS]
        ]
        np.testing.assert_allclose(
            both - both[0], expected.to_numpy(), atol=1e-12, rtol=0
        )
    sha = scoring.save("by-class", rows)
    c.write(
        OUT / "diagnosis.json",
        c.seal(
            dict(code=c.file_sha(__file__), sha=sha, evaluation=ev["evaluation_sha"]),
            "diagnosis_sha",
        ),
    )


if __name__ == "__main__":
    run()
