"""Post-hoc isolation of the two-half-year rule by race class."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_gate_scores as s


@threadpool_limits.wrap(limits=1)
def run():
    sc, prev, n, c, out = s.sc, s.prev, s.n, s.c, s.OUT
    proof = c.sealed(c.read(out / "report.json"), "report_sha")
    scores = c.sealed(c.read(out / "scores.json"), "evaluation_sha")
    assert proof["report_sha"] == scores["report"] and proof["sha"] == c.file_sha(
        out / "predictions.npz"
    )
    assert scores["files"]["metrics"] == c.file_sha(out / "metrics.csv")
    z = sc.panel()
    assert z.groupby("race_id").op.nunique().eq(1).all()
    is_open = z.op.eq(1).to_numpy()[:, None]
    with np.load(out / "predictions.npz") as data:
        baseline = data["locked"]
        gate = data["gate_sign_2_free"]
        probs = dict(
            incumbent=z[s.inp.BASE].to_numpy(float),
            locked=baseline,
            previous=data["previous"],
            gate_sign_2_free=gate,
            maiden_gate=np.where(is_open, baseline, gate),
            open_gate=np.where(is_open, gate, baseline),
        )
    np.testing.assert_array_equal(
        probs["maiden_gate"][is_open[:, 0]], baseline[is_open[:, 0]]
    )
    _, prices, frozen = prev.load()
    ref = pd.read_parquet(sc.podium.OUT / "anchor.parquet")
    pd.testing.assert_frame_equal(ref[n.K], z[n.K])
    ref[sc.b.NEW] = baseline
    _, market = sc.s.rs.cohorts_for(ref, prices, frozen, True)
    marks = (
        z[n.K]
        .merge(
            market[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one"
        )
        .market_group.fillna("absent")
        .to_numpy()
    )
    d, _, _ = s.prior.evaluate(z, probs, marks)
    d = d.drop(columns=["matched"] + ["matched_" + k for k in prev.KEYS])
    table = d.set_index(["model", "period"])
    delta = ["delta_" + k for k in prev.KEYS]
    official = pd.read_csv(out / "metrics.csv").set_index(["model", "period"])
    np.testing.assert_allclose(
        table.loc["gate_sign_2_free", delta],
        official.loc["gate_sign_2_free", delta],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        table.loc["maiden_gate", delta[:3]] + table.loc["open_gate", delta[:3]],
        table.loc["gate_sign_2_free", delta[:3]],
        atol=1e-12,
        rtol=0,
    )
    files = {
        "isolation": s.save("isolation", d),
        "isolation-sensitivity": s.save(
            "isolation-sensitivity",
            prev.sensitivity(
                ["maiden_gate", "open_gate"], probs, ref, prices, frozen, table
            ),
        ),
    }
    c.write(
        out / "followup.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                evaluation=scores["evaluation_sha"],
                files=files,
            ),
            "followup_sha",
        ),
    )


if __name__ == "__main__":
    run()
