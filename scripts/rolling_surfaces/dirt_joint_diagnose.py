"""Separate the effect of moving the 5% mix and changing the fitted coefficients."""

from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from . import dirt_joint_score as scoring
from .dirt_joint import OUT, K, LIVE, REF, EVENTS, c, cols

MATCH = {
    "fixed_root": ["refit_root", "refit_full"],
    "fixed30": ["refit30"],
    "fixed32": ["refit32"],
    "zero": ["refit_full"],
    "refit_root": ["refit_full"],
    LIVE: ["end5", "zero", "fixed_root", "fixed30", "fixed32"],
    REF: ["end5", "zero", "fixed_root", "fixed30", "fixed32"],
}
DETAIL = scoring.DOC.with_name("dirt-joint-controls.csv")
GROUPS = scoring.DOC.with_name("dirt-joint-market.csv")


def diagnostics():
    proof = c.sealed(c.read(OUT / "predictions.json"), "pred_sha")
    assert proof["sha"] == c.file_sha(OUT / "predictions.parquet")
    z = pd.read_parquet(OUT / "predictions.parquet")
    controls = []
    for name in ("control", "ablation/predictions"):
        path = OUT / (name + ".parquet")
        card = c.sealed(c.read(path.with_suffix(".json")), "control_sha")
        assert card["sha"] == c.file_sha(path) and card["odds_invariant"]
        data = pd.read_parquet(path)
        np.testing.assert_array_equal(z[K], data[K])
        z = z.merge(data, on=K, validate="one_to_one")
        small = z.field_size.lt(8)
        starts = np.flatnonzero(~z.race_id.duplicated())
        for tag in card["arms"]:
            p = z[cols(tag)].to_numpy(float)
            assert p.min() > 0 and p.max() < 1 and np.diff(p, axis=1).min() >= 0
            np.testing.assert_array_equal(p[small], z.loc[small, cols(LIVE)])
            np.testing.assert_allclose(
                np.add.reduceat(p, starts, axis=0),
                np.add.reduceat(z[EVENTS].to_numpy(float), starts, axis=0),
                atol=1e-10,
                rtol=0,
            )
        controls.append(card["control_sha"])
    # Change only the old 95% term. The remaining 5% is the original
    # separately trained ordered forecast, already in the frozen reference.
    end = z[cols(REF)].to_numpy(float) + 0.95 * (
        z[cols("zero")].to_numpy(float) - z[cols(LIVE)].to_numpy(float)
    )
    assert end.min() > 0 and end.max() < 1 and np.diff(end, axis=1).min() >= 0
    np.testing.assert_array_equal(end[small], z.loc[small, cols(LIVE)])
    np.testing.assert_allclose(
        np.add.reduceat(end, starts, axis=0),
        np.add.reduceat(z[EVENTS].to_numpy(float), starts, axis=0),
        atol=1e-10,
        rtol=0,
    )
    z[cols("end5")] = end
    prices, _, sha = scoring.score.prior.tables()
    z[cols("cap")] = z[cols(LIVE)].to_numpy(float)
    z = scoring.old.market(z, LIVE, prices)
    entries = []
    for ref, candidates in MATCH.items():
        with patch.object(scoring, "REFS", [ref]):
            entries.append(scoring.compare(z, [ref, *candidates]))
    result = pd.concat(entries, ignore_index=True)
    result.to_csv(DETAIL, index=False)
    labels = []
    for name, frame in [("all", z), *z.groupby(z.race_date.str[:4])]:
        for arm in [
            LIVE,
            REF,
            "refit_full",
            "refit_root",
            "refit30",
            "lift_signed_100",
            "zero",
            "end5",
        ]:
            for sign in (1, -1):
                q = frame[frame.group.eq(sign)]
                for event in EVENTS:
                    a = q[event].mean()
                    b = q[arm + "_" + event].mean()
                    labels.append(
                        dict(
                            period=name,
                            arm=arm,
                            group=sign,
                            event=event,
                            rows=len(q),
                            observed=a,
                            predicted=b,
                            abs_pp=abs(a - b) * 100,
                        )
                    )
    groups = pd.DataFrame(labels)
    groups.to_csv(GROUPS, index=False)
    main = pd.read_csv(scoring.DOC)
    for key, rows in groups[groups.arm.eq("refit_full")].groupby("period"):
        matched = main[main.arm.eq("refit_full") & main.period.eq(key)]
        np.testing.assert_allclose(
            rows.abs_pp.mean(), matched.market_pp_new.to_numpy(), atol=1e-11, rtol=0
        )
    c.write(
        OUT / "diagnosis.json",
        c.seal(
            dict(
                primary=proof["pred_sha"],
                controls=controls,
                code=c.file_sha(Path(__file__)),
                scores=c.file_sha(DETAIL),
                market=c.file_sha(GROUPS),
                prices=sha,
            ),
            "diag_sha",
        ),
    )
    print(
        result.loc[
            result.period.eq("all"),
            ["reference", "arm"] + [m + "_delta" for m in scoring.score.METRICS[:4]],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    diagnostics()
