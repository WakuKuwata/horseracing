"""Read-back check using winner selection, per-runner errors and paired days."""

from pathlib import Path
import numpy as np
import pandas as pd
from .gap_five_score import ARMS, LAYERS, EVENTS, OUT, DOC, c, load, entry, PLAN


def pooled(name):
    receipt = c.sealed(c.read(OUT / (name + "-scores.json")), "score_sha")
    assert c.file_sha(PLAN) == receipt["protocol"]
    assert receipt["metrics"] == entry(name)["result"]["metrics"]
    path = DOC / ("gap-five-" + name + ".csv")
    assert c.file_sha(path) == receipt["scores"]
    saved = pd.read_csv(path)
    frames = []
    for year in ("2022", "2023"):
        d, _, p = load(name, year)
        assert receipt["predictions"][year] == c.file_sha(p)
        frames.append(d)
    data = pd.concat(frames, ignore_index=True)
    assert data.race_date.nunique() == 215
    ix, dates = pd.factorize(data.race_date, sort=True)
    weights = np.vstack(
        [
            np.ones(len(dates)),
            np.random.default_rng(20231222).multinomial(
                len(dates), np.full(len(dates), 1.0 / len(dates)), size=4000
            ),
        ]
    )
    rows = []
    references = ["control"] + ([ARMS[name]] if name not in ("two", "three") else [])
    for layer in LAYERS:
        for e in EVENTS:
            y = data[e].to_numpy(float)
            select = y == 1 if e == "win" else np.full(len(data), True)

            def loss(arm):
                v = data[arm + "_" + layer + "_" + e].to_numpy(float)[select]
                if e == "win":
                    return -np.log(v)
                return np.square(v - y[select])

            new = loss(name)
            n = np.bincount(ix[select])
            for base in references:
                old = loss(base)
                delta = new - old
                for year in (2022, 2023):
                    spans = data.race_date.to_numpy()[select]
                    for period, mask in [
                        ("year", np.ones(len(spans), bool)),
                        ("H1", spans < str(year) + "-07-01"),
                        ("H2", spans >= str(year) + "-07-01"),
                    ]:
                        mask &= (spans >= str(year)) & (spans < str(year + 1))
                        value = saved.loc[
                            (saved.year == year)
                            & (saved.event == e)
                            & (saved.period == period)
                            & (saved.layer == layer)
                            & (saved.reference == base)
                        ]
                        np.testing.assert_allclose(
                            value[["baseline", "candidate", "delta"]].to_numpy(),
                            [[old[mask].mean(), new[mask].mean(), delta[mask].mean()]],
                            rtol=0,
                            atol=1e-12,
                        )
                change = (
                    weights @ np.bincount(ix[select], weights=delta) / (weights @ n)
                )
                low, high = np.quantile(change[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        arm=name,
                        reference=base,
                        layer=layer,
                        event=e,
                        days=len(dates),
                        races=data.race_id.nunique(),
                        runners=len(data),
                        baseline=old.mean(),
                        candidate=new.mean(),
                        delta=change[0],
                        low=low,
                        high=high,
                        partial_turf_correction=name in ("one", "two", "three")
                        and layer == "final",
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scores = pd.concat([pooled(arm) for arm in ARMS], ignore_index=True)
    path = DOC / "gap-five-pooled.csv"
    scores.to_csv(path, index=False, float_format="%.14g")
    c.write(
        OUT / "pooled.json", dict(sha=c.file_sha(path), code=c.file_sha(Path(__file__)))
    )
    print(
        scores.query('reference=="control"')
        .pivot(index=["arm", "layer"], columns="event", values="delta")[EVENTS]
        .to_string(float_format="%.9f")
    )
