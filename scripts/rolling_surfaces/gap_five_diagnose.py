"""Decompose held-fixed winner experiments without tuning their weights."""

import pandas as pd
import numpy as np
from .gap_five_score import DOC, load, K, OUT, c, ARMS, LAYERS
from .gap_five_inputs import PRIOR


def diagnostic(arm, year):
    data, _, _ = load(arm, year)
    inputs = pd.read_parquet(PRIOR / "inputs.parquet")
    d = data.merge(inputs, on=K, how="left", indicator=True, validate="1:1")
    assert d.pop("_merge").eq("both").all()
    if arm == "one":
        d["paired"] = d.cha_paired_result.fillna(-1)
        d["last"] = (
            pd.cut(
                d.cha_last_index,
                [-np.inf, 19, 24, np.inf],
                labels=["low", "mid", "high"],
            )
            .astype("str")
            .fillna("unknown")
        )
        groups = ["paired", "last"]
    else:
        d["entry"] = d.nyukyu_nth.clip(upper=4).fillna(-1)
        groups = ["entry"]
    d["all"] = "all"
    d["pwin"] = pd.cut(
        d.control_raw_win,
        [-1, 0.05, 0.1, 0.2, 1],
        labels=["up_to_5", "5_to_10", "10_to_20", "above_20"],
    )
    rows = []
    for key in ["all", "pwin", *groups]:
        for level, t in d.groupby(key, observed=True):
            for layer in LAYERS:
                for e in ["top2", "place"]:
                    y = t[e].to_numpy(float)
                    base = t["control_" + layer + "_" + e].to_numpy(float)
                    plain = t[ARMS[arm] + "_" + layer + "_" + e].to_numpy(float)
                    candidate = t[arm + "_" + layer + "_" + e].to_numpy(float)
                    change = candidate - base
                    linear = 2 * np.mean(change * (base - y))
                    quadratic = np.mean(change**2)

                    def loss(a):
                        return np.mean((a - y) ** 2)

                    delta = loss(candidate) - loss(base)
                    np.testing.assert_allclose(
                        delta, linear + quadratic, atol=1e-14, rtol=0
                    )
                    rows.append(
                        dict(
                            arm=arm,
                            year=year,
                            layer=layer,
                            feature=key,
                            level=level,
                            event=e,
                            n=len(t),
                            baseline=loss(base),
                            architecture=loss(plain) - loss(base),
                            features=loss(candidate) - loss(plain),
                            delta=delta,
                            linear=linear,
                            quadratic=quadratic,
                            contribution=delta * len(t) / len(d),
                        )
                    )
    result = pd.DataFrame(rows)
    for (layer, e), t in result.groupby(["layer", "event"]):
        np.testing.assert_allclose(
            t.groupby("feature").contribution.sum(),
            t[t.feature == "all"].delta.iloc[0],
            atol=1e-14,
        )
    return result


if __name__ == "__main__":
    tab = pd.concat(
        [diagnostic(arm, year) for arm in ("one", "five") for year in ("2023", "2022")],
        ignore_index=True,
    )
    path = DOC / "gap-five-fixed.csv"
    tab.to_csv(path, index=False, float_format="%.13g")
    print(
        tab.query("feature=='all'")[
            [
                "arm",
                "year",
                "layer",
                "event",
                "architecture",
                "features",
                "delta",
                "linear",
                "quadratic",
            ]
        ].to_string(index=False, float_format="%.9f")
    )
    c.write(
        OUT / "diagnostics.json", dict(code=c.file_sha(__file__), csv=c.file_sha(path))
    )
