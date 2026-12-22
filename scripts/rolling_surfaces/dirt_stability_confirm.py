"""Frozen 90/10 follow-up on 2023 and sensitivity to historical coverage."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_direct_predict as direct, dirt_stability as st
from . import dirt_second_score as score, dirt_top2_score as prev

OUT, K, EVENTS, c, cols = st.OUT, st.K, st.EVENTS, st.c, st.cols
DOC = score.DOC.with_name("dirt-stability-confirm.csv")
ARM = "direct_fixed_10"


def prediction():
    selected = c.sealed(c.read(OUT / "scores.json"), "score_sha")
    assert selected["eligible"] == [ARM]
    proof = c.sealed(c.read(direct.OUT / "confirm-stage.json"), "stage_sha")
    assert (
        proof["sha"] == c.file_sha(direct.OUT / "confirm-stage.parquet")
        and proof["odds_invariant"]
    )
    early = pd.read_parquet(direct.OUT / "confirm-stage.parquet")
    late = pd.read_parquet(direct.OUT / "stage.parquet")
    assert (
        c.file_sha(direct.OUT / "stage.parquet")
        == c.sealed(c.read(direct.OUT / "stage.json"), "stage_sha")["sha"]
    )
    mature = pd.read_parquet(OUT / "mature.parquet")
    assert c.sealed(c.read(OUT / "mature.json"), "fit_sha")["sha"] == c.file_sha(
        OUT / "mature.parquet"
    )
    mature = mature[K + EVENTS + st.V + cols("control")].copy()
    z = mature.merge(
        pd.concat([early, late], ignore_index=True), on=K, validate="one_to_one"
    )
    assert z[K].equals(mature[K]) and len(z) == 62636 + 22372
    y = z.finish_order.fillna(4)
    np.testing.assert_array_equal(
        z[EVENTS],
        np.column_stack(
            [y.eq(1), y.le(2), np.where(z.field_size.lt(8), y.le(2), y.le(3))]
        ),
    )
    p = z[st.V].to_numpy(float)
    raw = direct.marginal(z, p)
    tags = ["control", "short", "medium"]
    small = z.race_date.lt("2024")
    for tag, name in [("short", "confirm"), ("medium", "warmup")]:
        path = st.f.OUT / (name + ".parquet")
        if tag == "short":
            assert (
                c.file_sha(path)
                == c.sealed(c.read(st.f.OUT / "confirm-fits.json"), "fit_sha")["sha"]
            )
        else:
            assert (
                c.file_sha(path)
                == c.sealed(c.read(st.f.OUT / "warmup.json"), "warmup_sha")[
                    "predictions"
                ]
            )
        q = pd.read_parquet(path)
        np.testing.assert_array_equal(
            z.loc[small, K + EVENTS + st.V], q[K + EVENTS + st.V]
        )
        z.loc[small, cols(tag)] = q[cols(st.LOCK)].to_numpy(float)
    for tag in tags:
        mask = small if tag != "control" else np.ones(len(z), dtype=bool)
        b = z.loc[mask, cols(tag)].to_numpy(float)
        p90 = b + (raw[mask] - b) * 0.1
        direct.check(z[mask], {tag: p90})
        z.loc[mask, cols(tag + "10")] = p90
    seen = pd.read_parquet(OUT / "direct.parquet")
    np.testing.assert_allclose(z.loc[~small, st.V], seen[st.V], rtol=0, atol=0)
    prior = seen[cols(st.LOCK)].to_numpy(float)
    np.testing.assert_allclose(
        prior + (raw[~small] - prior) * 0.1, seen[cols(ARM)], rtol=0, atol=1e-13
    )
    path = OUT / "confirm.parquet"
    z.to_parquet(path, index=False)
    c.write(
        OUT / "confirm.json",
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                eligible=selected["score_sha"],
                stage=proof["stage_sha"],
                sha=c.file_sha(path),
            ),
            "confirm_sha",
        ),
    )
    return pd.read_parquet(path)


def run():
    z = prediction()
    z[cols("cap")] = z[cols("control10")].to_numpy(float)
    prices, _, sha = score.prior.tables()
    z = prev.market(z, "v32", prices)
    dates = z.race_date.drop_duplicates()
    results = []
    for key, sel in [
        *score.common.periods(dates),
        ("late", dates.ge("2025-07-01")),
        ("2023-26", dates.ge("2023")),
    ]:
        q = z[z.race_date.isin(dates[sel])]
        n = int(sel.sum())
        counts = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(45821).multinomial(
                    n, np.full(n, 1 / n), size=4000
                ),
            ]
        )
        for level in (
            ["control", "short", "medium"]
            if key.startswith("2023") and key != "2023-26"
            else ["control"]
        ):
            names = ["v32", level, level + "10"]
            metrics = {
                name: score.metrics(
                    counts @ score.daily(q, q[cols(name)].to_numpy(float))
                )
                for name in names
            }
            for ref in names[:2]:
                row = dict(
                    period=key,
                    training=level,
                    reference=ref,
                    races=q.race_id.nunique(),
                    rows=len(q),
                    market_races=q[q.group.ne(2)].race_id.nunique(),
                )
                delta = metrics[names[-1]] - metrics[ref]
                assert np.isfinite(delta).all()
                for k, v in zip(score.METRICS, delta.T, strict=True):
                    row[k + "_delta"] = v[0]
                    row[k + "_lo"], row[k + "_hi"] = np.quantile(v[1:], [0.025, 0.975])
                results.append(row)
    df = pd.DataFrame(results)
    df.to_csv(DOC, index=False)
    c.write(
        OUT / "confirm-scores.json",
        c.seal(
            dict(
                source=c.file_sha(OUT / "confirm.json"), prices=sha, csv=c.file_sha(DOC)
            ),
            "score_sha",
        ),
    )
    print(
        df[df.period.isin(["2023", "all", "2023-26", "late", "2024"])][
            ["period", "training", "reference"]
            + [k for k in df if k.endswith("_delta")]
        ].to_string(index=False, float_format=lambda x: f"{x:+.8f}")
    )


if __name__ == "__main__":
    run()
