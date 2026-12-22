"""Independent per-runner paired loss and model-receipt checks for roles study."""

from pathlib import Path
import numpy as np
import pandas as pd
from .roles_score import DOC, OUT, PLAN, EVENTS, c, cols, load
from . import roles_dirt_fit as dirt, roles_turf_fit as turf
from .roles_dirt import DATES


def check_scores(surface):
    rec = c.sealed(c.read(OUT / f"{surface}-scores.json"), "score_sha")
    path = DOC / f"roles-{surface}.csv"
    assert rec["scores"] == c.file_sha(path) and rec["protocol"] == c.file_sha(PLAN)
    assert rec["code"] == c.file_sha(Path(__file__).with_name("roles_score.py"))
    z, receipts = load(surface)
    if surface == "turf":
        extra = [
            pd.read_parquet(OUT.parent / f"refit5-v1/turf/{y}.parquet")
            for y in (2023, 2024, 2025)
        ]
        combined = pd.concat([*extra, z], ignore_index=True)
    assert all(receipts[k] == rec["inputs"][k] for k in receipts)
    table = pd.read_csv(path, dtype={"period": str})
    for period, batch in table.groupby("period"):
        if period == "2023-to-2026-11-01":
            q = combined
        elif period == "pooled":
            q = z
        else:
            dates = z.race_date
            mask = dates.str.startswith(period[:4])
            if "H" in period:
                mask &= dates.str[5:7].le("06").eq(period.endswith("H1"))
            q = z[mask]
        days, index = np.unique(q.race_date, return_inverse=True)
        n = len(days)
        draws = np.random.default_rng(20231222).multinomial(n, [1 / n] * n, size=4000)
        y = q[EVENTS].to_numpy(float)
        denom = np.column_stack(
            [
                np.bincount(index, weights=v)
                for v in (y[:, 0], np.ones(len(y)), np.ones(len(y)))
            ]
        )
        assert denom[:, 0].sum() == q.race_id.nunique()
        for (a, b, layer), g in batch.groupby(["arm", "reference", "layer"]):
            p = q[cols(a + "_" + layer)].to_numpy(float)
            base = q[cols(b + "_" + layer)].to_numpy(float)
            diff = (p - base) * (p + base - 2 * y)
            diff[:, 0] = y[:, 0] * np.log(base[:, 0] / p[:, 0])
            agg = np.column_stack([np.bincount(index, weights=v) for v in diff.T])
            boot = (draws @ agg) / (draws @ denom)
            calc = np.vstack(
                [diff.sum(0) / denom.sum(0), np.quantile(boot, [0.025, 0.975], axis=0)]
            )
            np.testing.assert_allclose(
                g.set_index("event").loc[EVENTS, ["delta", "low", "high"]],
                calc.T,
                rtol=0,
                atol=1e-13,
            )
    print(surface, len(table), "verified")


def check_models():
    for stamp in DATES:
        path = dirt.OUT / (stamp + ".parquet")
        rec = c.sealed(c.read(path.with_suffix(".json")), "stage_sha")
        assert c.file_sha(path) == rec["sha"] and rec["code"] == c.file_sha(
            dirt.__file__
        )
        assert (
            rec["odds_invariant"]
            and rec["calibration"] <= rec["rules"]["results_through"] < stamp
        )
    for stamp in turf.DATES:
        for stream in ("win", "all_rival_and_pace", "both_rival_sources"):
            path = turf.ROOT / stamp / (stream + ".parquet")
            rec = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
            assert c.file_sha(path) == rec["sha"] and rec["code"] == c.file_sha(
                turf.__file__
            )
            assert (
                rec["odds_invariant"]
                and rec["last_cal"] <= rec["window"]["results_through"] < stamp
            )
            old = (
                OUT.parent
                / "refit5-v1/turf/logits/2023-01-01"
                / (stream + ".meta.json")
            )
            for key in ("numeric", "categorical"):
                assert c.read(old)[key] == c.read(path.with_suffix(".meta.json"))[key]
    print("training and frozen turf input contracts verified")


if __name__ == "__main__":
    check_models()
    for name in ("turf", "dirt"):
        check_scores(name)
