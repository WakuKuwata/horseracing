"""Build a JRDB diagnostic table without current odds, forecasts or outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import hurdle_pool_inputs as pool

ROOT = Path("artifacts/jrdb-morning-dataset")
OUT = ROOT / "gap-research-v1"
K = pool.n.K
PREFIX = "hurdle_"


def project(q, history):
    """Use planned rider from KYI, actual rider of earlier starts from SED."""
    take, valid, _ = pool.t.i.memory(q, history, 6)
    mean = pool.t.i.mean
    np.testing.assert_array_equal(valid.sum(1), np.minimum(q.jump_starts, 6))
    course = q.venue_code.to_numpy(int)[:, None]
    rider = q.jockey_id.str.split(":").str[-1].to_numpy(int)[:, None]
    dist = q.distance.to_numpy(float)[:, None]
    same = (take("rider") == rider) & valid
    home = (take("course") == course) & valid
    near = (np.abs(take("distance") - dist) <= 100) & valid
    any_hist = valid[:, 0]
    x = pd.DataFrame(index=q.index)
    for name, mask in (("rider", same), ("venue", home), ("near", near)):
        x[name + "_last"] = np.where(any_hist, mask[:, 0], np.nan)
        x[name + "_n"] = mask.sum(1)
        x[name + "_form"] = mean(np.where(mask, take("rank_value"), np.nan))
    x["distance_delta"] = dist[:, 0] - take("distance")[:, 0]
    x["last_par"] = take("par")[:, 0]
    x["par_mean"] = mean(take("par"))
    x["early"] = take("early")[:, 0]
    x["advance"] = take("passing_gain")[:, 0]
    x["late_avg"] = mean(take("closing"))
    x["past_top3_rate"] = mean(take("top3"))
    x["last_done"] = take("done")[:, 0]
    for name, field in (("clock", "clock_edge"), ("form", "rank_value")):
        vals = take(field)
        x[name + "_scatter"] = pd.DataFrame(vals).std(axis=1).to_numpy()
        x[name + "_peak"] = pd.DataFrame(vals).max(axis=1).to_numpy()
        x[name + "_peak_gap"] = x[name + "_peak"] - vals[:, 0]
    x["clock_edge_vs_rivals"] = q.mean_clock - q.groupby(
        "race_id"
    ).mean_clock.transform("mean")
    x["debut_share"] = pool.opp.opponents(q, "debut")
    x["senior_share"] = pool.opp.opponents(
        q.assign(senior=q.jump_starts.ge(4).astype(float)), "senior"
    )
    x["idm_rank"] = q.groupby("race_id").idm.rank(method="min", ascending=False)
    x["idm_tie_size"] = q.groupby(["race_id", "idm"]).horse_id.transform("size")
    # Count a rider's *other* horses only; avoid duplicating the pair's form.
    h = history[
        ["horse_id", "when", "rider", "course", "done", "rank_value", "top3", "op"]
    ]
    keys = q[["horse_id", "op"]].assign(
        rider=rider[:, 0],
        course=course[:, 0],
        now=q.race_date.to_numpy("datetime64[D]").astype(int),
        ix=q.index,
    )
    pairs = keys.merge(h, on="rider", suffixes=("_card", ""))
    pairs = pairs.loc[
        (pairs.horse_id_card != pairs.horse_id)
        & (pairs.now - pairs.when).between(7, 730)
    ]
    for name, sub in (
        ("rider_hist", pairs),
        ("rider_home", pairs[pairs.course == pairs.course_card]),
        ("rider_class", pairs[pairs.op == pairs.op_card]),
    ):
        g = sub.groupby("ix")
        x[name + "_n"] = g.size().reindex(q.index, fill_value=0)
        for stat in ("done", "rank_value", "top3"):
            x[name + "_" + stat] = g[stat].mean()
    return x


def build():
    meta = pool.c.sealed(pool.c.read(pool.OUT / "inputs.json"), "input_sha")
    assert meta["sha"] == pool.c.file_sha(pool.OUT / "panel.parquet")
    keep = ["jump_starts", "idm", *pool.SETS["full"]]
    panel = pd.read_parquet(
        pool.OUT / "panel.parquet",
        columns=K + keep,
        filters=[("race_date", ">=", "2024")],
    )
    cards, _ = pool.opp.prev.inp.data({})
    hist = pool.opp.strength(pool.opp.sources({}))
    q = panel.merge(cards, on=K, validate="one_to_one", how="left")
    assert q[["venue_code", "distance", "jockey_id"]].notna().all().all()
    x = project(q, hist)
    for year, group in q.groupby(q.race_date.str[:4]):
        sample = group[group.race_date.eq(group.race_date.min())]
        cutoff = str(pd.Timestamp(sample.race_date.min()).date() - pd.Timedelta(days=7))
        audit = project(sample, hist[hist.race_date.le(cutoff)])
        pd.testing.assert_frame_equal(x.loc[sample.index], audit, check_exact=True)
    features = panel[keep].join(x).astype(float).add_prefix(PREFIX)
    assert not np.isinf(features.to_numpy()).any()
    assert not features.isna().all().any()
    out = panel[K].join(features)
    assert (
        len(out) == 3777
        and out.race_id.nunique() == 331
        and not out.duplicated(K).any()
    )
    return out


if __name__ == "__main__":
    table = build()
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT / "hurdle.parquet", index=False)
    print(table.shape)
