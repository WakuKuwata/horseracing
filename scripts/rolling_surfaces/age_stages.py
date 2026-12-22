"""Trace differences before and after each shared correction on paired test fields."""

from unittest.mock import patch
from threadpoolctl import threadpool_limits
import pandas as pd
from .age_replay import OUT, cr, d, g, c, v, load_year
from .recheck_scores import tables, cohorts_for, vs


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    proof = c.sealed(c.read(OUT / "replay.json"), "report_sha")
    cards, _, base, opponent, formal = d.load()
    deployed = d.deployed()
    arms = {}
    for year in (2025, 2026):
        stats = {}
        forecast = load_year(year, stats)
        assert all(proof["roots"][k] == s for k, s in stats.items())
        z = base.loc[base.race_date.str.startswith(str(year))].reset_index(drop=True)
        pd.testing.assert_frame_equal(z[cr.K], forecast[cr.K], check_dtype=False)
        panel = v.frame(z, z[d.cols("stock")].to_numpy(float))

        def chain(values):
            mixed = g.replace_global(
                panel, cards, z[d.cols("old")].to_numpy(float), values
            )
            out = d.revised(mixed, deployed, cards, opponent, formal)
            return dict(
                raw=values,
                specialists=mixed.p,
                draw=out["v8"],
                pace=out["v9"],
                opponent=out["v12"],
                incident=out["v13"],
            )

        left = chain(forecast[d.cols("base")].to_numpy(float))
        right = chain(forecast[d.heads].to_numpy(float))
        for key in left:
            arms.setdefault(key, []).append(v.projections(z, left[key], right[key]))
    prices, cohorts, _ = tables()
    results = []
    for k, pair in arms.items():
        z = pd.concat(pair, ignore_index=True)
        if k in ("raw", "incident"):
            key = "deployed_raw" if k == "raw" else "deployed"
            path = OUT / (key + ".parquet")
            assert c.file_sha(path) == proof["files"][key]
            pd.testing.assert_frame_equal(
                z, pd.read_parquet(path), check_exact=True, check_dtype=False
            )
        _, y = cohorts_for(z, prices, cohorts["fixed"], k == "incident")
        for period, block in [("all", z), *z.groupby(z.race_date.str[:4])]:
            diffs = vs.losses(block, "base_", "new_") + [
                vs.group_loss(y.loc[y.race_id.isin(block.race_id)])
            ]
            results.append(
                dict(
                    stage=k, period=period, **dict(zip(vs.METRICS, diffs, strict=True))
                )
            )
    t = pd.DataFrame(results)
    t.to_csv(OUT / "stages.csv", index=False)
    print(t.round(8).to_string(index=False))


if __name__ == "__main__":
    run()
