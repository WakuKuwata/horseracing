"""Recompute every tabulated point comparison and check all training boundaries."""

from .score import OUT, c, pd, np, observations
from .check import group_loss, losses


def verify(surface):
    folder = OUT / surface
    files = c.read(folder / ("replay.json" if surface == "dirt" else "report.json"))
    assert len(files["folds"]) == 10
    for stamp, fold in files["folds"].items():
        fit = fold if surface == "dirt" else fold["fit"]
        dt = pd.Timestamp(stamp)
        assert (
            (dt - pd.DateOffset(years=3)).date().isoformat()
            <= fit["first"]
            <= fit["last"]
            <= (dt - pd.Timedelta(days=8)).date().isoformat()
        )
    print(surface, len(files["folds"]), "chronology passed")
    scores = c.sealed(c.read(folder / "scores.json"), "scores_sha")
    assert c.file_sha(folder / "comparison.csv") == scores["result"]
    assert c.file_sha(OUT / "market/market.parquet") == scores["prices"]
    for scope, ref in [("main", "base"), ("early", "base")] + (
        [("fixed", "live")] if surface == "dirt" else []
    ):
        path = folder / (
            "supplement.parquet" if scope == "early" else "predictions.parquet"
        )
        assert (
            c.file_sha(path) == scores["early" if scope == "early" else "predictions"]
        )
        frame = pd.read_parquet(path)
        if scope == "fixed":
            frame = frame.loc[frame.race_date.ge("2025-01-01")]
        table = pd.read_csv(folder / "comparison.csv")
        table = table.loc[table.scope.eq(scope)]
        _, prices = observations(
            frame, pd.read_parquet(OUT / "market/market.parquet"), ref
        )
        for period, z in table.groupby("period"):
            select = frame.loc[
                frame.race_date.between(z.from_day.iloc[0], z.to_day.iloc[0])
            ]
            subset = prices.loc[prices.race_id.isin(select.race_id)]
            assert (
                select.race_id.nunique() == z.races.iloc[0]
                and subset.race_id.nunique() == z.market_races.iloc[0]
            )
            signed = losses(select, ref + "_", "new_") + [group_loss(subset)]
            np.testing.assert_allclose(signed, z.delta, atol=1e-12, rtol=0)
        print(scope, "all period metrics passed")


if __name__ == "__main__":
    for name in ["dirt", "hurdle"]:
        verify(name)
