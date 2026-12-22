"""Collect complete 10am rosters only after archival forecasts are frozen."""

from . import flat_podium as fit, market, recheck_scores

OUT, K, c = fit.OUT, fit.K, fit.c


def main():
    sources = []
    for name in ("turf", "dirt"):
        proof = c.sealed(c.read(OUT / (name + ".json")), "fit_sha")
        path = OUT / (name + ".parquet")
        assert proof["predictions"] == c.file_sha(path)
        sources.append(
            {
                "surface": name,
                "from": "2024-01-01",
                "until_exclusive": "2026-11-02",
                "winner_column": "base_win",
                "path": str(path),
                "file_sha": proof["predictions"],
            }
        )
    priced, receipt = market.purchase._calendar(sources)
    prices = priced[K + ["price"]].rename(columns={"price": "odds10_win"})
    # Cross-check the independently archived dirt price tape.
    prior, _, sha = recheck_scores.tables()
    dirt = prices[priced.surface.eq("dirt")]
    rows = dirt.merge(prior, on=K, validate="one_to_one")
    assert len(rows) == len(dirt) and rows.odds10_win_x.eq(rows.odds10_win_y).all()
    path = OUT / "prices.parquet"
    prices.to_parquet(path, index=False)
    print(receipt["by_surface"])
    c.write(
        OUT / "prices.json",
        c.seal(
            dict(
                sources=sources,
                archive=receipt,
                prices=c.file_sha(path),
                prior=sha,
                script=c.file_sha(__file__),
            ),
            "prices_sha",
        ),
    )


if __name__ == "__main__":
    main()
