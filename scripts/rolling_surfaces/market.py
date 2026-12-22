"""Separate post-forecast SED 10am price tape using the turf study's exact market filters."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from scripts.jrdb_archive200 import stable_longshot_purchase_validation as purchase

c, KEYS = purchase.c, purchase.KEYS
ROOT = c.ROOT / "artifacts/jrdb-morning-dataset"
LONG = ROOT / "long-2007-20261108-v1"
OUT = ROOT / "rolling-surfaces-v1/market"
FIRST, STOP = "2022-01-01", "2026-11-02"
TRACKS = {2: "dirt", 3: "obstacle"}


def cards():
    manifest = c.sealed(c.read(LONG / "manifest.json"), "manifest_sha")
    blocks = []
    for year in range(2022, 2027):
        files = manifest["years"][str(year)]["files"]

        def read(kind, col):
            src = LONG / files[kind]["path"]
            c.require(c.file_sha(src) == files[kind]["sha256"], "MARKET_CARD_CHANGED")
            return pd.read_parquet(src, columns=[*KEYS, col])

        fields = read("features", "track_code")
        results = read("labels", "win")
        c.require(fields[KEYS].equals(results[KEYS]), "MARKET_KEYS_MISMATCH")
        blocks.append(fields.assign(win=results.win))
    x = pd.concat(blocks, ignore_index=True)
    x = x.loc[
        x.race_date.between(FIRST, STOP, inclusive="left") & x.track_code.isin(TRACKS)
    ].copy()
    c.require(
        not x.duplicated(KEYS).any()
        and x.groupby(KEYS[:2]).track_code.nunique().eq(1).all(),
        "MARKET_ROSTER",
    )
    return x, manifest["manifest_sha"]


def main():
    fields, manifest_sha = cards()
    group = fields.groupby(KEYS[:2])
    eligible = group.win.transform("sum").eq(1) & fields.win.notna().groupby(
        [fields.race_date, fields.race_id]
    ).transform("all")
    # _calendar requires a probability column. Equal weights just validate field
    # completeness. Neither the weights nor its ticket decisions are exported.
    fields["uniform"] = 1.0 / group.win.transform("size")
    sources = []
    with TemporaryDirectory() as tmp:
        for track, name in TRACKS.items():
            path = Path(tmp).resolve() / f"{name}.parquet"
            fields.loc[
                fields.track_code.eq(track) & eligible, [*KEYS, "win", "uniform"]
            ].to_parquet(path, index=False)
            sources.append(
                {
                    "surface": name,
                    "from": FIRST,
                    "until_exclusive": STOP,
                    "winner_column": "uniform",
                    "path": str(path),
                    "file_sha": c.file_sha(path),
                }
            )
        priced, proof = purchase._calendar(sources)
    prices = (
        priced[[*KEYS, "price"]]
        .rename(columns={"price": "odds10_win"})
        .sort_values(KEYS)
        .reset_index(drop=True)
    )
    c.require(
        not prices.duplicated(KEYS).any() and prices.odds10_win.ge(1).all(),
        "MARKET_PRICES",
    )
    OUT.mkdir(parents=True, exist_ok=False)
    prices.to_parquet(OUT / "market.parquet", index=False)
    for track, name in TRACKS.items():
        all_rows = fields.loc[fields.track_code.eq(track)]
        quotes = priced.loc[priced.surface.eq(name)]
        proof["by_surface"][name].update(
            raw_fields=int(all_rows.race_id.nunique()),
            races=int(quotes.race_id.nunique()),
            rows=len(quotes),
            by_year={
                y: int(v.race_id.nunique())
                for y, v in quotes.groupby(quotes.race_date.str[:4])
            },
        )
    print(proof["by_surface"])
    c.write(
        OUT / "receipt.json",
        c.seal(
            dict(
                first=FIRST,
                stop=STOP,
                manifest_sha=manifest_sha,
                file_sha=c.file_sha(OUT / "market.parquet"),
                code_sha={
                    str(Path(m).relative_to(c.ROOT)): c.file_sha(m)
                    for m in (
                        __file__,
                        purchase.__file__,
                        purchase.archive.__file__,
                        purchase.archive.odds_ablation.__file__,
                    )
                },
                **proof,
            ),
            "receipt_sha",
        ),
        immutable=True,
    )


if __name__ == "__main__":
    main()
