"""Post-forecast JRDB SED 10am quotes joined to reconciled HJC gross win payouts."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import market, flat_podium_market as flat

c, K, archive = market.c, market.KEYS, market.purchase.archive
START, END = "2024-01-01", "2026-11-01"
OUT = market.ROOT / "market-progress-v1"


def inputs():
    a = c.sealed(c.read(flat.OUT / "prices.json"), "prices_sha")
    b = c.sealed(c.read(market.OUT / "receipt.json"), "receipt_sha")
    manifest = c.sealed(c.read(market.LONG / "manifest.json"), "manifest_sha")
    assert a["archive"]["inventory"] == b["inventory"]
    assert manifest["manifest_sha"] == b["manifest_sha"]
    blocks = []
    for year in ("2024", "2025", "2026"):
        files = manifest["years"][year]["files"]
        pieces = []
        for name, col in (("features", "track_code"), ("labels", "win")):
            path = market.LONG / files[name]["path"]
            assert c.file_sha(path) == files[name]["sha256"]
            pieces.append(pd.read_parquet(path, columns=K + [col]))
        assert pieces[0][K].equals(pieces[1][K])
        blocks.append(pieces[0].assign(win=pieces[1].win))
    panel = pd.concat(blocks, ignore_index=True)
    assert not panel.duplicated(K).any()
    panel["field_count"] = panel.groupby("race_id").win.transform("size")
    priced = []
    for index, (path, digest) in enumerate(
        [
            (flat.OUT / "prices.parquet", a["prices"]),
            (market.OUT / "market.parquet", b["file_sha"]),
        ]
    ):
        assert c.file_sha(path) == digest
        table = pd.read_parquet(
            path, filters=[("race_date", ">=", START), ("race_date", "<=", END)]
        )
        merged = table.merge(panel, on=K, validate="one_to_one")
        assert len(merged) == len(table)
        if index == 0:
            assert merged.track_code.isin([1, 2]).all()
            priced.append(merged)
        else:
            priced.append(merged[merged.track_code.eq(3)])
    z = pd.concat(priced, ignore_index=True).sort_values(K).reset_index(drop=True)
    groups = z.groupby("race_id")
    assert z.win.notna().all() and not z.duplicated(K).any()
    assert groups.win.transform("size").eq(z.field_count).all()
    assert groups.win.sum().eq(1).all() and groups.track_code.nunique().eq(1).all()
    assert np.isfinite(z.odds10_win).all() and z.odds10_win.ge(1).all()
    return z, a, b


def run():
    z, flat_proof, other_proof = inputs()
    inventory, receipt = archive.long_dataset._inventory(
        market.purchase.ROOT, date.fromisoformat(START), date.fromisoformat(END)
    )
    assert receipt == flat_proof["archive"]["inventory"]
    outcomes = archive._payouts(inventory)
    payments = []
    for day, race, horse in z.loc[
        z.win, ["race_date", "race_id", "horse_number"]
    ].itertuples(index=False, name=None):
        win, _, _ = outcomes[day, race]
        book = archive._book(win, [horse])
        assert book is not None
        payments.append((day, race, horse, book[horse]))
    join = ["race_date", "race_id", "horse_number"]
    settled = z.merge(
        pd.DataFrame(payments, columns=join + ["actual_return"]).astype(
            z[join].dtypes.to_dict()
        ),
        on=join,
        how="left",
        validate="one_to_one",
    )
    settled["actual_return"] = settled.actual_return.fillna(0).astype("int64")
    assert settled[K].equals(z[K]) and settled.actual_return.gt(0).eq(z.win).all()
    summary = {
        str(k): dict(rows=len(v), races=v.race_id.nunique(), days=v.race_date.nunique())
        for k, v in z.groupby("track_code")
    }
    print(summary)
    OUT.mkdir(exist_ok=True)
    path = OUT / "prices.parquet"
    tab = settled[K + ["odds10_win", "actual_return"]]
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(path), tab, check_exact=True)
    else:
        tab.to_parquet(path, index=False)
    proof = c.seal(
        dict(
            start=START,
            end=END,
            by_track=summary,
            sha=c.file_sha(path),
            code=c.file_sha(Path(__file__)),
            inventory=receipt,
            flat=flat_proof["prices_sha"],
            obstacle=other_proof["receipt_sha"],
            times=[
                archive.odds_ablation.MIN_POST_MINUTES,
                archive.odds_ablation.MAX_POST_MINUTES,
            ],
            description="JRDB SED 10am complete win quote fields with single winner matched to HJC. Gross actual_return in JPY per 100 JPY, losing selections zero. Post-prediction diagnosis only.",
        ),
        "prices_sha",
    )
    meta = path.with_suffix(".json")
    if meta.exists():
        assert c.read(meta) == proof
    else:
        c.write(meta, proof, immutable=True)


if __name__ == "__main__":
    run()
