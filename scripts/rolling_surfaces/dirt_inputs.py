"""Bind JRDB cards and chronological dirt specialist mixtures before scoring."""

from .dirt_root import a as a, f, keys, labels, heads, c, flat, out, pd
from scripts.jrdb_archive200 import stable_goal_annual_dirt_latest_stock as stock
from threadpoolctl import threadpool_limits

g = stock.graph


def read(root):
    return flat.production._doc(root / "report.json", "report_sha", pins)


def table(root, name):
    return flat.production._table(root / name, read(root)["files"][name], pins)


pins = {}


def snapshot():
    panels, _, _ = g.sources.anchors(
        pins, ("2022", "2023", "2024", "2025", "2026"), "2026-11-01"
    )
    originals = g.sources.globals_(panels, pins, ["2022", "2023", "2024"])
    rows, _, _, _ = stock.reservoir.archived_stock(pins)
    late, _ = stock.reservoir.archived_global(rows, pins)
    originals.update({k: v["data"] for k, v in late.items()})
    y21 = table(f.graph.OUT, "2021-corrected.parquet")
    fields = y21[[*keys, *labels]].copy()
    for family, stage in [("old", "raw"), ("stock", "v7")]:
        fields[[family + "_" + h for h in heads]] = y21[
            [f"{stage}_current_margin50_{h}" for h in heads]
        ]
    frames = [fields]
    for year, global_ in originals.items():
        p = panels[year]
        block = p.rows[[*keys, *labels]].copy()
        block[["old_" + h for h in heads]] = g.sources.align(p, global_, heads)
        block[["stock_" + h for h in heads]] = p.p
        frames.append(block)
    stock_rows = flat._order(pd.concat(frames, ignore_index=True))
    return stock_rows


@threadpool_limits.wrap(limits=1)
def main():
    data = {}
    source = g.p.forecast.dirt.t.HISTORY
    reg = flat.production._doc(g.p.INPUT / "report.json", "report_sha", pins)
    cards = g.sources._archive(
        source,
        reg["sources"][str(source)],
        pins,
        columns=f.graph.upper.CARD_COLS,
        filters=[("track_code", "=", 2), ("race_date", ">=", "2019-01-01")],
    )
    print("cards", len(cards), flush=True)
    stock_rows = snapshot()
    print("v7", len(stock_rows), flush=True)
    early = []
    for year in [2019, 2020]:
        past = table(f.graph.upper.OUT, f"corrected-{year}.parquet")
        early.append(past.rename(columns=lambda k: k.replace("_current_", "_")))
    for name, panel in [
        ("cards", cards),
        ("legacy", pd.concat(early, ignore_index=True)),
        ("stock", stock_rows),
    ]:
        path = out / (name + ".parquet")
        panel.to_parquet(path, index=False)
        data[name] = c.file_sha(path)
    opponent, incidents, proof = stock.reservoir._prior_inputs(pins)
    print(type(opponent), type(incidents), proof, flush=True)
    import pickle

    with (out / "history.pkl").open("wb") as fh:
        pickle.dump((opponent, incidents), fh)
    data["history"] = c.file_sha(out / "history.pkl")
    c.write(
        out / "source.json",
        dict(inputs=pins, sha=data, history=proof, code=c.file_sha(__file__)),
    )


if __name__ == "__main__":
    main()
