"""Exploratory field-size diagnostic identified after the primary comparison."""

from pathlib import Path
import numpy as np
import pandas as pd
from .extension_scores import rs, ROOT, c, K, ar, d, v


def run():
    folder = ROOT / "conversion"
    proof = c.sealed(c.read(folder / "replay.json"), "replay_sha")
    prices, cohorts, price_sha = rs.tables()
    results, counts, windows, details, files = [], [], [], {}, {}
    for scope in ("dated", "live"):
        live = scope == "live"
        key = scope + "_podium"
        path = folder / (key + ".parquet")
        assert proof["files"][key] == c.file_sha(path)
        z = pd.read_parquet(path)
        size = z.groupby("race_id").horse_number.transform("size")
        assert size.ge(5).all()
        # Gate complete fields using only the number of starters. No row is removed from scoring.
        small = size.lt(8)
        for period, b in rs.slices(z):
            for gate, q in b.groupby(small.loc[b.index]):
                y = q.place.to_numpy(float)
                delta = (q.new_place - y) ** 2 - (q.base_place - y) ** 2
                counts.append(
                    dict(
                        scope=scope,
                        period=period,
                        small=gate,
                        rows=len(q),
                        races=q.race_id.nunique(),
                        delta=delta.mean(),
                        contribution=delta.sum() / len(b),
                    )
                )
        for head in v.EVENTS:
            z.loc[small, "new_" + head] = z.loc[small, "base_" + head]
        frozen = cohorts["fixed" if live else "dated"]
        name = "podium_8plus_posthoc"
        stats, table = rs.measure(name, z, prices, frozen, True)
        details[scope] = stats
        results.append(pd.DataFrame(table).assign(stage="final", scope=scope))
        if live:
            _, y = rs.cohorts_for(z, prices, frozen, True)
            windows.append(pd.DataFrame(rs.vs.sliced(z, y)).assign(model=name))
            cards = pd.read_parquet(d.out / "cards.parquet", columns=K + ["age"])
            p = v.OUT / "opp3.parquet"
            assert c.file_sha(p) == c.read(ar.cr.prior.OUT / "report.json")["source"]
            segments = pd.DataFrame(rs.subgroups(z, cards, pd.read_parquet(p)))
            np.testing.assert_array_equal(
                z.loc[~small, "new_place"],
                pd.read_parquet(path).loc[~small, "new_place"],
            )
    for name, t in [
        ("field_metrics", pd.concat(results)),
        ("field_effects", pd.DataFrame(counts)),
        ("field_windows", pd.concat(windows)),
        ("field_groups", segments),
    ]:
        output = folder / (name + ".csv")
        t.to_csv(output, index=False)
        files[name] = c.file_sha(output)
    c.write(
        folder / "field_report.json",
        c.seal(
            dict(
                posthoc=True,
                prices=price_sha,
                code=c.file_sha(Path(__file__)),
                training=c.file_sha(folder / "replay.json"),
                scores=details,
                files=files,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
