"""Evaluate the sealed all_3 predictions, then attach SED 10:00 win prices."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
from .turf_three_year_2023_fit import OUT, a, lock, fit
from .turf_transfer_chain_score import SCORER, summary, HEADS


def main():
    start, stop, n, h = lock()["window"]
    path = OUT / "predictions.parquet"
    proof = json.loads((OUT / "replay.json").read_text())
    assert a.c.file_sha(path) == proof["sha"]
    for p, digest in proof["pins"].items():
        assert a.c.file_sha(Path(p)) == digest
    cols = {
        f"{side}_corrected_{head}_probability": f"{side}_corrected_{head}"
        for side in ("control", "candidate")
        for head in HEADS
    }
    frame = SCORER["load_pair"](path, start, stop, cols, ["corrected"])
    assert len(frame) == h and frame.race_id.nunique() == n
    for past in ["all_3", "2022"]:
        prior = pd.read_parquet(
            fit.OUT / f"{past}.parquet", columns=["race_date", "race_id"]
        )
        assert not set(prior.race_date).intersection(frame.race_date)
        assert not set(prior.race_id).intersection(frame.race_id)
    with TemporaryDirectory() as tmp:
        market, source = SCORER["market_panel"](
            frame,
            {"surface": "turf", "from": start, "until_exclusive": stop},
            Path(tmp) / "control.parquet",
            "corrected",
        )
    market[[*a.KEYS, "market_group"]].to_parquet(OUT / "groups.parquet", index=False)
    periods = dict(year=frame, **{k: v for k, v in frame.groupby("training_anchor")})
    comparison = []
    output = {}
    for name, v in periods.items():
        marked = market.loc[market.race_date.isin(v.race_date)]
        result = summary(v, marked, ["corrected"])
        meta = dict(
            period=name,
            races=v.race_id.nunique(),
            runners=len(v),
            days=v.race_date.nunique(),
            market_races=marked.race_id.nunique(),
            market_runners=len(marked),
        )
        output[name] = dict(**meta, **result)
        print(meta, flush=True)
        metrics = result["proper"]["corrected"]
        err = result["market"]["corrected"]
        market_gap = dict(
            control=err["control"],
            candidate=err["candidate"],
            candidate_minus_control=err["absolute_error_macro_delta"],
            paired_day_95=err["absolute_error_macro_paired_day_95"],
        )
        for key, cell in {**metrics, "market": market_gap}.items():
            row = dict(
                **meta,
                metric=key,
                control=cell["control"],
                candidate=cell["candidate"],
                delta=cell["candidate_minus_control"],
                low=cell["paired_day_95"][0],
                high=cell["paired_day_95"][1],
            )
            print(key, row["delta"], row["low"], row["high"])
            comparison.append(row)
    table = pd.DataFrame(comparison)
    table.to_csv(OUT / "comparison.csv", index=False)
    signed = dict(
        predictions=proof["sha"],
        scorer=a.c.file_sha(Path(__file__)),
        original_scorer=a.c.file_sha(fit.prev.t.archive.SCORER),
        source=source,
        results=output,
        all_four_lower=bool((table.loc[table.period == "year", "delta"] < 0).all()),
        production_changed=False,
    )
    (OUT / "evaluation.json").write_text(
        json.dumps(signed, indent=2, allow_nan=False) + "\n"
    )
    np.testing.assert_equal(len(table), 12)


if __name__ == "__main__":
    main()
