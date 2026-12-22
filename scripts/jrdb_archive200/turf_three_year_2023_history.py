"""Descriptive multi-year context for 2023. Does not replace the fixed confirmation year."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from .turf_three_year_2023_fit import OUT, a, fit, lock
from .turf_transfer_chain_score import SCORER, HEADS, summary


def main():
    lock()
    prior = fit.OUT
    early = json.loads((prior / "2022.json").read_text())
    past = json.loads((prior / "evaluation.json").read_text())
    current = json.loads((OUT / "evaluation.json").read_text())
    datasets = [
        (prior / "2022.parquet", early["sha"], "control", "all_3"),
        (
            OUT / "predictions.parquet",
            current["predictions"],
            "control_corrected",
            "candidate_corrected",
        ),
        (
            prior / "all_3.parquet",
            past["sha"]["all_3"],
            "control_corrected",
            "candidate_corrected",
        ),
    ]
    frames = []
    for file, digest, control, candidate in datasets:
        assert a.c.file_sha(file) == digest
        mapping = {
            f"{prefix}_{h}_probability": f"{arm}_corrected_{h}"
            for prefix, arm in ((control, "control"), (candidate, "candidate"))
            for h in HEADS
        }
        rows = SCORER["load_pair"](
            file, "2022-01-01", "2026-11-02", mapping, ["corrected"]
        )
        frames.append(
            rows[
                [
                    *a.KEYS,
                    "win",
                    "top2",
                    "place",
                    "training_anchor",
                    *mapping.values(),
                    "control_corrected_place",
                    "candidate_corrected_place",
                ]
            ]
        )
    joined = pd.concat(frames, ignore_index=True)
    assert not joined.duplicated(a.KEYS).any()
    assert joined.race_date.is_monotonic_increasing
    with TemporaryDirectory() as temp:
        market, source = SCORER["market_panel"](
            joined,
            {"surface": "turf", "from": "2022-01-01", "until_exclusive": "2026-11-02"},
            Path(temp) / "base.parquet",
            "corrected",
        )
    result = summary(joined, market, ["corrected"])
    full = []
    for col in ["year", "training_anchor"]:
        labels = joined.race_date.str[:4] if col == "year" else joined.training_anchor
        for k, rows in joined.groupby(labels):
            prices = market.loc[market.race_date.isin(rows.race_date)]
            cell = summary(rows, prices, ["corrected"])
            scores = [
                cell["proper"]["corrected"][key]["candidate_minus_control"]
                for key in ["win", "top2", "place"]
            ]
            scores.append(cell["market"]["corrected"]["absolute_error_macro_delta"])
            if col == "year":
                if k == "2023":
                    expected = [
                        current["results"]["year"]["proper"]["corrected"][key][
                            "candidate_minus_control"
                        ]
                        for key in ["win", "top2", "place"]
                    ] + [
                        current["results"]["year"]["market"]["corrected"][
                            "absolute_error_macro_delta"
                        ]
                    ]
                elif k == "2022":
                    expected = early["arms"]["all_3"]["delta"]
                else:
                    expected = past["separate" if k == "2024" else "recent"]["years"][
                        k
                    ]["arms"]["all_3"]["delta"]
                np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
            full.append(
                dict(
                    period=k,
                    races=rows.race_id.nunique(),
                    market_races=prices.race_id.nunique(),
                    win_nll=scores[0],
                    top2_brier=scores[1],
                    place_brier=scores[2],
                    market_pp=100 * scores[3],
                )
            )
    pd.DataFrame(full).to_csv(OUT / "history.csv", index=False)
    record = dict(
        inputs={str(p): digest for p, digest, _, _ in datasets},
        script=a.c.file_sha(Path(__file__)),
        source=source,
        races=joined.race_id.nunique(),
        rows=len(joined),
        market_races=market.race_id.nunique(),
        pooled=result,
    )
    (OUT / "history.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(result["proper"], result["market"]["corrected"]["absolute_error_macro_delta"])


if __name__ == "__main__":
    main()
