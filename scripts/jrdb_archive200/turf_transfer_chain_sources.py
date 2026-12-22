"""Dated turf foundation and yearly correction witnesses for the transfer study."""

import json
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_turf_v16 as a
from . import turf_bilateral_transfer as t

OUT = t.OUT.with_name("turf-transfer-chain-v1")
KEYS, HEADS, LABELS = a.KEYS, a.HEADS, a.LABELS
YEARS = ("2024", "2025", "2026")


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@threadpool_limits.wrap(limits=1)
def recent():
    OUT.mkdir(exist_ok=True)
    pins = {}
    with patch.multiple(a, YEARS=YEARS, SUPPORT=("2022", "2023", *YEARS)):
        manifest, ancestors, _, record = a._ancestry(pins)
        roots, census, _ = a._frozen_inputs(pins, ancestors)
        print(census, flush=True)
        sources, _, _, _ = a._annual_reference(manifest, ancestors, record, pins)
    canonical = a._public_roots(pins)
    report = a._frame(a.OUT / "report.json", "report_sha", pins)
    witness = a._table(
        a.OUT / "historical-paired-predictions.parquet",
        report["prediction_tape_sha"],
        pins,
    )
    proof = {}
    for year in YEARS:
        s = sources[year]
        target = a._year(roots, year)
        parent = a.flat._join(target[KEYS], canonical[year], HEADS)
        pd.testing.assert_frame_equal(
            target[KEYS], s["v7"].rows[KEYS], check_dtype=False
        )
        root = a._forecast(target, a.frozen.BOTH)
        global_p = a._forecast(parent)
        signed = s["v7"].p
        s["v7"].check((signed - 0.6 * global_p) / 0.4)
        v7 = signed + 0.6 * (root - global_p)
        s["v7"].check(v7)
        rows = a._with_predictions(target[[*KEYS, *LABELS]], root, "raw_control")
        rows = a._with_predictions(rows, v7, "v7_control")
        if year != "2026":
            check = a._year(witness, year)
            pd.testing.assert_frame_equal(rows[KEYS], check[KEYS], check_dtype=False)
            a._assert_vectors(v7, a._forecast(check, "v7_" + a.CANDIDATE))
            rows = a._with_predictions(
                rows, a._forecast(check, "corrected_" + a.CANDIDATE), "witness"
            )
        rows.to_parquet(OUT / f"{year}.parquet", index=False)
        s["v15_ledger"].to_parquet(OUT / f"{year}-ledger.parquet", index=False)
        np.savez(
            OUT / f"{year}.npz",
            **{k: s[k] for k in ("x10", "v10_fit", "v13_fit", "v15_fit", "v16_fit")},
        )
        proof[year] = {k: v for k, v in s.items() if k.endswith(("through", "gap"))}
        print(year, proof[year], flush=True)
    save("annual.json", dict(proof=proof, pins=pins, census=census))


if __name__ == "__main__":
    recent()
