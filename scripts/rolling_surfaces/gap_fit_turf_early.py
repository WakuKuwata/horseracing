"""Supplementary 2022 turf replay; no podium history exists for January."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import gap_fit_turf as base
from .gap_fit_turf import a, c, e, replay, K, PROBE, INPUT

OUT = base.OUT.parent / "turf2022"
STAMPS = ["2022-01-01", "2022-07-01"]


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    pins = {}
    assert (
        c.file_sha(INPUT)
        == c.sealed(c.read(INPUT.with_suffix(".json")), "input_sha")["sha"]
    )
    rows, arch = base.read_train(pins)
    rows = base.add_features(rows[rows.race_date.lt("2023")], pins)
    data = e.flat._order(
        rows[rows.track_code.eq(1) & rows.race_date.str.startswith("2022")]
    )
    missing = sorted(set(e.rules.CARD).union(e.prior.CARD) - set(data))
    proof = a._frame(e.flat.SOURCE / "registration.json", "registration_sha", pins)
    path = e.flat.SOURCE / "features.parquet"
    extra = pd.read_parquet(
        replay.checked(path, proof["sources"][str(path)], pins),
        columns=K + missing,
        filters=[
            ("track_code", "=", 1),
            ("race_date", ">=", STAMPS[0]),
            ("race_date", "<", "2023-01-01"),
        ],
    )
    data = e.flat._join(data, extra, missing).drop(columns="finish_order")
    assert not set(PROBE) & set(data)
    early = a._frame(e.OUT / "report.json", "report_sha", pins)
    layers = c.read(
        replay.checked(
            e.OUT / "dated-v3-v4-layers.json",
            early["files"]["dated-v3-v4-layers.json"],
            pins,
        )
    )
    name = "2022-v16-analogue-predictions.parquet"
    signed = a._table(e.OUT / name, early["files"][name], pins)
    pd.testing.assert_frame_equal(data[K], signed[K], check_dtype=False)
    ctrl = a._with_predictions(
        data[K], a._forecast(signed, "raw_" + e.CANDIDATE), "foundation"
    )
    assert early["same_day_price_mutation_bitwise_at_both_foundations"]
    ctrl.to_parquet(OUT / "control.parquet", index=False)
    fields = a._frame(e.branch.OUT / "registration.json", "registration_sha", pins)[
        "added_rival_features"
    ]
    parts, logs = [], {}
    for stamp in STAMPS:
        frame = data[
            data.race_date.lt(STAMPS[1])
            if stamp == STAMPS[0]
            else data.race_date.ge(STAMPS[1])
        ].reset_index(drop=True)
        receipt = a._frame(e.OUT / "fits" / stamp / "receipt.json", "fit_sha", pins)
        assert receipt["fit_sha"] == early["train_reports"][stamp]
        assert (
            max(receipt["calibration_max_dates"])
            <= receipt["window"]["results_through"]
            < stamp
        )
        filename = f"fits/{stamp}/category-model.json"
        cat = c.read(
            replay.checked(e.OUT / filename, receipt["fit_files"][filename], pins)
        )
        with patch.object(base, "OUT", OUT):
            trees, report = base.train(rows, arch, "both", stamp)
        assert (
            report["learn"] == receipt["pooled_long_rows"]
            and report["window"] == receipt["window"]
        )
        layer = layers[stamp]

        def predict(frame):
            trunk = e.long._graph(frame, trees, [layer["trunk_v3"]], layer["v4"])["v4"]
            sizes = e.flat.refinement.odds.sizes_from_ids(frame.race_id.to_numpy())
            x = e.branch._design(frame, fields, cat["encoding"])
            logits = e.branch.model._embedding(
                x, sizes, [np.asarray(v) for v in cat["weights"]], True
            )[3]
            embedding = e.flat.refinement._marginals(
                logits + e.flat.refinement._offset(frame), sizes, cat["temperature"]
            )
            return 0.75 * trunk + 0.25 * embedding

        pred = predict(frame)
        np.testing.assert_array_equal(pred, predict(frame.assign(**PROBE)))
        parts.append(a._with_predictions(frame[K], pred, "foundation"))
        logs[stamp] = report
    candidate = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(candidate[K], ctrl[K], check_dtype=False)
    candidate.to_parquet(OUT / "both.parquet", index=False)
    for arm in ["both", "control"]:
        c.write(
            OUT / (arm + ".json"),
            c.seal(
                dict(
                    sha=c.file_sha(OUT / (arm + ".parquet")),
                    arm=arm,
                    source=pins,
                    code=c.file_sha(__file__),
                    parent=c.file_sha(Path(base.__file__)),
                    folds=logs if arm == "both" else early["train_reports"],
                    price_invariant=True,
                ),
                "root_sha",
            ),
        )


if __name__ == "__main__":
    main()
