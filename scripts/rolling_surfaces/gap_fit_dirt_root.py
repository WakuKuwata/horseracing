"""Rebuild the v24 dirt roots using unchanged rolling production training."""

import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import age_root as r

K, c, H = r.keys, r.c, r.heads
OUT = r.out.parent.parent / "gap-fit-v1" / "dirt"
EXTRA = OUT.parent / "inputs.parquet"
ENTRY = ["gap_entry_" + k for k in ("1", "2", "3", "4plus")]
SLOPE = ["cyb_course_slope"]
ARMS = dict(control=[], both=ENTRY + SLOPE, entry=ENTRY, slope=SLOPE)
DATES = ["2023-01-01", "2023-07-01"]


def source(arm):
    path = r.out / "projected.parquet"
    proof = c.read(path.with_suffix(".json").with_name("projection.json"))
    assert c.file_sha(path) == proof["sha"]
    rows = pd.read_parquet(path, filters=[("race_date", "<", "2024-01-01")])
    sha = {"projection": proof["sha"]}
    if ARMS[arm]:
        sha["extra"] = c.file_sha(EXTRA)
        extras = pd.read_parquet(EXTRA, columns=K + ["nyukyu_nth", "cyb_course_slope"])
        n = extras.nyukyu_nth
        for j, name in enumerate(ENTRY, 1):
            val = n.eq(j) if j < 4 else n.ge(4)
            extras[name] = val.fillna(False).astype(float)
        assert extras.cyb_course_slope.dropna().isin([0, 1]).all()
        enriched = rows.merge(
            extras[K + ARMS[arm]], on=K, how="left", indicator=True, validate="1:1"
        )
        np.testing.assert_array_equal(rows[K], enriched[K])
        assert enriched.pop("_merge").eq("both").all()
        rows = enriched
    assert not rows.duplicated(K).any()
    return rows, sha


def run(arm):
    config = r.f.parent.train.policy()
    pins = c.read(r.out / "projection.json")["inputs"]
    rows, sha = source(arm)
    for key in DATES:
        anchor = pd.Timestamp(key).date()
        bounds = r.f.parent.train.period(anchor, config)
        learn, tune = r.f.parent.train._split(
            rows, "flat", bounds, config, rows.race_date.max()
        )
        ref = r.reference(anchor, bounds, pins)
        cards = r.f.fitting._rows_for_fold(rows[rows.track_code.eq(2)], bounds)
        np.testing.assert_array_equal(cards[K], ref[K])
        pd.testing.assert_series_equal(
            cards.finish_order, ref.finish_order, check_dtype=False
        )
        for j in r.labels:
            cards[j] = ref[j]
        checkpoint = OUT / arm / key
        checkpoint.mkdir(parents=True, exist_ok=True)
        report = dict(
            bounds=bounds,
            arm=arm,
            inputs=sha,
            first=learn.race_date.min(),
            last_train=learn.race_date.max(),
            first_calibration=tune.race_date.min(),
            last_calibration=tune.race_date.max(),
            first_evaluation=cards.race_date.min(),
            last_evaluation=cards.race_date.max(),
            n=len(cards),
            races=cards.race_id.nunique(),
            fits={},
            code=c.file_sha(__file__),
        )
        result = checkpoint / "root.parquet"
        receipt = result.with_suffix(".json")
        if receipt.exists():
            old = c.sealed(c.read(receipt), "fit_sha")
            assert all(old[k] == v for k, v in report.items() if k != "fits")
            assert old["sha"] == c.file_sha(result)
            continue
        assert tune.race_date.max() <= bounds["results_through"] < cards.race_date.min()
        components = []
        for kind, gate, contract in r.contracts(pins, config):
            fit, cal = (
                r.flat._order(z.loc[gate(z)]) if gate else z for z in (learn, tune)
            )
            print(key, arm, kind, len(fit), len(cal), flush=True)
            spec = {**contract, "numeric": contract["numeric"] + ARMS[arm]}
            pair = r.f.peer._fit_components(fit, cal, spec, anchor, pins)
            components.append(pair)
            record = dict(n_fit=len(fit), n_cal=len(cal), models={})
            for role, (model, meta) in pair.items():
                assert model.feature_name() == spec["numeric"] + spec["categorical"]
                assert not set(model.feature_name()).intersection(
                    r.f.parent.ODDS_PROBES
                )
                path = checkpoint / (kind + "-" + role + ".txt")
                model.save_model(str(path))
                c.write(path.with_suffix(".json"), meta)
                splits = dict(
                    zip(
                        model.feature_name(),
                        model.feature_importance().tolist(),
                        strict=True,
                    )
                )
                record["models"][role] = dict(
                    sha=c.file_sha(path),
                    spec=c.file_sha(path.with_suffix(".json")),
                    splits={k: splits[k] for k in ARMS[arm]},
                )
            report["fits"][kind] = record
        forecast = r.a._mix(cards, *components)
        for val in (1.1, 999.9):
            probe = cards.assign(
                **{f: val for f in (*r.f.parent.ODDS_PROBES, "odds10_place")}
            )
            pd.testing.assert_frame_equal(
                forecast, r.a._mix(probe, *components), check_exact=True
            )
        out = ref[K + r.labels].copy()
        out[H] = forecast[[r.a.CANDIDATE + "_" + k for k in H]].to_numpy(float)
        if arm == "control":
            np.testing.assert_allclose(
                out[H], ref[["base_" + k for k in H]], rtol=0, atol=1e-12
            )
        out.to_parquet(result, index=False)
        report.update(sha=c.file_sha(result), odds_invariant=True, pins=pins.copy())
        c.write(receipt, c.seal(report, "fit_sha"))
        print("done", key, arm, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for arm in sys.argv[1:]:
            run(arm)
