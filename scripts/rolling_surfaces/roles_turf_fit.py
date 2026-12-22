"""Re-fit frozen refit5 joint on the two available 2026 half-year origins."""

from datetime import date
from time import monotonic
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .four_check_inputs import OUT as PREVIOUS, K, c, source
from .gap_fit_turf import a, e, replay, PROBE
from .dirt_direct import stage_loss, score

OUT = PREVIOUS.parent / "roles-v1/turf"
ROOT = OUT / "logits"
DATES = [f"{year}-{mo}-01" for year in (2026,) for mo in ("01", "07")]


@threadpool_limits.wrap(limits=1)
def main():
    pins = {}
    reg = a._frame(e.long.OUT / "registration.json", "registration_sha", pins)
    receipt = a._frame(e.long.OUT / "inputs.json", "input_sha", pins)
    assert reg["registration_sha"] == receipt["registration_sha"]
    name = "long-rival-training.parquet"
    path = replay.checked(e.long.OUT / name, receipt["files"][name], pins)
    data = pd.read_parquet(path, filters=[("race_date", "<", "2027-01-01")])
    extra = PREVIOUS / "inputs.parquet"
    pins[str(extra)] = c.file_sha(extra)
    assert (
        pins[str(extra)]
        == c.sealed(c.read(extra.with_suffix(".json")), "input_sha")["sha"]
    )
    assert not set(data) & set(PROBE) and data.track_code.isin([1, 2]).all()
    before = pd.read_parquet(extra, columns=K + ["cha_last_index"])
    new = data.loc[data.race_date.ge(DATES[0]), K]
    assert (
        before.race_date.max() < new.race_date.min()
        and new.race_date.max() == "2026-11-01"
    )
    dates = set(new.race_date)
    workout, proof = source.workouts(dates)
    assert len(proof) == 2 * len(dates)
    keys = ["race_date", "race_id", "horse_number"]
    fresh = new.merge(
        workout[keys + ["cha_last_index"]], on=keys, how="left", validate="1:1"
    )
    fresh["cha_last_index"] = fresh.cha_last_index.astype(float)
    OUT.mkdir(exist_ok=True, parents=True)
    ext = OUT / "workouts.parquet"
    fresh.to_parquet(ext, index=False)
    c.write(
        ext.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(ext),
                sources=proof,
                prior=pins[str(extra)],
                reader=c.file_sha(source.__file__),
            ),
            "input_sha",
        ),
    )
    pins[str(ext)] = c.file_sha(ext)
    rows = data.merge(
        pd.concat([before, fresh], ignore_index=True),
        on=K,
        how="left",
        validate="1:1",
        indicator=True,
    )
    assert rows.pop("_merge").eq("both").all()
    np.testing.assert_array_equal(data[K], rows[K])
    del data
    cfg = e.train.policy()
    cfg = {**cfg, "history_from": {**cfg["history_from"], "flat": "2007-01-01"}}
    arch = reg["architecture"]
    turf = rows[rows.track_code.eq(1)].reset_index(drop=True)
    for stamp in DATES:
        day = date.fromisoformat(stamp)
        window = e.train.period(day, cfg)
        test = turf[
            turf.race_date.between(stamp, window["next_anchor"], inclusive="left")
        ]
        root = ROOT / stamp
        root.mkdir(parents=True, exist_ok=True)
        for label, base in {**arch, "win": arch["both_rival_sources"]}.items():
            specialist = label == "win"
            learn = turf if specialist else rows
            fit, cal = e.train._split(learn, "flat", window, cfg, learn.race_date.max())
            assert (
                fit.race_date.max()
                < cal.race_date.min()
                <= cal.race_date.max()
                <= window["results_through"]
                < test.race_date.min()
            )
            start = monotonic()
            spec = dict(base, numeric=base["numeric"] + ["cha_last_index"])
            reference = (
                PREVIOUS.parent
                / "refit5-v1/turf/logits/2023-07-01"
                / (label + ".meta.json")
            )
            pins[str(reference)] = c.file_sha(reference)
            old = c.read(reference)
            assert all(spec[k] == old[k] for k in ("numeric", "categorical"))
            features = spec["numeric"] + spec["categorical"]
            assert not set(features) & set(PROBE)
            kw = {"objective": stage_loss(fit, 0)} if specialist else {}
            model, info = e.train._fit_flat(fit, cal, spec, day, **kw)
            assert model.feature_name() == features
            path = root / (label + ".txt")
            model.save_model(str(path))
            c.write(path.with_suffix(".meta.json"), info)
            feed = test[K + features]
            output = test[K].copy()
            for i in [0] if specialist else [1, 2]:
                y = score(model, info, feed, i)
                assert np.isfinite(y).all()
                for val in (1.1, 999.9):
                    np.testing.assert_array_equal(
                        y,
                        score(model, info, feed.assign(**dict.fromkeys(PROBE, val)), i),
                    )
                output[f"logit{i + 1}"] = y
            out = path.with_suffix(".parquet")
            output.to_parquet(out, index=False)
            splits = dict(
                zip(features, model.feature_importance().tolist(), strict=True)
            )
            meta = dict(
                window=window,
                nfit=len(fit),
                ncal=len(cal),
                first=fit.race_date.min(),
                last=fit.race_date.max(),
                first_cal=cal.race_date.min(),
                last_cal=cal.race_date.max(),
                test=test.race_date.min(),
                n=len(test),
                races=test.race_id.nunique(),
                inputs=pins,
                code=c.file_sha(__file__),
                model=c.file_sha(path),
                info=c.file_sha(path.with_suffix(".meta.json")),
                sha=c.file_sha(out),
                odds_invariant=True,
                splits=splits.get("cha_last_index"),
            )
            c.write(out.with_suffix(".json"), c.seal(meta, "fit_sha"))
            print(
                stamp, label, round(monotonic() - start, 1), meta["splits"], flush=True
            )
            del fit, cal, kw, model


if __name__ == "__main__":
    main()
