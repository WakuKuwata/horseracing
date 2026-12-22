"""Replay the frozen combined turf arm on four-check 2024–25 vintages."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import four_check_turf_replay as old
from . import refit5_extra_fit as trained
from .four_check_turf_replay import (
    base,
    fit,
    a,
    e,
    c,
    study,
    K,
    EVENTS,
    podium,
    DATES,
    PROBE,
    forecast,
    production,
    win,
    update,
)

OUT = trained.OUT


def roots(stamp, frame, control, vintage, fields, cutoff, pins):
    raw, limits, signatures = old.roots(
        stamp, frame, control, vintage, fields, cutoff, pins
    )
    del raw["expert"], limits["expert"], signatures["win"]
    path = trained.ROOT / stamp / "win.parquet"
    receipt = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
    assert receipt["odds_invariant"] and receipt["last_cal"] <= cutoff < stamp
    assert receipt["sha"] == c.file_sha(path)
    assert receipt["code"] == c.file_sha(trained.__file__)
    assert receipt["model"] == c.file_sha(path.with_suffix(".txt"))
    assert receipt["info"] == c.file_sha(path.with_suffix(".meta.json"))
    assert receipt["test"] == frame.race_date.min() and receipt["n"] == len(frame)
    spec = c.read(path.with_suffix(".meta.json"))
    original = c.read(old.OUT / "logits" / stamp / "both_rival_sources.meta.json")
    for key in ["numeric", "categorical"]:
        assert spec[key] == original[key]
    assert spec["numeric"][-1] == "cha_last_index"
    source = frame[K + ["field_size"]].merge(
        pd.read_parquet(path), on=K, validate="1:1"
    )
    pd.testing.assert_frame_equal(frame[K], source[K], check_dtype=False)
    signatures["win"] = receipt["fit_sha"]
    raw["joint"], limits["joint"] = update(source, raw["direct"], win(source), 10)
    np.testing.assert_array_equal(raw["joint"][:, 1:], raw["direct"][:, 1:])
    probe = source.assign(**PROBE)
    np.testing.assert_array_equal(
        raw["joint"], update(probe, raw["direct"], win(probe), 10)[0]
    )
    return raw, limits, signatures


@threadpool_limits.wrap(limits=1)
def main():
    proof = c.sealed(c.read(old.OUT / "foundation.json"), "root_sha")
    assert proof["code"] == c.file_sha(base.__file__) and proof["odds_invariant"]
    assert proof["sha"] == c.file_sha(old.OUT / "foundation.parquet")
    pins = {}
    stock, data, vintage, fields = base.sources(pins)
    pd.testing.assert_frame_equal(
        stock, pd.read_parquet(old.OUT / "foundation.parquet")
    )
    full = a._forecast(stock, "raw_control")
    v29, v31, ref, info = production()
    cards = study.panel("turf")[K + ["track_code"] + podium.INPUTS]
    ctx = fit.load()
    ctx.p7 = ctx.p7.copy()
    prior15 = ctx.prior[15].copy()
    for year in ("2024", "2025"):
        blocks, folds = [], {}
        for stamp in [s for s in DATES if s.startswith(year)]:
            cutoff = proof["folds"][stamp]["cutoff"]
            end = str((pd.Timestamp(stamp) + pd.DateOffset(months=6)).date())
            ix = data.race_date.between(stamp, end, inclusive="left").to_numpy(bool)
            frame = data[ix].reset_index(drop=True)
            idx = np.flatnonzero(ctx.root.training_anchor.eq(stamp))
            np.testing.assert_array_equal(
                ctx.p7[idx], a._forecast(stock[ix], "v7_control")
            )
            raw, limits, hashes = roots(
                stamp, frame, full[ix], vintage, fields, cutoff, pins
            )
            rows = frame[K].merge(cards, on=K, validate="1:1")
            pd.testing.assert_frame_equal(frame[K], rows[K], check_dtype=False)
            out, trace = forecast(
                ctx,
                prior15,
                stamp,
                v29[stamp],
                v31[stamp],
                ref,
                rows,
                raw,
                limits,
                cutoff,
            )
            blocks.append(out)
            print(stamp, trace, flush=True)
            folds[stamp] = dict(**trace, stages=hashes)
        assert all(proof["pins"][k] == val for k, val in pins.items())
        result = pd.concat(blocks, ignore_index=True)
        assert not result.duplicated(K).any() and len(result) == len(
            ref[ref.race_date.str.startswith(year)]
        )
        archived = old.OUT / (year + ".parquet")
        previous = c.sealed(c.read(archived.with_suffix(".json")), "pred_sha")
        assert previous["code"] == c.file_sha(old.__file__) and previous[
            "sha"
        ] == c.file_sha(archived)
        columns = (
            K
            + EVENTS
            + [
                f"{arm}_{layer}_{event}"
                for arm in ("control", "direct")
                for layer in ("raw", "final")
                for event in EVENTS
            ]
        )
        pd.testing.assert_frame_equal(
            result[columns],
            pd.read_parquet(archived, columns=columns),
            check_exact=True,
        )
        for stamp, fold in folds.items():
            for key in e.long.v2.STREAMS:
                assert fold["stages"][key] == previous["folds"][stamp]["stages"][key]
        path = OUT / (year + ".parquet")
        result.to_parquet(path, index=False)
        c.write(
            path.with_suffix(".json"),
            c.seal(
                dict(
                    **info,
                    code=c.file_sha(__file__),
                    sha=c.file_sha(path),
                    foundation=proof["root_sha"],
                    source=previous["pred_sha"],
                    folds=folds,
                    odds_invariant=True,
                    protocol=c.file_sha(
                        Path(__file__).with_name("refit5_extra_protocol.json")
                    ),
                    races=result.race_id.nunique(),
                    runners=len(result),
                ),
                "pred_sha",
            ),
        )


if __name__ == "__main__":
    main()
