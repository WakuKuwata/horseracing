"""Independent paired checks for the five downstream refits."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from .dirt_end5_audit import ROOT, OUT, DOC, HALVES, REFS, KEY, Y, audit, c, cols, read


def run():
    anchor = c.sealed(c.read(OUT / "full.json"), "audit_sha")
    assert anchor["predictions"] == c.file_sha(ROOT / "predictions.parquet")
    z = pd.read_parquet(
        ROOT / "predictions.parquet",
        columns=KEY + Y + ["field_size"] + sum(map(cols, REFS), []),
    )
    plan = read("follow/plan")
    assert plan["code"] == c.file_sha(Path(__file__).with_name("dirt_end5_follow.py"))
    assert plan["downstream"] == anchor["source"]["proof"]
    assert plan["source"] == read("replay")["sha256"]
    folder = ROOT / "follow"
    for tag in plan["arms"]:
        model = read("follow/" + tag + "_fit")
        upper = c.sealed(c.read(folder / (tag + ".json")), "up_sha")
        assert model["source"] == upper["up_sha"] and upper["replay"] == plan["source"]
        assert (
            upper["sha"] == c.file_sha(folder / (tag + ".parquet"))
            and upper["odds_invariant"]
        )
        assert (
            model["sha"] == c.file_sha(folder / (tag + "_fit.parquet"))
            and model["odds_invariant"]
        )
        assert HALVES.issubset(model["models"])
        for day, fit in model["models"].items():
            stop = pd.Timestamp(day) - pd.Timedelta(days=8)
            assert pd.Timestamp(fit["last"]) <= stop
            if day in HALVES:
                assert pd.Timestamp(fit["specialists"]["last"]) <= stop
        q = pd.read_parquet(folder / (tag + "_fit.parquet"))
        np.testing.assert_array_equal(q[KEY], z[KEY])
        z[cols(tag)] = q[cols(tag)]
    path = DOC.with_name("dirt-end5-follow.csv")
    card = read("follow/scores")
    assert card["sha"] == c.file_sha(path) and card["rows"] == 130
    frame = pd.read_csv(path)
    with patch.object(audit, "REF", REFS):
        arms = audit.verify_predictions(z, z[KEY])
    stat = audit.verify_metrics(z, arms, frame)
    good = []
    for (ref, tag), q in frame[frame.period.isin(audit.REQUIRED)].groupby(
        ["reference", "arm"]
    ):
        if (
            q[[m + "_delta" for m in audit.METRICS[:4]]].lt(0).all().all()
            and q[q.period.eq("late")].exact2_market_pp_delta.item() < 0
        ):
            good.append((ref, tag))
    main = pd.read_csv(DOC)
    sel = frame.reference.eq("end5") & frame.period.isin(["all", "2025H2"])
    keys = ["period", "reference", "arm"]
    diff = frame[sel].merge(
        main, on=keys, validate="one_to_one", suffixes=("_new", "_fixed")
    )
    print(
        diff[
            [
                "period",
                "arm",
                "place_brier_delta_new",
                "place_brier_delta_fixed",
                "win_nll_delta_new",
                "top2_brier_delta_new",
                "market_pp_delta_new",
            ]
        ].to_string(index=False, float_format="%.8f")
    )
    result = dict(
        verification=stat,
        passed=good,
        score=card["sha256"],
        code=c.file_sha(Path(__file__)),
    )
    c.write(OUT / "follow.json", c.seal(result, "audit_sha"))
    print(result)


if __name__ == "__main__":
    run()
