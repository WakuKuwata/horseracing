"""Score the protected forecasts against production and the previous experiment."""

from unittest.mock import patch
import numpy as np
import pandas as pd
from . import hurdle_three_scores as hs
from . import hurdle_protect as p

w, c, OUT, rs = p.w, p.c, p.OUT, hs.scorer
KEYS = w.h.KEYS
HEADS = list(w.hi.EVENTS)


def load(folder, method):
    name = method + "_idm_v7"
    path = folder / (name + ".parquet")
    proof = c.sealed(c.read(folder / "report.json"), "report_sha")
    assert proof["files"][name] == c.file_sha(path)
    return pd.read_parquet(path)


def evaluate():
    bind = c.sealed(c.read(OUT / "binding.json"), "binding_sha")
    assert all(c.file_sha(k) == sha for k, sha in bind["programs"].items())
    assert bind["training"] == c.file_sha(OUT / "report.json") and bind[
        "prior"
    ] == c.file_sha(w.OUT / "report.json")
    assert c.read(OUT / "report.json")["plan"] == p.PLAN
    with patch.multiple(hs, OUT=OUT, METHODS=p.METHODS):
        hs.evaluate()
    proof = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    prices = pd.read_parquet(rs.score.OUT / "market/market.parquet")
    groups = pd.read_parquet(rs.score.OUT / "hurdle/main-groups.parquet")
    prior = load(w.OUT, "shallow")
    now = load(OUT, "protected")
    profile = pd.read_parquet(
        w.h.OUT / "cards.parquet", columns=KEYS + ["jump_starts", "idm"]
    )
    baseline = ["base_" + h for h in HEADS]
    forecast = ["new_" + h for h in HEADS]
    pd.testing.assert_frame_equal(
        now[KEYS + HEADS + baseline], prior[KEYS + HEADS + baseline], check_exact=True
    )
    np.testing.assert_array_equal(now[forecast[1:]], prior[forecast[1:]])
    pairs = now.copy()
    pairs[baseline] = prior[forecast].to_numpy()
    stats, records = rs.measure("protected_idm", pairs, prices, groups, False)
    metrics = pd.read_csv(OUT / "metrics.csv").assign(reference="production")
    other = (
        pd.DataFrame(records)
        .rename(columns={"first": "from_day", "last": "to_day"})
        .assign(reference="shallow_idm", scope="main", stage="v7")
    )
    other.period = other.period.replace({"all": "main"})
    joined = pd.concat([metrics, other], ignore_index=True)
    z = now.merge(profile, on=KEYS, validate="one_to_one").merge(
        groups[KEYS + ["market_group"]], on=KEYS, how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(now[KEYS], z[KEYS])
    z["prior_win"] = prior.new_win
    allowed = p.eligible(z)
    size = allowed.groupby(z.race_id).transform("sum")
    movable = allowed & size.ge(2)
    changed = z.base_win.ne(z.new_win)
    np.testing.assert_array_equal(changed, movable)
    np.testing.assert_allclose(
        z.groupby("race_id").new_win.sum(), 1, atol=1e-12, rtol=0
    )
    assert z.new_win.le(z.new_top2).all() and z.new_top2.le(z.new_place).all()
    assert z.loc[z.jump_starts.ge(3), forecast].equals(
        z.loc[z.jump_starts.ge(3), baseline].set_axis(forecast, axis=1)
    )
    z["segment"] = np.select(
        [z.jump_starts.eq(0), z.jump_starts.ge(3), ~allowed, size.lt(2)],
        ["first", "3+", "high_idm", "alone"],
        "movable",
    )
    tables = []
    for period, block in rs.slices(z):
        for label, frame in block.groupby("segment"):
            wins = frame.loc[frame.win]
            tables.append(
                dict(
                    period=period,
                    segment=label,
                    runners=len(frame),
                    races=frame.race_id.nunique(),
                    wins=len(wins),
                    market_runners=int(
                        frame.market_group.isin(["model_higher", "model_lower"]).sum()
                    ),
                    changed=frame.new_win.ne(frame.base_win).sum(),
                    base=frame.base_win.sum(),
                    prior=frame.prior_win.sum(),
                    new=frame.new_win.sum(),
                    prior_nll=np.log(wins.base_win / wins.prior_win).sum()
                    / block.race_id.nunique(),
                    new_nll=np.log(wins.base_win / wins.new_win).sum()
                    / block.race_id.nunique(),
                )
            )
    summary = pd.DataFrame(tables)
    for period, frame in summary.groupby("period"):
        assert np.isclose(
            frame.new_nll.sum(),
            proof["scores"]["protected_idm"]["v7"]["scores"][
                "main" if period == "all" else period
            ]["proper"]["corrected"]["win"]["candidate_minus_control"],
            atol=1e-12,
            rtol=0,
        )
    doc = c.ROOT / "docs/research"
    joined.to_csv(doc / "hurdle-protect.csv", index=False)
    summary.to_csv(doc / "hurdle-protect-groups.csv", index=False)
    c.write(
        OUT / "comparison.json",
        c.seal(
            dict(
                scores=stats,
                results=c.file_sha(doc / "hurdle-protect.csv"),
                groups=c.file_sha(doc / "hurdle-protect-groups.csv"),
                code=c.file_sha(__file__),
                source=c.file_sha(OUT / "evaluation.json"),
            ),
            "comparison_sha",
        ),
    )
    print((OUT / "stages.csv").read_text())


if __name__ == "__main__":
    evaluate()
