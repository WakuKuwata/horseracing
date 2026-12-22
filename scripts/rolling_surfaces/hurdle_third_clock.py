"""After forecasts only: check whether a fast second start carried to the third."""

import pandas as pd
from . import hurdle_third_scores as score
from .hurdle_third_diagnosis import contexts


def run():
    score.prepare()
    out = score.OUT
    card = (
        pd.read_parquet(out / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    pins = {}
    _, hist = score.h.m.prev.inp.data(pins)
    result = card[score.n.K].merge(
        hist[score.n.K + ["clock_edge", "done"]],
        on=score.n.K,
        how="left",
        validate="one_to_one",
    )
    pd.testing.assert_frame_equal(
        result[score.n.K], card[score.n.K], check_exact=True, check_dtype=False
    )
    assert (result.clock_edge.notna() | result.done.eq(0)).all()
    sel = contexts(card, pd.read_parquet(out / "fixed.parquet"))
    records = []
    for period, a in score.prior.periods(card):
        if period not in score.PERIODS:
            continue
        for k in sel.columns:
            if not k.startswith("fast"):
                continue
            group = a[sel.loc[a.index, k]]
            retained = result.loc[group.index, "clock_edge"].gt(0).fillna(False)
            records.append(
                dict(
                    period=period,
                    group=k,
                    rows=len(group),
                    retained=retained.sum(),
                    clock_rate=retained.mean(),
                    place=group.place.sum(),
                    place_rate=group.place.mean(),
                    retained_missed=(retained & ~group.place.eq(1)).sum(),
                )
            )
    score.save("clock", records)
    print(
        pd.DataFrame(records)
        .query("period in ['all','2022-25']")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
