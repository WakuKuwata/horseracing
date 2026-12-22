"""Extract the fitted clock, rank and intersection heads of one frozen fold."""

from datetime import date, timedelta

from . import hurdle_pool_inputs as study


def export_anchor(day="2026-07-01"):
    c = study.c
    sustain = study.b.third.inp.prev.OUT
    promotion = study.old.m.OUT
    podium = study.old.OUT
    clock = c.sealed(c.read(sustain / "report.json"), "report_sha")["folds"][day]
    ranks = c.sealed(c.read(promotion / "inputs.json"), "input_sha")["fits"][day]
    ties = c.sealed(c.read(podium / "inputs.json"), "input_sha")["folds"][day]
    stamp = date.fromisoformat(day)
    for fold in (clock, ranks, ties):
        if fold["cutoff"] != str(stamp - timedelta(days=8)) or fold["start"] != str(
            stamp.replace(year=stamp.year - 3)
        ):
            raise ValueError("Unexpected anchor training range")
    return {
        "clock": {
            pop: {key: clock["fits"][pop][key] for key in ("fixed", "promoted")}
            for pop in ("lower", "all")
        },
        "promo_scale": clock["promo_scale"],
        "second": ranks["params"]["fixed_second_split"],
        "fast": ranks["params"]["fixed_third_fast"],
        "opponents": ranks["params"]["fixed_brier_opponents"],
        "ties": ties["fit"],
    }
