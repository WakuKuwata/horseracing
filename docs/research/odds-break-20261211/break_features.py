"""Annual lead-only refits adding one feature family to the common baseline."""

from pathlib import Path

import pandas as pd
from break_fit import OUT, pf, save
from break_score import binary
from home_raw import KEY, check, s


def main():
    check(OUT / "audit.json")
    info = s.eh.read(OUT / "fit.json")
    q = pd.read_parquet(OUT / "panel.parquet")
    groups = {
        "blood": "sire dam cross ped_speed sire_forward sire_speed sire_sustained dam_forward dam_speed dam_sustained",
        "work": "work finish workout_rank cha_workout_days_ago work_change finish_change opponent_work",
        "yard": "trainer prep yard_forward yard_speed yard_sustained young_forward young_speed young_sustained",
        "jockey": "jockey ride switch pilot_forward pilot_speed pilot_sustained ride_forward ride_speed ride_sustained",
        "rivals": "intent ped_speed urge draw_urge inside outside other_high margin near",
    }
    cards = []
    for y in range(2021, 2027):
        tr = q.available.lt(pd.Timestamp(y, 1, 1)) & q.start.notna()
        test = q[q.evaluate & q.year.eq(y)]
        pred = test[KEY].copy()
        for block, names in groups.items():
            fields = info["base"] + names.split()
            assert set(names.split()) <= set(info["extra"])
            mdl = pf.model(q, fields, q.start, tr, 46)
            pred["add_" + block] = pf.predict(mdl, test, fields)
        cards.append(pred)
        print(y, flush=True)
    z = pd.read_parquet(OUT / "settled.parquet").merge(
        pd.concat(cards), on=KEY, validate="1:1"
    )
    assert len(z) == 59600
    rows = []
    for (src, cat), v in z.groupby(["source", "class_name"]):
        for col in ["base_lead", "lead"] + ["add_" + k for k in groups]:
            rows.append(
                dict(
                    source=src,
                    group=cat,
                    model=col,
                    **binary(v, v.start, col, "base_lead"),
                )
            )
    files = [OUT / "ablation.csv", OUT / "ablation.parquet"]
    pd.DataFrame(rows).to_csv(files[0], index=False)
    pd.concat(cards, ignore_index=True).to_parquet(files[1], index=False)
    save("features", [Path(__file__), OUT / "audit.json", *files], blocks=groups)


if __name__ == "__main__":
    main()
