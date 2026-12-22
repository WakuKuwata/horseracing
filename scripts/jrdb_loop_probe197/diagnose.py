"""197 diagnostics (never a selection input): gain share of the new columns and per-segment NLL difference.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.diagnose --stage screen --arms S,K,B
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import common as C
from . import evaluate as E
from .fit import out_dir, schema


def gain(arm, years, seeds):
    base = set(schema("CLR0")[0] + schema("CLR0")[1])
    total = None
    for year in years:
        for seed in range(1, seeds + 1):
            g = pd.Series(json.loads((out_dir(arm, year, seed) / "manifest.json").read_text())["gain"])
            g = g / g.sum() * 100
            total = g if total is None else total.add(g, fill_value=0)
    mean = (total / (len(years) * seeds)).sort_values(ascending=False)
    new = mean[[n for n in mean.index if n not in base]]
    return {"new_share_pct": float(new.sum()), "top_new": new.head(12).round(3).to_dict(), "sire_line_pct": float(mean.get("sire_line", np.nan))}


def _race_nll(frame):
    share = frame.p_raw / frame.groupby("race_id").p_raw.transform("sum")
    win = frame.won.eq(1)
    return pd.Series(-np.log(np.clip(share[win].to_numpy(), 1e-15, 1)), index=frame.race_id[win].to_numpy())


def segments(arm, years, seeds):
    cols = C.KEYS + ["track_type", "dist_band", "age", "career_starts", "field_size", "race_class_canon", "going", "won", "popularity"]
    base = C.load_base(cols)
    race = base.groupby("race_id").agg(
        surface=("track_type", "first"), dist=("dist_band", "first"), wet=("going", lambda s: s.iloc[0] != "良"),
        cls=("race_class_canon", "first"), young=("age", lambda s: s.max() <= 3),
        lowcareer_share=("career_starts", lambda s: float((s <= 2).mean())), field=("field_size", "first"),
    )
    winner = base.loc[base.won.fillna(False).astype(bool)].drop_duplicates("race_id").set_index("race_id")
    race["winner_pop"] = pd.cut(winner.popularity.reindex(race.index), [0, 1, 3, 6, 99], labels=["1", "2-3", "4-6", "7+"])
    race["winner_lowcareer"] = winner.career_starts.reindex(race.index).le(2)
    race["lowcareer_race"] = race.lowcareer_share.ge(0.5)
    diffs = []
    for year in years:
        cand, ctrl, _ = E.year_frames(arm, year, seeds)
        diffs.append(_race_nll(cand) - _race_nll(ctrl))
    diff = pd.concat(diffs).rename("d")
    joined = race.join(diff, how="inner")
    out = {}
    for key in ("surface", "dist", "wet", "young", "lowcareer_race", "winner_lowcareer", "winner_pop"):
        grouped = joined.groupby(key, observed=True).d.agg(["mean", "size"])
        out[key] = {str(k): {"delta_nll": float(v["mean"]), "races": int(v["size"])} for k, v in grouped.iterrows()}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=list(E.STAGES))
    parser.add_argument("--arms", required=True)
    args = parser.parse_args(argv)
    spec = E.STAGES[args.stage]
    report = {}
    for arm in args.arms.split(","):
        report[arm] = {"gain": gain(arm, spec["years"], spec["seeds"]), "segments": segments(arm, spec["years"], spec["seeds"])}
        g = report[arm]["gain"]
        print(f"== {arm}: new columns {g['new_share_pct']:.2f}% of gain, sire_line {g['sire_line_pct']:.2f}%")
        print("  top:", ", ".join(f"{k.replace('jrdb197_', '')} {v:.2f}" for k, v in list(g["top_new"].items())[:8]))
        for key, values in report[arm]["segments"].items():
            print(f"  {key}: " + "  ".join(f"{k}={v['delta_nll']:+.5f}({v['races']})" for k, v in values.items()))
    (C.ART / "evaluation").mkdir(parents=True, exist_ok=True)
    (C.ART / f"evaluation/diagnose-{args.stage}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
