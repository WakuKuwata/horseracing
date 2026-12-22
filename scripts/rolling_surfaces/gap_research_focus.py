"""Post-screen sensitivity checks. No model fitting for deployment."""

from pathlib import Path

import numpy as np
import pandas as pd
from .gap_research import OUT, DOC, EVENTS, c, data, contrast, arrays, CUT


def flags(z, surface):
    if surface == "obstacle":
        middle = z.new_win.gt(0.05) & z.new_win.le(0.15)
        stay = z.hurdle_rider_last.eq(1)
        stronger = z.hurdle_opp_step.round(8).ge(0).where(z.hurdle_opp_step.notna())
        return {
            "tougher_stay_middle": stronger.where(stay & middle),
            "tougher_switch_middle": stronger.where(z.hurdle_rider_last.eq(0) & middle),
            "tougher_stay": stronger.where(stay),
            "op_rivals_up": z.hurdle_proven_step.round(8)
            .gt(0)
            .where(z.hurdle_proven_step.notna()),
            "eight_plus": z.hurdle_jump_starts.ge(8).where(middle),
            "one": z.hurdle_one,
            "first": z.hurdle_debut,
        }
    pair = z.cha_paired_result
    first = z.nyukyu_nth.eq(1).where(z.nyukyu_nth.ge(1))
    slope = z.cyb_course_slope
    ready = z.cyb_week_before_index
    last = z.cha_last_index
    entries = z.prior_starts_since_2017
    work = z.cyb_workout_index
    rule = {
        "paired_1": pair.eq(1).where(pair.notna()),
        "paired_1_vs_2": pair.eq(1).where(pair.isin([1, 2])),
        "paired_1_vs_3": pair.eq(1).where(pair.isin([1, 3])),
        "paired_2_vs_3": pair.eq(2).where(pair.isin([2, 3])),
        "paired_1_last_high": pair.eq(1).where(pair.notna() & last.ge(25)),
        "paired_1_last_lower": pair.eq(1).where(pair.notna() & last.lt(25)),
        "paired_1_young": pair.eq(1).where(pair.notna() & z.age.le(3)),
        "paired_1_older": pair.eq(1).where(pair.notna() & z.age.ge(4)),
        "paired_observed": pair.notna(),
        "last_high": last.ge(25).where(last.ge(25) | last.le(19)),
        "week_high": ready.ge(62).where(ready.ge(62) | ready.le(49)),
        "week_high_work_low": ready.ge(62).where(
            (ready.ge(62) | ready.le(49)) & work.lt(55)
        ),
        "first": first,
        "first_vs_2": first.where(z.nyukyu_nth.le(2)),
        "first_vs_3plus": first.where(z.nyukyu_nth.ne(2)),
        "first_experienced": first.where(entries.ge(4)),
        "first_return": first.where(z.previous_days_ago.ge(60)),
        "first_recent": first.where(z.previous_days_ago.lt(60)),
        "first_slope": first.where(slope.eq(1)),
        "first_no_slope": first.where(slope.eq(0)),
        "slope": slope,
        "slope_first": slope.where(z.nyukyu_nth.eq(1)),
        "slope_later": slope.where(z.nyukyu_nth.ge(2)),
        "wood": z.cyb_course_wood,
        "inside": z.frame.le(2).where(z.frame.le(2) | z.frame.ge(7)),
        "layoff": z.previous_days_ago.ge(60).where(
            z.previous_days_ago.ge(60) | z.previous_days_ago.le(21)
        ),
    }
    return rule


def within(z, flag, market=False, extra=None):
    ok = np.isfinite(flag)
    if market:
        ok &= z.gap.notna().to_numpy()
    x = z.loc[ok].copy()
    x["flag"] = flag[ok]
    x = x[x.groupby("race_id").flag.transform("nunique").eq(2)]
    if x.race_id.nunique() < 30:
        return {}
    fields = ["gap"] if market else EVENTS
    for e in EVENTS:
        x[e] = x[e].to_numpy(float) - x["new_" + e]
    p = x.new_win
    rest = x.previous_days_ago
    control = pd.DataFrame(
        dict(
            p=p,
            logp=np.log(p),
            top=x.new_top2,
            show=x.new_place,
            age=x.age.clip(upper=8),
            starts=np.log1p(x.prior_starts_since_2017),
            rest=np.log1p(rest.fillna(0)),
            missing=rest.isna().astype(float),
            long=rest.ge(60).astype(float),
            short=rest.le(21).astype(float),
            idm=x.idm.fillna(0),
            missing_idm=x.idm.isna().astype(float),
        )
    )
    if extra:
        for f in extra:
            control[f] = x[f].fillna(0)
            control["missing_" + f] = x[f].isna().astype(float)
    raw = pd.concat([x[["flag"] + fields], control], axis=1)
    demean = raw - raw.groupby(x.race_id).transform("mean")
    a = demean[control.columns].to_numpy(float)
    b = demean[["flag"] + fields].to_numpy(float)
    res = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
    w, v = res[:, 0], res[:, 1:]
    if w @ w < 3:
        return {}
    coeff = w @ v / (w @ w)
    scores = w[:, None] * (v - w[:, None] * coeff)
    daily = pd.DataFrame(scores).groupby(x.race_date.to_numpy()).sum()
    se = (
        np.linalg.norm(daily, axis=0) / (w @ w) * np.sqrt(len(daily) / (len(daily) - 1))
    )
    result = {("market_" if market else "") + "races": x.race_id.nunique()}
    for e, val, err in zip(fields, coeff, se, strict=True):
        result.update({e: val, e + "_se": err})
    return result


def main():
    z, _ = data()
    rows = []
    for surface, x in z.groupby("surface"):
        rules = flags(x, surface)
        for label, mask in {
            "all": x.period.ge(0),
            "early": x.race_date.lt("2025-06-24"),
            "late": x.race_date.ge(CUT),
            "priced": x.gap.notna(),
            "unpriced": x.gap.isna(),
            **{str(i): x.period.eq(i) for i in range(6)},
        }.items():
            t = x[mask]
            q = arrays(t)
            for k, f in rules.items():
                flag = f[mask].to_numpy(float, na_value=np.nan)
                vals = contrast(q, flag)
                common = dict(surface=surface, feature=k, window=label)
                rows.append(dict(**common, method="strata", **vals))
                if label in ("all", "late"):
                    rows.append(
                        dict(
                            **common,
                            method="same_race",
                            **within(t, flag),
                            **within(t, flag, True),
                        )
                    )
                    if surface != "obstacle" and k in (
                        "paired_1",
                        "week_high",
                        "last_high",
                        "first",
                        "slope",
                    ):
                        extra = [
                            "chokyo_index",
                            "kyusha_index",
                            "cyb_workout_index",
                            "cyb_finish_index",
                            "ref_win",
                            "ref_place",
                            "jockey_win_rate",
                            "past_final_win_last",
                            "delta_idm",
                        ]
                        if k != "first":
                            extra += ["nyukyu_nth"]
                        if k != "slope":
                            extra += ["cyb_course_slope"]
                        if k != "week_high":
                            extra += ["cyb_week_before_index"]
                        if k != "last_high":
                            extra += ["cha_last_index"]
                        if k != "paired_1":
                            extra += ["paired_won", "paired_known"]
                        else:
                            extra += [
                                "cha_paired_age",
                                "cha_paired_kind",
                                "cha_work_kind",
                            ]
                        sample = t.assign(
                            paired_won=t.cha_paired_result.eq(1).astype(float),
                            paired_known=t.cha_paired_result.notna().astype(float),
                        )
                        rows.append(
                            dict(
                                **common,
                                method="same_race_extra",
                                **within(sample, flag, extra=extra),
                                **within(sample, flag, True, extra),
                            )
                        )
    table = pd.DataFrame(rows)
    path = DOC / "gap-research-focus.csv"
    table.to_csv(path, index=False, float_format="%.10g")
    c.write(
        OUT / "focus.json",
        c.seal(
            dict(
                result=c.file_sha(path),
                code=c.file_sha(Path(__file__)),
                source=c.file_sha(OUT / "analysis.json"),
            ),
            "focus_sha",
        ),
    )


if __name__ == "__main__":
    main()
