"""Project pre-race turf closing responses to historically observed race pace."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import turf_pressure_features as old

KEYS, RACE = old.KEYS, old.RACE
LAG, LOOKBACK, STARTS, PACE_HISTORY = 7, 720, 10, 730
RIVAL, GAIN, CLOSING, MATCH = EXTRA = (
    "turf_rival_forward_share",
    "turf_fast_pace_late_gain_response",
    "turf_fast_pace_closing_response",
    "turf_fast_pace_late_gain_x_today_pressure",
)
FIELDS = (*old.FORM_COLUMNS, "distance", "first_3f", "corner_4")


def _historical_pace(form, completed):
    """Compare each known race with course-distance races strictly before it."""
    grouping = [form.race_date, form.race_id]
    first = form.first_3f.where(completed & form.first_3f.between(27, 52))
    grouped = first.groupby(grouping, sort=False)
    race = form[RACE + ["distance"]].copy()
    race["seconds"] = grouped.transform("median").where(grouped.transform("count").ge(4))
    race = race.drop_duplicates(RACE).sort_values("race_date").copy()
    race["venue"] = race.race_id.str[4:6]
    race["pace"] = np.nan
    for _, course in race.groupby(["venue", "distance"], sort=False):
        course = course.loc[course.seconds.notna()]
        days = pd.to_datetime(course.race_date).to_numpy(dtype="datetime64[D]").astype(np.int64)
        values = course.seconds.to_numpy(dtype=float)
        lower = np.searchsorted(days, days - PACE_HISTORY, side="left")
        upper = np.searchsorted(days, days - LAG, side="right")
        strength = [
            np.clip(np.median(values[left:right]) - current, -1, 1) if right - left >= 12 else np.nan
            for left, right, current in zip(lower, upper, values, strict=True)
        ]
        race.loc[course.index, "pace"] = strength
    return race[RACE + ["pace"]]


def _past_events(form):
    group = [form.race_date, form.race_id]
    sizes = form.horse_number.groupby(group).transform("size")
    denom = sizes.sub(1).where(sizes.ge(2))
    completed = form.abnormal_code.eq(0) & form.finish_order.between(1, sizes)
    early = old._event_facts(form).early
    contender = completed & early.gt(.25)
    closing = form.last_3f.where(completed & form.last_3f.between(27, 52))
    by_race = closing.groupby(group, sort=False)
    n = by_race.transform("count")
    closing_rank = by_race.rank(method="average").sub(1).div(n.sub(1).where(n.ge(4)))
    late_gain = form.corner_4.sub(form.finish_order).div(denom).where(form.corner_4.between(1, sizes))
    facts = form[KEYS].assign(
        early=early,
        gain=late_gain.where(contender),
        closing=closing_rank.rsub(.5).where(contender),
    )
    return facts.merge(_historical_pace(form, completed), on=RACE, how="left", validate="many_to_one")


def _latest(query, history):
    facts = old.shared.flat._order(history)
    old.shared.c.require(not facts.duplicated(["horse_id","race_date"]).any(), "TURF_CLOSER_HISTORY_KEY")
    facts = facts.assign(seen=pd.to_datetime(facts.race_date))
    variables = ["seen", "pace", "gain", "closing"]
    moves = facts.groupby("horse_id", sort=False)[variables]
    wide = pd.concat([moves.shift(i).add_suffix(f"_{i}") for i in range(STARTS)], axis=1)
    known_from = facts.seen + pd.Timedelta(days=LAG)
    ledger = wide.assign(horse_id=facts.horse_id, effective_on=known_from)
    now = pd.to_datetime(query.race_date)
    matched = old.ability._asof(query, ledger, ["horse_id"], now)
    days = now.to_numpy(dtype="datetime64[ns]")[:, None]
    seen = matched[[f"seen_{i}" for i in range(STARTS)]].to_numpy(dtype="datetime64[ns]")
    in_time = (seen >= days - np.timedelta64(LOOKBACK,"D")) & (seen <= days - np.timedelta64(LAG,"D"))
    return {name: np.where(in_time, matched[[f"{name}_{i}" for i in range(STARTS)]].to_numpy(float, na_value=np.nan),
                            np.nan) for name in variables[1:]}


def _slope(tempo, performance):
    valid = np.isfinite(tempo) & np.isfinite(performance)
    n = valid.sum(axis=1)
    denom = np.maximum(n,1)[:,None]
    x = np.where(valid,tempo,0)
    y = np.where(valid,performance,0)
    x = np.where(valid,x - x.sum(axis=1,keepdims=True)/denom,0)
    y = np.where(valid,y - y.sum(axis=1,keepdims=True)/denom,0)
    variation = np.square(x).sum(axis=1)
    return np.where((n>=2) & (variation>1e-12), (x*y).sum(axis=1)/(1+variation), np.nan)


def project(turf, form):
    """Use completed prior races and forecast-race identities only."""
    past = _past_events(form)
    propensity = old._propensity(turf,past)
    share, _ = old._peer_context(turf,propensity)
    data = _latest(turf,past)
    gain = _slope(data["pace"],data["gain"])
    closing = _slope(data["pace"],data["closing"])
    return turf[KEYS].assign(**{RIVAL:share, GAIN:gain, CLOSING:closing, MATCH:gain*(share-.25)})


def add_features(training,pins):
    directory = old.shared.base.start.BACKFILL.RELEASE.parent
    manifest = old.shared.flat.production._doc(directory/"manifest.json","release_sha",pins)
    form = old.shared.flat._checked_file(directory/"form.parquet",manifest["files"]["form.parquet"],pins)
    script = Path(__file__).resolve()
    pins[str(script)] = old.shared.c.file_sha(script)
    turf = training.loc[training.track_code.eq(1),KEYS]
    begin = (pd.Timestamp(turf.race_date.min())-pd.Timedelta(days=LOOKBACK+PACE_HISTORY)).date().isoformat()
    end = (pd.Timestamp(turf.race_date.max())-pd.Timedelta(days=LAG)).date().isoformat()
    history = pd.read_parquet(form,columns=list(FIELDS),
        filters=[("track_code","=",1),("race_date",">=",begin),("race_date","<=",end)])
    projected = project(turf,history)
    enriched = old.shared.flat._order(training.merge(projected,on=KEYS,how="left",validate="one_to_one"))
    return enriched, {
        "source_sha":manifest["files"]["form.parquet"], "form_rows":len(history), "form_dates":[history.race_date.min(),history.race_date.max()],
        "first_available_lag_days":LAG, "forecast_rows":len(projected),
        "coverage":{name:int(projected[name].notna().sum()) for name in EXTRA}, "market_features":[],
    }
