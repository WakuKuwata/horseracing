"""Reconcile the exact starter census with the current turf v3 prediction inputs."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import refine_stable_features as context
from . import stable_recent_card_backfill as backfill
from . import stable_turf_v3_campaign as prior

c, flat, train, admitted = prior.c, prior.flat, prior.train, prior.admitted
publisher, ability, odds, morning = (
    backfill.publisher,
    backfill.ability,
    backfill.odds,
    backfill.morning,
)
old, rival = prior.old, prior.history.locked.rival
KEYS, HEADS, LABELS = prior.KEYS, prior.HEADS, prior.LABELS
ROOT = prior.OUT.parent
LEDGER = ROOT / "stable-three-year-official-races-20261204-v1"
OUT = ROOT / "stable-turf-three-year-inputs-20261204-v2"
CARD = list(
    dict.fromkeys(
        (
            *prior.CARD,
            "carried_weight",
            "form_finish_frac_last",
            "form_finish_frac_mean3",
            "form_first3f_frac_last",
            "form_first3f_frac_mean3",
            "form_time_gap_km_last",
            "form_time_gap_km_mean3",
            "form_last3f_frac_last",
            "form_last3f_frac_mean3",
            "form_early_pos_frac_last",
            "form_finish_gain_frac_last",
            "rest_log",
            "idm",
            "cyb_finish_index",
            "workout_available_share",
            "form_last_same_surface",
            "course_surface_finish",
            "band_surface_finish",
            "course_surface_count",
            "last5_finish_trend",
            "last5_clock_trend",
            "past_status_share",
            "relative_late_rank",
        )
    )
)


def _complete_keys(prediction, roster):
    both = roster[KEYS].merge(
        prediction[KEYS], how="inner", on=KEYS, validate="one_to_one"
    )
    size = both.groupby("race_id").size()
    actual = roster.groupby("race_id").size()
    quoted = prediction.groupby("race_id").size()
    eligible = size.index[
        size.eq(actual.reindex(size.index)) & size.eq(quoted.reindex(size.index))
    ]
    return set(eligible)


def _older_card(panel, role, pins):
    book = flat.SOURCE / (
        "features.parquet"
        if role == "archive"
        else "morning-replay/morning-features.parquet"
    )
    if role == "archive":
        reg = flat.production._doc(
            flat.SOURCE / "registration.json", "registration_sha", pins
        )
        sha = reg["sources"][str(book)]
    else:
        reg = flat.production._doc(
            book.with_name("morning-inputs.json"), "morning_sha", pins
        )
        sha = reg["files"][book.name]["sha256"]
    raw = pd.read_parquet(
        flat._checked_file(book, sha, pins),
        columns=[*KEYS, *CARD],
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", str(panel.rows.race_date.min())),
        ],
    )
    return flat._join(panel.rows[KEYS], raw, CARD)


def _subset(cards, roster):
    result = cards.loc[cards.race_id.isin(roster.race_id)].merge(
        roster[KEYS], on=KEYS, how="inner", validate="one_to_one"
    )
    c.require(len(result) == len(roster), "TURF_THREE_YEAR_REVISED_MISSING_STARTER")
    return flat._order(
        result.assign(
            entry_status="started",
            field_size=result.groupby("race_id").horse_id.transform("size"),
        )
    )


def _batch_core(cards, archive):
    """Vectorized D−7 history projection for archive-revised cards only."""
    last = date.fromisoformat(cards.race_date.max())
    (form, prices), recent = archive.official_history(last)
    entrants = set(cards.horse_id)
    active_form = form.loc[
        form.race_id.isin(form.loc[form.horse_id.isin(entrants), "race_id"])
    ]
    active_prices = prices.loc[
        prices.race_id.isin(prices.loc[prices.horse_id.isin(entrants), "race_id"])
    ]
    earlier = archive.previous.loc[archive.previous.horse_id.isin(entrants)].copy()
    if recent:
        late = []
        for member in recent:
            late.extend(
                (member.day.isoformat(), *keys, *result)
                for keys, result in publisher._previous_rows(member, entrants).items()
            )
        extra = pd.DataFrame(late, columns=earlier.columns)
        earlier = pd.concat((earlier, extra), ignore_index=True)
    outcome_label = "status" if "status" in earlier else "result_status"
    rank = "rank" if "rank" in earlier else "finish_order"
    eligible = earlier[outcome_label].isin(("finished", "stopped", "disqualified"))
    earlier = earlier.loc[eligible].sort_values(
        ["race_date", "race_id", "horse_number"], kind="stable"
    )
    recent_finish = earlier[rank].le(3).fillna(False).astype(float)
    three = (
        recent_finish.groupby(earlier.horse_id, sort=False)
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(0)
    )
    earlier = earlier.assign(
        effective_on=pd.to_datetime(earlier.race_date) + pd.Timedelta(days=ability.LAG),
        last_observed=pd.to_datetime(earlier.race_date),
        previous_finish_order=earlier[rank],
        previous_top3_rate_last3_observed=three.reindex(earlier.index),
    )
    calendar = pd.to_datetime(cards.race_date)
    lag = ability._asof(
        cards,
        earlier[
            [
                "horse_id",
                "effective_on",
                "last_observed",
                "previous_finish_order",
                "previous_top3_rate_last3_observed",
            ]
        ],
        ["horse_id"],
        calendar,
    )
    lag["previous_days_ago"] = (calendar - lag.pop("last_observed")).dt.days
    for name, dtype in morning.FEATURES_BY_SOURCE["SED"].items():
        cards[name] = lag[name].astype(dtype)
    overall, by_surface = ability.form_history(active_form)
    cards = ability.attach_form(
        cards,
        overall.loc[overall.horse_id.isin(entrants)],
        by_surface.loc[by_surface.horse_id.isin(entrants)],
    )
    cards = odds._join_history(cards, odds._past_odds(active_prices))
    for name, col in zip(("ref_win", "ref_place"), publisher.REF_FIELDS, strict=True):
        cards[name] = odds._log_share(cards[col], cards.race_id)
    for name, col in publisher.loop.PEERS.items():
        cards[name] = cards[col] - cards.groupby("race_id", sort=False)[col].transform(
            "median"
        )
    return _extend(cards, form)


def _extend(cards, form):
    entrants = form.horse_id.isin(cards.horse_id)
    subset = form.loc[form.race_id.isin(form.loc[entrants, "race_id"])].copy()
    subset["win"] = subset.finish_order.eq(1)
    cards = context._field_context(cards)
    cards = cards.assign(distance_band=context._band(cards.distance))
    cards = context._horse_history(cards, subset)
    cards = cards.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(cards, form).T, strict=True))
    )
    min_day = (
        date.fromisoformat(cards.race_date.min()) - pd.Timedelta(days=600)
    ).isoformat()
    return rival._project(cards, form.loc[form.race_date.ge(min_day)])


def _refit_prediction(cards, third, pins):
    for col in set(CARD) - set(cards.columns):
        cards[col] = np.nan
    read = flat.production._doc
    earlier = old.reference.meta.earlier.OUT
    previous = read(earlier / "report.json", "report_sha", pins)
    recent = read(rival.OUT / "report.json", "report_sha", pins)
    _, _, layers = admitted._proof(pins, admitted.policy())
    layer = layers[0][0]
    result = []
    starts = np.char.add(
        cards.race_date.str[:4].to_numpy(str),
        np.where(cards.race_date.str[5:7].lt("07"), "-01-01", "-07-01"),
    )
    for anchor in np.unique(starts):
        index = starts == anchor
        target = flat._order(cards.loc[index])
        archive, references = (
            (earlier, previous["fits"][0 if anchor.endswith("-01-01") else 1])
            if anchor.startswith("2023")
            else (rival.OUT, recent["fits"][anchor])
        )
        compared = []
        for branch in admitted.original.STREAMS:
            model_files = {
                Path(name).name: flat._checked_file(archive / name, sha, pins)
                for name, sha in references[branch].items()
            }
            model = lgb.Booster(model_file=str(model_files["model.txt"]))
            spec = c.read(model_files["model-inputs.json"])
            predicted = flat._predict(model, target, spec)[HEADS].to_numpy(float)
            mutated = target.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
            np.testing.assert_array_equal(
                predicted, flat._predict(model, mutated, spec)[HEADS].to_numpy(float)
            )
            compared.append(predicted)
        old_base = admitted.original._compose(*compared)
        old_fit = third["anchor_fits"][anchor][
            f"{layer['feature_family']}-{layer['ridge']}"
        ]
        weighted = admitted._apply(target, old_base, [{**layer, "weights": old_fit}])
        result.append(
            target[[*KEYS, *CARD]].assign(**dict(zip(HEADS, weighted.T, strict=True)))
        )
    return flat._order(pd.concat(result, ignore_index=True))


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, backfill.__file__, prior.__file__)
    }
    official = flat.production._doc(LEDGER / "report.json", "report_sha", pins)
    line_map = {
        kind: flat.production._table(
            LEDGER / f"{kind}.parquet", official["files"][f"{kind}.parquet"], pins
        )
        for kind in ("races", "runners")
    }
    census = line_map["races"].loc[lambda table: table.track_code.eq(1)]
    roster = flat._order(
        line_map["runners"].loc[
            lambda table: table.track_code.eq(1) & table.win.notna()
        ]
    )
    totals = census.race_id.map(roster.groupby("race_id").size())
    c.require(
        totals.eq(census.started_count).all(), "TURF_THREE_YEAR_OFFICIAL_STARTER_COUNT"
    )
    adopted, third = prior._adopted(pins)
    archive, _, _ = prior._source(pins, third, "archive")
    observed, _, _ = prior._source(pins, third, "morning")
    trusted, warm = [], None
    for panel, label in (
        (archive, "signed_revised_archive"),
        (observed, "saved_morning_original"),
    ):
        matched = _complete_keys(panel.rows, roster)
        cards = _older_card(panel, "archive" if panel is archive else "morning", pins)
        forecast = cards.assign(
            **dict(zip(HEADS, panel.p.T, strict=True)), source=label
        )
        trusted.append(forecast.loc[forecast.race_id.isin(matched)])
        if panel is archive:
            warm = panel.rows.loc[
                panel.rows.race_date.lt(official["period"]["start"]), [*KEYS, *LABELS]
            ]
            warm = flat._join(warm, forecast, [*CARD, *HEADS, "source"])
    trusted = pd.concat(trusted, ignore_index=True)
    missing = roster.loc[~roster.race_id.isin(trusted.race_id)]
    recovery = backfill.Archive(pins, date.fromisoformat(official["period"]["start"]))
    separate, archive_rows, lost = [], [], []
    for stamp, group in missing.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        if stamp in recovery.saved:
            exact, form, role = recovery.project(day)
            found = _complete_keys(exact, group)
            for race in group.loc[~group.race_id.isin(found), "race_id"].unique():
                wanted = group.loc[group.race_id.eq(race)]
                try:
                    archive_rows.append(
                        _subset(exact, wanted)[list(morning.ROW_DTYPES)]
                    )
                except (OSError, ValueError, RuntimeError, TypeError, KeyError) as err:
                    lost.append(
                        {"race_id": race, "race_date": stamp, "reason": str(err)}
                    )
            if found:
                separate.append(
                    _refit_prediction(
                        _extend(exact.loc[exact.race_id.isin(found)], form), third, pins
                    ).assign(source=role)
                )
        else:
            try:
                card = recovery._retrospective_cards(day)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as err:
                lost.extend(
                    {"race_id": race, "race_date": stamp, "reason": str(err)}
                    for race in group.race_id.unique()
                )
                continue
            for race, field in group.groupby("race_id", sort=False):
                try:
                    archive_rows.append(_subset(card, field))
                except (OSError, ValueError, RuntimeError, TypeError, KeyError) as err:
                    lost.append(
                        {"race_id": race, "race_date": stamp, "reason": str(err)}
                    )
    if archive_rows:
        cards = flat._order(pd.concat(archive_rows, ignore_index=True))
        projected = _batch_core(cards, recovery)
        # Optional pedigree or human support columns exist in earlier signed cards.
        # Added races do not use these unavailable keys as filled-in evidence.
        for col in set(CARD) - set(projected.columns):
            projected[col] = np.nan
        separate.append(
            _refit_prediction(projected, third, pins).assign(
                source="historical_final_starter_reconstruction"
            )
        )
    output = flat._order(pd.concat([trusted, *separate], ignore_index=True))
    c.require(not output.duplicated(KEYS).any(), "TURF_THREE_YEAR_DUPLICATE_FORECASTS")
    joined = flat._join(
        roster.loc[roster.race_id.isin(output.race_id), [*KEYS, *LABELS]],
        output,
        [*CARD, *HEADS, "source"],
    )
    tape = store.write_parquet("all-targets.parquet", joined)
    start = store.write_parquet("training-warmup.parquet", warm)
    evidence = store.write_json("late-source-receipts.json", recovery.traces)
    matched = int(joined.race_id.nunique())
    c.require(
        matched + len(lost) == len(census), "TURF_THREE_YEAR_COVERAGE_UNEXPLAINED"
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "inputs": pins,
                "v3_model_sha": adopted["report_sha"],
                "official_races_sha": official["report_sha"],
                "period": official["period"],
                "expected": len(census),
                "matched": matched,
                "missing": lost,
                "dead_heats": int(census.dead_heat.sum()),
                "no_same_day_odds_predictors": True,
                "source_race_counts": {
                    str(k): int(v)
                    for k, v in joined.groupby("source").race_id.nunique().items()
                },
                "files": {
                    path.name: c.file_sha(path) for path in (tape, start, evidence)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
