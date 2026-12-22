"""Test year-aware JRDB class evidence using past within-horse transitions."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_surface_transition_neighbors as core
from . import stable_v12_dirt_collateral_form as collateral
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores
from . import stable_v7_feature_residual as fit

p, c, audit, KEYS, HEADS = core.p, core.c, core.audit, core.KEYS, core.HEADS
LONG = p.ROOT / "long-2007-20261108-v1"
TRACKS = {"turf": 1, "dirt": 2}
COLUMNS = ("joken_code", "grade_code")
FAMILIES = (
    "raw_class_change",
    "old_class_scale",
    "recent_class_scale",
    "class_scale_difference",
)
MODERN = int(np.datetime64("2019-01-01", "D").astype(int))


def _class_code(rows):
    joken = rows.joken_code.astype("string").fillna("").str.strip()
    grade = pd.to_numeric(rows.grade_code, errors="coerce").fillna(0).astype(int)
    acceptable = joken.str.fullmatch("[A-Z0-9]{2}")
    grade = grade.where(grade.between(1, 6) & joken.eq("OP"), 0)
    return joken.str.cat(grade.astype(str), sep="/").where(acceptable, "")


def _long_cards(pins):
    manifest = audit._sealed(LONG / "manifest.json", "manifest_sha", pins)
    frames = []
    for year in manifest["years"].values():
        evidence = year["files"]["features"]
        path = LONG / evidence["path"]
        c.require(c.file_sha(path) == evidence["sha256"], "CLASS_BRIDGE_RAW_MANIFEST")
        pins[str(path)] = evidence["sha256"]
        frames.append(pd.read_parquet(path, columns=[*KEYS, *COLUMNS]))
    return pd.concat(frames, ignore_index=True)


def _results(pins):
    path = baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"
    c.require(c.file_sha(path) == pins[str(path)], "CLASS_BRIDGE_RESULT_PIN")
    return pd.read_parquet(
        path, columns=[*KEYS, "track_code", "distance", "finish_order", "abnormal_code"]
    )


def _history(results, prior_cards):
    size = results.groupby(KEYS[:2], sort=False).race_id.transform("size")
    good = (
        results.finish_order.between(1, size)
        & size.ge(2)
        & ~results.abnormal_code.isin([3, 4])
    )
    quality = (0.5 - (results.finish_order - 1) / (size - 1).clip(lower=1)).where(good)
    fact = results.assign(quality=quality).merge(
        prior_cards, on=KEYS, how="left", validate="one_to_one"
    )
    return _facts(fact)


def _facts(fact):
    output = fact.assign(day=core._ordinal(fact.race_date), condition=_class_code(fact))
    return output.sort_values(
        ["horse_id", "race_date", "race_id"], kind="stable"
    ).reset_index(drop=True)


def _book(history):
    prev = history.groupby("horse_id", sort=False)[
        ["day", "track_code", "distance", "condition", "quality"]
    ].shift()
    valid = (
        history.track_code.eq(prev.track_code)
        & history.condition.ne(prev.condition)
        & history.condition.ne("")
        & prev.condition.ne("")
        & (history.day - prev.day).between(14, 150)
        & (history.distance - prev.distance).abs().le(350)
        & history.quality.notna()
        & prev.quality.notna()
    )
    rows = history.loc[valid, ["track_code", "day", "condition"]].assign(
        previous=prev.condition[valid],
        value=history.quality[valid] - prev.quality[valid],
    )
    reverse = rows.rename(
        columns={"condition": "previous", "previous": "condition"}
    ).assign(value=-rows.value)
    rows = pd.concat([rows, reverse]).sort_values("day", kind="stable")
    return {
        key: (x.day.to_numpy(), np.r_[0.0, np.cumsum(x.value.to_numpy())])
        for key, x in rows.groupby(["track_code", "previous", "condition"], sort=False)
    }


def _evidence(book, track, origin, target, day):
    key = track, origin, target
    if key not in book:
        return 0.0, 0.0, 0.0
    days, cumulative = book[key]
    historic, lo, hi = np.searchsorted(days, [MODERN, day - 1095, day - core.LAG + 1])
    historic = min(historic, hi)
    old = cumulative[historic] / (historic + 25.0)
    recent = (cumulative[hi] - cumulative[lo] + 25 * old) / (hi - lo + 25.0)
    return old, recent, float(np.log1p(hi - lo) / 5.0)


def _prior(card, history):
    facts = history.set_index("horse_id")[
        ["day", "track_code", "condition", "quality", "distance"]
    ].reset_index()
    target = _facts(card.assign(quality=np.nan)).set_index(KEYS)
    target = target.loc[card.set_index(KEYS).index].reset_index()
    lookup = {
        k: g[["day", "track_code", "condition", "quality", "distance"]].to_numpy()
        for k, g in facts.loc[facts.horse_id.isin(target.horse_id)].groupby(
            "horse_id", sort=False
        )
    }
    for i, row in enumerate(target.itertuples(index=False)):
        records = lookup.get(row.horse_id)
        if records is None:
            continue
        end = np.searchsorted(records[:, 0], row.day - core.LAG + 1)
        eligible = records[max(0, end - 10) : end]
        candidates = eligible[
            (eligible[:, 1] == row.track_code)
            & (eligible[:, 2] != "")
            & (np.abs(eligible[:, 4] - row.distance) <= 350)
            & (row.day - eligible[:, 0] <= 270)
        ]
        if len(candidates) and row.condition:
            yield i, row, candidates[-1]


def _design(panel, card, history, book):
    output = np.zeros((len(card), 10))
    used = np.zeros(len(card), bool)
    c.require(cards_equal(card, panel.rows), "CLASS_BRIDGE_CARD_MISMATCH")
    for i, row, earlier in _prior(card, history):
        day, track, condition, quality, distance = earlier
        changed = condition != row.condition
        used[i] = changed
        quality = float(quality) if np.isfinite(quality) else 0.0
        old, recent, support = _evidence(book, track, condition, row.condition, row.day)
        output[i] = (
            quality,
            changed,
            float(row.condition.startswith("OP/")) - float(condition.startswith("OP/")),
            np.clip((row.distance - distance) / 350, -1, 1),
            old,
            old * quality,
            recent,
            recent * quality,
            (recent - old) * support,
            np.exp(-(row.day - day) / 90) * (recent - old),
        )
    norm = core._center(panel, output)
    return dict(
        zip(
            FAMILIES,
            (norm[:, :4], norm[:, :6], norm[:, [0, 1, 2, 3, 6, 7]], norm),
            strict=True,
        )
    ), used


def cards_equal(card, labels):
    return np.array_equal(card[KEYS].to_numpy(object), labels[KEYS].to_numpy(object))


def _build(pins):
    flat, _, panels = baseline._baselines(pins)
    source = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(source) == pins[str(source)], "CLASS_BRIDGE_CARD_PIN")
    cols = [*KEYS, "track_code", "distance", *COLUMNS]
    cards = pd.read_parquet(source, columns=cols)
    history = _history(_results(pins), _long_cards(pins))
    track_book = _book(history)
    by_surface = {}
    for surface in TRACKS:
        by_surface[surface] = {}
        for name in ("2024", "2025", "2026", "morning"):
            if name == "morning":
                panel, card, added, receipts = morning.load(surface, pins)
                x, used = {name: [] for name in FAMILIES}, []
                for stamp, raw in card.groupby("race_date", sort=False):
                    day = date.fromisoformat(stamp)
                    cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
                    members = publisher._recent(day - timedelta(days=core.LAG), cutoff)
                    c.require(
                        [publisher.morning.reference(m) for m in members]
                        == receipts[stamp]["formal_sed"],
                        "CLASS_BRIDGE_SAVED_SED",
                    )
                    recent_rows = [
                        collateral._formal(member).merge(
                            publisher._result_fields(member)[0][
                                [*KEYS, "abnormal_code"]
                            ],
                            on=KEYS,
                            validate="one_to_one",
                        )
                        for member in members
                    ]
                    if recent_rows:
                        recent = pd.concat(recent_rows)
                        extension = _history(
                            recent.drop(columns=list(COLUMNS)),
                            recent[[*KEYS, *COLUMNS]],
                        )
                        local = pd.concat(
                            [history, extension], ignore_index=True
                        ).sort_values(["horse_id", "day", "race_id"], kind="stable")
                        c.require(
                            not local.duplicated(KEYS).any(),
                            "CLASS_BRIDGE_RECENT_DUPLICATE",
                        )
                        book = _book(local)
                    else:
                        local, book = history, track_book
                    group = scores._subset(panel, panel.days == stamp)
                    part, scope = _design(group, raw[cols], local, book)
                    disturbed = raw.assign(win_odds=1.01, place_odds=998.0)
                    other, other_scope = _design(group, disturbed[cols], local, book)
                    for family in FAMILIES:
                        np.testing.assert_array_equal(part[family], other[family])
                    np.testing.assert_array_equal(scope, other_scope)
                    for family in FAMILIES:
                        x[family].append(part[family])
                    used.append(scope)
                x = {k: np.vstack(v) for k, v in x.items()}
                scope = np.concatenate(used)
                extra = {"morning_original": ~added, "morning_additional": added}
            else:
                panel = panels[surface][name]
                form = panel.rows[KEYS].merge(
                    cards, on=KEYS, validate="one_to_one", how="left"
                )
                x, scope = _design(panel, form, history, track_book)
                extra = {}
            flags = {"transition": np.logical_or.reduceat(scope, panel.starts), **extra}
            by_surface[surface][name] = core.Period(panel, x, flags)
    return flat, by_surface


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    flat, panels = _build(pins)
    rules = {
        c.digest(rule): rule
        for rule in (
            dict(family=f, penalty=r, share=a, scope=s)
            for f, r, a, s in product(
                FAMILIES, (0.025, 0.15), (0.20, 0.50, 0.80), ("all", "supported")
            )
        )
    }
    registered = c.seal(
        {
            "settings": rules,
            "fit": "2024 H1",
            "selection": "2024 H2",
            "source_sha": pins,
            "v12_release_sha": flat["release_sha"],
            "same_day_odds_used": False,
            "class_scale": "Earlier finishing percentage paired within a horse, same surface and similar distance. Fixed pre-2019 and rolling 3-year estimates with 7-day cutoff. Associations, not causal estimates.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    results = {}
    for surface, periods in panels.items():
        dev = periods["2024"]
        fit_races = dev.panel.days < core.CUT
        train = scores._subset(dev.panel, fit_races)
        model = {
            (key, r): fit._fit(train, x[fit_races[dev.panel.races]], r)
            for (key, x), r in product(dev.design.items(), (0.025, 0.15))
        }
        reviewed = {
            k: scores._score(dev.panel, q, ~fit_races)
            for k, q in core._predict(dev, rules, model)
        }
        chosen = {
            min(
                (k for k in rules if rules[k]["family"] == f),
                key=lambda k: (reviewed[k]["worst_relative"], k),
            )
            for f in FAMILIES
        }
        frozen = {k: rules[k] for k in sorted(chosen)}
        selection = c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "choices": frozen,
                "development": reviewed,
                "coefficients": {
                    f"{f}:{r}": x.tolist() for (f, r), x in sorted(model.items())
                },
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        checks = {}
        vectors = []
        for tag in ("2025", "2026", "morning"):
            data = periods[tag]
            panel = data.panel
            masks = {tag: np.ones(len(panel.sizes), bool), **data.flags}
            for k, q in core._predict(data, frozen, model):
                for label, mask in masks.items():
                    name = f"{tag}_class_transition" if label == "transition" else label
                    checks.setdefault(name, {})[k] = scores._score(
                        panel, q, mask, detail=True
                    )
                if tag == "morning":
                    row = panel.rows[KEYS].assign(candidate=k)
                    for j, head in enumerate(HEADS):
                        row[f"incumbent_{head}"] = panel.p[:, j]
                        row[f"candidate_{head}"] = q[:, j]
                    vectors.append(row)
        path = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
        )
        passing = [
            k
            for k in frozen
            if all(
                max(checks[x][k]["delta"].values()) < 0
                for x in (
                    "2025",
                    "2026",
                    "morning",
                    "morning_original",
                    "morning_additional",
                )
            )
        ]
        results[surface] = {
            "screened": len(rules),
            "selection_sha": selection["selection_sha"],
            "frozen": frozen,
            "holdouts": checks,
            "passing_main_groups": passing,
            "morning_vectors_sha": c.file_sha(path),
        }
        print(surface, len(rules), len(passing), flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "results": results,
                "v12_release_sha": flat["release_sha"],
                "source_sha": pins,
                "registration_sha": registered["registration_sha"],
                "same_day_odds_used": False,
                "morning_synthetic_quotes_invariant": True,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
