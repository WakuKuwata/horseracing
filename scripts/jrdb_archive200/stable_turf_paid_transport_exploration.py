"""Explore independently fitting third-place transfers on known JRDB form."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_rank_transport_study as transport

flat, c = transport.flat, transport.c
KEYS, HEADS = transport.KEYS, transport.HEADS
OUT = transport.OUT.with_name("stable-turf-paid-transport-exploration-20261203-v1")
GROUPS = {
    "readiness_only": ("readiness",),
    "course_only": ("course",),
    "interactions_only": ("interactions",),
    "combined_no_tails": ("course", "readiness", "interactions"),
}


def _shortlist(info):
    eligible = [
        (name, scope["2024-25"]["vs_adopted"])
        for name, scope in info.items()
        if all(x["vs_adopted"]["all_three_improved"] for x in scope.values())
    ]
    return min(eligible, key=lambda x: (sum(x[1]["delta"].values()), x[0]))[0]


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    paths = (Path(__file__).resolve(), Path(transport.__file__).resolve())
    pins = {str(p): c.file_sha(p) for p in paths}
    src = transport.reference._read(transport.OUT / "report.json", "report_sha", pins)
    selected = transport.reference._read(
        transport.OUT / "selection.json", "selection_sha", pins
    )
    enrolled = transport.reference._read(
        transport.OUT / "registration.json", "registration_sha", pins
    )
    panel, period, base, _, adopted, _ = transport.reference._load(pins)
    c.require(
        src["registration_sha"]
        == selected["registration_sha"]
        == enrolled["registration_sha"]
        and src["selection_sha"] == selected["selection_sha"]
        and enrolled["adopted_turf_sha"] == adopted["report_sha"]
        and src["same_day_jra_odds_in_input"] is False,
        "TURF_PAID_TRANSPORT_LINK",
    )
    first = _shortlist(src["development"])
    tape = flat.production._table(
        transport.OUT / "predictions.parquet", src["predictions_sha"], pins
    )
    use = np.isin(period, ("2024", "2025", "2026", "morning"))
    first_cols = [f"{first}:{head}" for head in HEADS]
    aligned = flat._join(panel.rows.loc[use, KEYS], tape, first_cols + ["period"])
    np.testing.assert_array_equal(aligned.period, period[use])
    candidate = base.copy()
    candidate[use, :2] = aligned[first_cols[:2]].to_numpy(float)
    design = transport._transport_basis(panel, base, transport._cards(panel, pins))
    sign = c.seal(
        {
            "inputs": pins,
            "adopted_turf_sha": adopted["report_sha"],
            "frozen_win_and_top2": first,
            "source_selection": "Prior study's minimum pooled sum of loss deltas among arms passing both individual development years",
            "hypotheses": GROUPS,
            "setups": transport.SETUPS,
            "same_day_jra_odds_in_input": False,
            "previously_evaluated_saved_am": True,
            "primary_morning_role": "exploratory: prior saved AM results prompted isolating the third boundary",
            "method": "Keep the first two signed transport boundaries exactly and refit the third with form, experience and pedigree alone",
        },
        "registration_sha",
    )
    store.write_json("registration.json", sign)
    models = {
        f"{group}-{rule}": candidate.copy()
        for group in GROUPS
        for rule in transport.SETUPS
    }
    models["freeze_paid3"] = candidate
    dates = panel.rows.race_date.to_numpy()
    fits = {}

    def generate(years):
        for anchor in (a for a in transport.FOLDS if a.year in years):
            start = anchor.isoformat()
            end = (
                f"{anchor.year}-07-01"
                if anchor.month == 1
                else f"{anchor.year + 1}-01-01"
            )
            train = (dates <= (anchor - timedelta(days=transport.LAG)).isoformat()) & (
                period != "morning"
            )
            test = (dates >= start) & (dates < end)
            past = flat.p.Panel(panel.rows.loc[train])
            fits[start] = {"through": str(past.days.max())}
            for group, members in GROUPS.items():
                trained = np.concatenate(
                    [design[key][train] for key in members], axis=2
                )
                unseen = np.concatenate([design[key][test] for key in members], axis=2)
                for rule, setup in transport.SETUPS.items():
                    name = f"{group}-{rule}"
                    coef = transport._fit(past, base[train], trained, setup)[2]
                    models[name][test, 2] = base[test, 2] + unseen[:, 2] @ coef
                    fits[start][name] = coef.tolist()
            print(start, len(past.days), "past races", flush=True)

    def score(scopes):
        out = {name: {} for name in models}
        for role, ids in scopes.items():
            mask = np.isin(period, ids)
            local = flat.p.Panel(panel.rows.loc[mask])
            for name, values in models.items():
                local.check(values[mask])
                out[name][role] = transport.evaluation._score(
                    local, base[mask], values[mask]
                )["vs_adopted"]
        return out

    generate((2024, 2025))
    dev = score({"2024": ("2024",), "2025": ("2025",), "2024-25": ("2024", "2025")})
    shortlist = [
        name
        for name, answer in dev.items()
        if all(x["all_three_improved"] for x in answer.values())
    ]
    selected = c.seal(
        {"registration_sha": sign["registration_sha"], "shortlist": shortlist},
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    generate((2026,))
    confirmation = score({"2026": ("2026",), "morning": ("morning",)})
    passed = [
        name
        for name in shortlist
        if all(x["all_three_improved"] for x in confirmation[name].values())
    ]
    result = panel.rows.loc[use, KEYS].assign(
        period=period[use],
        **{
            f"{name}:{head}": values[use, i]
            for name, values in {"baseline": base, **models}.items()
            for i, head in enumerate(HEADS)
        },
    )
    predictions = store.write_parquet("predictions.parquet", result)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": sign["registration_sha"],
                "selection_sha": selected["selection_sha"],
                "development": dev,
                "confirmation": confirmation,
                "fixed_anchors": fits,
                "exploratory_all_three": passed,
                "predictions_sha": c.file_sha(predictions),
                "same_day_jra_odds_in_input": False,
                "fresh_morning_holdout": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
