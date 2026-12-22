"""Test past-only race-level trust in the frozen conditional turf challengers."""

from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_blend_conditional_heads as heads

OUT = heads.OUT.with_name("stable-turf-blend-conditional-gates-20261203-v2")
METHODS = ("conditional_context", "balanced_paid_context")
GATES = (
    "field_size",
    "leader_strength",
    "challenger_disagreement",
    "field_size_and_leader",
)
WEIGHTS = (0, 0.2, 0.4, 0.6, 0.8, 1)


def _groups(panel, baseline, challenger, gate):
    sizes = np.digitize(panel.sizes, (11, 15))
    marker = np.maximum.reduceat(baseline[:, 0], panel.starts)
    favorite = np.digitize(marker, (0.24, 0.37))
    if gate == "field_size":
        return sizes
    if gate == "leader_strength":
        return favorite
    if gate == "field_size_and_leader":
        return sizes * 3 + favorite
    average = np.add.reduceat(
        np.mean(np.abs(challenger - baseline), axis=1), panel.starts
    )
    return np.digitize(average / panel.sizes, (0.003, 0.007))


def _events(panel, prob):
    return heads.flat.comparison._vector_scores(panel, prob)


def _fit(panel, base, shifted, groups, available):
    """Choose local shrinkage by the largest normalized loss change."""
    metrics = heads.flat.comparison.METRICS
    series = [_events(panel, base + weight * (shifted - base)) for weight in WEIGHTS]

    def best(mask, pooled):
        v0 = np.array([series[0][metric][0][mask].sum() for metric in metrics])
        denominator = np.maximum(v0, 1e-12)
        values = np.array(
            [[s[metric][0][mask].sum() for metric in metrics] for s in series]
        )
        effects = (values - v0[None, :]) / denominator[None, :]
        prior = 0 if pooled is None else 0.001 * np.square(np.asarray(WEIGHTS) - pooled)
        return WEIGHTS[int(np.argmin(effects.max(axis=1) + prior))]

    overall = best(available, None)
    options = {}
    for group in np.unique(groups):
        use = available & (groups == group)
        options[int(group)] = best(use, overall) if use.sum() >= 75 else overall
    return options


@threadpool_limits.wrap(limits=1)
def run():
    c, flat = heads.c, heads.flat
    pins = {str(Path(__file__).resolve()): c.file_sha(Path(__file__))}
    parent = heads._read(heads.OUT / "report.json", "report_sha", pins)
    registered = heads._read(heads.OUT / "registration.json", "registration_sha", pins)
    tape = flat.production._table(
        heads.OUT / "predictions.parquet", parent["predictions_sha"], pins
    )
    panel, period, base, streams, adopted, v16 = heads._load(pins)
    c.require(
        parent["registration_sha"] == registered["registration_sha"]
        and registered["adopted_turf_sha"] == adopted["report_sha"],
        "CONDITIONAL_GATE_SOURCE",
    )
    source = c.seal(
        {
            "pins": pins,
            "methods": METHODS,
            "groups": GATES,
            "possible_weights": WEIGHTS,
            "preselection": "2024 fit, 2025 validation and selection; 2024–2025 fit through Dec 24, 2026 and 09:00 confirmation",
            "same_day_jra_odds_in_input": False,
            "training_parent_sha": parent["report_sha"],
            "v16": v16,
            "chronological_adopted_sha": adopted["report_sha"],
        },
        "registration_sha",
    )
    store = ArtifactStore(OUT)
    store.write_json("registration.json", source)
    values = {k: base.copy() for k in METHODS}
    days = panel.rows.race_date.to_numpy()
    for anchor in heads.FOLDS:
        cutoff = anchor.isoformat()
        end = (
            f"{anchor.year}-07-01" if anchor.month == 1 else f"{anchor.year + 1}-01-01"
        )
        take = (days >= cutoff) & (days < end)
        data = flat.p.Panel(
            panel.rows.loc[take].assign(
                **dict(zip(heads.HEADS, base[take].T, strict=True))
            )
        )
        _, hit, design = heads._inputs(data, base[take], [p[take] for p in streams])
        for name in METHODS:
            coef = np.asarray(parent["fixed_anchors"][cutoff][name])
            n = coef.shape[1]
            if name.startswith("conditional"):
                candidate = heads._conditional_predict(data, hit, design, coef)
            else:
                candidate = data._balanced(
                    np.einsum("nkd,kd->nk", design[:, :, :n], coef)
                )
            values[name][take] = base[take] + 0.5 * (candidate - base[take])
    in_2026 = days >= "2026-01-01"
    for name in METHODS:
        cols = [f"{name}-0.5:{head}" for head in heads.HEADS]
        parity = flat._join(panel.rows.loc[in_2026, heads.KEYS], tape, cols)
        np.testing.assert_array_equal(
            values[name][in_2026], parity[cols].to_numpy(float)
        )
    experiment = {}
    cohort_2024 = (panel.days >= "2024-01-01") & (panel.days <= "2024-12-24")
    cohort_both = (panel.days >= "2024-01-01") & (panel.days <= "2025-12-24")

    def apply(name, gate, mask, training):
        groups = _groups(panel, base, values[name], gate)
        score = _fit(panel, base, values[name], groups, training)
        w = np.array([score[x] for x in groups])[panel.races][mask, None]
        return base[mask] + w * (values[name][mask] - base[mask]), score

    def score(mask, forecast):
        sample = flat.p.Panel(panel.rows.loc[mask])
        sample.check(forecast)
        return flat.comparison._summary(
            {"eval": heads._observe(sample, forecast, base[mask])}, ("eval",)
        )

    shortlist = []
    check = period == "2025"
    for method in METHODS:
        for gate in GATES:
            name = f"{method}/{gate}"
            forecast, weights = apply(method, gate, check, cohort_2024)
            result = score(check, forecast)
            experiment[name] = {
                "2025_validation": result,
                "weights_from_2024": {str(k): v for k, v in weights.items()},
            }
            if result["all_three_improved"]:
                shortlist.append(name)
    selected = c.seal(
        {
            "registration_sha": source["registration_sha"],
            "validated_in_2025": shortlist,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    for label in experiment:
        method, gate = label.split("/")
        for role in ("2026", "morning"):
            check = period == role
            forecast, weights = apply(method, gate, check, cohort_both)
            experiment[label][role] = score(check, forecast)
            experiment[label]["weights_from_2024_2025"] = {
                str(k): v for k, v in weights.items()
            }
    accepted = [
        label
        for label in shortlist
        if all(experiment[label][p]["all_three_improved"] for p in ("2026", "morning"))
    ]
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": source["registration_sha"],
                "selection_sha": selected["selection_sha"],
                "tested": experiment,
                "qualified": accepted,
                "same_day_jra_odds_in_input": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
