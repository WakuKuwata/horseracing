"""Test a consensus among independently trained dirt specialists."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_seasonal_update_gates as gates

t, d, a, s, c, cal, mix, common = (
    gates.t,
    gates.d,
    gates.a,
    gates.mix.s,
    gates.c,
    gates.cal,
    gates.mix,
    gates.common,
)
V5, FIXED, PRED, METRICS = gates.V5, gates.FIXED, gates.PRED, gates.METRICS
ALTERNATIVES = ("sparse_history", "full_field_third")
NAMES = ("preceding_season", *ALTERNATIVES)
ALTERNATE_STUDY = mix.release.STUDIES / "stable-dirt-training-robustness-20261201-v1"
FAMILIES = (
    "probability_mean",
    "latent_mean",
    "probability_median_committee",
    "latent_median_committee",
)


def _rules():
    records = []
    for method in FAMILIES[:2]:
        for weights in product(
            (0.0625, 0.125, 0.25),
            (0.0, 0.0625, 0.125, 0.25),
            (0.0, 0.0625, 0.125, 0.25),
        ):
            if any(weights[1:]) and sum(weights) <= 0.5:
                records.append({"family": method, "shares": list(weights)})
    for method in FAMILIES[2:]:
        for share in (0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5):
            records.append({"family": method, "shares": [share]})
    return [{**r, "id": common.digest(r)} for r in records]


def _cohort(base, batch, full, expected):
    period, rows, anchors, targets = batch
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    bands = d._fields(rows, sizes)
    days = rows.race_date.to_numpy()[starts]
    mix_weight = np.repeat(np.where(bands["short"], 0.25, 0.5), sizes)[:, None]
    v5 = anchors[V5]
    candidates = np.stack([v5, *(full[k] for k in NAMES)])
    experts = base + (candidates - base) / mix_weight
    latent = np.log(np.maximum(experts[:, :, 0], 1e-300)) * s.TEMPERATURES[0]
    latent -= np.repeat(np.add.reduceat(latent, starts, axis=1) / sizes, sizes, axis=1)
    for score, expert in zip(latent, experts, strict=True):
        c.REQUIRE(
            np.allclose(
                s._compose("joint", score, (), sizes), expert, atol=2e-10, rtol=0
            ),
            "DIRT_EXPERT_NATIVE_MARGINALS_CHANGED",
        )
    controls = {key: a._events(rows, p, labels) for key, p in anchors.items()}
    benchmark = {key: d._summaries(ev, bands) for key, ev in controls.items()}
    for origin, saved in (
        (benchmark[V5], targets[V5]),
        (benchmark[FIXED], targets[FIXED]),
        (d._summaries(a._events(rows, base, labels), bands), expected),
    ):
        c.REQUIRE(
            all(
                scores["races"] == saved[band]["races"]
                and all(abs(scores[k] - saved[band][k]) <= 1e-12 for k in METRICS)
                for band, scores in origin.items()
            ),
            "DIRT_EXPERT_COHORT_SCORE_CHANGED",
        )
    return (
        period,
        rows,
        labels,
        sizes,
        starts,
        days,
        bands,
        anchors,
        controls,
        benchmark,
        experts,
        latent,
        mix_weight,
    )


def _evaluate(environment, rules, store, *, development):
    (
        period,
        rows,
        labels,
        sizes,
        starts,
        days,
        bands,
        anchors,
        controls,
        benchmark,
        experts,
        latent,
        w,
    ) = environment
    old, changes = latent[0], latent[1:] - latent[0]
    native, increments = experts[0], experts[1:] - experts[0]
    center = np.median(latent[1:], axis=0)
    effect = s._compose("joint", center, (), sizes) - native
    trials, forecasts = [], {}
    for rule in rules:
        family, strength = rule["family"], np.asarray(rule["shares"])
        if family == "probability_mean":
            change = (strength[:, None, None] * increments).sum(axis=0)
        elif family == "latent_mean":
            score = old + (strength[:, None] * changes).sum(axis=0)
            change = s._compose("joint", score, (), sizes) - native
        elif family == "probability_median_committee":
            change = strength[0] * effect
        else:
            score = old + strength[0] * (center - old)
            change = s._compose("joint", score, (), sizes) - native
        p = anchors[V5] + w * change
        c.REQUIRE(
            np.isfinite(p).all()
            and p.min() >= -1e-12
            and p.max() <= 1 + 1e-12
            and (np.diff(p, axis=1) >= -1e-12).all()
            and np.allclose(
                np.add.reduceat(p, starts, axis=0), [1, 2, 3], atol=1e-10, rtol=0
            ),
            "DIRT_EXPERT_COMPOSITION_INVALID",
        )
        val = a._events(rows, p, labels)
        scores = d._summaries(val, bands)
        delta = {
            key: t.ctx._all_deltas(scores, values) for key, values in benchmark.items()
        }
        overall = max(
            delta[key]["all_dirt"][metric] / benchmark[key]["all_dirt"][metric]
            for key, metric in product((V5, FIXED), METRICS)
        )
        guard = max(
            overall,
            *(delta[FIXED]["long"][m] / benchmark[FIXED]["long"][m] for m in METRICS),
            delta[FIXED]["middle"]["top2_brier"]
            / benchmark[FIXED]["middle"]["top2_brier"],
        )
        result = {
            **rule,
            "metrics": scores,
            "delta": delta,
            "overall": overall,
            "guarded": guard,
            "prediction_sha256": c._hash(p),
        }
        if not development:
            result["paired_day95"] = {
                k: {
                    name: d._paired(val, v, mask, days)
                    for name, mask in bands.items()
                    if mask.any()
                }
                for k, v in controls.items()
            }
            if period == "morning":
                result["leave_one_day_out"] = cal._omit_a_day(val, controls, days)
            forecasts.update({f"{rule['id']}_{n}": p[:, j] for j, n in enumerate(PRED)})
        trials.append(result)
    if forecasts:
        store.write_parquet(
            f"{period}/predictions.parquet", rows[c.KEYS].assign(**forecasts)
        )
    record = {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": benchmark,
        "rules": trials,
    }
    store.write_json(f"{period}/results.json", record)
    print(period, len(sizes), "races", len(trials), "rules", flush=True)
    return record


def _base(period, rows, refs, detail):
    if period == "2025":
        path = c.serving.refined_release_path(mix.release.ROOT)
        record = c._sealed(path, "release_sha")
        year, batch = next(c.historic_batches(path, record, refs))
        c.REQUIRE(year == 2025, "DIRT_EXPERT_2025_BASE_CHANGED")
        region = batch.rows.track_code.eq(2).to_numpy()
        frame = (
            batch.rows.loc[region, c.KEYS]
            .assign(**dict(zip(PRED, batch.base[region].T, strict=True)))
            .reset_index(drop=True)
        )
    else:
        name = (
            "2026/predictions/production.parquet"
            if period == "2026"
            else "morning/predictions.parquet"
        )
        frame = mix._read(
            mix.release.EVIDENCE / name, detail["output_pins"][name], refs
        )
        if period == "morning":
            frame = frame.rename(columns={f"production_{k}": k for k in PRED})
    return mix._aligned(rows, frame)


def _old_full_from_half(rows, period, v5, report, refs):
    filename = f"{period}/predictions.parquet"
    frame = mix._read(ALTERNATE_STUDY / filename, report["outputs"][filename], refs)
    rules = report["evidence"][period]["rules"]
    result = {}
    for scheme in ALTERNATIVES:
        rule = next(r for r in rules if r["scheme"] == scheme)
        c.REQUIRE(rule["replacement_share"] == 0.5, "DIRT_EXPERT_ALT_RATIO_CHANGED")
        put = mix._aligned(
            rows, frame.rename(columns={f"{rule['id']}_{k}": k for k in PRED})
        )
        result[scheme] = v5 + 2 * (put - v5)
    return result


def _new_full(base, batch, models, spec):
    rows = batch[1]
    sizes = d.refine.prev._fast_layout(rows)[0]
    w = np.repeat(np.where(d._fields(rows, sizes)["short"], 0.25, 0.5), sizes)[:, None]
    return {
        key: base + w * (t._marginals(model, rows, spec, sizes) - base)
        for key, model in models.items()
    }


def _frozen_rows():
    root = cal.STUDY
    return c._sealed(root / "report.json", "report_sha"), c._sealed(
        root / "selection.json", "selection_sha"
    )


def run(output):
    store = ArtifactStore(output.resolve())
    old = c._sealed(gates.ORIGINAL / "report.json", "report_sha")
    std = c._sealed(gates.STRICT / "report.json", "report_sha")
    selection = c._sealed(gates.ORIGINAL / "selection.json", "selection_sha")
    detail = c._sealed(mix.release.EVIDENCE / "report.json", "report_sha")
    comparisons = c._sealed(ALTERNATE_STUDY / "report.json", "report_sha")
    matched, matched_selection = _frozen_rows()
    paths = (
        gates.ORIGINAL / "report.json",
        gates.ORIGINAL / "selection.json",
        gates.STRICT / "report.json",
        cal.STUDY / "report.json",
        cal.STUDY / "selection.json",
        ALTERNATE_STUDY / "report.json",
        mix.release.EVIDENCE / "report.json",
        Path(__file__),
    )
    refs = {str(path): common.file_sha(path) for path in paths}
    c.REQUIRE(
        len(selection["rules"]) == 1
        and selection["rules"][0]["replacement_share"] == 0.125
        and refs[str(gates.ORIGINAL / "selection.json")]
        == old["outputs"]["selection.json"]
        and refs[str(cal.STUDY / "selection.json")]
        == matched["outputs"]["selection.json"]
        and std["fit"]["days_between"] >= 8
        and all(
            r["days_between"] >= 8
            for yr, r in old["model_fits"].items()
            if yr != "2026"
        ),
        "DIRT_EXPERT_SOURCES_CHANGED",
    )
    strict_id = selection["rules"][0]["id"]
    grid = _rules()
    registration = common.seal(
        {
            "experts": NAMES,
            "rules": grid,
            "no_current_jra_prices": True,
            "reused_evaluation": True,
            "selection": "Only 2024. Choose an overall and guarded minimax winner relative to v5 and strict 12.5%, plus a guarded winner for each ensemble family.",
            "cohorts": "2025, 2026 and morning 49 from prior matched replay; 2023 requires re-creating two complementary models with unchanged old training boundary, and is triggered only if any fixed rule passes all three periods against both anchors.",
            "consensus": "Constant expert allocations. A latent ensemble centers the common-temperature PL win logits race-by-race and uses the same historical stage temperatures. Each v5 dirt fraction remains unchanged.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    development, new = gates._development(refs, matched, matched_selection, old)
    basefile = "2024/predictions.parquet"
    p = mix._read(cal.STUDY / basefile, matched["outputs"][basefile], refs)
    base = mix._aligned(
        development[1], p.rename(columns={f"base_{k}": k for k in PRED})
    )
    alternate_spec = gates._hash_path(
        ALTERNATE_STUDY / "2024/inputs.json",
        comparisons["outputs"]["2024/inputs.json"],
        refs,
    )
    models = {}
    for name in ALTERNATIVES:
        path = f"2024/models/{name}.txt"
        fitted = gates._hash_path(
            ALTERNATE_STUDY / path, comparisons["outputs"][path], refs
        )
        models[name] = lgb.Booster(model_file=str(fitted))
    expected_path = "2024/results.json"
    original_scores = gates._hash_path(
        mix.release.EVIDENCE / expected_path, detail["output_pins"][expected_path], refs
    )
    expected = c._sealed(original_scores, "results_sha")["controls"]["production"]
    alternatives = _new_full(base, development, models, common.read(alternate_spec))
    table = _evaluate(
        _cohort(base, development, {"preceding_season": new, **alternatives}, expected),
        grid,
        store,
        development=True,
    )
    picked = {}
    for group, goal in (
        ("overall", "overall"),
        ("guarded", "guarded"),
        *((f, "guarded") for f in FAMILIES),
    ):
        options = [
            r
            for r in table["rules"]
            if group in ("overall", "guarded") or r["family"] == group
        ]
        picked[group] = min(
            options, key=lambda r: (r[goal], sum(r["shares"]), r["id"])
        )["id"]
    trials = [r for r in grid if r["id"] in picked.values()]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "picks": picked,
                "rules": trials,
                "development_sha": common.file_sha(store.root / "2024/results.json"),
            },
            "selection_sha",
        ),
    )
    archived = mix._read(
        t.HISTORY,
        matched["source_pins"][str(t.HISTORY)],
        refs,
        list(dict.fromkeys([*c.KEYS, *c.LABELS, "track_code", "distance"])),
    )
    archive = archived.loc[archived.track_code.eq(2)]
    evidence = {}
    for period in ("2025", "2026", "morning"):
        rows = (
            mix._morning(refs, detail)[1]
            if period == "morning"
            else archive.loc[archive.race_date.str.startswith(period)]
        )
        source, directory = (
            (old, gates.ORIGINAL) if period == "2025" else (std, gates.STRICT)
        )
        batch = gates._cohort(
            period, rows, matched, matched_selection, source, directory, strict_id, refs
        )
        b = _base(period, batch[1], refs, detail)
        v5, fixed = (batch[2][k] for k in (V5, FIXED))
        old_full = {
            "preceding_season": v5 + 8 * (fixed - v5),
            **_old_full_from_half(batch[1], period, v5, comparisons, refs),
        }
        expected = detail["morning" if period == "morning" else "replays"]
        if period != "morning":
            expected = expected[period]
        evidence[period] = _evaluate(
            _cohort(b, batch, old_full, expected["controls"]["production"]),
            trials,
            store,
            development=False,
        )
    passes = gates._passes(evidence)
    qualifiers = [
        rule
        for rule in trials
        if all(
            rule["id"] in successful[anchor]
            for successful in passes.values()
            for anchor in (V5, FIXED)
        )
    ]
    if qualifiers:
        v5_release = c._sealed(
            c.serving.distance_release_path(mix.release.ROOT), "release_sha"
        )
        pin_path = (
            mix.release.EVIDENCE / "2026/models/all_dirt/existing/joint/inputs.json"
        )
        relative = str(pin_path.relative_to(mix.release.EVIDENCE))
        input_spec = common.read(
            gates._hash_path(pin_path, detail["output_pins"][relative], refs)
        )
        historical, *_ = t._data(refs, input_spec, v5_release)
        year = historical.race_date.str[:4].astype(int)
        old_source = t.ctx.PRIOR / "report.json"
        refs[str(old_source)] = common.file_sha(old_source)
        oldbatch, _ = t.ctx._older(refs, c._sealed(old_source, "report_sha"))
        base2023 = oldbatch[2]
        batch = gates._cohort(
            "2023",
            historical.loc[year.eq(2023)],
            matched,
            matched_selection,
            old,
            gates.ORIGINAL,
            strict_id,
            refs,
        )
        mix._aligned(
            batch[1],
            oldbatch[1][c.KEYS].assign(**dict(zip(PRED, base2023.T, strict=True))),
        )
        models, spec = t._fit(
            historical.loc[year.between(2016, 2021)].reset_index(drop=True),
            2023,
            ALTERNATIVES,
            input_spec,
            store,
        )
        fit2023 = _new_full(base2023, batch, models, spec)
        v5, fixed = (batch[2][k] for k in (V5, FIXED))
        sizes = d.refine.prev._fast_layout(batch[1])[0]
        control = d._summaries(
            a._events(batch[1], base2023, d.refine.prev._fast_layout(batch[1])),
            d._fields(batch[1], sizes),
        )
        fit2023["preceding_season"] = v5 + 8 * (fixed - v5)
        evidence["2023"] = _evaluate(
            _cohort(base2023, batch, fit2023, control),
            qualifiers,
            store,
            development=False,
        )
        passes = gates._passes(evidence)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "development_candidates": len(grid),
                "development_distinct_predictions": len(
                    {r["prediction_sha256"] for r in table["rules"]}
                ),
                "picks": picked,
                "test_candidates": len(trials),
                "evidence": evidence,
                "passes": passes,
                "passed_all_primary_vs_both": [r["id"] for r in qualifiers],
                "fresh_future_holdout": False,
                "source_pins": refs,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
