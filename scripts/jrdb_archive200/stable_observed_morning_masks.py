"""Replay observed morning workout missingness in flat-race training."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_surface_transition_neighbors as core
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores
from . import stable_v7_feature_residual as fit

p, c, KEYS = core.p, core.c, core.KEYS
COLUMNS = ("cha_workout_days_ago", "cyb_workout_index", "cyb_finish_index")
LEARN_UNTIL = "2026-11-23"
METHODS = ("unaltered", "independent", "observed_profile")


def _matrix(frame):
    return frame[list(COLUMNS)].to_numpy(float, na_value=np.nan)


def _design(panel, values):
    known = np.isfinite(values)
    zeroed = np.where(known, values, 0.0)
    count = np.maximum(np.add.reduceat(known, panel.starts, axis=0), 1)
    means = np.add.reduceat(zeroed, panel.starts, axis=0) / count
    centered = np.where(known, zeroed - means[panel.races], 0.0)
    scale = np.sqrt(np.add.reduceat(centered**2, panel.starts, axis=0) / count)
    standard = (centered / np.maximum(scale[panel.races], 0.1)).clip(-3, 3)
    mass = panel.p[:, [0, 2]] * panel.sizes[panel.races, None]
    return core._center(
        panel,
        np.column_stack((standard, known, standard[:, 1:] * mass, known[:, 1:] * mass)),
    )


def _corruption_mask(panel, templates, method, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((len(panel.rows), len(COLUMNS)), bool)
    if method == "observed_profile":
        for start, size, template in zip(
            panel.starts,
            panel.sizes,
            rng.integers(0, len(templates), len(panel.starts)),
            strict=True,
        ):
            rows = templates[template]
            # Evenly map horse-number positions when field sizes differ.
            idx = np.floor((np.arange(size) + 0.5) / size * len(rows)).astype(int)
            mask[start : start + size] = rows[idx]
    elif method == "independent":
        rate = np.concatenate(templates).mean(axis=0)
        mask = rng.uniform(size=mask.shape) < rate
    return mask


def _availability(panel, matrix):
    mask = ~np.isfinite(matrix)
    affected = np.logical_or.reduceat(mask.any(axis=1), panel.starts)
    cooccurrence = np.unique(mask, axis=0, return_counts=True)
    return {
        "races": len(panel.sizes),
        "runners": len(matrix),
        "races_with_missing": int(affected.sum()),
        "missing": {name: int(mask[:, i].sum()) for i, name in enumerate(COLUMNS)},
        "missing_pattern_count": {
            "".join(str(int(f)) for f in flags): int(n)
            for flags, n in zip(*cooccurrence, strict=True)
        },
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    flat, _, base = baseline._baselines(pins)
    source = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(source) == pins[str(source)], "MORNING_MASK_CARD_HASH")
    raw = pd.read_parquet(source, columns=[*KEYS, *COLUMNS])
    recipe = {
        c.digest(r): r
        for r in (
            dict(family=family, seed=seed, penalty=penalty, share=share, scope="all")
            for family, seed, penalty, share in product(
                METHODS, (19, 37), (0.05, 0.20), (0.15, 0.40, 0.70)
            )
            if family != "unaltered" or seed == 19
        )
    }
    studies = {}
    for surface in ("turf", "dirt"):
        saved, card, additional, _ = morning.load(surface, pins)
        values = _matrix(card)
        np.testing.assert_array_equal(
            values, _matrix(card.assign(win_odds=1.01, place_odds=999.0))
        )
        observed = values.copy()
        archive = base[surface]
        panel = archive["2024"]
        learn = panel.days < core.CUT
        studies[surface] = (saved, observed, additional, archive, learn)
    registration = c.seal(
        {
            "same_day_odds_used": False,
            "flat_release_sha": flat["release_sha"],
            "source_sha": pins,
            "rules": recipe,
            "response_data": "2024 H1 for fitting, 2024 H2 for candidate selection, 2025/26 temporal cohorts",
            "missing_profiles": "Only workout observation indicators from signed mornings through 2026-11-23. No values or outcome labels from 2026 morning are used to fit or freeze a candidate.",
            "morning_holdout": "2026-11-28 onward is held out of missing-profile templates. Earlier mornings are diagnostic only.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {}
    for surface, (saved, observed, additional, archive, learn) in studies.items():

        def archived(panel):
            return _matrix(
                panel.rows[KEYS].merge(raw, on=KEYS, validate="one_to_one", how="left")
            )

        early_mornings = saved.days <= LEARN_UNTIL
        templates = [
            ~np.isfinite(observed[start : start + size])
            for start, size in zip(
                saved.starts[early_mornings], saved.sizes[early_mornings], strict=True
            )
        ]
        panel = archive["2024"]
        train = scores._subset(panel, learn)
        training = archived(panel)[learn[panel.races]]
        dev = _design(panel, archived(panel))
        params, audits, estimates = {}, {}, {}
        for rule in recipe.values():
            method, seed, penalty = rule["family"], rule["seed"], rule["penalty"]
            key = method, seed, penalty
            if key in params:
                continue
            altered = training.copy()
            mask = _corruption_mask(train, templates, method, seed)
            altered[mask] = np.nan
            audits[f"{method}:{seed}"] = _availability(train, altered)
            params[key] = fit._fit(train, _design(train, altered), penalty)
            estimates[key] = panel._balanced(dev @ params[key]) - panel.p
        development = {
            k: scores._score(
                panel,
                panel.p
                + rule["share"]
                * estimates[(rule["family"], rule["seed"], rule["penalty"])],
                ~learn,
            )
            for k, rule in recipe.items()
        }
        chosen = {
            min(
                (key for key, rule in recipe.items() if rule["family"] == method),
                key=lambda x: (development[x]["worst_relative"], x),
            )
            for method in METHODS
        }
        fixed = {key: recipe[key] for key in sorted(chosen)}
        selection = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "development": development,
                "frozen": fixed,
                "training_availability": audits,
                "coefficients": {
                    f"{f}:{s}:{r}": q.tolist()
                    for (f, s, r), q in sorted(params.items())
                },
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        outcomes, vectors = {}, []
        for tag in ("2025", "2026", "morning"):
            panel = saved if tag == "morning" else archive[tag]
            matrix = observed if tag == "morning" else archived(panel)
            design = _design(panel, matrix)
            cohorts = {tag: np.ones(len(panel.sizes), bool)}
            if tag == "morning":
                cohorts.update(
                    templates_diagnostic=early_mornings,
                    morning_later=~early_mornings,
                    morning_original=~additional,
                    morning_additional=additional,
                )
            q = {}
            for key, rule in fixed.items():
                x = params[rule["family"], rule["seed"], rule["penalty"]]
                q[key] = panel.p + rule["share"] * (
                    panel._balanced(design @ x) - panel.p
                )
                panel.check(q[key])
            unaltered = next(
                k for k, rule in fixed.items() if rule["family"] == "unaltered"
            )
            control = baseline._panel(panel.rows, q[unaltered])
            matched = {}
            for key, rule in fixed.items():
                coef = params["unaltered", 19, rule["penalty"]]
                v = panel.p + rule["share"] * (panel._balanced(design @ coef) - panel.p)
                matched[key] = baseline._panel(panel.rows, v)
                if tag == "morning":
                    row = panel.rows[KEYS].assign(candidate=key)
                    for label, probability in (
                        ("incumbent", panel.p),
                        ("candidate", q[key]),
                        ("unaltered", control.p),
                        ("matched_unaltered", v),
                    ):
                        for index, head in enumerate(core.HEADS):
                            row[f"{label}_{head}"] = probability[:, index]
                    vectors.append(row)
            for group, mask in cohorts.items():
                outcomes[group] = {
                    key: {
                        "incumbent": scores._score(panel, values, mask, detail=True),
                        "unaltered": scores._score(control, values, mask, detail=True),
                        "matched_unaltered": scores._score(
                            matched[key], values, mask, detail=True
                        ),
                    }
                    for key, values in q.items()
                }
        improving = [
            key
            for key, rule in fixed.items()
            if rule["family"] != "unaltered"
            and all(
                max(outcomes[tag][key][ref]["delta"].values()) < 0
                for tag, ref in product(
                    ("2025", "2026", "morning_later"),
                    ("incumbent", "unaltered", "matched_unaltered"),
                )
            )
        ]
        path = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
        )
        results[surface] = {
            "screened": len(recipe),
            "frozen": fixed,
            "selection_sha": selection["selection_sha"],
            "outcomes": outcomes,
            "fully_improving": improving,
            "morning_vectors_sha": c.file_sha(path),
            "template_fields": len(templates),
            "template_and_later_availability": {
                label: _availability(
                    scores._subset(saved, mask), observed[mask[saved.races]]
                )
                for label, mask in (
                    ("template", early_mornings),
                    ("later", ~early_mornings),
                )
            },
        }
        print(surface, len(recipe), len(templates), len(improving), flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "results": results,
                "registration_sha": registration["registration_sha"],
                "v12_release_sha": flat["release_sha"],
                "same_day_odds_used": False,
                "saved_quote_mutation_invariant": True,
                "production_changed": False,
                "source_sha": pins,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
