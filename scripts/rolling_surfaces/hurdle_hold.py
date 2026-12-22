"""Update only first-time and 1–2 start IDM coefficients, retaining the experienced arm."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_three as prior

s, hi, h, hv, early, c = prior.s, prior.hi, prior.h, prior.hv, prior.early, prior.c
OUT = prior.OUT.parents[1] / "rolling-retention-v1" / "hurdle"
METHODS = ("refit", "restore", "residual", "locked")
STAGES = ("v2", "v7")


def expand(beta):
    return np.vstack([beta[:3] + beta[3:], beta[:3] + beta[3:], beta[:3]])


def train(fold, frozen, witness):
    # Preserve the previous study's upstream OOF probabilities, group centering,
    # by-field weights and 4-class loss with L2. Only six coefficient rows vary.
    panel = early.older.ref._panel(fold.rows, fold.probabilities)
    idm = fold.rows.idm.to_numpy(float)
    starts = fold.rows.jump_starts.to_numpy(float)
    design = np.concatenate(
        [
            prior.design(idm[i : i + n], starts[i : i + n])["separate"]
            for i, n in zip(panel.starts, panel.sizes, strict=True)
        ]
    )
    weight = 1 / panel.sizes[panel.races]

    def fit(x, offset):
        # The original training routine uses log(mass) as a fixed offset.
        shifted = SimpleNamespace(
            mass=np.maximum(panel.mass, 1e-14) * np.exp(offset), outcomes=panel.outcomes
        )
        assert shifted.mass.min() > 1e-14
        return early.older.ref.adjustment._fit(shifted, x, weight, early.v2.IDM_PENALTY)

    base = expand(frozen)
    joint = early.older.ref.adjustment._fit(panel, design, weight, early.v2.IDM_PENALTY)
    np.testing.assert_allclose(joint, witness, atol=1e-12, rtol=0)
    fresh = fit(design[:, :6], design[:, 6:] @ base[6:])
    residual = fit(design[:, :6], design @ base)
    result = {
        "refit": np.vstack([fresh, base[6:]]),
        "restore": np.vstack([joint[:6], base[6:]]),
        "residual": np.vstack([base[:6] + residual, base[6:]]),
    }
    for beta in result.values():
        np.testing.assert_array_equal(beta[6:], frozen[:3])
    return result


@contextmanager
def overlay(beta, frozen):
    original = early.v2._overlays

    def custom(base, idm, starts, experience, current):
        c7, _ = original(base, idm, starts, experience, current)
        assert c7 is not None
        np.testing.assert_array_equal(current, frozen)
        legacy = early.v2._idm_matrix(idm, starts) @ current
        # Keep each 3+ pre-normalization logit exactly at its incumbent value.
        # Group-wise changes are uncentered at inference; a per-column constant
        # cancels under the field mass constraints.
        g = prior.group(starts)
        x = np.column_stack(
            [
                np.clip((idm - idm.mean()) / 4, -4, 4),
                pd.Series(idm).rank(pct=True).to_numpy() - 0.5,
                np.ones(len(idm)),
            ]
        )
        diff = (beta - expand(current)).reshape(3, 3, 4)
        new = legacy + np.einsum("ij,ijk->ik", x, diff[g])
        np.testing.assert_array_equal(new[g == 2], legacy[g == 2])
        centered = prior.design(idm, starts)["separate"] @ beta
        np.testing.assert_allclose(new - new.mean(0), centered, atol=1e-12, rtol=0)
        return c7, early.v2._balanced(c7, new)

    with patch.object(early.v2, "_overlays", custom):
        yield


def exclusive(p):
    return np.diff(np.column_stack([np.zeros(len(p)), p, np.ones(len(p))]), axis=1)


def lock(rows, base, candidate):
    """Keep 3+ probabilities exactly, redistributing only the younger rank masses."""
    out = base.copy()
    novice = rows.jump_starts.to_numpy(float) < 3
    for idx in rows.groupby("race_id", sort=False).indices.values():
        ix = idx[novice[idx]]
        if len(ix) < 2:
            continue
        target = exclusive(base[ix]).sum(0)
        matrix = np.maximum(exclusive(candidate[ix]), 1e-14)
        for _ in range(300):
            matrix *= target / matrix.sum(axis=0)
            matrix /= matrix.sum(axis=1, keepdims=True)
            if np.max(np.abs(matrix.sum(0) - target)) < 1e-12:
                break
        np.testing.assert_allclose(matrix.sum(0), target, atol=1e-10, rtol=0)
        out[ix] = matrix[:, :3].cumsum(1).clip(0, 1)
        assert early.v2._valid_forecast(out[idx])
    np.testing.assert_array_equal(out[~novice], base[~novice])
    return out


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, data, receipt = hv.load(h.OUT)
    assert not set(h.PROBE) & set(rows)
    pins = {}
    _, _, frozen, _ = h.s.graph._frozen(pins)
    old = h.prior._read(prior.OUT / "report.json", "report_sha", pins)
    assert old["inputs"] == receipt["input_sha"]
    reference = {}
    for stage in STAGES:
        key = "separate_idm_" + stage
        reference[stage] = h.prior._table(
            prior.OUT / (key + ".parquet"), old["files"][key], pins
        )
    folds = {}
    params = {}
    for anchor in hv.TEST:
        fold, proof = hi.sample(rows, data, anchor)
        assert fold.rows.race_date.max() <= proof["cutoff"] < str(anchor)
        learned = train(fold, frozen[1], old["folds"][str(anchor)]["beta"]["separate"])
        params[anchor] = learned
        folds[str(anchor)] = dict(
            fit=proof, beta={k: b.tolist() for k, b in learned.items()}
        )
        print(anchor, proof["eligible_races"], flush=True)
    print("training complete", flush=True)
    outputs = {}
    project = h.Projection(rows, data, receipt["bridge"])
    keys = [*h.KEYS, *hi.EVENTS]
    stamps = rows.race_date.map(h.study.prior._anchor)
    with patch.object(early.research, "_form", project.form):
        for anchor, learned in params.items():
            mask = stamps.eq(anchor).to_numpy()
            card = rows.loc[mask].reset_index(drop=True)
            raw = data["raw"][mask]
            control, held = h.checked(card, raw, frozen, project)
            assert not any(held.values())
            for stage, source in reference.items():
                ref = source.loc[source.race_id.isin(card.race_id)].reset_index(
                    drop=True
                )
                pd.testing.assert_frame_equal(
                    card[keys], ref[keys], check_dtype=False, check_exact=True
                )
                np.testing.assert_array_equal(
                    hv.paid(card, control[stage]),
                    ref[["base_" + k for k in hi.EVENTS]].to_numpy(),
                )
            choices = {}
            for method, beta in learned.items():
                with overlay(beta, frozen[1]):
                    output, held = h.checked(card, raw, frozen, project)
                assert not any(held.values())
                choices[method] = output
            # At each scored endpoint show the result of protecting the 3+ horses.
            # v7 is a single final lock on the ordinary refit chain, not a cascade.
            choices["locked"] = {}
            for stage in STAGES:
                before, after = control[stage], choices["refit"][stage]
                locked = lock(card, before, after)
                np.testing.assert_array_equal(
                    locked, lock(card.assign(**h.PROBE), before, after)
                )
                choices["locked"][stage] = locked
            experienced = card.jump_starts.ge(3).to_numpy()
            audit = folds[str(anchor)]
            audit.update(races=card.race_id.nunique(), runners=len(card), changes={})
            for method, output in choices.items():
                for stage in STAGES:
                    part = card[keys].copy()
                    for prefix, arm in [("base", control), ("new", output)]:
                        part[[prefix + "_" + k for k in hi.EVENTS]] = hv.paid(
                            card, arm[stage]
                        )
                    key = method + "_idm_" + stage
                    outputs.setdefault(key, []).append(part)
                    err = np.abs(
                        control[stage][experienced] - output[stage][experienced]
                    )
                    audit["changes"][key] = dict(
                        max=float(err.max()), affected=int((err > 1e-10).any(1).sum())
                    )
            print("inference", anchor, flush=True)
    files = {}
    for key, pieces in outputs.items():
        df = pd.concat(pieces, ignore_index=True)
        assert len(df) == 3777 and df.race_id.nunique() == 331
        pd.testing.assert_frame_equal(
            df[keys], reference["v7"][keys], check_dtype=False, check_exact=True
        )
        path = OUT / (key + ".parquet")
        df.to_parquet(path, index=False)
        files[key] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                inputs=receipt["input_sha"],
                sources=pins,
                files=files,
                folds=folds,
                script_sha=c.file_sha(__file__),
                odds_invariant=True,
                current_and_legacy_verified=True,
                production_changed=False,
                no_fallback=True,
                recipe=dict(
                    primary="refit",
                    bands=prior.LABELS,
                    penalty=early.v2.IDM_PENALTY,
                    current=frozen[1].tolist(),
                    refit="Fit six rows with 3+ release coefficients as fixed offset",
                    restore="Three-group fit, restore release 3+ rows",
                    residual="Fit six differences using whole release as offset",
                    locked="Refit, then protect experienced probabilities at serving output. v2 lock scored separately, not fed to v7.",
                    timing="Rolling three years through D-8, chronological v1 and frozen experience, v3-v7. No current prices.",
                ),
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
