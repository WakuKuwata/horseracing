"""Chronological IDM refits with one coefficient vector per experience group."""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_split as s

hi, early, h, c, hv = s.hi, s.early, s.h, s.c, s.hv
OUT = s.OUT.parents[1] / "rolling-extension-v1" / "hurdle"
METHODS = ("separate", "pooled", "nested")
LABELS = ("first", "1-2", "3+")


def group(starts):
    assert (
        np.isfinite(starts).all()
        and (starts >= 0).all()
        and (starts == np.floor(starts)).all()
    )
    return np.select([starts == 0, starts <= 2], [0, 1], default=2)


def design(idm, starts):
    x = np.column_stack(
        [
            np.clip((idm - idm.mean()) / 4, -4, 4),
            pd.Series(idm).rank(pct=True).to_numpy() - 0.5,
            np.ones(len(idm)),
        ]
    )
    bands = group(starts)
    pieces = [x * (bands == i)[:, None] for i in range(3)]
    shared = np.column_stack([x, x * (starts <= 2)[:, None]])

    def centered(a):
        return a - a.mean(axis=0)

    return dict(
        legacy=centered(shared),
        separate=centered(np.column_stack(pieces)),
        pooled=centered(np.column_stack([x, *pieces])),
        nested=centered(np.column_stack([shared, pieces[0]])),
    )


def fit(fold):
    panel = early.older.ref._panel(fold.rows, fold.probabilities)
    starts = fold.rows.jump_starts.to_numpy(float)
    idm = fold.rows.idm.to_numpy(float)
    terms = [
        design(idm[i : i + n], starts[i : i + n])
        for i, n in zip(panel.starts, panel.sizes, strict=True)
    ]
    weight = 1 / panel.sizes[panel.races]
    beta = {
        name: early.older.ref.adjustment._fit(
            panel,
            np.concatenate([m[name] for m in terms]),
            weight,
            early.v2.IDM_PENALTY,
        )
        for name in ("legacy", *METHODS)
    }
    np.testing.assert_array_equal(
        beta["legacy"], early.older._fit_earlier_base(fold, early.C7)[1]
    )
    counts = dict(
        zip(LABELS, np.bincount(group(starts), minlength=3).tolist(), strict=True)
    )
    return beta, counts


@contextmanager
def replace_overlay(name, coef):
    original = early.v2._overlays

    def custom(base, idm, starts, experience, unused):
        # Let the existing overlay perform all release checks and retain exact experience input.
        c7, _ = original(base, idm, starts, experience, unused)
        if c7 is None:
            return None, None
        return c7, early.v2._balanced(c7, design(idm, starts)[name] @ coef)

    with patch.object(early.v2, "_overlays", custom):
        yield


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, data, receipt = hv.load(h.OUT)
    assert not set(h.PROBE) & set(rows)
    pins = {}
    _, _, frozen, _ = h.s.graph._frozen(pins)
    old = h.prior._read(s.OUT / "report.json", "report_sha", pins)
    assert receipt["input_sha"] == old["inputs"]
    reference = {}
    for stage in s.STAGES:
        key = "exp3_idm_" + stage
        reference[stage] = h.prior._table(
            s.OUT / (key + ".parquet"), old["files"][key], pins
        )
    params, folds = {}, {}
    for anchor in hv.TEST:
        fold, proof = hi.sample(rows, data, anchor)
        assert fold.rows.race_date.max() <= proof["cutoff"] < str(anchor)
        learned, counts = fit(fold)
        params[anchor] = learned
        folds[str(anchor)] = dict(
            fit=proof, counts=counts, beta={k: v.tolist() for k, v in learned.items()}
        )
        print(anchor, proof["eligible_races"], counts, flush=True)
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
            with replace_overlay("legacy", learned["legacy"]):
                legacy, held = h.checked(card, raw, frozen, project)
                assert not any(held.values())
            for stage, source in reference.items():
                ref = source.loc[source.race_id.isin(card.race_id)].reset_index(
                    drop=True
                )
                pd.testing.assert_frame_equal(
                    card[keys], ref[keys], check_dtype=False, check_exact=True
                )
                for prefix, arm in [("base", control), ("new", legacy)]:
                    np.testing.assert_array_equal(
                        hv.paid(card, arm[stage]),
                        ref[[prefix + "_" + k for k in hi.EVENTS]].to_numpy(),
                    )
            folds[str(anchor)].update(races=card.race_id.nunique(), runners=len(card))
            for name in METHODS:
                with replace_overlay(name, learned[name]):
                    model, held = h.checked(card, raw, frozen, project)
                assert not any(held.values())
                for stage in s.STAGES:
                    part = card[keys].copy()
                    for prefix, arm in [("base", control), ("new", model)]:
                        part[[prefix + "_" + k for k in hi.EVENTS]] = hv.paid(
                            card, arm[stage]
                        )
                    outputs.setdefault(name + "_idm_" + stage, []).append(part)
            print("inference", anchor, flush=True)
    files = {}
    for name, blocks in outputs.items():
        df = pd.concat(blocks, ignore_index=True)
        assert len(df) == 3777 and df.race_id.nunique() == 331
        pd.testing.assert_frame_equal(
            df[keys], reference["v7"][keys], check_dtype=False, check_exact=True
        )
        path = OUT / (name + ".parquet")
        df.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                sources=pins,
                inputs=receipt["input_sha"],
                files=files,
                folds=folds,
                script_sha=c.file_sha(__file__),
                odds_invariant=True,
                production_changed=False,
                current_and_legacy_verified=True,
                no_fallback=True,
                recipe=dict(
                    primary="separate",
                    bands=LABELS,
                    penalty=early.v2.IDM_PENALTY,
                    separate="Three distinct group blocks",
                    pooled="Common coefficients plus three group blocks",
                    nested="Original two-group design plus a debut-only block",
                    timing="Three years before Jan/Jul through D-8. Four-category residual on chronological v1. Frozen experience before IDM, followed by frozen v3-v7. No same-day prices.",
                ),
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
