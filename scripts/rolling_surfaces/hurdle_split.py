"""Replace just experience or just IDM, with the counterpart kept at release values."""

from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_independent as hi

c, h, early, hv = hi.c, hi.h, hi.early, hi.hv
OUT = hi.OUT.parents[1] / "rolling-recheck-v1" / "hurdle"
OBJECTIVES = {"exp3": None, **hi.OBJECTIVES}
STAGES = ("v2", "v7")
PARTS = ("experience", "idm")


def hybrid(rows, raw, objectives, parameters, which):
    """Apply one independent-head overlay and one unmodified release overlay."""
    assert early._supported(rows, "v2").all()
    sizes, matrices = hi.designs(rows, raw)
    p = raw.copy()
    sections = np.r_[0, sizes.cumsum()]
    repairs = 0
    for j, (matrix, coef) in enumerate(zip(matrices, parameters, strict=True)):
        if j == which:
            changed = np.column_stack(
                [
                    hi.Head(p[:, k], sizes, k + 1, obj).predict(matrix @ coef[:, k])
                    for k, obj in enumerate(objectives)
                ]
            )
            fields = np.split(changed, sections[1:-1])
            repairs += sum(not early.v2._valid_forecast(a) for a in fields)
            updated = np.concatenate([hi.coherent(a) for a in fields])
        else:
            by_field = []
            for lo, hi_idx in zip(sections[:-1], sections[1:], strict=True):
                adjusted = early.v2._balanced(p[lo:hi_idx], matrix[lo:hi_idx] @ coef)
                assert adjusted is not None and early.v2._valid_forecast(adjusted)
                by_field.append(adjusted)
            updated = np.concatenate(by_field)
        p = p + early.v2.C7_SHARE * (updated - p) if j == 0 else updated
    return p, repairs


def check_one(card, raw, project, frozen, name, which, learned):
    pair = list(frozen[:2])
    pair[which] = learned[which]
    theta = (*pair, *frozen[2:])
    if name == "exp3":
        probs, held = h.checked(card, raw, theta, project)
        return probs, held, 0
    probes = []

    def apply(block, base, idm, experience_coef, idm_coef):
        np.testing.assert_array_equal(idm, block.idm)
        pred, repairs = hybrid(
            block, base, OBJECTIVES[name], (experience_coef, idm_coef), which
        )
        probes.append(repairs)
        return pred, {}

    with patch.object(early.v2, "apply", apply):
        model, held = h.checked(card, raw, theta, project)
    assert len(probes) == 2 and probes[0] == probes[1]
    return model, held, probes[0]


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, data, receipt = hv.load(h.OUT)
    assert not set(h.PROBE) & set(rows)
    project = h.Projection(rows, data, receipt["bridge"])
    pins = {}
    _, _, frozen, _ = h.s.graph._frozen(pins)
    prior = h.prior._read(hv.OUT / "report.json", "report_sha", pins)
    prev = h.prior._read(hi.OUT / "report.json", "report_sha", pins)
    exp3 = h.prior._table(hv.OUT / "exp3.parquet", prior["files"]["exp3"], pins)
    before = h.prior._table(hi.OUT / "exp3_v2.parquet", prev["files"]["exp3_v2"], pins)
    assert receipt["input_sha"] == prior["roots"][-1] == prev["inputs"]
    assert exp3.race_id.nunique() == 331 and len(exp3) == 3777
    stamps = rows.race_date.map(h.study.prior._anchor)
    audit, outputs, parameters = {}, {}, {}
    keys = [*h.KEYS, *hi.EVENTS]
    for anchor in hv.TEST:
        fold, proof = hi.sample(rows, data, anchor)
        assert fold.rows.race_date.max() <= proof["cutoff"] < str(anchor)
        params = {"exp3": early.older._fit_earlier_base(fold, early.C7)}
        for name, obj in hi.OBJECTIVES.items():
            params[name] = hi.train(fold, obj)
            for idx, k in enumerate(PARTS):
                np.testing.assert_allclose(
                    params[name][idx],
                    prev["folds"][str(anchor)][name][k],
                    rtol=0,
                    atol=1e-12,
                )
        audit[str(anchor)] = dict(
            fit=proof,
            parameters={k: [w.tolist() for w in pair] for k, pair in params.items()},
        )
        parameters[anchor] = params
        print(anchor, proof["eligible_races"], flush=True)
    print("training_complete", flush=True)
    with patch.object(early.research, "_form", project.form):
        for anchor, params in parameters.items():
            mask = stamps.eq(anchor).to_numpy()
            card = rows.loc[mask].reset_index(drop=True)
            raw = data["raw"][mask]
            control, baseline_held = h.checked(card, raw, frozen, project)
            previous, _ = h.checked(card, raw, (*params["exp3"], *frozen[2:]), project)
            assert not any(baseline_held.values())
            info = audit[str(anchor)]
            info.update(races=card.race_id.nunique(), runners=len(card))
            for stage, source in zip(STAGES, (before, exp3), strict=True):
                ref = source.loc[source.race_id.isin(card.race_id)].reset_index(
                    drop=True
                )
                pd.testing.assert_frame_equal(
                    card[keys], ref[keys], check_dtype=False, check_exact=True
                )
                for prefix, arm in [("base", control), ("new", previous)]:
                    np.testing.assert_array_equal(
                        hv.paid(card, arm[stage]),
                        ref[[prefix + "_" + k for k in hi.EVENTS]].to_numpy(),
                    )
            for name, learned in params.items():
                for j, part in enumerate(PARTS):
                    key = name + "_" + part
                    model, held, repairs = check_one(
                        card, raw, project, frozen, name, j, learned
                    )
                    info[key] = dict(
                        projection_races=repairs,
                        fallback={k: len(v) for k, v in held.items()},
                    )
                    for stage in STAGES:
                        frame = card[keys].copy()
                        for prefix, arm in [("base", control), ("new", model)]:
                            frame[[prefix + "_" + k for k in hi.EVENTS]] = hv.paid(
                                card, arm[stage]
                            )
                        outputs.setdefault(key + "_" + stage, []).append(frame)
            print("inference", anchor, flush=True)
    files = {}
    for name, blocks in outputs.items():
        frame = pd.concat(blocks, ignore_index=True)
        pd.testing.assert_frame_equal(
            frame[keys], exp3[keys], check_dtype=False, check_exact=True
        )
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                sources=pins,
                inputs=receipt["input_sha"],
                files=files,
                folds=audit,
                script_sha=c.file_sha(__file__),
                dependencies={
                    k.__name__: c.file_sha(k.__file__) for k in (hi, h, hv, early.v2)
                },
                odds_invariant=True,
                current_and_joint_verified=True,
                production_changed=False,
                recipe=dict(
                    primary="exp3",
                    objectives=OBJECTIVES,
                    experience_share=early.v2.C7_SHARE,
                    penalties=hi.PENALTIES,
                    method="Rolling 3 years ending 8 days before Jan/Jul. Both fits use chronological raw forecasts. Apply experience then IDM, replacing only the indicated overlay. v3-v7 frozen. No target-date odds.",
                ),
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
