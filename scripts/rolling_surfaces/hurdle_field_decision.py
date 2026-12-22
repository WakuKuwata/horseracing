"""Record the historical decision and additional cohort checks separately."""

import numpy as np
import pandas as pd
from . import hurdle_field_scores as s

OUT, c = s.OUT, s.c
PICK = "joint_active_full_shared_48_10"
PERIODS = [
    "all",
    "2022-25",
    "2024-25",
    "through_h1",
    "since_2022",
    "main",
    "latest_year",
    "2022_except_2026H1",
    "2024_except_2026H1",
]
GROUP_PERIODS = ["all", "since_2022", "main", "latest_year"]


def run():
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    evaluation = c.sealed(c.read(OUT / "scores.json"), "evaluation_sha")
    assert evaluation["report"] == report["report_sha"] and evaluation[
        "code"
    ] == c.file_sha(s.__file__)
    for name, sha in evaluation["files"].items():
        assert sha == c.file_sha(OUT / (name + ".csv"))
    metrics = pd.read_csv(OUT / "metrics.csv")
    decisions = pd.read_csv(OUT / "decisions.csv").set_index("model")
    focus = pd.read_csv(OUT / "focus.csv")
    passing = decisions.index[decisions.eligible]

    def passed(frame, cols):
        return frame[cols].lt(-1e-12).all(axis=1).groupby(frame.model).all()

    supplemental = metrics[metrics.period.isin(PERIODS)]
    subgroup = focus[
        focus.period.isin(GROUP_PERIODS) & focus.group.isin(["target", "peers"])
    ]
    assert supplemental.groupby("model").size().eq(len(PERIODS)).all()
    assert subgroup.groupby("model").size().eq(2 * len(GROUP_PERIODS)).all()
    cols = ["delta_" + k for k in s.prev.KEYS]
    stable = passing.intersection(passed(supplemental, cols).loc[lambda x: x].index)
    selected = stable.intersection(passed(subgroup, cols).loc[lambda x: x].index)
    assert selected.tolist() == [PICK]
    with np.load(OUT / "predictions.npz") as data:
        z = s.sc.panel()
        active = s.m.active(z) & z.op.eq(0).to_numpy()
        np.testing.assert_array_equal(data[PICK][~active], data["locked"][~active])
        assert report["sha"] == c.file_sha(OUT / "predictions.npz")
    result = dict(
        code=c.file_sha(__file__),
        evaluation=evaluation["evaluation_sha"],
        frozen=s.m.LOCK,
        eligible=passing.tolist(),
        supplemental_periods=PERIODS,
        supplemental_pass=stable.tolist(),
        supplemental_cohorts=["target", "peers"],
        cohort_periods=GROUP_PERIODS,
        recommendation=PICK,
        scope="maiden fields including a horse with exactly two prior jump starts",
        weight=0.10,
        penalty=0.48,
        status="recommended based on historical replays; supplementary selection is post-hoc; not deployed",
        production_changed=False,
    )
    path = OUT / "decision.json"
    c.write(path, c.seal(result, "decision_sha"))
    (s.sc.s.DOCS / "hurdle-field-decision.json").write_bytes(path.read_bytes())
    print(len(passing), len(stable), selected.tolist())


if __name__ == "__main__":
    run()
