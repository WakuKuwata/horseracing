"""Join the frozen incumbent market groups after the restricted forecasts are saved."""

from unittest.mock import patch

import numpy as np
import pandas as pd

from . import hurdle_three_scores as previous
from .hurdle_win import OUT, METHODS, PLAN, c, h, hi


def evaluate():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["plan"] == PLAN and proof["odds_invariant"]
    with patch.multiple(previous, OUT=OUT, METHODS=METHODS):
        previous.evaluate()
    source = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    cols = h.KEYS + ["jump_starts"]
    profile = pd.read_parquet(h.OUT / "cards.parquet", columns=cols)
    prices = pd.read_parquet(previous.scorer.score.OUT / "hurdle/main-groups.parquet")
    audits = []
    for name in METHODS:
        key = name + "_idm_v7"
        data = pd.read_parquet(OUT / (key + ".parquet"))
        data = data.merge(profile, on=h.KEYS, validate="one_to_one")
        data = data.merge(
            prices[h.KEYS + ["market_group"]],
            on=h.KEYS,
            how="left",
            validate="one_to_one",
        )
        assert len(data) == 3777
        active = data.jump_starts.between(1, 2)
        possible = active & active.groupby(data.race_id).transform("sum").ge(2)
        changed = data.new_win.ne(data.base_win)
        assert (~changed | possible).all()
        for event in hi.EVENTS:
            sel = (
                ~possible
                if event == "win"
                else (
                    data.jump_starts.ge(3)
                    if "shallow" in name
                    else pd.Series(True, index=data.index)
                )
            )
            np.testing.assert_array_equal(
                data["new_" + event][sel], data["base_" + event][sel]
            )
        relative = data.new_win / data.base_win

        def scope(label, mask):
            rows = data.loc[mask]
            winners = mask & data.win
            return dict(
                method=name,
                group=label,
                races=rows.race_id.nunique(),
                runners=len(rows),
                wins=int(winners.sum()),
                market_group_runners=int(
                    rows.market_group.isin(["model_higher", "model_lower"]).sum()
                ),
                win_changes=int(changed[mask].sum()),
                nll_contribution=float(-np.log(relative[winners]).sum() / 331),
                win_brier_delta=float(
                    (
                        (rows.new_win - rows.win) ** 2 - (rows.base_win - rows.win) ** 2
                    ).mean()
                ),
            )

        for label, mask in [
            ("first", data.jump_starts.eq(0)),
            ("1-2", active),
            ("3+", data.jump_starts.ge(3)),
            ("eligible", possible),
            ("changed", changed),
        ]:
            audits.append(scope(label, mask))
    pd.DataFrame(audits).to_csv(OUT / "exposure.csv", index=False)
    assert source["files"]["metrics"] == c.file_sha(OUT / "metrics.csv")
    path = c.ROOT / "docs/research/hurdle-win.csv"
    path.write_bytes((OUT / "metrics.csv").read_bytes())
    print((OUT / "stages.csv").read_text())


if __name__ == "__main__":
    evaluate()
