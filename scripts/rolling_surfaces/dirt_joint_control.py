"""Place the joint 5% before the same layers, keeping their archived parameters."""

from unittest.mock import patch
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from . import dirt_win33_replay as replay, dirt_win33_predict as win
from . import dirt_joint_refit_up as up
from .dirt_joint import OUT, K, c, cols, LIVE

ARMS = ["fixed_root", "fixed30", "fixed32"]


def insert(old, raw, active):
    result = old.copy()
    result[active] += 0.05 * (raw[active] - old[active])
    return result


def frozen(z, raw, active, root=False):
    history = c.sealed(c.read(replay.prior.OUT / "replay/history.json"), "history_sha")
    prev = replay.prev
    panel = replay.prior.replay.prepare(False)
    if root:
        records = c.sealed(c.read(up.ri.OUT / "inputs.json"), "input_sha")["folds"]
        cards, legacy, stock, opponent, formal = up.d.load()
        # Keep original conversion fits and historical coefficients even though
        # the PL scores entering them changed from January 2023 onward.
        with patch.object(
            up.ri.cv,
            "train",
            side_effect=[v["fit"] for _, v in sorted(records.items())],
        ):
            part, data = up.upfit(up.source(), cards, legacy, stock)
        assert all(
            v["fit"] == records[k]["fit"] and records[k]["last"] < k
            for k, v in data.items()
        )
        block, _ = up.legacy_fit(part, cards, opponent, formal, False)
        pos = panel.race_date.ge("2023")
        np.testing.assert_array_equal(panel.loc[pos, K], block[K])
        panel.loc[pos, up.FIELDS] = block[up.FIELDS].to_numpy(float)
        small = pos & panel.field_size.lt(8)
        panel.loc[small, up.ri.BASE] = panel.loc[small, prev.BASE].to_numpy(float)
        errors = prev.upstream.mistakes(panel)
        panel[errors.columns] = errors
    panel = panel[panel.race_date.ge("2024")].reset_index(drop=True)
    np.testing.assert_array_equal(panel[K], z[K])
    base = insert(z[cols("v30")].to_numpy(float), raw, active)
    results = []
    for key, m in sorted(history["folds"].items()):
        if key < "2024":
            continue
        assert m["last"] < key
        sel = panel.race_date.str[:4].eq(key[:4]) & panel.race_date.str[5:7].lt(
            "07"
        ).eq(key[5:7] == "01")
        test = panel.loc[sel].copy()
        if root:
            feed = prev.prediction(test, m["params"])
            base[sel] = feed[prev.BASE].to_numpy(float)
        else:
            test[replay.ri.BASE] = base[sel]
            feed = prev.extend(test.drop(columns=prev.EVENTS))
        field = feed[feed.field_size.ge(8)]
        offset = prev.parent.joint.Podium(field.race_id).anchor(
            field[prev.BASE].to_numpy(float)
        )
        full = base[sel].copy()
        full[active[sel]] = prev.old.forecast(
            field[K + prev.old.FORM], offset, m["model"]
        )
        feed[prev.parent.FULL] = full
        stage, _ = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
        results.append(stage)
    return base, np.vstack(results)


@patch.object(replay.g.dirt.parents, "_panel", replay.d.stock._panel)
def run():
    z = win.source(False)
    active = z.field_size.ge(8).to_numpy(bool)
    old = z[cols("v32")].to_numpy(float)
    raw = old.copy()
    raw[active, 0] = win.win(z)[active]
    raw = win.direct.marginal(z, raw)

    m = win.learning()
    output = z[K].copy()
    for key, (base, stock) in zip(
        ARMS,
        [
            frozen(z, raw, active, True),
            frozen(z, raw, active),
            (z[cols("v30")].to_numpy(float), insert(old, raw, active)),
        ],
        strict=True,
    ):
        test = z.copy()
        test[cols("v30")] = base
        test[cols("v32")] = stock
        p = win.forecast(test, m)[LIVE]
        p[~active] = old[~active]
        output[cols(key)] = p
        print(key, flush=True)
    path = OUT / "control.parquet"
    output.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                arms=ARMS,
                code=c.file_sha(Path(__file__)),
                note="Diagnostic only, frozen upstream control uses archived pre-2023 residual history.",
                odds_invariant=True,
            ),
            "control_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
