"""Compare individual hurdle overlays against the incumbent, preserving v7 market cohorts."""

from unittest.mock import patch
import numpy as np
import pandas as pd
from . import variant_scores as vs
from .hurdle_split import c, hi, OUT, OBJECTIVES, PARTS, STAGES

score = vs.score


def evaluate():
    training = c.sealed(c.read(OUT / "report.json"), "report_sha")
    proof = c.sealed(c.read(hi.OUT / "evaluation.json"), "evaluation_sha")
    price = score.OUT / "market/market.parquet"
    assert c.file_sha(price) == proof["prices"]
    assert training["odds_invariant"] and training["current_and_joint_verified"]
    prices = pd.read_parquet(price)
    groups_path = score.OUT / "hurdle/main-groups.parquet"
    groups = pd.read_parquet(groups_path).reset_index(drop=True)
    old = c.sealed(c.read(hi.OUT / "report.json"), "report_sha")
    reference = {}
    for stage in STAGES:
        key = "binary" + ("_v2" if stage == "v2" else "")
        source = hi.OUT / (key + ".parquet")
        assert old["files"][key] == c.file_sha(source)
        reference[stage] = pd.read_parquet(source)
    compare = vs.KEYS + vs.HEADS + ["base_" + k for k in vs.HEADS]
    details, metrics, windows, summary = {}, {}, [], []
    for method in OBJECTIVES:
        for part in PARTS:
            name = method + "_" + part
            details[name] = {}
            for stage in STAGES:
                key = name + "_" + stage
                path = OUT / (key + ".parquet")
                assert c.file_sha(path) == training["files"][key]
                rows = pd.read_parquet(path)
                pd.testing.assert_frame_equal(
                    rows[compare],
                    reference[stage][compare],
                    check_exact=True,
                    check_dtype=False,
                )
                x, y = score.observations(rows, prices, "base")
                pd.testing.assert_frame_equal(
                    y[vs.KEYS].reset_index(drop=True),
                    groups[vs.KEYS],
                    check_dtype=False,
                )
                if stage == "v7":
                    np.testing.assert_array_equal(
                        y.market_group.to_numpy(), groups.market_group.to_numpy()
                    )
                y["market_group"] = groups.market_group.to_numpy()
                with patch.object(score, "observations", return_value=(x, y)):
                    stats, results, _ = score.compare(rows, prices, "base", "main")
                table = pd.DataFrame(results).assign(model=name, stage=stage)
                vs.confirm(table, rows, y)
                metrics[key] = table
                spans = pd.DataFrame(vs.sliced(rows, y)).assign(model=name, stage=stage)
                windows.append(spans)
                main = (
                    table.loc[table.period.eq("main")]
                    .set_index("metric")
                    .loc[vs.METRICS, "delta"]
                )
                annual = bool(
                    table.loc[table.period.str.fullmatch("[0-9]{4}"), "delta"]
                    .lt(0)
                    .all()
                )
                line = dict(
                    model=name,
                    stage=stage,
                    **main.to_dict(),
                    all_improved=bool(main.lt(0).all()),
                    every_year=annual,
                    improved_windows=int(spans.all_four.sum()),
                )
                details[name][stage] = dict(scores=stats, summary=line)
                summary.append(line)
                print(
                    name,
                    stage,
                    main.round(7).to_list(),
                    line["improved_windows"],
                    flush=True,
                )
    files = {}
    for name, df in [
        ("metrics", pd.concat(metrics.values())),
        ("windows", pd.concat(windows)),
        ("stages", pd.DataFrame(summary)),
    ]:
        path = OUT / (name + ".csv")
        df.to_csv(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                training=c.file_sha(OUT / "report.json"),
                prices=proof["prices"],
                cohort=c.file_sha(groups_path),
                files=files,
                scores=details,
                script_sha=c.file_sha(__file__),
                deployment_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    evaluate()
