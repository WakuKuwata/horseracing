"""Score separate hurdle heads, keeping the final incumbent market cohorts fixed."""

import numpy as np
import pandas as pd
from . import variant_scores as vs
from .dirt_diagnosis import PLAN, ROOT, c

score = vs.score
KEYS = vs.KEYS
OUT = ROOT / "hurdle"


def evaluate():
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    training = c.sealed(c.read(OUT / "report.json"), "report_sha")
    old = vs.ROOT / "hurdle"
    proof = c.sealed(c.read(old / "evaluation.json"), "evaluation_sha")
    price = score.OUT / "market/market.parquet"
    assert c.file_sha(price) == proof["prices"]
    prices = pd.read_parquet(price)
    original = old / "exp3.parquet"
    assert c.file_sha(original) == proof["inputs"]["exp3"]
    ref = pd.read_parquet(original)
    cohort = pd.read_parquet(score.OUT / "hurdle/main-groups.parquet")
    assert training["current_and_exp3_exact"] and training["odds_invariant"]
    data, rolling, details, stages = [], [], {}, []
    for model in ("exp3", "independent", "binary"):
        for stage in ("v7", "v2"):
            name = model + ("_v2" if stage == "v2" else "")
            path = OUT / (name + ".parquet")
            if name == "exp3":
                z = ref
            else:
                assert c.file_sha(path) == training["files"][name]
                z = pd.read_parquet(path)
            check = KEYS + vs.HEADS
            if stage == "v7":
                check += ["base_" + k for k in vs.HEADS]
            pd.testing.assert_frame_equal(
                z[check], ref[check], check_exact=True, check_dtype=False
            )
            x, y = score.observations(z, prices, "base")
            pd.testing.assert_frame_equal(
                y[KEYS].reset_index(drop=True),
                cohort[KEYS].reset_index(drop=True),
                check_dtype=False,
            )
            y["market_group"] = cohort.market_group.to_numpy()
            delta = vs.losses(z, "base_", "new_") + [vs.group_loss(y)]
            stages.append(
                dict(
                    model=model,
                    stage=stage,
                    **dict(zip(vs.METRICS, delta, strict=True)),
                )
            )
            if stage == "v2":
                continue
            stats, results, groups = score.compare(z, prices, "base", "main")
            pd.testing.assert_frame_equal(
                groups.reset_index(drop=True),
                cohort.reset_index(drop=True),
                check_dtype=False,
            )
            table = pd.DataFrame(results).assign(model=model)
            vs.confirm(table, z, y)
            np.testing.assert_allclose(
                table.loc[table.period.eq("main")]
                .set_index("metric")
                .loc[vs.METRICS, "delta"],
                delta,
                atol=1e-12,
                rtol=0,
            )
            data.append(table)
            spans = pd.DataFrame(vs.sliced(z, y)).assign(model=model)
            rolling.append(spans)
            details[model] = dict(
                scores=stats,
                all_improved=max(delta) < 0,
                every_year=bool(
                    table.loc[table.period.str.fullmatch("[0-9]{4}"), "delta"]
                    .lt(0)
                    .all()
                ),
                windows=int(spans.all_four.sum()),
            )
    frame = pd.DataFrame(stages)
    print(frame.round(7).to_string(index=False))
    files = {}
    for key, table in [
        ("stages", frame),
        ("metrics", pd.concat(data)),
        ("windows", pd.concat(rolling)),
    ]:
        path = OUT / (key + ".csv")
        table.to_csv(path, index=False)
        files[key] = c.file_sha(path)
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                scores=details,
                training=c.file_sha(OUT / "report.json"),
                prices=proof["prices"],
                code=c.file_sha(__file__),
                plan=c.file_sha(PLAN),
                files=files,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    evaluate()
