"""219 第 2 段 b: 新しい読み込み(annual219.serving)を、2026 年版で今の本番の読み込みと比べる。

同じ道具で作った 2026 年版の一覧を新しい読み込みで読み、`load_native_production` の束とヘッドごとに比べる。
- モデルの sha が同じ
- 各段の 2026 年の学習の表の行(既定 400 レース)から作る入力の行列が同じ(NaN の位置も)
- 各段の予測の関数の出力がビット同じ(180/C112/P128 = production._mean、CLR = 191、S+K = 201、204 = predict)

  live/.venv/bin/python -m scripts.rollover219.annual.check_loader <annual-2026.json> [--races 400]
本番の成果物・設定は読むだけ。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config/source-exclusive-model180.json"


def sample(frame, races):
    frame = frame.loc[pd.to_datetime(frame.race_date).dt.year.eq(2026)]
    keep = frame.race_id.drop_duplicates().iloc[:races]
    return frame.loc[frame.race_id.isin(keep)].reset_index(drop=True)


def same_matrix(a, b):
    return (
        a.shape == b.shape
        and np.array_equal(np.isnan(a), np.isnan(b))
        and np.array_equal(np.nan_to_num(a), np.nan_to_num(b))
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--races", type=int, default=400)
    a = p.parse_args()
    from horseracing_training.annual219 import probes, serving
    from horseracing_training.jrdb_feature_cycle179.model import design_matrix
    from horseracing_training.source_exclusive180 import production as P
    from horseracing_training.source_exclusive180.production import (
        load_native_production,
    )
    from horseracing_training.source_exclusive180.runner import _eligible

    from scripts.jrdb_loop_probe197 import fit as F
    from scripts.jrdb_production191 import model as M191
    from scripts.jrdb_production201 import model as M201
    from scripts.jrdb_production204 import model as M204
    from scripts.rollover219.annual.g1_probes import REGS

    config = json.loads(CONFIG.read_bytes())
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha

    prod = load_native_production(
        config["registration_path"],
        expected_registration_file_sha=config["registration_file_sha"],
        quality_path=config["quality_path"],
        expected_quality_file_sha=config["quality_file_sha"],
        activation=config,
        expected_activation_sha=identity_sha(config),
    )
    doc = json.loads(a.manifest.read_bytes())
    _, heads, binding = serving.load_annual_heads(
        a.manifest, expected_annual_sha=doc["annual_sha"], activation=config
    )
    base_reg = json.loads(
        (ROOT / "artifacts/source-exclusive180/registration.json").read_bytes()
    )
    tables = {
        h: sample(_eligible(pd.read_parquet(base_reg["rows_path"])), a.races)
        for h in serving.BASE_HEADS
    }
    for arm in ("C112", "P128", "CLR"):
        R = probes.module(arm)
        data, _, _ = R.input_schema(R.validate_registration(REGS[arm]), arm)
        tables[serving.HEAD_OF[arm]] = sample(
            R._eligible(pd.read_parquet(data["path"])), a.races
        )
    tables["winSK"] = sample(F.load("S+K"), a.races)
    m204 = sample(
        pd.read_parquet(ROOT / "artifacts/sk-10am-market204/evaluation.parquet"),
        a.races,
    ).assign(lead_minutes=90.0)
    for h in ("winSK204", "marketSK204", "winSK204Annual15"):
        tables[h] = m204
    result = {
        "heads": {},
        "prod_heads": sorted(prod.heads),
        "annual_heads": sorted(heads),
    }
    for head in sorted(heads):
        old, new, rows = prod.heads[head], heads[head], tables[head]
        row = {
            "seeds": len(new),
            "model_shas_same": [s.manifest["model_sha"] for s in old]
            == [s.manifest["model_sha"] for s in new],
            "matrix_same": all(
                same_matrix(
                    design_matrix(rows, o.manifest), design_matrix(rows, n.manifest)
                )
                for o, n in zip(old, new, strict=True)
            ),
            "rows": len(rows),
        }
        if head in serving.BASE_HEADS or head in ("win112", "win128"):
            row["prediction_same"] = bool(
                np.array_equal(P._mean(old, rows), P._mean(new, rows))
            )
        elif head == "winCLR":
            row["prediction_same"] = bool(
                np.array_equal(
                    M191._mean_prediction(old, rows), M191._mean_prediction(new, rows)
                )
            )
        elif head == "winSK":
            row["prediction_same"] = bool(
                np.array_equal(
                    M201.mean_prediction(old, rows), M201.mean_prediction(new, rows)
                )
            )
        result["heads"][head] = row
    market_old, market_new = prod.heads["marketSK204"], heads["marketSK204"]
    for head in ("winSK204", "winSK204Annual15"):
        result["heads"][head]["prediction_same"] = bool(
            np.array_equal(
                M204.predict(prod.heads[head], market_old, m204),
                M204.predict(heads[head], market_new, m204),
            )
        )
    result["all_same"] = result["prod_heads"] == result["annual_heads"] and all(
        all(v for k, v in r.items() if k.endswith("_same"))
        for r in result["heads"].values()
    )
    result["binding_sha"] = binding["binding_sha"]
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
