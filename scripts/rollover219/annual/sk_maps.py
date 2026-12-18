"""219 第 2 段 b: S+K の年次版のカテゴリの辞書を、学習の行だけから作る(モデルは作り直さない)。

2026 年の採用文書の辞書(`source-adoption201/release-v1/category-maps.json`)と同じ手順。
同じコードを 2007〜2025 年の行で回すと本番の辞書と一致することを先に確かめてから書く。

  live/.venv/bin/python -m scripts.rollover219.annual.sk_maps <run の S+K フォルダ> [--through 2026-11-08]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PROD = ROOT / "artifacts/source-adoption201/release-v1/category-maps.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--through", default="2026-11-08")
    a = p.parse_args()
    from horseracing_training.jrdb_feature_cycle179.model import category_maps
    from scripts.jrdb_loop_probe197 import fit as F

    frame = F.load("S+K")
    numeric, categorical = F.schema("S+K")
    prod = json.loads(PROD.read_bytes())
    dates = pd.to_datetime(frame.race_date)
    old = frame.loc[dates.dt.year.between(2007, 2025)]
    m, o = category_maps(old, categorical)
    if not (m == prod["cat_maps"] and o == prod["observed_categories"] and categorical == prod["categorical"]
            and numeric == prod["numeric"] and len(old) == prod["training_rows"]):
        raise SystemExit("2026 procedure check failed: maps differ from production")
    train = frame.loc[dates.dt.year.ge(2007) & dates.le(pd.Timestamp(a.through))]
    maps, observed = category_maps(train, categorical)
    doc = {"schema_version": "annual219-sk-maps-v1", "train_from": "2007-01-01", "data_through": a.through,
           "training_last_race_date": str(train.race_date.max()), "training_rows": len(train), "numeric": numeric,
           "categorical": categorical, "cat_maps": maps, "observed_categories": observed,
           "reconstructed_from_training_only": True,
           "procedure_check_2026": "same code on 2007-2025 equals artifacts/source-adoption201/release-v1/category-maps.json"}
    out = a.folder / "category-maps.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(train), "out": str(out)}))


if __name__ == "__main__":
    main()
