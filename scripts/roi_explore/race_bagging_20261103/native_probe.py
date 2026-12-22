"""Native cached-score and query-selection acceptance, without any racing data."""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

spec = importlib.util.spec_from_file_location("bagging_probe_backend", Path(__file__).with_name("native_backend.py"))
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)
backend.configure()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261103)
    groups = np.tile(np.array([2, 3, 5, 7]), 20)
    x = rng.normal(size=(int(groups.sum()), 5))
    y = (x[:, 0] + .3 * x[:, 1] + rng.normal(size=len(x)) > 0).astype(int)
    params = dict(objective="binary", metric="binary_logloss", verbosity=-1,
                  num_threads=1, deterministic=True, force_row_wise=True,
                  learning_rate=.1, num_leaves=15, min_data_in_leaf=1,
                  bagging_fraction=.8, bagging_freq=1, seed=17)
    result = {}
    for name, query, counts in [("row", False, groups), ("singleton", True, np.ones(len(x), int)),
                                ("query", True, groups)]:
        ds = lgb.Dataset(x, y, group=counts, free_raw_data=False)
        booster = lgb.Booster(dict(params, bagging_by_query=query), ds)
        errors = []
        for i in range(1, 4):
            booster.update()
            cached = booster._Booster__inner_predict(0).copy()
            external = booster.predict(x, num_threads=1)
            errors.append(float(np.max(np.abs(cached - external))))
            np.savez(args.out / f"{name}-{i}.npz", cached=cached, external=external)
        booster.save_model(str(args.out / f"{name}.txt"))
        (args.out / f"{name}-dump.json").write_text(json.dumps(booster.dump_model(), indent=2) + "\n")
        result[name] = {"cached_external_max_differences": errors}
    lib = Path(lgb.basic._LIB._name)
    report = {"library": str(lib), "library_sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "results": result, "params": params, "n_rows": len(x), "n_queries": len(groups)}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
