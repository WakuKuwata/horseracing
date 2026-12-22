"""One-off frozen-file codec diagnosis; zero model loads/predict/DB/HTTP."""
import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

BASE = Path('artifacts/highhit-forward-capture-20261107/run02')
OUT = Path('artifacts/highhit-forward-capture-independent-20261107')
spec = importlib.util.spec_from_file_location('independent', 'scripts/roi_explore/highhit_forward_capture_independent_20261107/audit_retry01.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
protocol = a.read(BASE/'protocol.json')
bundle = BASE/'frozen-model-repo'/protocol['model_bundle']
manifest = a.read(bundle)
features = pd.read_parquet(BASE/'features-preweight.parquet')
first = a.read(BASE/'first-snapshot.json')
diffs = []
matrices = []
for target in first['targets']:
    rid = target['race']['race_id']
    rows = features.loc[features.race_id.eq(rid)].sort_values('horse_id', kind='stable').reset_index(drop=True)
    pred = a.read(BASE/f'prediction-{rid}.json')
    for member, saved_member in zip(manifest['members'], pred['members'], strict=True):
        with (bundle.parent/member['artifact_dir']/'preprocessor.pkl').open('rb') as f:
            prep = pickle.load(f)
        data = rows.copy()
        for col in prep['categorical_cols']:
            data[col] = data[col].astype('category')
        cols = prep['feature_cols']
        for col in cols:
            if col not in prep['categorical_cols'] and col not in prep['encoders']:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        encoded = data[cols].drop(columns=list(prep['encoders']))
        for col, enc in prep['encoders'].items():
            encoded[col] = data[col].astype(object).map(enc.mapping).fillna(enc.prior).astype(float)
        encoded = encoded[cols]
        file = BASE/f"encoded-{rid}-{member['id']}.parquet"
        actual = pd.read_parquet(file)
        assert actual.columns.tolist() == encoded.columns.tolist() and actual.index.equals(encoded.index)
        patched = actual.copy()
        mismatch = []
        for col in cols:
            x, y = actual[col], encoded[col]
            try:
                pd.testing.assert_series_equal(x, y, check_exact=True)
            except AssertionError:
                assert isinstance(x.dtype, pd.CategoricalDtype) and isinstance(y.dtype, pd.CategoricalDtype), col
                assert len(x.cat.categories) == len(y.cat.categories) == 0, col
                assert x.cat.ordered is y.cat.ordered is False
                assert x.isna().all() and y.isna().all()
                assert np.array_equal(x.cat.codes, y.cat.codes) and (x.cat.codes == -1).all()
                rec = {'file': str(file), 'race_id': rid, 'member_id': member['id'], 'column': col,
                       'rows': len(x), 'saved_categories_dtype': str(x.cat.categories.dtype),
                       'rebuilt_categories_dtype': str(y.cat.categories.dtype), 'saved_categories': [],
                       'rebuilt_categories': [], 'ordered': False, 'all_missing_both': True,
                       'all_codes_minus_one_both': True, 'source_dtype_receipt': saved_member['encoded_matrix']['source_dtypes'][col],
                       'readback_dtype_receipt': saved_member['encoded_matrix']['readback_dtypes'][col]}
                diffs.append(rec)
                mismatch.append(col)
                patched[col] = x.cat.set_categories(y.cat.categories)
        pd.testing.assert_frame_equal(patched, encoded, check_exact=True)
        # Match installed LightGBM input logic: categories -> integer codes; -1 -> NaN.
        def numeric(frame):
            out = frame.copy()
            for col in cols:
                if isinstance(out[col].dtype, pd.CategoricalDtype):
                    out[col] = out[col].cat.codes.replace({-1: np.nan})
            return out.to_numpy(dtype=float)
        np.testing.assert_array_equal(numeric(actual), numeric(encoded), strict=True)
        matrices.append({'file': str(file), 'rows': len(actual), 'columns': len(cols), 'empty_category_codec_columns': mismatch,
                         'all_other_columns_exact': True, 'native_numeric_arrays_exact_including_nan': True})
result = {'status': 'DIAGNOSED_CODEC_ONLY', 'first_failed_file': diffs[0]['file'], 'first_failed_column': diffs[0]['column'],
          'matrices_checked': len(matrices), 'differences': diffs, 'matrices': matrices,
          'native_model_loads': 0, 'native_predictions': 0, 'DB_calls': 0, 'HTTP_calls': 0,
          'retry01_original_native_predictions_before_failure': 0,
          'retry01_original_progress': ['all parent/model bindings verified at start', '6 model mirror files+metadata verified',
           'model/stage cutoff verified', 'first snapshot clocks/SQL/current COUNT verified', 'all 5 static digests verified',
           'all raw4 SHA/row/column contracts verified', 'raw4 prior-result scope verified', 'original SQL numeric values verified',
           'runtime/native SHA verified', '138 rebuilt features exact for all 5 targets', '6 model bodies loaded (no prediction)',
           'first target history/career counts exact', 'first encoded matrix stopped at empty going categorical metadata'],
          'remaining_full_checks': ['30 native predictions and all heads', 'second snapshot prices/static/clocks',
                                    'all eligibility reasons', 'durable decision/status/admission receipts', 'post bindings']}
assert len(matrices) == 30
with (OUT/'codec-diagnosis.json').open('x') as f:
    json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    f.write('\n')
print(json.dumps({'status': result['status'], 'matrices': len(matrices), 'differences': len(diffs),
                  'columns': sorted(set(r['column'] for r in diffs)), 'first_file': diffs[0]['file']}))
