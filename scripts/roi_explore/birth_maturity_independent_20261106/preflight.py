"""Independently reconstruct every DOB feature graph from frozen prior observations."""
from common import OWN, ROOT, OUT, OLD, sha, read, write, verify, sources, begin, close, failure
import csv
from datetime import datetime
import hashlib
import numpy as np
import pandas as pd
from features_oracle import build, EXTRA, LAST, KEYS, f32_diagnostic

INVENTORY = ROOT / 'artifacts/birthdate-inventory-20261106'
COHORTS = {'long': ('prepared-input.parquet', 918187, 64701),
           'judged389': ('replay-judged389.parquet', 5254, 389),
           'nearpost21': ('replay-nearpost21.parquet', 265, 21)}


def preserved(old, new):
    pd.testing.assert_frame_equal(old.reset_index(drop=True), new[old.columns].reset_index(drop=True), check_exact=True)
    for c in old:
        if old[c].dtype.kind in 'fc':
            assert old[c].to_numpy().tobytes() == new[c].to_numpy().tobytes(), c


def compare_columns(actual, expected):
    assert actual.columns.tolist() == expected.columns.tolist()
    assert len(actual) == len(expected)
    differences = {}
    for c in actual:
        a, b = actual[c], expected[c]
        np.testing.assert_array_equal(a.isna().to_numpy(), b.isna().to_numpy(), err_msg=c)
        known = a.notna().to_numpy()
        if pd.api.types.is_datetime64_any_dtype(a.dtype):
            np.testing.assert_array_equal(pd.to_datetime(a).to_numpy('datetime64[ns]'), pd.to_datetime(b).to_numpy('datetime64[ns]'), err_msg=c)
        elif a.dtype.kind == 'f':
            aa, bb = a.to_numpy(float), b.to_numpy(float)
            error = float(abs(aa[known] - bb[known]).max(initial=0.))
            assert error <= 1e-10, (c, error)
            differences[c] = {'maximum_float64_absolute_difference': error, **f32_diagnostic(aa, bb)}
        else:
            np.testing.assert_array_equal(a.to_numpy(object)[known], b.to_numpy(object)[known], err_msg=c)
    return differences


def raw_provenance_sample(events):
    # Fixed deterministic sample: every source file's first/last stored source,
    # plus up to400 pseudorandom events and all conflicting-DOB sources.
    chosen = set()
    for _, group in events.groupby('raw_path', sort=True):
        chosen.add(group.index[0]); chosen.add(group.index[-1])
    chosen.update(np.random.default_rng(20261106).choice(len(events), min(400, len(events)), replace=False).tolist())
    chosen.update(events.index[events.horse_id.duplicated(keep=False)].tolist())
    selected = events.loc[sorted(chosen)]
    checked = 0
    for name, group in selected.groupby('raw_path', sort=True):
        wanted = {int(row.line_no): row for row in group.itertuples(index=False)}
        assert len(wanted) == len(group)
        path = (ROOT / name).resolve(); assert path.is_relative_to(ROOT / 'raw_data/jra-van')
        with path.open('rb') as stream:
            for number, raw in enumerate(stream, 1):
                if number not in wanted:
                    continue
                row = wanted.pop(number)
                assert hashlib.sha256(raw).hexdigest() == row.raw_line_sha256
                fields = next(csv.reader([raw.rstrip(b'\r\n').decode('cp932')]))
                assert len(fields) == 73
                normalize = lambda v: v.strip().replace('\u3000', '')
                assert normalize(fields[61]) == row.horse_id
                assert datetime.strptime(normalize(fields[3]), '%Y.%m.%d').date().isoformat() == row.first_observed_date
                assert datetime.strptime(normalize(fields[72]), '%Y%m%d').date().isoformat() == row.birth_date
                checked += 1
                if not wanted:
                    break
        assert not wanted, name
    return {'events_checked': checked, 'source_files_checked': int(selected.raw_path.nunique()),
            'all_conflicting_sources_included': True, 'method': 'file endpoints plus fixedseed400 and all conflicts; no outcome columns accessed'}


def main():
    prep = read(OUT / 'prepare-protocol.json')
    inputs = [ROOT / n for n in prep['input_and_source_sha256']] + [OUT / n for n in read(OUT / 'prepare-output-sha256.json')]
    inputs += [OUT / 'prepare-output-sha256.json', OWN / 'selftest.json', INVENTORY / 'protocol.json',
               INVENTORY / 'output-sha256.json', INVENTORY / 'report.json', INVENTORY / 'birth-events.parquet']
    dest, bindings, started = begin('preflight', inputs)
    try:
        assert read(OWN / 'selftest.json')['status'] == 'PASS'
        verify(prep['input_and_source_sha256']); verify(read(OUT / 'prepare-output-sha256.json'), OUT)
        complete = read(OLD / 'completion-validation.json')
        assert complete['status'] == complete['independent_full'] == complete['independent_preflight'] == 'PASS'
        verify(read(OLD / 'completion-output-sha256.json')); verify(read(OLD / 'protocol.json')['input_and_source_sha256'])
        verify(read(INVENTORY / 'protocol.json')['source_and_input_sha256']); verify(read(INVENTORY / 'output-sha256.json'))
        inventory = read(INVENTORY / 'report.json'); assert inventory['status'] == 'PASS'
        events = pd.read_parquet(INVENTORY / 'birth-events.parquet').reset_index(drop=True)
        assert len(events) == inventory['distinct_horse_DOB_events']
        provenance = raw_provenance_sample(events)
        reports = {}; summary = read(OUT / 'input-summary.json')
        for cohort, (filename, rows, races) in COHORTS.items():
            old = pd.read_parquet(OLD / filename); frame = pd.read_parquet(OUT / filename)
            assert len(frame) == rows and frame.race_id.nunique() == races
            preserved(old, frame); assert frame.columns.tolist() == old.columns.tolist() + EXTRA + [LAST]
            expected = build(events, old)
            graph = pd.read_parquet(OUT / f'graph-{cohort}.parquet')
            graph_differences = compare_columns(graph, expected)
            differences = compare_columns(frame[KEYS + EXTRA + [LAST]], expected[KEYS + EXTRA + [LAST]])
            assert all(frame[c].dtype == np.dtype('float64') for c in EXTRA)
            for c in ('birth_first_observed_date', 'birth_conflict_observed_date', 'birth_peer_last_source_date', LAST):
                known = graph[c].notna()
                assert pd.to_datetime(graph.loc[known, c]).lt(pd.to_datetime(frame.loc[known, 'race_date'])).all()
            assert frame[EXTRA[1]].notna().equals(graph.birth_peer_count.gt(0))
            known = expected.birth_date.notna()
            age = pd.to_numeric(frame.age, errors='coerce')
            mismatches = int((age[known] != frame.year[known] - expected.birth_date[known].dt.year).sum())
            if cohort != 'long':
                assert frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all() and frame.groupby('race_id').y_win.sum().eq(1).all()
                if cohort == 'nearpost21':
                    assert not frame.complete_results.fillna(False).any() and frame[['y_top2', 'y_top3']].isna().all().all()
            reports[cohort] = {'rows': rows, 'races': races, 'old_all_columns_bits_unchanged': True,
                'known_rows': int(known.sum()), 'relative_known_rows': int(expected[EXTRA[1]].notna().sum()),
                'reasons': expected.birth_reason.value_counts().to_dict(), 'nominal_age_mismatches': mismatches,
                'graph_differences': graph_differences, 'differences': differences}
            assert summary['cohorts'][cohort]['rows'] == rows and summary['cohorts'][cohort]['races'] == races
            print(f'independent_birth_maturity_features cohort={cohort} rows={rows}', flush=True)
        result = close(dest, bindings, started, {'birth_events': len(events), 'cohorts': reports,
            'raw_provenance_sample': provenance, 'all_target_graphs_verified': True,
            'strict_prior_DOB_and_conflict_observation_verified': True, 'focal_and_missing_exclusion_verified': True,
            'float32_agreement_is_diagnostic_only': True, 'oldV_provenance_verified': True,
            'inventory_source_and_output_hashes_verified': True})
        write(OWN / 'preflight.json', {'status': 'PASS', 'result_sha256': sha(dest / 'result.json'),
            'output_sha256': sha(dest / 'output-sha256.json'), 'rows': {c: v['rows'] for c, v in reports.items()}, 'new_fits': 0})
        write(OWN / 'source-sha256.json', {str(p.relative_to(ROOT)): sha(p) for p in sources()})
        return result
    except BaseException as error:
        failure(dest, started, error)
        raise


if __name__ == '__main__':
    main()
