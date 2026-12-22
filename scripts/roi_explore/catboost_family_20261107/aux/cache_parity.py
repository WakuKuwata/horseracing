"""Zero-prediction witness that failed baseline caches match the guarded retry."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'artifacts/catboost-family-20261107'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    archive = json.loads((OUT/'failed-cache-archive.json').read_text())
    assert archive['status']=='PASS' and archive['cache_files']==3
    evidence = {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
        str((OUT/'failed-cache-archive.json').relative_to(ROOT)): sha(OUT/'failed-cache-archive.json')}
    records=[]
    for item in archive['records']:
        old, new = ROOT/item['archive_path'], ROOT/item['original_path']
        assert sha(old)==item['sha256'] and sha(old)==sha(new)
        pd.testing.assert_frame_equal(pd.read_parquet(old),pd.read_parquet(new),check_exact=True)
        evidence.update({str(p.relative_to(ROOT)):sha(p) for p in [old,new]})
        records.append({'old':item['archive_path'],'new':item['original_path'],'byte_equal':True,'all_columns_exact':True})
    with (OUT/'failed-cache-parity.json').open('x') as stream:
        json.dump({'status':'PASS','files_checked':3,'records':records,'new_fits':0,'native_predictions':0,
            'evidence_sha256':evidence},stream,indent=2)
    print('PASS3 baseline caches exactly preserved; native predictions0/fits0')

if __name__=='__main__':
    main()
