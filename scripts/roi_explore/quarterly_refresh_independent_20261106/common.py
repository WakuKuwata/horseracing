"""Create-once evidence utilities shared only by the independent auditors."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import hashlib
import json
from pathlib import Path
import time
import traceback

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
OWN=ROOT/'artifacts/quarterly-refresh-independent-20261106'
OWN.mkdir(exist_ok=True)
OUT=ROOT/'artifacts/quarterly-refresh-20261106'
OLD=ROOT/'artifacts/track-variant-20261104'
MATH=ROOT/'artifacts/first3f-scarcity-recheck-independent-20261103/math_oracle.py'

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False,default=str)
        stream.write('\n')

def verify(mapping,base=ROOT):
    for name,digest in mapping.items():
        assert sha(base/name)==digest,name

def sources():
    return sorted([*SRC.glob('*.py'),MATH])

def begin(phase,inputs):
    dest=OWN/phase
    dest.mkdir(exist_ok=False)
    manifest={str(p.relative_to(ROOT)):sha(p) for p in sorted(set([*sources(),*inputs]))}
    write(dest/'protocol.json',{'phase':phase,'source_and_input_sha256':manifest,'new_fits':0,'new_database_calls':0,'threads':1})
    return dest,manifest,time.monotonic()

def close(dest,manifest,started,result):
    verify(manifest)
    result.update(status='PASS',new_fits=0,new_database_calls=0,elapsed_seconds=time.monotonic()-started)
    write(dest/'result.json',result)
    write(dest/'output-sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print(json.dumps({'status':'PASS','phase':dest.name,'elapsed_seconds':result['elapsed_seconds']}),flush=True)
    return result

def failure(dest,started,error):
    write(dest/'failure.json',{'error':str(error),'type':type(error).__name__,'traceback':traceback.format_exc(),
                             'elapsed_seconds':time.monotonic()-started,'new_fits':0})
