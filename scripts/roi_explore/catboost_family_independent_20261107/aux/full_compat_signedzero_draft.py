"""Check-only recovery for four CatBoost metadata numbers; frozen scoring stays intact."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'

import argparse
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

SOURCE=Path(__file__).resolve()
QASOURCE=SOURCE.parents[1]
sys.path.insert(0,str(QASOURCE))
from common import ROOT,OWN,OUT,sha,read,write,verify
from features_oracle import imports,PARAMS,predictive_payload,YEARS,SEEDS
import numpy as np

ALLOWED=('bayesian_matrix_reg','learning_rate','rsm','subsample')
PREP=OWN/'compatibility-preparation'
PROTOCOL=OWN/'full-compat-protocol.json'
ORIGINAL_ASSERT="assert resolved==spec['resolved_params']==receipt['resolved_params']"
REPLACEMENT_ASSERT="assert _metadata_compatibility(resolved,spec['resolved_params'],receipt['resolved_params'],model,member)"


def exact(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return set(a)==set(b) and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return np.asarray([a],dtype='>f8').tobytes()==np.asarray([b],dtype='>f8').tobytes()
    return a==b


def strict_params(actual,expected):
    """Only observed top-level float rendering can differ; no epsilon comparison."""
    assert type(actual) is dict and type(expected) is dict and set(actual)==set(expected)
    differences={}
    for name,old in expected.items():
        current=actual[name]
        if exact(current,old):
            continue
        assert name in ALLOWED,(name,'not a registered representation field')
        assert type(old) is float and type(current) is float,(name,'float types changed')
        assert np.isfinite(old) and np.isfinite(current)
        rendered=float(format(old,'.10g'))
        assert current==rendered,(name,'not the exact observed ten-significant-digit serialization')
        assert np.float32(old).tobytes()==np.float32(current).tobytes(),(name,'float32 bits differ')
        differences[name]={'saved':old,'loaded':current,'loaded_equals_saved_10g':True,'float32_bits_equal':True}
    return differences


def payload_equal(a,b):
    assert exact(predictive_payload(a),predictive_payload(b)), 'Predictive trees,quantization or scale/bias changed'
    return True


def frozen_full():
    path=QASOURCE/'full.py'
    parent=read(OUT/'protocol.json')
    assert parent['input_and_source_sha256'][str(path.relative_to(ROOT))]==sha(path)
    spec=importlib.util.spec_from_file_location('catboost_family_frozen_full_compatibility',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def native_source(full):
    original=inspect.getsource(full.native)
    assert original.count(ORIGINAL_ASSERT)==1
    amended=original.replace(ORIGINAL_ASSERT,REPLACEMENT_ASSERT)
    a,b=ast.parse(original),ast.parse(amended)
    oldnode=ast.parse(ORIGINAL_ASSERT).body[0]
    newnode=ast.parse(REPLACEMENT_ASSERT).body[0]
    matches=[]
    for node in ast.walk(a):
        if isinstance(node,ast.Assert) and ast.dump(node)==ast.dump(oldnode):
            matches.append(node)
    assert len(matches)==1
    matches[0].test=copy.deepcopy(newnode.test)
    assert ast.dump(a)==ast.dump(b),'The adapter changed more than the registered metadata assertion'
    return original,amended


def members():
    result=[(OUT/'fits'/f'year_{year}'/'catboost'/f'seed_{seed:02}',300) for year in YEARS for seed in SEEDS]
    result += [(OUT/'repeat-aa'/f'repeat_{i:02}',300) for i in (1,2)]
    result += [(OUT/'smoke/year_2026/catboost/seed_01',3)]
    return result


def prepare():
    """Metadata and JSON export only; no native predictions or parameter fits."""
    full=frozen_full();original,amended=native_source(full)
    paths=[SOURCE,QASOURCE/'full.py',OUT/'protocol.json',OUT/'fit-complete.json',OUT/'repeat-aa-report.json',OUT/'smoke-report.json']
    for member,_ in members():
        paths += [member/n for n in ('model.cbm','model.json','feature_spec.json','receipt.json')]
    before={str(p.relative_to(ROOT)):sha(p) for p in paths}
    PREP.mkdir(parents=True,exist_ok=False)
    write(PREP/'protocol.json',{'status':'FROZEN','source_and_input_sha256':before,
        'allowed_fields':list(ALLOWED),'guard':'loaded==float(format(saved,.10g)) AND float32 bit equality; all other keys/types exact',
        'original_native_source_sha256':hashlib.sha256(original.encode()).hexdigest(),
        'adapted_native_source_sha256':hashlib.sha256(amended.encode()).hexdigest(),
        'AST_assertions_changed':1,'new_fits':0,'new_predictions':0})
    CB,_=imports();proof={}
    for member,rounds in members():
        spec,receipt=read(member/'feature_spec.json'),read(member/'receipt.json')
        assert exact(spec['resolved_params'],receipt['resolved_params'])
        assert exact(spec['params'],dict(PARAMS,iterations=rounds,random_seed=receipt['seed']))
        assert exact(spec['params'],receipt['requested_params'])
        verify(receipt['hashes'],member)
        model=CB.CatBoostClassifier().load_model(str(member/'model.cbm'))
        resolved=model.get_all_params();differences=strict_params(resolved,spec['resolved_params'])
        assert model.tree_count_==rounds and model.feature_names_==spec['feature_order']
        output=PREP/'loaded'/member.relative_to(OUT)/'model.json'
        output.parent.mkdir(parents=True,exist_ok=True)
        assert not output.exists()
        model.save_model(str(output),format='json')
        payload_equal(read(member/'model.json'),read(output))
        name=str(member.relative_to(OUT))
        proof[name]={'model_sha256':sha(member/'model.cbm'),'saved_json_sha256':sha(member/'model.json'),
            'loaded_json_sha256':sha(output),'loaded_json':str(output.relative_to(ROOT)),
            'resolved_before_save':spec['resolved_params'],'resolved_after_load':resolved,
            'exact_representation_differences':differences,'predictive_payload_exact':True,'rounds':rounds}
    assert len(proof)==27
    verify(before)
    write(PREP/'result.json',{'status':'PASS','members':proof,'models_checked':27,
        'representation_differences':sum(len(v['exact_representation_differences']) for v in proof.values()),
        'new_fits':0,'new_predictions':0,'guard_changes':1,'predictive_parameter_changes':0,'model_file_changes':0})
    write(PREP/'output-sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in PREP.rglob('*') if p.is_file()})
    print('PASS independent27-model metadata and predictive-payload proof; predictions/fits0',flush=True)


def freeze():
    proof=read(PREP/'result.json');assert proof['status']=='PASS' and proof['models_checked']==27
    verify(read(PREP/'protocol.json')['source_and_input_sha256']);verify(read(PREP/'output-sha256.json'))
    paths={SOURCE,*QASOURCE.glob('*.py'),OUT/'protocol.json',OUT/'protocol-sha256.json',
        OWN/'source-sha256.json',OWN/'preflight/result.json',OWN/'preflight/output-sha256.json'}
    paths.update(p for p in PREP.rglob('*') if p.is_file())
    # Freeze after author replay's sole guarded retry is closed, before QA scoring.
    paths.update(p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    author_aux=ROOT/'scripts/roi_explore/catboost_family_20261107/aux'
    if author_aux.exists():paths.update(author_aux.glob('*.py'))
    paths.update((ROOT/'docs/plan').glob('catboost-family*20261107.md'))
    full=frozen_full();original,amended=native_source(full)
    write(PROTOCOL,{'status':'FROZEN','source_and_input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
        'original_main_protocol_sha256':sha(OUT/'protocol.json'),'original_full_source_sha256':sha(QASOURCE/'full.py'),
        'original_native_source_sha256':hashlib.sha256(original.encode()).hexdigest(),
        'adapted_native_source_sha256':hashlib.sha256(amended.encode()).hexdigest(),
        'AST_assertions_changed':1,'numerical_functions_changed':0,'allowed_fields':list(ALLOWED),
        'guard':'exact .10g representation and same float32 bits; no epsilon; strict unlisted types/values',
        'native_parameter_fits':0,'policy_threshold_changes':0,'calibration_changes':0,
        'CI_or_gate_changes':0,'metadata_preparation_sha256':sha(PREP/'result.json')})
    write(OWN/'full-compat-protocol-sha256.json',{'sha256':sha(PROTOCOL)})
    verify(read(PROTOCOL)['source_and_input_sha256'])
    print('Frozen independent check-only compatibility protocol before first full audit',flush=True)


def verify_compatibility():
    assert read(OWN/'full-compat-protocol-sha256.json')['sha256']==sha(PROTOCOL)
    protocol=read(PROTOCOL);verify(protocol['source_and_input_sha256'])
    assert protocol['AST_assertions_changed']==1 and protocol['numerical_functions_changed']==0
    return protocol


def run():
    verify_compatibility()
    assert not (OWN/'full').exists(),'Canonical full audit must never have run before'
    proof=read(PREP/'result.json')['members']
    full=frozen_full();original,amended=native_source(full)
    protocol=read(PROTOCOL)
    assert hashlib.sha256(original.encode()).hexdigest()==protocol['original_native_source_sha256']
    assert hashlib.sha256(amended.encode()).hexdigest()==protocol['adapted_native_source_sha256']
    def metadata_compatibility(actual,expected,receipt_expected,model,member):
        assert exact(expected,receipt_expected)
        strict_params(actual,expected)
        name=str(member.relative_to(OUT));record=proof[name]
        assert exact(expected,record['resolved_before_save']) and exact(actual,record['resolved_after_load'])
        assert sha(member/'model.cbm')==record['model_sha256']
        assert sha(member/'model.json')==record['saved_json_sha256']
        loaded=ROOT/record['loaded_json'];assert sha(loaded)==record['loaded_json_sha256']
        payload_equal(read(member/'model.json'),read(loaded))
        assert model.tree_count_==record['rounds']
        return True
    full.__dict__['_metadata_compatibility']=metadata_compatibility
    # Source/AST-checked one-assertion substitution. Every prediction operation,
    # pooling operation, native call, metric, ledger and gate remains frozen.
    exec(compile(amended,str(SOURCE)+':one_registered_assertion','exec'),full.__dict__)
    original_close=full.close
    def close_with_evidence(dest,bindings,started,result):
        verify_compatibility()
        result['metadata_compatibility']={'status':'PASS','protocol_sha256':sha(PROTOCOL),
            'metadata_preparation_sha256':sha(PREP/'result.json'),'models_checked':27,
            'AST_assertions_changed':1,'numerical_functions_changed':0,'new_fits':0,
            'predictive_parameter_changes':0,'frozen_core_source_unchanged':True}
        return original_close(dest,bindings,started,result)
    full.close=close_with_evidence
    sys.argv=[str(QASOURCE/'full.py')]
    return full.main()


def selftest():
    saved={k:v for k,v in zip(ALLOWED,(.10000000149011612,.05000000074505806,.800000011920929,.800000011920929))}
    saved.update(depth=6,has_time=True,other_float=.5,nested={'value':2.})
    loaded={k:float(format(v,'.10g')) if k in ALLOWED else copy.deepcopy(v) for k,v in saved.items()}
    cases=[]
    assert strict_params(saved,saved)=={}
    assert set(strict_params(loaded,saved))==set(ALLOWED)
    cases.extend(['exact_values_allowed','only_four_observed_10g_float32_renderings_allowed'])
    def rejects(actual,expected=saved):
        try:strict_params(actual,expected)
        except AssertionError:return
        raise AssertionError('Invalid compatibility metadata was accepted')
    invalid=copy.deepcopy(loaded);invalid['learning_rate']=saved['learning_rate']+1e-12
    assert np.float32(invalid['learning_rate']).tobytes()==np.float32(saved['learning_rate']).tobytes()
    rejects(invalid);cases.append('same_float32_but_not_exact_10g_rejected')
    invalid=copy.deepcopy(loaded);invalid['learning_rate']+=1e-5
    rejects(invalid);cases.append('different_predictive_float32_rejected')
    rejects({'learning_rate':1.00000006},{'learning_rate':1.0000000596046446})
    cases.append('10g_rounding_crossing_float32_midpoint_rejected')
    invalid=copy.deepcopy(loaded);invalid['depth']=7
    rejects(invalid);cases.append('unlisted_integer_change_rejected')
    invalid=copy.deepcopy(loaded);invalid['other_float']=float(np.nextafter(.5,1.))
    rejects(invalid);cases.append('unlisted_small_float_change_rejected')
    invalid=copy.deepcopy(loaded);invalid['rsm']=str(invalid['rsm'])
    rejects(invalid);cases.append('changed_type_rejected')
    invalid=copy.deepcopy(loaded);invalid['nested']['value']=3.
    rejects(invalid);cases.append('nested_metadata_change_rejected')
    invalid=copy.deepcopy(loaded);invalid.pop('has_time')
    rejects(invalid);cases.append('missing_parameter_rejected')
    full=frozen_full();original,amended=native_source(full)
    assert original!=amended
    cases.append('source_and_AST_prove_only_one_metadata_assertion_replaced')
    doc={'oblivious_trees':[{'leaf_values':[1.,2.]}],'features_info':{'borders':[.3]},'scale_and_bias':[1.,[0.]],'model_info':{'timestamp':'old'}}
    changed=copy.deepcopy(doc);changed['model_info']['timestamp']='new';payload_equal(doc,changed)
    changed['features_info']['borders']=[.4]
    try:payload_equal(doc,changed)
    except AssertionError:pass
    else:raise AssertionError('Changed quantization was accepted')
    cases.append('nonpredictive_metadata_ignored_but_quantization_payload_changes_rejected')
    zeros=copy.deepcopy(doc);zeros['oblivious_trees'][0]['leaf_values']=[-0.,2.]
    positive=copy.deepcopy(zeros);positive['oblivious_trees'][0]['leaf_values']=[0.,2.]
    try:payload_equal(zeros,positive)
    except AssertionError:pass
    else:raise AssertionError('Predictive payload signed-zero change was accepted')
    cases.append('predictive_payload_signed_zero_requires_IEEE64_bit_equality')
    return {'status':'PASS','synthetic_cases':len(cases),'cases':cases,'new_fits':0,'new_predictions':0,
        'source_sha256':{str(SOURCE.relative_to(ROOT)):sha(SOURCE),str((QASOURCE/'full.py').relative_to(ROOT)):sha(QASOURCE/'full.py')}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','freeze','run','selftest'))
    arg=parser.parse_args().command
    if arg=='selftest':print(json.dumps(selftest(),indent=2))
    else:{'prepare':prepare,'freeze':freeze,'run':run}[arg]()
