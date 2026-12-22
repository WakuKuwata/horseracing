"""Candidate-only 41 win-probability adjustment, preserving incumbent race mass."""
import numpy as np
from scripts.jrdb_morning184 import common as C
from horseracing_training.source_exclusive180.production import native_frame_sha

KEYS=['race_id','horse_id','race_date']
FEATURE='candidate_sire_turf_long'

def apply(frame, candidate_frame, manifest):
    """Apply the frozen fold; missing feature means zero log adjustment.

    Caller verifies source proof and that incumbent is the trained round-204 model.
    """
    C.require(len(frame)>=2 and not frame.duplicated(KEYS).any()
              and not candidate_frame.duplicated(KEYS).any(), 'PEDIGREE41_FIELD_INVALID')
    field=frame.reset_index(drop=True)
    joined=field[KEYS].merge(candidate_frame[KEYS+[FEATURE]],on=KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
    C.require(joined['_merge'].eq('both').all() and joined[KEYS].equals(field[KEYS]), 'PEDIGREE41_FIELD_UNMATCHED')
    fold=manifest['fold']; base=field.p_raw.to_numpy(float); raw=joined[FEATURE].to_numpy(float)
    C.require(fold['status']=='OK' and np.isfinite([fold['mean'],fold['scale'],fold['coefficient']]).all()
              and fold['scale']>0 and np.isfinite(base).all() and (base>0).all() and (base<=1).all()
              and not np.isinf(raw).any(), 'PEDIGREE41_INPUT_INVALID')
    z=np.zeros(len(field)); valid=np.isfinite(raw); z[valid]=np.clip((raw[valid]-fold['mean'])/fold['scale'],-4,4)
    race=field.race_id.factorize(sort=False)[0]; mass=np.bincount(race,weights=base)[race]
    scores=base*np.exp(np.clip(fold['coefficient']*z,-20,20)); output=mass*scores/np.bincount(race,weights=scores)[race]
    C.require(np.isfinite(output).all() and (output>0).all(), 'PEDIGREE41_OUTPUT_INVALID')
    fallback=np.isin(race,race[output>1]); output=np.where(fallback,base,output)
    C.require(np.allclose(np.bincount(race,weights=output)[race],mass,rtol=0,atol=1e-12), 'PEDIGREE41_MASS_CHANGED')
    updated=field.assign(p_raw=output)
    audit={'status':'PROCESSED','round':41,'mean':fold['mean'],'scale':fold['scale'],'coefficient':fold['coefficient'],
           'feature_nonmissing':int(valid.sum()),'baseline_prediction_sha':native_frame_sha(field),
           'adjusted_prediction_sha':native_frame_sha(updated),'fallback_race_ids':sorted(field.loc[fallback,'race_id'].unique().tolist())}
    return updated,audit
