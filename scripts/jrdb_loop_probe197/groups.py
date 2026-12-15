"""197: registry of candidate feature groups (file under artifacts/jrdb-loop-probe197/features)."""

from . import features_b as B
from . import features_b2 as B2
from . import features_k as K
from . import features_s as S
from . import features_sr as SR

GROUPS = {
    "S": {"file": "S.parquet", "numeric": S.FEATURES, "categorical": (), "builder": "features_s.py"},
    "K": {"file": "K.parquet", "numeric": K.FEATURES, "categorical": (), "builder": "features_k.py"},
    "B": {"file": "B.parquet", "numeric": B.FEATURES, "categorical": B.CATEGORICAL, "builder": "features_b.py"},
    # robustness: K without the ratio of the (final) market odds to the JRDB baseline odds
    "KX": {
        "file": "K.parquet",
        "numeric": tuple(n for n in K.FEATURES if n != K.PREFIX + "log_odds_over_kijun"),
        "categorical": (),
        "builder": "features_k.py",
    },
    "B2": {"file": "B2.parquet", "numeric": B2.FEATURES, "categorical": (), "builder": "features_b2.py"},
    "SR": {"file": "SR.parquet", "numeric": SR.FEATURES, "categorical": (), "builder": "features_sr.py"},
    # pedigree diagnostics: existing base columns only
    "DL": {"file": None, "numeric": (), "categorical": ("damsire_line",)},
    "NOSIRE": {"file": None, "numeric": (), "categorical": (), "drop": ("sire_line",)},
}
