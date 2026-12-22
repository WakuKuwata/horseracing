"""Reuse the frozen original quote151 inference unchanged; fitting is forbidden."""
from pathlib import Path
import importlib.util
path = Path(__file__).resolve().parents[1] / "track_variant_mixture_20261105/quote151.py"
spec = importlib.util.spec_from_file_location("heterogeneous_original_quote151", path)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
CONFIG = original.CONFIG
predict_quote_rows = original.predict_quote_rows
input_paths = original.input_paths
def source_paths():
    return [Path(__file__), *original.source_paths()]
